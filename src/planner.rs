//! PewPew Pilot VAM: camera + LiDAR vision-action planner.
//!
//! Runs the ONNX graphs exported by `python3 -m vam.export`:
//! a frozen DINOv2 encoder for the forward camera, then a small fusion head
//! that also sees a LiDAR bird's-eye-view raster and the ego state (speed,
//! yaw rate from LiDAR odometry) plus a navigation command, and predicts the
//! next 3 s of ego waypoints. A pure-pursuit controller turns the path into
//! steering / speed actions for the Twizy.
//!
//! Preprocessing here must stay identical to `vam/common.py`; the shared
//! constants are read from `models/pewpew_vam.json`.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::loader::DurLARSequence;
use crate::perception::{build_session, ort_env, resize_rgb_to_chw};

pub const META_FILE: &str = "pewpew_vam.json";
const PLAN_CACHE_CAP: usize = 400;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageSpec {
    pub modality: String,
    pub height: usize,
    pub width: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BevSpec {
    pub x_min: f32,
    pub x_max: f32,
    pub y_min: f32,
    pub y_max: f32,
    pub res: f32,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub ground_z: f32,
    pub ego_radius: f32,
    pub obstacle_z: [f32; 2],
    pub ground_band: [f32; 2],
    pub count_norm: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RouteCommandSpec {
    pub lookahead_m: f64,
    pub max_frames: usize,
    pub threshold_deg: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VehicleSpec {
    pub name: String,
    pub wheelbase_m: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VamMeta {
    pub name: String,
    pub version: u32,
    pub backbone: String,
    pub heads: HashMap<String, String>,
    #[serde(default)]
    pub trained_on: Vec<String>,
    pub image: ImageSpec,
    pub bev: BevSpec,
    pub waypoint_times: Vec<f64>,
    pub commands: Vec<String>,
    pub route_command: RouteCommandSpec,
    pub vehicle: VehicleSpec,
    #[serde(default)]
    pub metrics: serde_json::Value,
    /// Optional MeanFlow generative heads (same routing as `heads`).
    #[serde(default)]
    pub flow_heads: HashMap<String, String>,
    /// Fixed (K, 6, 2) noise for one-step sampling; sample 0 is all zeros.
    #[serde(default)]
    pub flow_noise: Vec<Vec<[f32; 2]>>,
    #[serde(default)]
    pub flow_metrics: serde_json::Value,
}

struct PlannerEngine {
    meta: VamMeta,
    models_dir: PathBuf,
    device: &'static str,
    backbone: Mutex<Session>,
    heads: Mutex<HashMap<String, Arc<Mutex<Session>>>>,
}

static ENGINE: OnceLock<Result<PlannerEngine, String>> = OnceLock::new();

#[derive(Default)]
struct PlanCache {
    order: VecDeque<String>,
    entries: HashMap<String, Arc<String>>,
}

static PLAN_CACHE: OnceLock<Mutex<PlanCache>> = OnceLock::new();

pub struct Poses {
    pub ids: Vec<String>,
    pub times: Vec<f64>,
    pub mats: Vec<[[f64; 4]; 4]>,
    index: HashMap<String, usize>,
}

type PoseCache = HashMap<PathBuf, (SystemTime, Arc<Poses>)>;
static POSES: OnceLock<Mutex<PoseCache>> = OnceLock::new();

pub fn models_available(models_dir: &Path) -> bool {
    models_dir.join(META_FILE).is_file()
}

fn read_meta(models_dir: &Path) -> Result<VamMeta, String> {
    let path = models_dir.join(META_FILE);
    let text = fs::read_to_string(&path).map_err(|_| {
        format!(
            "{} missing. Train and export the planner: python3 -m vam.odometry && python3 -m vam.build_dataset && python3 -m vam.train && python3 -m vam.export",
            path.display()
        )
    })?;
    serde_json::from_str(&text).map_err(|e| format!("Invalid {}: {e}", path.display()))
}

fn cpu_session(env: &ort::environment::Environment, path: &Path) -> Result<Session, String> {
    let builder = Session::builder(env).map_err(|e| format!("Session builder error: {e}"))?;
    let mut builder = builder
        .with_optimization_level(GraphOptimizationLevel::All)
        .unwrap_or_else(|e| e.recover());
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))
}

fn engine(models_dir: &Path) -> Result<&'static PlannerEngine, String> {
    if ENGINE.get().is_none() && !models_available(models_dir) {
        // Don't latch the error: the models may be exported while the server runs.
        return Err(read_meta(models_dir).err().unwrap_or_default());
    }
    ENGINE
        .get_or_init(|| {
            let meta = read_meta(models_dir)?;
            let env = ort_env()?;
            let bb_path = models_dir.join(&meta.backbone);
            if !bb_path.is_file() {
                return Err(format!("{} missing. Run `python3 -m vam.export`.", bb_path.display()));
            }
            let cache = models_dir.join(".coreml_cache").join("vam_backbone");
            let _ = fs::create_dir_all(&cache);
            let (backbone, coreml) = build_session(env, &bb_path, true, &cache)?;
            Ok(PlannerEngine {
                meta,
                models_dir: models_dir.to_path_buf(),
                device: if coreml { "coreml" } else { "cpu" },
                backbone: Mutex::new(backbone),
                heads: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

pub fn init_planner_in_background(models_dir: PathBuf) {
    if models_available(&models_dir) {
        std::thread::spawn(move || {
            let _ = engine(&models_dir);
        });
    }
}

impl PlannerEngine {
    fn head_file(&self, seq_name: &str) -> String {
        self.meta
            .heads
            .get(seq_name)
            .or_else(|| self.meta.heads.get("*"))
            .cloned()
            .unwrap_or_default()
    }

    fn flow_head_file(&self, seq_name: &str) -> Option<String> {
        if self.meta.flow_noise.is_empty() {
            return None;
        }
        self.meta
            .flow_heads
            .get(seq_name)
            .or_else(|| self.meta.flow_heads.get("*"))
            .cloned()
    }

    fn head(&self, file: &str) -> Result<Arc<Mutex<Session>>, String> {
        let mut heads = self.heads.lock().map_err(|_| "planner head cache poisoned".to_string())?;
        if let Some(h) = heads.get(file) {
            return Ok(Arc::clone(h));
        }
        let env = ort_env()?;
        // The fusion head is tiny; CPU avoids CoreML partitioning overhead.
        let session = Arc::new(Mutex::new(cpu_session(env, &self.models_dir.join(file))?));
        heads.insert(file.to_string(), Arc::clone(&session));
        Ok(session)
    }
}

#[derive(Serialize)]
pub struct PlannerStatus {
    pub available: bool,
    pub device: &'static str,
    pub detail: Option<String>,
    pub meta: Option<VamMeta>,
}

pub fn planner_status(models_dir: &Path) -> PlannerStatus {
    match read_meta(models_dir) {
        Ok(meta) => PlannerStatus {
            available: true,
            device: ENGINE
                .get()
                .and_then(|e| e.as_ref().ok())
                .map(|e| e.device)
                .unwrap_or(if cfg!(target_os = "macos") { "coreml" } else { "cpu" }),
            detail: None,
            meta: Some(meta),
        },
        Err(e) => PlannerStatus {
            available: false,
            device: "none",
            detail: Some(e),
            meta: None,
        },
    }
}

// ---------------------------------------------------------------------------
// Ego poses from LiDAR odometry (data/<seq>/vam/poses.txt)
// ---------------------------------------------------------------------------

pub fn load_poses(seq: &DurLARSequence) -> Option<Arc<Poses>> {
    let path = seq.path.join("vam").join("poses.txt");
    let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok()?;
    let cache = POSES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some((t, p)) = guard.get(&path)
        && *t == mtime
    {
        return Some(Arc::clone(p));
    }
    let text = fs::read_to_string(&path).ok()?;
    let mut ids = Vec::new();
    let mut times = Vec::new();
    let mut mats = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(fid) = parts.next() else { continue };
        let vals: Vec<f64> = parts.filter_map(|v| v.parse().ok()).collect();
        let (t, m) = match vals.len() {
            13 => (vals[0], &vals[1..]),
            12 => (ids.len() as f64 * 0.1, &vals[..]),
            _ => continue,
        };
        let mut mat = [[0.0; 4]; 4];
        for r in 0..3 {
            for c in 0..4 {
                mat[r][c] = m[r * 4 + c];
            }
        }
        mat[3][3] = 1.0;
        ids.push(fid.to_string());
        times.push(t);
        mats.push(mat);
    }
    if ids.is_empty() {
        return None;
    }
    let index = ids.iter().enumerate().map(|(i, id)| (id.clone(), i)).collect();
    let poses = Arc::new(Poses { ids, times, mats, index });
    if let Ok(mut guard) = cache.lock() {
        guard.insert(path, (mtime, Arc::clone(&poses)));
    }
    Some(poses)
}

fn rigid_inv(t: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = t[c][r];
        }
        out[r][3] = -(t[0][r] * t[0][3] + t[1][r] * t[1][3] + t[2][r] * t[2][3]);
    }
    out[3][3] = 1.0;
    out
}

fn matmul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

fn yaw_of(t: &[[f64; 4]; 4]) -> f64 {
    t[1][0].atan2(t[0][0])
}

/// Causal speed (m/s) and yaw rate (rad/s) over the last 3 frames.
pub fn ego_measurements(p: &Poses, k: usize) -> (f64, f64) {
    let n = p.mats.len();
    let (mut j, mut k) = (k.saturating_sub(3), k);
    if k == j {
        j = 0;
        k = 1.min(n - 1);
        if k == j {
            return (0.0, 0.0);
        }
    }
    let rel = matmul(&rigid_inv(&p.mats[j]), &p.mats[k]);
    let dt = (p.times[k] - p.times[j]).max(1e-3);
    (rel[0][3].hypot(rel[1][3]) / dt, yaw_of(&rel) / dt)
}

/// Recorded ego positions at t_k + `times`, expressed in frame k.
pub fn future_waypoints(p: &Poses, k: usize, times: &[f64]) -> Vec<[f64; 2]> {
    let n = p.mats.len();
    let inv = rigid_inv(&p.mats[k]);
    let xy = |i: usize| -> [f64; 2] {
        let m = &p.mats[i];
        [
            inv[0][0] * m[0][3] + inv[0][1] * m[1][3] + inv[0][2] * m[2][3] + inv[0][3],
            inv[1][0] * m[0][3] + inv[1][1] * m[1][3] + inv[1][2] * m[2][3] + inv[1][3],
        ]
    };
    let t_last = p.times[n - 1];
    let mut out = Vec::new();
    for &dt in times {
        let tau = p.times[k] + dt;
        if tau > t_last + 1e-6 || n < 2 {
            break;
        }
        let mut j = p.times.partition_point(|&t| t <= tau).saturating_sub(1);
        j = j.max(k).min(n - 2);
        let a = ((tau - p.times[j]) / (p.times[j + 1] - p.times[j]).max(1e-6)).clamp(0.0, 1.0);
        let (pj, pj1) = (xy(j), xy(j + 1));
        out.push([(1.0 - a) * pj[0] + a * pj1[0], (1.0 - a) * pj[1] + a * pj1[1]]);
    }
    out
}

/// Turn intent over the next stretch of the recorded route (stand-in for a
/// navigation system's turn-by-turn instruction). 0 = left, 1 = straight, 2 = right.
pub fn route_command(p: &Poses, k: usize, spec: &RouteCommandSpec) -> usize {
    let n = p.mats.len();
    let mut dist = 0.0;
    let mut last = k;
    for j in (k + 1)..n.min(k + spec.max_frames + 1) {
        dist += (p.mats[j][0][3] - p.mats[j - 1][0][3]).hypot(p.mats[j][1][3] - p.mats[j - 1][1][3]);
        last = j;
        if dist >= spec.lookahead_m {
            break;
        }
    }
    if dist < 2.0 {
        return 1;
    }
    let dyaw = yaw_of(&matmul(&rigid_inv(&p.mats[k]), &p.mats[last])).to_degrees();
    if dyaw > spec.threshold_deg {
        0
    } else if dyaw < -spec.threshold_deg {
        2
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// LiDAR bird's-eye-view raster (mirror of vam.common.build_bev)
// ---------------------------------------------------------------------------

pub fn build_bev(points: &[[f32; 4]], s: &BevSpec) -> Vec<f32> {
    let (h, w) = (s.height, s.width);
    let cells = h * w;
    let mut n_obs = vec![0u32; cells];
    let mut n_gnd = vec![0u32; cells];
    let mut hmax = vec![0.0f32; cells];
    let mut refl = vec![0.0f64; cells];

    for &[x, y, z, inten] in points {
        if !(x.is_finite() && y.is_finite() && z.is_finite() && inten.is_finite()) {
            continue;
        }
        if x.hypot(y) < s.ego_radius {
            continue;
        }
        let row = ((s.x_max - x) / s.res).floor();
        let col = ((s.y_max - y) / s.res).floor();
        if row < 0.0 || col < 0.0 || row >= h as f32 || col >= w as f32 {
            continue;
        }
        let idx = row as usize * w + col as usize;
        let zr = z - s.ground_z;
        if zr >= s.obstacle_z[0] && zr < s.obstacle_z[1] {
            n_obs[idx] += 1;
            if zr > hmax[idx] {
                hmax[idx] = zr;
            }
        }
        if zr >= s.ground_band[0] && zr < s.ground_band[1] {
            n_gnd[idx] += 1;
            refl[idx] += (inten.min(255.0) / 255.0) as f64;
        }
    }

    let mut bev = vec![0.0f32; s.channels * cells];
    for i in 0..cells {
        bev[i] = ((n_obs[i] as f32).ln_1p() / s.count_norm).min(1.0);
        bev[cells + i] = (hmax[i] / s.obstacle_z[1]).min(1.0);
        bev[2 * cells + i] = ((n_gnd[i] as f32).ln_1p() / s.count_norm).min(1.0);
        bev[3 * cells + i] = if n_gnd[i] > 0 {
            (refl[i] / n_gnd[i] as f64) as f32
        } else {
            0.0
        };
    }
    bev
}

// ---------------------------------------------------------------------------
// Pure-pursuit controls on the predicted path
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Controls {
    pub steer_deg: f64,
    pub curvature: f64,
    pub lookahead_m: f64,
    pub target_speed_mps: f64,
    pub accel_mps2: f64,
    pub action: &'static str,
}

fn point_at_arclength(pts: &[[f64; 2]], target: f64) -> [f64; 2] {
    let mut acc = 0.0;
    for seg in pts.windows(2) {
        let len = (seg[1][0] - seg[0][0]).hypot(seg[1][1] - seg[0][1]);
        if acc + len >= target && len > 1e-9 {
            let a = (target - acc) / len;
            return [seg[0][0] + a * (seg[1][0] - seg[0][0]), seg[0][1] + a * (seg[1][1] - seg[0][1])];
        }
        acc += len;
    }
    *pts.last().unwrap_or(&[0.0, 0.0])
}

pub fn pure_pursuit(wps: &[[f64; 2]], times: &[f64], v_now: f64, wheelbase: f64) -> Controls {
    let mut path = vec![[0.0, 0.0]];
    path.extend_from_slice(wps);
    let length: f64 = path
        .windows(2)
        .map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1]))
        .sum();
    let target_speed = if wps.len() >= 2 && times.len() >= 2 {
        (wps[1][0] - wps[0][0]).hypot(wps[1][1] - wps[0][1]) / (times[1] - times[0]).max(1e-3)
    } else if let (Some(w), Some(t)) = (wps.first(), times.first()) {
        w[0].hypot(w[1]) / t.max(1e-3)
    } else {
        0.0
    };
    let lookahead = (1.2 * target_speed.max(v_now)).clamp(3.0, 12.0);
    let (curvature, used) = if length < 0.5 {
        (0.0, 0.0)
    } else {
        let la = lookahead.min(length);
        let [x, y] = point_at_arclength(&path, la);
        let d2 = x * x + y * y;
        (if d2 > 1e-6 { 2.0 * y / d2 } else { 0.0 }, la)
    };
    let accel = (target_speed - v_now) / 0.75;
    let action = if target_speed < 0.3 && v_now < 0.5 {
        "hold"
    } else if accel < -0.8 {
        "brake"
    } else if accel > 0.5 {
        "accelerate"
    } else {
        "cruise"
    };
    Controls {
        steer_deg: round_n((curvature * wheelbase).atan().to_degrees(), 2),
        curvature: round_n(curvature, 4),
        lookahead_m: round_n(used, 2),
        target_speed_mps: round_n(target_speed, 2),
        accel_mps2: round_n(accel, 2),
        action,
    }
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct PlanError {
    ade: f64,
    fde: f64,
    horizon_s: f64,
}

#[derive(Serialize)]
struct FlowBranch {
    /// Zero-noise sample: the deterministic MeanFlow plan.
    waypoints: Vec<[f64; 2]>,
    /// All K one-step samples (index 0 == `waypoints`).
    samples: Vec<Vec<[f64; 2]>>,
    controls: Controls,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<PlanError>,
    /// Best-of-K error vs the recorded driver.
    #[serde(skip_serializing_if = "Option::is_none")]
    best_error: Option<PlanError>,
}

#[derive(Serialize)]
struct PlanBranch {
    command: String,
    waypoints: Vec<[f64; 2]>,
    controls: Controls,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<PlanError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    flow: Option<FlowBranch>,
}

#[derive(Serialize)]
struct EgoState {
    speed_mps: f64,
    yaw_rate: f64,
    source: &'static str,
}

#[derive(Serialize)]
struct PlanResponse {
    frame_id: String,
    model: String,
    head: String,
    out_of_sample: bool,
    device: &'static str,
    inference_ms: f64,
    times: Vec<f64>,
    route_command: String,
    ego: EgoState,
    plans: Vec<PlanBranch>,
    ground_truth: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    flow_head: Option<String>,
}

fn round_n(v: f64, d: i32) -> f64 {
    let f = 10f64.powi(d);
    (v * f).round() / f
}

fn plan_error(pred: &[[f64; 2]], gt: &[[f64; 2]], times: &[f64]) -> Option<PlanError> {
    let n = pred.len().min(gt.len());
    if n == 0 {
        return None;
    }
    let errs: Vec<f64> = (0..n)
        .map(|i| (pred[i][0] - gt[i][0]).hypot(pred[i][1] - gt[i][1]))
        .collect();
    Some(PlanError {
        ade: round_n(errs.iter().sum::<f64>() / n as f64, 2),
        fde: round_n(errs[n - 1], 2),
        horizon_s: times[n - 1],
    })
}

fn cache_get(key: &str) -> Option<Arc<String>> {
    PLAN_CACHE.get_or_init(Default::default).lock().ok()?.entries.get(key).cloned()
}

fn cache_put(key: String, value: Arc<String>) {
    if let Ok(mut c) = PLAN_CACHE.get_or_init(Default::default).lock() {
        if c.entries.insert(key.clone(), value).is_none() {
            c.order.push_back(key);
        }
        while c.order.len() > PLAN_CACHE_CAP {
            if let Some(old) = c.order.pop_front() {
                c.entries.remove(&old);
            }
        }
    }
}

pub fn run_plan_json(seq: &DurLARSequence, frame_id: &str, models_dir: &Path) -> Result<Arc<String>, String> {
    let poses = load_poses(seq).ok_or_else(|| {
        format!(
            "No LiDAR odometry for {}. Run `python3 -m vam.odometry --sequence {}`.",
            seq.name,
            seq.path.display()
        )
    })?;
    let key = format!("{}|{}|{}", seq.path.display(), frame_id, poses.ids.len());
    if let Some(hit) = cache_get(&key) {
        return Ok(hit);
    }
    let eng = engine(models_dir)?;
    let meta = &eng.meta;
    let k = *poses
        .index
        .get(frame_id)
        .ok_or_else(|| format!("Frame {frame_id} has no odometry pose"))?;
    let img_path = seq
        .image_path(&meta.image.modality, frame_id)
        .ok_or_else(|| format!("No {} image for frame {frame_id}", meta.image.modality))?;

    let t0 = Instant::now();
    let (speed, yaw_rate) = ego_measurements(&poses, k);
    let route_cmd = route_command(&poses, k, &meta.route_command);
    let gt = future_waypoints(&poses, k, &meta.waypoint_times);

    let (img_res, bev) = std::thread::scope(|s| {
        let img_handle = s.spawn(|| -> Result<Vec<f32>, String> {
            let rgb = image::open(&img_path)
                .map_err(|e| format!("Failed to decode {}: {e}", img_path.display()))?
                .to_rgb8();
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            let inv_std = meta.image.std.map(|v| 1.0 / v);
            Ok(resize_rgb_to_chw(
                rgb.as_raw(),
                w,
                h,
                meta.image.width,
                meta.image.height,
                meta.image.mean,
                inv_std,
            ))
        });
        let bev = build_bev(&seq.load_points(frame_id, 1), &meta.bev);
        let img = img_handle
            .join()
            .map_err(|_| "image worker panicked".to_string())
            .and_then(|r| r);
        (img, bev)
    });
    let pixels = img_res?;

    let tokens: Vec<f32> = {
        let input = Tensor::from_array((
            [1usize, 3, meta.image.height, meta.image.width],
            pixels.into_boxed_slice(),
        ))
        .map_err(|e| format!("backbone tensor error: {e}"))?;
        let mut sess = eng.backbone.lock().map_err(|_| "backbone mutex poisoned".to_string())?;
        let outputs = sess
            .run(ort::inputs![input])
            .map_err(|e| format!("backbone inference failed: {e}"))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract tokens: {e}"))?;
        data.to_vec()
    };
    let n_tokens = tokens.len() / 384;

    let head_file = eng.head_file(&seq.name);
    let head = eng.head(&head_file)?;
    let flow_file = eng.flow_head_file(&seq.name);
    let flow_head = match &flow_file {
        Some(f) => Some(eng.head(f)?),
        None => None,
    };
    let k_samples = meta.flow_noise.len();
    let n_wp = meta.waypoint_times.len();
    let noise_flat: Vec<f32> = meta.flow_noise.iter().flatten().flat_map(|p| [p[0], p[1]]).collect();
    let mut plans = Vec::with_capacity(meta.commands.len());
    for (ci, cmd_name) in meta.commands.iter().enumerate() {
        let mut onehot = vec![0.0f32; meta.commands.len()];
        onehot[ci] = 1.0;
        let inputs = ort::inputs![
            "tokens" => Tensor::from_array(([1usize, n_tokens, 384], tokens.clone().into_boxed_slice()))
                .map_err(|e| format!("tokens tensor error: {e}"))?,
            "bev" => Tensor::from_array(([1usize, meta.bev.channels, meta.bev.height, meta.bev.width], bev.clone().into_boxed_slice()))
                .map_err(|e| format!("bev tensor error: {e}"))?,
            "meas" => Tensor::from_array(([1usize, 2], vec![speed as f32, yaw_rate as f32].into_boxed_slice()))
                .map_err(|e| format!("meas tensor error: {e}"))?,
            "command" => Tensor::from_array(([1usize, meta.commands.len()], onehot.into_boxed_slice()))
                .map_err(|e| format!("command tensor error: {e}"))?,
        ];
        let mut sess = head.lock().map_err(|_| "head mutex poisoned".to_string())?;
        let outputs = sess.run(inputs).map_err(|e| format!("planner head failed: {e}"))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract waypoints: {e}"))?;
        let wps: Vec<[f64; 2]> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| [round_n(c[0] as f64, 3), round_n(c[1] as f64, 3)])
            .collect();
        drop(outputs);
        drop(sess);

        let flow = match &flow_head {
            Some(fh) if noise_flat.len() == k_samples * n_wp * 2 => {
                let mut onehot = vec![0.0f32; meta.commands.len()];
                onehot[ci] = 1.0;
                let inputs = ort::inputs![
                    "tokens" => Tensor::from_array(([1usize, n_tokens, 384], tokens.clone().into_boxed_slice()))
                        .map_err(|e| format!("tokens tensor error: {e}"))?,
                    "bev" => Tensor::from_array(([1usize, meta.bev.channels, meta.bev.height, meta.bev.width], bev.clone().into_boxed_slice()))
                        .map_err(|e| format!("bev tensor error: {e}"))?,
                    "meas" => Tensor::from_array(([1usize, 2], vec![speed as f32, yaw_rate as f32].into_boxed_slice()))
                        .map_err(|e| format!("meas tensor error: {e}"))?,
                    "command" => Tensor::from_array(([1usize, meta.commands.len()], onehot.into_boxed_slice()))
                        .map_err(|e| format!("command tensor error: {e}"))?,
                    "noise" => Tensor::from_array(([1usize, k_samples, n_wp, 2], noise_flat.clone().into_boxed_slice()))
                        .map_err(|e| format!("noise tensor error: {e}"))?,
                ];
                let mut fs = fh.lock().map_err(|_| "flow head mutex poisoned".to_string())?;
                let out = fs.run(inputs).map_err(|e| format!("MeanFlow head failed: {e}"))?;
                let (_, data) = out[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Failed to extract MeanFlow samples: {e}"))?;
                let samples: Vec<Vec<[f64; 2]>> = data
                    .as_chunks::<2>()
                    .0
                    .chunks(n_wp)
                    .map(|traj| traj.iter().map(|c| [round_n(c[0] as f64, 3), round_n(c[1] as f64, 3)]).collect())
                    .collect();
                let centre = samples.first().cloned().unwrap_or_default();
                let best_error = samples
                    .iter()
                    .filter_map(|s| plan_error(s, &gt, &meta.waypoint_times))
                    .min_by(|a, b| a.ade.total_cmp(&b.ade));
                Some(FlowBranch {
                    controls: pure_pursuit(&centre, &meta.waypoint_times, speed, meta.vehicle.wheelbase_m),
                    error: plan_error(&centre, &gt, &meta.waypoint_times),
                    best_error,
                    waypoints: centre,
                    samples,
                })
            }
            _ => None,
        };

        plans.push(PlanBranch {
            command: cmd_name.clone(),
            controls: pure_pursuit(&wps, &meta.waypoint_times, speed, meta.vehicle.wheelbase_m),
            error: plan_error(&wps, &gt, &meta.waypoint_times),
            waypoints: wps,
            flow,
        });
    }

    let out_of_sample = meta.heads.contains_key(&seq.name) || !meta.trained_on.iter().any(|s| s == &seq.name);
    let response = PlanResponse {
        frame_id: frame_id.to_string(),
        model: meta.name.clone(),
        head: head_file,
        out_of_sample,
        device: eng.device,
        inference_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 1),
        times: meta.waypoint_times.clone(),
        route_command: meta.commands.get(route_cmd).cloned().unwrap_or_default(),
        ego: EgoState {
            speed_mps: round_n(speed, 3),
            yaw_rate: round_n(yaw_rate, 4),
            source: "lidar_odometry",
        },
        plans,
        ground_truth: gt.iter().map(|p| [round_n(p[0], 3), round_n(p[1], 3)]).collect(),
        flow_head: flow_file,
    };
    let json = Arc::new(serde_json::to_string(&response).map_err(|e| e.to_string())?);
    cache_put(key, Arc::clone(&json));
    Ok(json)
}

#[derive(Serialize)]
pub struct TrajectoryResponse {
    pub sequence: String,
    pub frame_ids: Vec<String>,
    pub times: Vec<f64>,
    /// [x, y, yaw] of the LiDAR in the first frame's coordinates.
    pub poses: Vec<[f64; 3]>,
}

pub fn trajectory(seq: &DurLARSequence) -> Option<TrajectoryResponse> {
    let p = load_poses(seq)?;
    Some(TrajectoryResponse {
        sequence: seq.name.clone(),
        frame_ids: p.ids.clone(),
        times: p.times.clone(),
        poses: p
            .mats
            .iter()
            .map(|m| [round_n(m[0][3], 3), round_n(m[1][3], 3), round_n(yaw_of(m), 4)])
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight_poses(n: usize, step: f64) -> Poses {
        let mut mats = Vec::new();
        let mut ids = Vec::new();
        let mut times = Vec::new();
        for i in 0..n {
            let mut m = [[0.0; 4]; 4];
            for d in 0..4 {
                m[d][d] = 1.0;
            }
            m[0][3] = i as f64 * step;
            mats.push(m);
            ids.push(format!("{i:010}"));
            times.push(i as f64 * 0.1);
        }
        let index = ids.iter().enumerate().map(|(i, id)| (id.clone(), i)).collect();
        Poses { ids, times, mats, index }
    }

    #[test]
    fn straight_line_measurements_and_labels() {
        let p = straight_poses(60, 0.5);
        let (v, w) = ego_measurements(&p, 10);
        assert!((v - 5.0).abs() < 1e-9 && w.abs() < 1e-12);
        let wps = future_waypoints(&p, 10, &[0.5, 1.0, 3.0]);
        assert_eq!(wps.len(), 3);
        assert!((wps[0][0] - 2.5).abs() < 1e-9 && (wps[2][0] - 15.0).abs() < 1e-9);
        let spec = RouteCommandSpec { lookahead_m: 25.0, max_frames: 60, threshold_deg: 30.0 };
        assert_eq!(route_command(&p, 10, &spec), 1);
    }

    #[test]
    fn pure_pursuit_turns_toward_left_path() {
        let times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let wps: Vec<[f64; 2]> = (1..=6)
            .map(|i| {
                let a = i as f64 * 0.12;
                [10.0 * a.sin(), 10.0 * (1.0 - a.cos())]
            })
            .collect();
        let c = pure_pursuit(&wps, &times, 2.4, 1.686);
        assert!(c.steer_deg > 0.0, "left path must steer left: {c:?}");
        assert!((c.curvature - 0.1).abs() < 0.02, "R=10 m arc: {c:?}");
    }

    #[test]
    fn bev_counts_obstacles_and_ground() {
        let spec = BevSpec {
            x_min: -12.0, x_max: 36.0, y_min: -24.0, y_max: 24.0, res: 0.375, height: 128, width: 128,
            channels: 4, ground_z: -1.7, ego_radius: 2.0, obstacle_z: [0.3, 3.5], ground_band: [-0.5, 0.3],
            count_norm: (24.0f32).ln_1p(),
        };
        let pts = [[10.0, 0.1, 0.0, 50.0], [10.0, 0.1, -1.7, 100.0], [0.5, 0.0, 0.0, 1.0]];
        let bev = build_bev(&pts, &spec);
        let row = ((36.0f32 - 10.0) / 0.375).floor() as usize;
        let col = ((24.0f32 - 0.1) / 0.375).floor() as usize;
        let i = row * 128 + col;
        let cells = 128 * 128;
        assert!(bev[i] > 0.0 && bev[cells + i] > 0.0 && bev[2 * cells + i] > 0.0);
        assert!((bev[3 * cells + i] - 100.0 / 255.0).abs() < 1e-6);
        assert_eq!(bev.iter().filter(|v| **v > 0.0).count(), 4, "ego return must be dropped");
    }
}
