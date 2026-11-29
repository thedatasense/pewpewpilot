# PewPewPilot · Full Self-Guessing

An interactive autonomous-driving cockpit for **128-channel Ouster LiDAR** and calibrated stereo cameras, with **on-device Apple Silicon perception** and a learned **camera + LiDAR vision-action planner**. A **Rust (`axum` + `ort`) backend** streams the sensors and runs the models; a **WebGL cockpit** shows the forward camera with projected LiDAR, 3D detections, a dense 3D scene, and the planner's predicted path, steering and speed.

<p align="center">
  <img src="docs/pewpew-meanflow.gif" alt="PewPew Pilot driving the Dec 09 drive: the forward camera with projected LiDAR returns, the planner's predicted 3-second path with 1, 2 and 3 second ticks, the driver's actual path as amber dashes, 3D detection labels, the bird's-eye radar and the Pilot card with steering wheel, target speed and action" width="780">
</p>
<p align="center"><sub>PewPew Pilot on a drive it never trained on. <a href="docs/pewpew-meanflow.mp4">Watch the full 40-second video (MP4)</a>.</sub></p>

<p align="center">
  <img src="docs/how-it-works.svg" alt="How PewPewPilot works: Raw Ouster OS1-128 LiDAR and Forward Camera flow through local CoreML RT-DETR + Depth Anything V2 sensor fusion in Rust to render a WebGL cockpit with 3D road mesh, 3D vehicle/pedestrian boxes, and dense RGB depth completion." width="780">
</p>

**Contents:** [What's inside](#whats-inside) · [Quick start](#quick-start) · [Cockpit controls](#cockpit-controls) · [Perception pipeline](#perception-pipeline) · [PewPew Pilot planner](#pewpew-pilot--camera--lidar-vision-action-model) · [Results](#results) · [Train it yourself](#train-it-yourself) · [API reference](#api-reference) · [Configuration](#configuration) · [Repository layout](#repository-layout) · [Data](#data) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations) · [Licences and citations](#licences-and-citations)

## What's inside

| Layer | Code | What it does |
| --- | --- | --- |
| Sensor streaming | [`src/loader.rs`](src/loader.rs), [`src/main.rs`](src/main.rs) | Serves 262k-point OS1-128 scans (`[x, y, z, intensity]` float32), forward camera images (`image_02` colour, `image_01` mono), the LiDAR's 360° ambient and reflectivity panoramas, GPS/IMU/lux telemetry, and calibration (`P_rect`, `R|T`). |
| Perception | [`src/perception.rs`](src/perception.rs) | Runs **RT-DETR** (`PekingU/rtdetr_r50vd`) and **Depth Anything V2 Small** through ONNX Runtime with the CoreML execution provider, aligns relative depth to metric LiDAR, lifts 2D detections to oriented 3D boxes, and builds a road mesh and a dense coloured point fill. Results cache to `data/<drive>/perception/`. |
| Planner | [`vam/`](vam), [`src/planner.rs`](src/planner.rs) | **PewPew Pilot**: an imitation-learned driving policy that fuses camera, LiDAR, ego state and a navigation command to predict the next 3 s of motion, with a regression head and a **MeanFlow** generative head. Pure pursuit turns the path into steering and speed. |
| Cockpit | [`static/`](static) | WebGL + Canvas HUD: full-bleed camera with LiDAR overlay and AR path, 3D chase/BEV/hood/front views, detection pills, bird's-eye radar, Pilot card, playback, and a click-to-measure return inspector. |

## Quick start

**Requirements:** macOS on Apple Silicon is recommended (CoreML acceleration); Linux and Intel Macs fall back to CPU. You need [Rust](https://rustup.rs) for the server and Python 3.10+ for the data and model scripts.

```sh
# 1. Get data: 12 frames of the first DurLAR drive (or see "Data" for all five drives)
python3 -m pip install huggingface_hub
python3 download_durlar.py --exemplar-only --frames 12

# 2. Optional: export the perception models for live 3D detection and depth
python3 -m pip install torch transformers onnx
python3 export_onnx_models.py

# 3. Build and run the server
./run_viewer.sh            # http://127.0.0.1:8000  (./run_viewer.sh 8080 for another port)
```

`run_viewer.sh` rebuilds the release binary whenever a Rust source file changes. Without real data, `python3 generate_sample_data.py` creates a synthetic drive. The planner needs the extra steps in [Train it yourself](#train-it-yourself), or you can download the trained model (see [Pretrained model](#pretrained-model)).

To bundle a drive into a single offline HTML file (no server; the AI features are off in this mode):

```sh
python3 export_sample_viewer.py pewpewpilot-viewer.html --sequence data/DurLAR_20210716_S
```

## Cockpit controls

| Control | What it does |
| --- | --- |
| **Video + LiDAR** | Full-screen forward camera with calibrated LiDAR overlay, the AR drive path, and corner detection brackets. The 3D view stays live in the picture-in-picture. |
| **3D Chase**, **BEV**, **Hood**, **Front** (`1`–`5`) | Low chase camera behind the ego car, top-down bird's-eye radar, roof-LiDAR origin, or front-facing lookback. `⇄` swaps main view and PIP; `⤢` enlarges the PIP. |
| **PewPew AI** (`A`) | Toggles perception: 3D objects, road mesh, dense depth fill. Settings → **Precompute 60f** caches frames ahead for smooth 10 Hz playback. |
| **Pilot** (`P`) | Toggles the PewPew Pilot planner. The camera, 3D and radar views show the predicted 3 s path (blue, ticks at 1/2/3 s), the driver's actual path (amber dashes), and the other commands' paths (dotted). The Pilot card shows a steering wheel, steer angle, target speed, an accelerate/cruise/brake/hold action, and how far the plan is from the driver at 3 s. |
| **Route / ← / ↑ / →** | Navigation command for the planner. **Route** follows the recorded drive's turn-by-turn intent; the amber dot marks the turn it takes. The arrows force turn-left, follow-lane or turn-right. Switching is instant (all three are computed every frame). |
| **Regression / MeanFlow** (`M`) | Switches planner heads. MeanFlow also draws its 6 sampled plans in violet and reports the best sample's error. |
| **Lasers** | Projects filtered LiDAR returns onto the camera image with the active palette. |
| **Return inspector** | Click any point in the camera or 3D view for metric range, forward, left, height and intensity, matched across views. |
| **Color Cam / Mono Cam / 360° Ambient / 360° Reflectivity** | Switches the camera feed, including the roof LiDAR's panoramic near-IR and reflectivity images. |
| **Playback** | `Space` play/pause (0.5×–5×, 1× = 10 Hz), `←`/`→` step frames, timeline scrub, loop. |
| **Settings** | Range and height filters, intensity floor, point size, sampling, overlay opacity, and toggles for grid, ego car and path, road mesh, depth fill, 3D objects, driver's path, other command paths, and sensor axes. |
| **Telemetry** | GPS, IMU and lux readings when the drive has them (the DurLAR_S exemplars do not; speed then comes from LiDAR odometry). |

Coordinates are in the LiDAR frame: `+x` forward, `+y` left, `+z` up.

## Perception pipeline

Each frame, [`src/perception.rs`](src/perception.rs) runs three things in parallel: RT-DETR on the camera (640×640), Depth Anything V2 Small (518×518), and LiDAR projection into the image. Then it:

1. **Makes depth metric.** It fits inverse depth to the projected LiDAR returns with a two-stage least-squares fit that trims outliers by median absolute deviation, turning relative depth into metres.
2. **Lifts detections to 3D.** For each driving-relevant class (person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, dog), it clusters the LiDAR returns inside the box, estimates heading from the cluster's principal axis, and falls back to the depth map when the box has too few returns.
3. **Builds the scene.** A smoothed 35×21 road mesh from ground returns, coloured from the camera, plus a dense camera-coloured point fill from metric depth.
4. **Caches** the result as JSON under `data/<drive>/perception/<frame>.json`, so a cached frame is served in under 0.5 ms.

### Depth Anything V2

Depth Anything V2 is a foundation model for monocular depth. Its teacher is trained only on synthetic images, avoiding the noisy labels of real-image depth. The teacher then pseudo-labels large amounts of real images, and a student is trained on those. The project uses the Small model twice: for metric depth in perception, and, frozen, as the planner's image encoder.

## PewPew Pilot · camera + LiDAR vision-action model

PewPew Pilot is an end-to-end driving policy learned by imitation from the recorded drives. Each frame it looks at the forward camera and the roof LiDAR, takes the car's current speed and yaw rate plus a navigation command, and predicts where the car will be at 0.5, 1.0, … 3.0 s. A pure-pursuit controller turns that path into a steering angle, a target speed and an action for the Renault Twizy that recorded DurLAR.

```mermaid
flowchart LR
  cam["Forward camera<br/>1024×544 → 224×420"] --> dino["DINOv2 ViT-S/14<br/>(Depth Anything V2 encoder, frozen)"] --> ctok["120 camera tokens"]
  lidar["OS1-128 scan<br/>262k returns"] --> bev["4-channel BEV raster<br/>48 × 48 m, 0.375 m cells"] --> cnn["BEV CNN"] --> ltok["64 LiDAR tokens"]
  ego["speed · yaw rate<br/>· command"] --> etok["ego token"]
  ctok & ltok & etok --> fuse["Transformer fusion<br/>3 layers"] --> dec["6 waypoint queries<br/>2 decoder layers"]
  dec --> reg["Regression head:<br/>CTRV rollout + residual"]
  dec --> mf["MeanFlow head:<br/>noise → 6 sampled plans<br/>in one step"]
  reg & mf --> pp["Pure pursuit →<br/>steer °, target speed, action"]
```

### Inputs

| Input | Shape | How it is made |
| --- | --- | --- |
| Camera | 3×224×420 | Forward colour camera, bilinear resize (half-pixel centres, no antialiasing), ImageNet normalisation. Encoded by the frozen DINOv2 ViT-S/14 from Depth Anything V2 Small into 481 tokens (CLS + 16×30 patches), with position embeddings pre-interpolated for this size. |
| LiDAR | 4×128×128 | Bird's-eye raster covering 12 m behind to 36 m ahead and 24 m each side at 0.375 m per cell. Channels: obstacle density and maximum obstacle height (0.3–3.5 m above the road), ground density, and mean ground reflectance. Returns within 2 m (the car itself) are dropped. |
| Ego state | 2 | Speed (m/s) and yaw rate (rad/s) over the last 0.3 s, from LiDAR odometry. Uses only past frames. |
| Command | 3 | One-hot turn left / follow lane / turn right. |

### Heads

- **Regression head.** Six learned waypoint queries cross-attend to the fused scene and predict a **residual on top of a constant turn-rate and velocity (CTRV) rollout** of the ego state. Physics handles the obvious part; camera and LiDAR only explain how the driver deviates from it. The loss is L1 weighted by 1/horizon, so the near-term path, which steering depends on, isn't drowned out.
- **MeanFlow head** ([Geng et al., 2025](https://arxiv.org/abs/2505.13447)). A generative head with the same encoder design. It learns the *average* velocity of the flow carrying the driver's (normalised) path to Gaussian noise, so **one** network pass maps noise to a plan. The server runs 6 samples per command in one batched pass. Sample 0 uses zero noise and is the deterministic plan the HUD drives with; the rest show a fan of plausible futures. The noise is fixed, so the fan is stable from frame to frame.

### Where the labels come from

The DurLAR_S exemplars have no GNSS/IMU, so [`vam/odometry.py`](vam/odometry.py) recovers the driver's trajectory with frame-to-frame **point-to-plane ICP** on the LiDAR scans: voxel downsampling, planar-normal filtering, Huber weights, a coarse-to-fine correspondence schedule and constant-velocity initialisation, with about 8 cm residual. Some scans were dropped in the recording; they show up as 2–3× jumps between consecutively numbered frames, so real timestamps are inferred from them and waypoints are interpolated in time. Projected into the camera, the recovered paths follow the lanes.

The **route command** is the turn the recorded path makes over the next 25 m (≥ 30° counts as a turn). It stands in for a sat-nav instruction: about 80% follow-lane, 14% right and 6% left.

### Controls

[`src/planner.rs`](src/planner.rs) runs pure pursuit on the predicted path. The lookahead is 1.2 s at the planned speed (clamped to 3–12 m), the curvature is κ = 2y/d², and the steering angle is atan(κ · 1.686 m), the Twizy's wheelbase. The target speed is the planned speed between 0.5 s and 1.0 s; the action is accelerate, cruise, brake or hold depending on the speed change it implies.

### Honest evaluation

- **Leave-one-drive-out.** Five drives (3,000 frames) give five folds: each head trains on four drives and is scored on the fifth.
- **Nested epoch selection.** The number of training epochs is chosen on an inner split of the four training drives, so the scored drive never influences any choice.
- **Out-of-sample viewing.** The viewer drives each route with the head that never saw it (the Pilot card shows **UNSEEN DRIVE**). A sixth head trained on all drives handles new data.
- **Baselines.** Constant velocity (CV) and CTRV extrapolation of the same measured ego state.

## Results

Pooled over all five held-out drives (2,852 frames with a full 3 s future). ADE is the average position error over the 6 waypoints; L2 @ t is the error at time t. Metres, lower is better.

| Planner | ADE | L2 @ 1 s | L2 @ 2 s | L2 @ 3 s |
| --- | --- | --- | --- | --- |
| **PewPew Pilot, MeanFlow (zero-noise plan)** | **0.73** | **0.20** | 0.75 | **1.76** |
| PewPew Pilot, regression | 0.79 | 0.35 | **0.69** | 1.88 |
| CTRV extrapolation | 1.33 | 0.37 | 1.38 | 3.16 |
| Constant velocity | 1.69 | 0.51 | 1.82 | 3.85 |
| *MeanFlow, best of 6 samples* | *0.61* | | | *1.20* |

On the 873 frames where the car is turning (heading change > 15° by 3 s):

| Planner | ADE | L2 @ 1 s | L2 @ 2 s | L2 @ 3 s |
| --- | --- | --- | --- | --- |
| **MeanFlow (zero-noise plan)** | **0.75** | **0.20** | 0.75 | **1.83** |
| Regression | 0.85 | 0.36 | **0.66** | 2.16 |
| CTRV extrapolation | 1.53 | 0.40 | 1.56 | 3.74 |
| Constant velocity | 2.23 | 0.64 | 2.38 | 5.15 |

Per held-out drive (ADE / error at 3 s):

| Held-out drive | Regression | MeanFlow plan | MeanFlow best of 6 | CTRV |
| --- | --- | --- | --- | --- |
| `DurLAR_20210716_S` | 1.19 / 2.80 | **0.75 / 1.81** | 0.65 / 1.39 | 1.62 / 3.86 |
| `DurLAR_20210901_S` | **0.77 / 1.79** | 0.92 / 2.18 | 0.75 / 1.57 | 1.43 / 3.37 |
| `DurLAR_20211012_S` | **0.67 / 1.64** | 0.75 / 1.90 | 0.58 / 1.11 | 1.25 / 2.96 |
| `DurLAR_20211208_S` | **0.60** / 1.50 | 0.64 / **1.44** | 0.55 / 0.93 | 1.17 / 2.82 |
| `DurLAR_20211209_S` | 0.73 / 1.66 | **0.61 / 1.47** | 0.50 / 0.99 | 1.17 / 2.79 |

What this says:

- **Both learned heads beat physics clearly.** Against CTRV, average error drops 41–45% and 3 s error 41–44%.
- **MeanFlow's single plan is best overall,** especially at 1 s (0.20 vs 0.35 m), the horizon steering uses. It is not a clean sweep: regression is better on two of the five drives.
- **The MeanFlow fan covers the driver.** The best of its 6 samples is within 1.2 m of the driver at 3 s; the samples spread about 0.8 m there.
- **The command is used.** Where the route turns, forcing "follow lane" raises the 3 s error from 2.31 m to 3.71 m for regression, and from 2.16 m to 2.95 m for MeanFlow.

Full numbers: `models/vam/metrics.json` and `models/vam/metrics_meanflow.json` after training.

### Pretrained model

The trained model is published on Hugging Face at [`binesh/pewpew-pilot`](https://huggingface.co/binesh/pewpew-pilot) under CC BY-NC 4.0 (non-commercial use only). It includes the ONNX backbone, all regression and MeanFlow heads, PyTorch weights, `pewpew_vam.json`, and the reference Python code. To use it, put its ONNX files and `pewpew_vam.json` in `models/`, run `python3 -m vam.odometry` for your drives (the planner needs the ego speed), and start the server.

## Train it yourself

Every step runs locally; training uses MPS on Apple Silicon (CPU otherwise). Times are for an M1 Max with all five DurLAR_S drives.

```sh
python3 download_durlar.py --all-drives --all-frames   # ~18 GB, five drives × 600 frames
python3 export_onnx_models.py                           # caches Depth Anything V2 Small locally

python3 -m vam.odometry        # LiDAR ICP odometry → data/<drive>/vam/poses.txt          (~4 min)
python3 -m vam.build_dataset   # frozen DINOv2 tokens + BEV + labels → data/_vam_cache/      (~1 min)
python3 -m vam.train           # regression: 5 held-out heads + 1 all-drives head           (~25 min)
python3 -m vam.train_meanflow  # MeanFlow: same protocol, optional                          (~35 min)
python3 -m vam.export          # ONNX graphs, models/pewpew_vam.json, parity references
./run_viewer.sh
```

| Step | Output | Notes |
| --- | --- | --- |
| `vam.odometry` | `data/<drive>/vam/poses.txt`, `odometry_quality.txt` | One line per frame: frame id, time (s), world←LiDAR 3×4 pose. `--retime` re-infers timestamps without re-running ICP. |
| `vam.build_dataset` | `data/_vam_cache/<drive>.npz` | Camera tokens (fp16), BEV rasters, causal ego state, route command, future waypoints and mask. About 300 MB per drive. |
| `vam.train` | `models/vam/head_*.pt`, `metrics.json` | AdamW (lr 3e-4, weight decay 0.05), cosine schedule, turns oversampled 4×, token/cell/whole-modality dropout, sensor noise. `--epochs N` fixes the budget instead of nested selection. |
| `vam.train_meanflow` | `models/vam/head_flow_*.pt`, `metrics_meanflow.json` | (r, t) from a logit-normal; 25% of pairs with r ≠ t; adaptive loss weighting; d/dt u by central finite differences. |
| `vam.export` | `models/pewpew_vam_*.onnx`, `pewpew_vam.json`, `vam/parity.json` | The backbone is exported once (`--skip-backbone` afterwards). The JSON carries every preprocessing constant, head routing, the MeanFlow noise, and metrics. |
| `vam.upload_hf` | Hugging Face model repo | `--repo user/name`, private unless `--public`, `--dry-run` to stage only. |

**Rust/Python parity.** The Rust server rebuilds the camera tensor and LiDAR raster itself, reading the constants from `pewpew_vam.json`. `vam.export` writes reference predictions from ONNX Runtime on CPU; the Rust planner (CoreML backbone, CPU heads) matches them within 0.6 mm on every reference frame.

## API reference

All endpoints are served by the Rust server (default `http://127.0.0.1:8000`).

| Method and path | Returns |
| --- | --- |
| `GET /health` | `{"status": "ok"}` |
| `GET /api/sequences` | All drives under `data/` with frame counts and available sensors. |
| `GET /api/sequence/{seq}/info` | Frame ids, calibration and sensor descriptions. |
| `GET /api/sequence/{seq}/frame/{frame}/points_bin?stride=1..10` | Raw float32 `[x, y, z, intensity]` records (`X-Point-Count`, `X-Point-Stride` headers). |
| `GET /api/sequence/{seq}/frame/{frame}/stats` | Point count and x/y/z/intensity ranges. |
| `GET /api/sequence/{seq}/frame/{frame}/image/{image_02,image_01,ambient,reflec}` | Camera or panorama image (TIFF is converted to PNG). |
| `GET /api/sequence/{seq}/frame/{frame}/telemetry` | GPS, IMU and lux records when present. |
| `GET /api/sequence/{seq}/frame/{frame}/perception` | 3D objects, road mesh and dense points (cached, or computed on demand). |
| `GET /api/sequence/{seq}/perception/status` | Cached frame count and device. |
| `POST /api/sequence/{seq}/perception/warmup?start=&count=` | Precomputes perception in the background. |
| `GET /api/sequence/{seq}/frame/{frame}/plan` | Planner output for all three commands (see below). |
| `GET /api/sequence/{seq}/trajectory` | The odometry trajectory: frame ids, timestamps, `[x, y, yaw]`. |
| `GET /api/planner/status` | Whether the planner is exported, its device, preprocessing constants and metrics. |
| `POST /api/generate_sample?frames=` | Generates the synthetic drive. |
| `POST /api/hf/download_sample?repo_id=` | Downloads DurLAR sample frames in the background. |

A `/plan` response looks like this (abbreviated, illustrative values):

```json
{
  "frame_id": "0000000150", "route_command": "left", "out_of_sample": true,
  "head": "pewpew_vam_head_holdout_DurLAR_20211012_S.onnx", "device": "coreml", "inference_ms": 81.5,
  "times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
  "ego": { "speed_mps": 3.1, "yaw_rate": 0.052, "source": "lidar_odometry" },
  "ground_truth": [[1.6, 0.0], [3.2, 0.1], "…"],
  "plans": [{
    "command": "left",
    "waypoints": [[1.6, 0.03], "…"],
    "controls": { "steer_deg": 2.5, "curvature": 0.026, "lookahead_m": 3.8, "target_speed_mps": 3.2, "accel_mps2": 0.1, "action": "cruise" },
    "error": { "ade": 0.31, "fde": 0.74, "horizon_s": 3.0 },
    "flow": { "waypoints": "…", "samples": ["… 6 plans …"], "controls": "…", "error": "…", "best_error": "…" }
  }, "… straight, right …"]
}
```

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `HOST`, `PORT` (or `--host`, `--port`) | `127.0.0.1`, `8000` | Listen address. |
| `DURLAR_ROOT_DIR` | auto-detected | Project root (the folder containing `static/`). |
| `DURLAR_DATA_DIR` | `<root>/data` | Where drives are scanned from. |
| `DURLAR_MODELS_DIR` | `<root>/models` | ONNX models and `pewpew_vam.json`. |
| `DURLAR_STATIC_DIR` | `<root>/static` | Cockpit files. |
| `DURLAR_READ_ONLY=1` | off | Read-only hosting: no model inference, no downloads, no sample generation; cached perception only. |
| `DURLAR_POINT_STRIDE` | `1` | Default point decimation (1–10) for `points_bin`. |

## Repository layout

```text
src/
  main.rs            axum routes, app state, static serving
  loader.rs          drive discovery, calibration, point/image/telemetry readers
  perception.rs      RT-DETR + Depth Anything V2 on CoreML, LiDAR fusion, caching
  planner.rs         PewPew Pilot: preprocessing, ONNX inference, pure pursuit, /plan
static/
  index.html         cockpit markup
  viewer.js          data loading, HUD, camera/minimap overlays, planner UI
  point-cloud.js     WebGL renderer: points, meshes, objects, plan ribbons
  viewer.css         cockpit styling
vam/
  common.py          shared constants, BEV raster, image preprocessing, pose helpers
  odometry.py        point-to-plane ICP LiDAR odometry, timestamp inference
  build_dataset.py   training cache: tokens, BEV, labels, route commands
  model.py           frozen DINOv2 backbone, regression head, MeanFlow head
  train.py           regression training, nested epoch selection, baselines
  train_meanflow.py  MeanFlow training and best-of-K evaluation
  export.py          ONNX export, pewpew_vam.json, parity references
  upload_hf.py       Hugging Face publishing
  hf/                model card and licences for the Hub
docs/                README media (GIFs, MP4, diagram)
download_durlar.py   DurLAR downloader          export_onnx_models.py   perception ONNX export
generate_sample_data.py  synthetic drive        export_sample_viewer.py offline HTML bundle
run_viewer.sh        build-if-needed + run       RAILWAY.md              read-only hosting guide
```

`data/` and `models/` are git-ignored; every script above regenerates them.

## Data

The cockpit is built around [DurLAR](https://github.com/l1997i/DurLAR): an Ouster OS1-128 LiDAR (128 channels, 360°, 2048×128 ambient and reflectivity panoramas), a Carnegie Robotics MultiSense S21 stereo camera, and OxTS GNSS/INS, on a Renault Twizy around Durham, UK.

```sh
python3 download_durlar.py --exemplar-only --frames 12       # quick look: 12 frames of one drive
python3 download_durlar.py --all-drives --frames 12          # short clips of all five drives
python3 download_durlar.py --all-drives --all-frames         # everything (re-run to resume)
```

**Other drives.** Put a drive folder under `data/` with `ouster_points/data/*.bin` (little-endian float32 `[x, y, z, intensity]`), `image_02/data/*.png`, and the calibration files `calib_cam_to_cam.txt` and `calib_lidar_to_cam.txt` (KITTI-style). For the planner, also run `python3 -m vam.odometry --sequence data/<drive>`. Camera projection uses the [authors' calibration](https://github.com/l1997i/DurLAR/blob/main/DurLAR_calibs.zip).

**Hosting.** [RAILWAY.md](RAILWAY.md) describes a read-only single-drive deployment on Railway.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Pilot card says "Planner not trained yet" | Run the [training steps](#train-it-yourself), or download the [pretrained model](#pretrained-model) into `models/`. |
| Pilot card says "No LiDAR odometry for …" | Run `python3 -m vam.odometry --sequence data/<drive>`. |
| First planner frame takes 10–25 s | CoreML compiles the backbone once and caches it in `models/.coreml_cache/`. Later frames take about 50–100 ms. |
| `Address already in use` | Another process has the port: `./run_viewer.sh 8001`. |
| No 3D objects or depth fill | Run `python3 export_onnx_models.py`, or precompute with Settings → **Precompute 60f**. |
| `ModuleNotFoundError: transformers` during training | `python3 -m pip install torch transformers onnx onnxruntime scipy pillow`. |
| Training is slow | Check MPS: `python3 -c "import torch; print(torch.backends.mps.is_available())"`. |

## Limitations

- **Open-loop replay, not a driving system.** Plans never steer the recorded car, so compounding errors are untested. Do not use any of this to control a real vehicle.
- **Very little data:** five one-minute drives on one campus, in left-hand traffic. Expect it to fail on other roads, weather, countries or sensor setups.
- **Labels inherit odometry error,** and the route command is derived from the recorded future, the way a navigation route would know it.
- The planner ignores traffic rules and other road users' intentions beyond what it learned implicitly.

## Licences and citations

- **Trained planner:** the planning heads were trained on DurLAR, whose terms allow **non-commercial research and educational use only**, so the published model is CC BY-NC 4.0. DurLAR's own terms apply to the data.
- **Code:** this repository does not yet include a licence file.
- **Depth Anything V2 Small** (the perception depth model and the planner's frozen encoder) is Apache-2.0. **RT-DETR** weights come from [`PekingU/rtdetr_r50vd`](https://huggingface.co/PekingU/rtdetr_r50vd).

```bibtex
@inproceedings{li2021durlar,
  title     = {DurLAR: A High-Fidelity 128-Channel LiDAR Dataset with Panoramic Ambient and Reflectivity Imagery for Multi-Modal Autonomous Driving Applications},
  author    = {Li, Li and Ismail, Khalid N. and Shum, Hubert P. H. and Breckon, Toby P.},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2021}
}

@article{yang2024depthanythingv2,
  title   = {Depth Anything V2},
  author  = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal = {arXiv:2406.09414},
  year    = {2024}
}

@article{geng2025meanflow,
  title   = {Mean Flows for One-step Generative Modeling},
  author  = {Geng, Zhengyang and Deng, Mingyang and Bai, Xingjian and Kolter, J. Zico and He, Kaiming},
  journal = {arXiv:2505.13447},
  year    = {2025}
}
```
