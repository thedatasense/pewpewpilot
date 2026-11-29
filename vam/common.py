"""Shared constants and sensor preprocessing for the PewPew Pilot VAM.

Everything here is mirrored in ``src/planner.rs``. The Rust server builds the
exact same camera tensor and LiDAR BEV raster at inference time, so change both
together (``models/pewpew_vam.json`` carries the values the server reads).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "data" / "_vam_cache"

FRAME_DT = 0.1  # OS1-128 spins at 10 Hz

# Planner horizon: 6 waypoints at 0.5 s spacing -> 3 s ahead.
WAYPOINT_STEPS = (5, 10, 15, 20, 25, 30)
NUM_WAYPOINTS = len(WAYPOINT_STEPS)

# High-level navigation command (conditional imitation learning).
COMMANDS = ("left", "straight", "right")

# Camera tensor: bilinear resize (half-pixel centres, no antialias), ImageNet norm.
IMG_H, IMG_W = 224, 420  # 16 x 30 DINOv2 patches, ~ the 2048x1088 aspect ratio
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)

# LiDAR bird's-eye-view raster in the LiDAR frame (+x forward, +y left).
BEV_X_MIN, BEV_X_MAX = -12.0, 36.0
BEV_Y_MIN, BEV_Y_MAX = -24.0, 24.0
BEV_RES = 0.375
BEV_H = int(round((BEV_X_MAX - BEV_X_MIN) / BEV_RES))  # rows: forward is up
BEV_W = int(round((BEV_Y_MAX - BEV_Y_MIN) / BEV_RES))  # cols: left is left
BEV_C = 4
GROUND_Z = -1.70  # nominal road height in the roof LiDAR frame
EGO_RADIUS = 2.0  # drop returns from the Twizy itself
OBST_Z = (0.30, 3.5)  # height above ground counted as obstacle
GROUND_BAND = (-0.5, 0.30)
COUNT_NORM = float(np.log1p(24.0))


def list_sequences(data_dir: Path = DATA_DIR) -> list[Path]:
    """Real DurLAR drives with LiDAR + forward camera."""
    out = []
    for p in sorted(data_dir.iterdir()):
        if re.fullmatch(r"DurLAR_\d{8}_S", p.name) and (p / "ouster_points" / "data").is_dir():
            out.append(p)
    return out


def frame_ids(seq: Path) -> list[str]:
    return sorted(f.stem for f in (seq / "ouster_points" / "data").glob("*.bin"))


def load_points(seq: Path, fid: str) -> np.ndarray:
    raw = np.fromfile(seq / "ouster_points" / "data" / f"{fid}.bin", dtype=np.float32)
    return raw[: raw.size - raw.size % 4].reshape(-1, 4)


def image_path(seq: Path, fid: str) -> Path | None:
    for ext in ("png", "jpg"):
        p = seq / "image_02" / "data" / f"{fid}.{ext}"
        if p.is_file():
            return p
    return None


def build_bev(points: np.ndarray) -> np.ndarray:
    """Rasterise [x, y, z, intensity] returns into a (4, H, W) float32 BEV.

    ch0 obstacle density, ch1 obstacle max height, ch2 ground density,
    ch3 mean ground reflectance.
    """
    p = points[np.isfinite(points).all(axis=1)]
    x, y, z, inten = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    keep = np.hypot(x, y) >= EGO_RADIUS
    row = np.floor((BEV_X_MAX - x) / BEV_RES).astype(np.int64)
    col = np.floor((BEV_Y_MAX - y) / BEV_RES).astype(np.int64)
    keep &= (row >= 0) & (row < BEV_H) & (col >= 0) & (col < BEV_W)
    zr = z - GROUND_Z
    obst = keep & (zr >= OBST_Z[0]) & (zr < OBST_Z[1])
    gnd = keep & (zr >= GROUND_BAND[0]) & (zr < GROUND_BAND[1])
    cells = BEV_H * BEV_W
    idx = row * BEV_W + col

    bev = np.zeros((BEV_C, cells), dtype=np.float32)
    n_obs = np.bincount(idx[obst], minlength=cells).astype(np.float32)
    n_gnd = np.bincount(idx[gnd], minlength=cells).astype(np.float32)
    bev[0] = np.minimum(1.0, np.log1p(n_obs) / COUNT_NORM)
    hmax = np.zeros(cells, dtype=np.float32)
    np.maximum.at(hmax, idx[obst], zr[obst].astype(np.float32))
    bev[1] = np.minimum(1.0, hmax / OBST_Z[1])
    bev[2] = np.minimum(1.0, np.log1p(n_gnd) / COUNT_NORM)
    refl = np.bincount(idx[gnd], weights=np.minimum(inten[gnd], 255.0) / 255.0, minlength=cells)
    bev[3] = np.where(n_gnd > 0, refl / np.maximum(n_gnd, 1.0), 0.0).astype(np.float32)
    return bev.reshape(BEV_C, BEV_H, BEV_W)


def preprocess_image(rgb_u8: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> (3, IMG_H, IMG_W) float32, matching ``resize_rgb_to_chw`` in Rust."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1)[None].float() / 255.0
    t = F.interpolate(t, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False, antialias=False)
    mean = torch.tensor(IMG_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMG_STD).view(1, 3, 1, 1)
    return ((t - mean) / std)[0].numpy().astype(np.float32)


def load_poses(seq: Path) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Read ``vam/poses.txt`` -> (frame ids, (N, 4, 4) world<-LiDAR poses, (N,) times in s)."""
    path = seq / "vam" / "poses.txt"
    if not path.is_file():
        return None
    ids, mats, times = [], [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 13:
            t, vals = vals[0], vals[1:]
        else:
            t = len(ids) * FRAME_DT
        ids.append(parts[0])
        m = np.eye(4)
        m[:3, :4] = np.array(vals[:12]).reshape(3, 4)
        mats.append(m)
        times.append(t)
    return ids, np.stack(mats), np.array(times)


def yaw_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def ego_measurements(poses: np.ndarray, times: np.ndarray, k: int, window: int = 3) -> tuple[float, float]:
    """Causal speed (m/s) and yaw rate (rad/s) over the last ``window`` frames.

    Frame 0 has no past, so it borrows the motion to frame 1.
    """
    j = max(0, k - window)
    if k == j:
        j, k = 0, min(1, len(poses) - 1)
        if k == j:
            return 0.0, 0.0
    rel = np.linalg.inv(poses[j]) @ poses[k]
    dt = max(float(times[k] - times[j]), 1e-3)
    return float(np.hypot(rel[0, 3], rel[1, 3]) / dt), yaw_of(rel) / dt


def future_waypoints(poses: np.ndarray, times: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Recorded ego positions at t_k + 0.5 s ... 3.0 s, in frame k (linear in time)."""
    inv = np.linalg.inv(poses[k])
    xy = np.einsum("ij,nj->ni", inv[:2], poses[:, :4, 3])
    wp = np.zeros((NUM_WAYPOINTS, 2), dtype=np.float32)
    mask = np.zeros(NUM_WAYPOINTS, dtype=np.float32)
    for i, s in enumerate(WAYPOINT_STEPS):
        tau = times[k] + s * FRAME_DT
        if tau > times[-1] + 1e-6:
            continue
        j = int(np.searchsorted(times, tau, side="right")) - 1
        j = min(max(j, k), len(times) - 2)
        a = float(np.clip((tau - times[j]) / max(times[j + 1] - times[j], 1e-6), 0.0, 1.0))
        wp[i] = (1 - a) * xy[j] + a * xy[j + 1]
        mask[i] = 1.0
    return wp, mask
