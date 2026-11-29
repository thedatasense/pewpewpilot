#!/usr/bin/env python3
"""LiDAR odometry for DurLAR drives (no GNSS/IMU in the DurLAR_S exemplars).

Runs frame-to-frame point-to-plane ICP on the Ouster OS1-128 scans and writes
``data/<sequence>/vam/poses.txt``: one line per frame,
``<frame_id> <t_sec> r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz`` (world <- LiDAR,
first frame = identity). The recovered trajectory is what the human driver
actually did, so it serves as the imitation-learning target for the planner.

    python3 -m vam.odometry                 # every DurLAR_*_S drive under data/
    python3 -m vam.odometry --sequence data/DurLAR_20210716_S
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from vam.common import DATA_DIR, FRAME_DT, frame_ids, list_sequences, load_points

SRC_VOXEL = 0.45
TGT_VOXEL = 0.30
MAX_RANGE = 60.0
MIN_RANGE = 2.5
HUBER = 0.10
SCHEDULE = [(6, 2.0), (6, 1.0), (14, 0.5)]  # (iterations, max correspondence distance)


def prepare(points: np.ndarray) -> np.ndarray:
    p = points[np.isfinite(points).all(axis=1), :3].astype(np.float64)
    r = np.hypot(p[:, 0], p[:, 1])
    return p[(r > MIN_RANGE) & (r < MAX_RANGE)]


def voxel_down(p: np.ndarray, size: float) -> np.ndarray:
    k = np.floor(p / size).astype(np.int64)
    k -= k.min(axis=0)
    dims = k.max(axis=0) + 1
    key = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    out = np.empty((counts.size, 3))
    for d in range(3):
        out[:, d] = np.bincount(inv, weights=p[:, d]) / counts
    return out


def normals(p: np.ndarray, tree: cKDTree, k: int = 12) -> tuple[np.ndarray, np.ndarray]:
    _, idx = tree.query(p, k=k, workers=2)
    nb = p[idx] - p[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    evals, evecs = np.linalg.eigh(cov)
    n = evecs[:, :, 0]
    # planarity: smallest eigenvalue small relative to the middle one
    planar = evals[:, 0] < 0.15 * np.maximum(evals[:, 1], 1e-9)
    return n, planar


def se3_exp(delta: np.ndarray) -> np.ndarray:
    w, v = delta[:3], delta[3:]
    theta = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-10:
        R = np.eye(3) + K
    else:
        R = np.eye(3) + np.sin(theta) / theta * K + (1 - np.cos(theta)) / theta**2 * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = v
    return T


def icp(src: np.ndarray, tgt: np.ndarray, tree: cKDTree, tn: np.ndarray, T0: np.ndarray):
    T = T0.copy()
    rmse, inliers = np.nan, 0.0
    for iters, max_d in SCHEDULE:
        for _ in range(iters):
            ps = src @ T[:3, :3].T + T[:3, 3]
            d, j = tree.query(ps, k=1, distance_upper_bound=max_d, workers=2)
            m = np.isfinite(d)
            if m.sum() < 50:
                break
            p, q, n = ps[m], tgt[j[m]], tn[j[m]]
            r = np.einsum("ij,ij->i", p - q, n)
            J = np.hstack([np.cross(p, n), n])
            a = np.abs(r)
            w = np.where(a < HUBER, 1.0, HUBER / np.maximum(a, 1e-12))
            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)
            delta = -np.linalg.solve(H + 1e-6 * np.eye(6), g)
            T = se3_exp(delta) @ T
            rmse = float(np.sqrt(np.mean(r[a < 0.3] ** 2))) if (a < 0.3).any() else np.nan
            inliers = float(m.mean())
            if np.linalg.norm(delta) < 1e-6:
                break
    return T, rmse, inliers


def estimate_times(poses: np.ndarray) -> np.ndarray:
    """Frame timestamps (s). DurLAR_S ships no timestamps and occasionally drops
    a scan or two, which shows up as a step ~2-3x its neighbours."""
    step = np.hypot(*np.diff(poses[:, :2, 3], axis=0).T)
    dt = np.full(len(step), FRAME_DT)
    for i in range(len(step)):
        nb = np.concatenate([step[max(0, i - 4) : i], step[i + 1 : i + 5]])
        med = float(np.median(nb)) if nb.size else 0.0
        if med <= 0.15:
            continue
        ratio = step[i] / med
        mult = round(ratio)
        if 2 <= mult <= 5 and abs(ratio - mult) < 0.35:
            dt[i] = mult * FRAME_DT
    return np.concatenate([[0.0], np.cumsum(dt)])


def write_poses(seq: Path, ids: list[str], poses: np.ndarray) -> np.ndarray:
    times = estimate_times(poses)
    lines = ["# frame_id  t_sec  world<-lidar 3x4 row-major  (vam.odometry point-to-plane ICP)"]
    for fid, t, T in zip(ids, times, poses):
        lines.append(f"{fid} {t:.2f} " + " ".join(f"{v:.6f}" for v in T[:3, :4].reshape(-1)))
    (seq / "vam").mkdir(exist_ok=True)
    (seq / "vam" / "poses.txt").write_text("\n".join(lines) + "\n")
    return times


def run_sequence(seq_path: str) -> str:
    seq = Path(seq_path)
    ids = frame_ids(seq)
    t0 = time.time()
    poses = [np.eye(4)]
    stats = [(0.0, 1.0)]
    prev_rel = np.eye(4)

    tgt = voxel_down(prepare(load_points(seq, ids[0])), TGT_VOXEL)
    for k in range(1, len(ids)):
        raw = prepare(load_points(seq, ids[k]))
        tree = cKDTree(tgt)
        tn, planar = normals(tgt, tree)
        tgt_p, tn_p = tgt[planar], tn[planar]
        tree_p = cKDTree(tgt_p)
        src = voxel_down(raw, SRC_VOXEL)
        rel, rmse, inl = icp(src, tgt_p, tree_p, tn_p, prev_rel)  # T_{k-1 <- k}
        step = np.hypot(rel[0, 3], rel[1, 3])
        if not np.isfinite(rel).all() or step > 3.5:  # >126 km/h between scans: reject
            rel = prev_rel
        poses.append(poses[-1] @ rel)
        stats.append((rmse, inl))
        prev_rel = rel
        tgt = voxel_down(raw, TGT_VOXEL)

    P = np.stack(poses)
    times = write_poses(seq, ids, P)
    st = np.array(stats[1:])
    np.savetxt(seq / "vam" / "odometry_quality.txt", st, fmt="%.4f", header="rmse_m inlier_ratio")
    return summarize(seq, P, times, f"in {time.time() - t0:.0f}s | ICP rmse p50 {np.nanmedian(st[:, 0]):.3f} m")


def summarize(seq: Path, P: np.ndarray, times: np.ndarray, extra: str = "") -> str:
    seg = np.hypot(*np.diff(P[:, :2, 3], axis=0).T)
    v = seg / np.diff(times)
    gaps = int((np.diff(times) > 1.5 * FRAME_DT).sum())
    return (
        f"{seq.name}: {len(P)} frames, {times[-1]:.1f}s, {gaps} dropped scans | path {seg.sum():.0f} m | "
        f"speed p50 {np.median(v):.1f} m/s max {v.max():.1f} m/s {extra}"
    )


def retime(seq: Path) -> str:
    from vam.common import load_poses

    ids, P, _ = load_poses(seq)
    return summarize(seq, P, write_poses(seq, ids, P), "(re-timed)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", type=Path, action="append", help="sequence dir (repeatable)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--retime", action="store_true", help="only re-estimate timestamps of existing poses")
    args = ap.parse_args()
    seqs = args.sequence or list_sequences(args.data_dir)
    if args.retime:
        for s in seqs:
            print(retime(s))
        return
    with Pool(min(len(seqs), 5)) as pool:
        for msg in pool.imap_unordered(run_sequence, [str(s) for s in seqs]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
