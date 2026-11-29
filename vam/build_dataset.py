#!/usr/bin/env python3
"""Build the VAM training cache from DurLAR drives + LiDAR odometry.

For every frame it stores frozen DINOv2 camera tokens, the LiDAR BEV raster,
causal ego measurements (speed, yaw rate), the route command and the future
waypoints the human driver actually took (from ``vam/poses.txt``).

    python3 -m vam.odometry          # first: recover ego poses
    python3 -m vam.build_dataset     # -> data/_vam_cache/<sequence>.npz
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from vam.common import (
    CACHE_DIR,
    COMMANDS,
    DATA_DIR,
    build_bev,
    ego_measurements,
    future_waypoints,
    image_path,
    list_sequences,
    load_points,
    load_poses,
    preprocess_image,
    yaw_of,
)

TURN_LOOKAHEAD_M = 25.0
TURN_MAX_FRAMES = 60
TURN_THRESHOLD_DEG = 30.0


def route_command(poses: np.ndarray, k: int) -> int:
    """Turn intent over the next ~25 m of the recorded route (a stand-in for a
    navigation system's turn-by-turn instruction)."""
    dist, last = 0.0, k
    for j in range(k + 1, min(len(poses), k + TURN_MAX_FRAMES + 1)):
        dist += float(np.hypot(*(poses[j][:2, 3] - poses[j - 1][:2, 3])))
        last = j
        if dist >= TURN_LOOKAHEAD_M:
            break
    if dist < 2.0:
        return COMMANDS.index("straight")
    dyaw = np.degrees(yaw_of(np.linalg.inv(poses[k]) @ poses[last]))
    if dyaw > TURN_THRESHOLD_DEG:
        return COMMANDS.index("left")
    if dyaw < -TURN_THRESHOLD_DEG:
        return COMMANDS.index("right")
    return COMMANDS.index("straight")


def _load_frame(args: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    import torch

    torch.set_num_threads(1)
    seq, fid = Path(args[0]), args[1]
    img = np.asarray(Image.open(image_path(seq, fid)).convert("RGB"))
    return preprocess_image(img).astype(np.float16), build_bev(load_points(seq, fid)).astype(np.float16)


def build_sequence(seq: Path, backbone, device, pool: Pool, batch: int = 32) -> Path:
    import torch

    loaded = load_poses(seq)
    if loaded is None:
        raise SystemExit(f"{seq.name}: missing vam/poses.txt - run `python3 -m vam.odometry` first")
    ids, poses, times = loaded
    n = len(ids)
    tokens = np.zeros((n, 481, 384), dtype=np.float16)
    bevs = np.zeros((n, 4, 128, 128), dtype=np.float16)
    t0 = time.time()
    pending, start = [], 0
    for i, (img, bev) in enumerate(pool.imap(_load_frame, [(str(seq), f) for f in ids], chunksize=4)):
        bevs[i] = bev
        pending.append(img)
        if len(pending) == batch or i == n - 1:
            x = torch.from_numpy(np.stack(pending).astype(np.float32)).to(device)
            with torch.no_grad():
                tokens[start : start + len(pending)] = backbone(x).float().cpu().numpy().astype(np.float16)
            start += len(pending)
            pending = []

    wps, masks, meas, cmds = [], [], [], []
    for k in range(n):
        wp, m = future_waypoints(poses, times, k)
        wps.append(wp)
        masks.append(m)
        meas.append(ego_measurements(poses, times, k))
        cmds.append(route_command(poses, k))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{seq.name}.npz"
    np.savez(
        out,
        frame_ids=np.array(ids),
        tokens=tokens,
        bev=bevs,
        waypoints=np.stack(wps),
        mask=np.stack(masks),
        meas=np.array(meas, dtype=np.float32),
        command=np.array(cmds, dtype=np.int64),
    )
    c = np.bincount(cmds, minlength=3)
    print(
        f"{seq.name}: {n} frames in {time.time() - t0:.0f}s | commands "
        + ", ".join(f"{name} {cnt}" for name, cnt in zip(COMMANDS, c))
        + f" | speed p50 {np.median(np.array(meas)[:, 0]):.1f} m/s",
        flush=True,
    )
    return out


def main() -> None:
    import torch

    from vam.model import load_backbone

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", type=Path, action="append")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    backbone = load_backbone().to(device)
    seqs = args.sequence or list_sequences(args.data_dir)
    with Pool(8) as pool:
        for seq in seqs:
            build_sequence(seq, backbone, device, pool)


if __name__ == "__main__":
    main()
