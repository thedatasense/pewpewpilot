#!/usr/bin/env python3
"""Export the PewPew Pilot VAM to ONNX for the Rust server.

Writes to ``models/``:
  pewpew_vam_backbone.onnx          frozen DINOv2 ViT-S/14 encoder (shared)
  pewpew_vam_head_<name>.onnx       one planning head per training run
  pewpew_vam.json                   preprocessing constants, head routing, metrics
  vam/parity.json                   reference predictions for Rust parity checks

    python3 -m vam.export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from vam import common as C
from vam.model import TOKEN_DIM, MeanFlowHead, VAMHead, load_backbone

OUT = C.MODELS_DIR
VAM_DIR = OUT / "vam"
TWIZY_WHEELBASE_M = 1.686


def _consolidate(path: Path) -> None:
    model = onnx.load(str(path), load_external_data=True)
    onnx.save_model(model, str(path), save_as_external_data=False)
    extra = Path(f"{path}.data")
    if extra.exists():
        extra.unlink()


def export_backbone(path: Path) -> None:
    bb = load_backbone().eval()
    dummy = torch.zeros(1, 3, C.IMG_H, C.IMG_W)
    with torch.no_grad():
        torch.onnx.export(bb, (dummy,), str(path), input_names=["pixel_values"], output_names=["tokens"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    _consolidate(path)


def export_head(state: Path, path: Path) -> None:
    # The fused eval-mode transformer kernel has no ONNX symbolic; trace the plain path.
    torch.backends.mha.set_fastpath_enabled(False)
    head = VAMHead().eval()
    head.load_state_dict(torch.load(state, map_location="cpu"))
    args = (
        torch.zeros(1, 481, TOKEN_DIM),
        torch.zeros(1, C.BEV_C, C.BEV_H, C.BEV_W),
        torch.tensor([[5.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
    )
    with torch.no_grad():
        torch.onnx.export(head, args, str(path), input_names=["tokens", "bev", "meas", "command"],
                          output_names=["waypoints"], opset_version=17, do_constant_folding=True, dynamo=False)
    _consolidate(path)


def export_flow_head(state: Path, path: Path, k: int) -> None:
    torch.backends.mha.set_fastpath_enabled(False)
    head = MeanFlowHead().eval()
    head.load_state_dict(torch.load(state, map_location="cpu"))
    args = (
        torch.zeros(1, 481, TOKEN_DIM),
        torch.zeros(1, C.BEV_C, C.BEV_H, C.BEV_W),
        torch.tensor([[5.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
        torch.zeros(1, k, C.NUM_WAYPOINTS, 2),
    )
    with torch.no_grad():
        torch.onnx.export(head, args, str(path), input_names=["tokens", "bev", "meas", "command", "noise"],
                          output_names=["samples"], opset_version=17, do_constant_folding=True, dynamo=False)
    _consolidate(path)


def parity_reference(heads: dict[str, str], n_per_seq: int = 3, flow_heads: dict[str, str] | None = None,
                     noise: np.ndarray | None = None) -> list[dict]:
    """Run the full pipeline from raw files through ONNX Runtime (CPU)."""
    import onnxruntime as ort
    from PIL import Image

    from vam.build_dataset import route_command

    bb = ort.InferenceSession(str(OUT / "pewpew_vam_backbone.onnx"), providers=["CPUExecutionProvider"])
    refs = []
    for seq in C.list_sequences():
        loaded = C.load_poses(seq)
        if loaded is None:
            continue
        ids, poses, times = loaded
        sess = ort.InferenceSession(str(OUT / heads.get(seq.name, heads["*"])), providers=["CPUExecutionProvider"])
        fsess = None
        if flow_heads:
            fsess = ort.InferenceSession(str(OUT / flow_heads.get(seq.name, flow_heads["*"])),
                                         providers=["CPUExecutionProvider"])
        for k in np.linspace(40, len(ids) - 40, n_per_seq).astype(int):
            img = np.asarray(Image.open(C.image_path(seq, ids[k])).convert("RGB"))
            tokens = bb.run(None, {"pixel_values": C.preprocess_image(img)[None]})[0]
            bev = C.build_bev(C.load_points(seq, ids[k]))[None]
            meas = np.array([C.ego_measurements(poses, times, int(k))], dtype=np.float32)
            cmd = route_command(poses, int(k))
            onehot = np.eye(len(C.COMMANDS), dtype=np.float32)[[cmd]]
            wp = sess.run(None, {"tokens": tokens, "bev": bev, "meas": meas, "command": onehot})[0][0]
            flow = None
            if fsess is not None:
                flow = fsess.run(None, {"tokens": tokens, "bev": bev, "meas": meas, "command": onehot,
                                        "noise": noise[None]})[0][0].round(4).tolist()
            refs.append({
                "flow_samples": flow,
                "sequence": seq.name, "frame_id": ids[k], "command": C.COMMANDS[cmd],
                "meas": meas[0].round(5).tolist(), "waypoints": wp.round(4).tolist(),
                "bev_sum": float(bev.sum()), "tokens_mean_abs": float(np.abs(tokens).mean()),
            })
    return refs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-backbone", action="store_true")
    args = ap.parse_args()

    if not args.skip_backbone:
        print("Exporting backbone...")
        export_backbone(OUT / "pewpew_vam_backbone.onnx")

    heads: dict[str, str] = {}
    for state in sorted(VAM_DIR.glob("head_*.pt")):
        if state.stem.startswith("head_flow_"):
            continue
        name = state.stem.removeprefix("head_")
        onnx_name = f"pewpew_vam_head_{name}.onnx"
        export_head(state, OUT / onnx_name)
        key = "*" if name == "all" else name.removeprefix("holdout_")
        heads[key] = onnx_name
        print(f"Exported {onnx_name}")
    if "*" not in heads:
        raise SystemExit("models/vam/head_all.pt missing - run `python3 -m vam.train` first")

    flow_heads: dict[str, str] = {}
    noise = None
    if (VAM_DIR / "head_flow_all.pt").is_file():
        from vam.train_meanflow import flow_noise

        noise = flow_noise()
        for state in sorted(VAM_DIR.glob("head_flow_*.pt")):
            name = state.stem.removeprefix("head_flow_")
            onnx_name = f"pewpew_vam_flow_{name}.onnx"
            export_flow_head(state, OUT / onnx_name, len(noise))
            flow_heads["*" if name == "all" else name.removeprefix("holdout_")] = onnx_name
            print(f"Exported {onnx_name}")

    metrics_path = VAM_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    from vam.build_dataset import TURN_LOOKAHEAD_M, TURN_MAX_FRAMES, TURN_THRESHOLD_DEG

    meta = {
        "name": "PewPew Pilot VAM",
        "version": 1,
        "backbone": "pewpew_vam_backbone.onnx",
        "heads": heads,
        "trained_on": metrics.get("drives", []),
        "image": {"modality": "image_02", "height": C.IMG_H, "width": C.IMG_W,
                  "mean": list(C.IMG_MEAN), "std": list(C.IMG_STD)},
        "bev": {"x_min": C.BEV_X_MIN, "x_max": C.BEV_X_MAX, "y_min": C.BEV_Y_MIN, "y_max": C.BEV_Y_MAX,
                "res": C.BEV_RES, "height": C.BEV_H, "width": C.BEV_W, "channels": C.BEV_C,
                "ground_z": C.GROUND_Z, "ego_radius": C.EGO_RADIUS, "obstacle_z": list(C.OBST_Z),
                "ground_band": list(C.GROUND_BAND), "count_norm": C.COUNT_NORM},
        "waypoint_times": [round(s * C.FRAME_DT, 2) for s in C.WAYPOINT_STEPS],
        "commands": list(C.COMMANDS),
        "route_command": {"lookahead_m": TURN_LOOKAHEAD_M, "max_frames": TURN_MAX_FRAMES,
                          "threshold_deg": TURN_THRESHOLD_DEG},
        "vehicle": {"name": "Renault Twizy", "wheelbase_m": TWIZY_WHEELBASE_M},
        "metrics": metrics.get("summary", {}),
    }
    if flow_heads:
        flow_metrics_path = VAM_DIR / "metrics_meanflow.json"
        meta["flow_heads"] = flow_heads
        meta["flow_noise"] = noise.tolist()
        meta["flow_metrics"] = (json.loads(flow_metrics_path.read_text()).get("summary", {})
                                if flow_metrics_path.is_file() else {})
    (OUT / "pewpew_vam.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {OUT / 'pewpew_vam.json'}")

    refs = parity_reference(heads, flow_heads=flow_heads or None, noise=noise)
    (VAM_DIR / "parity.json").write_text(json.dumps(refs, indent=1))
    print(f"Wrote {len(refs)} parity references to {VAM_DIR / 'parity.json'}")


if __name__ == "__main__":
    main()
