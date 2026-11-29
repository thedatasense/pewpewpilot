#!/usr/bin/env python3
"""Train the PewPew Pilot VAM planning head with leave-one-drive-out folds.

For each DurLAR drive a head is trained on the other drives and scored on the
held-out one against constant-velocity (CV) and constant-turn-rate (CTRV)
baselines. A final head is trained on every drive for new routes. The viewer
uses each drive's held-out head, so every path it draws is out-of-sample.

    python3 -m vam.train                    # -> models/vam/*.pt + metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vam.common import CACHE_DIR, COMMANDS, FRAME_DT, MODELS_DIR, NUM_WAYPOINTS, WAYPOINT_STEPS
from vam.model import VAMHead

OUT_DIR = MODELS_DIR / "vam"
TIMES = np.array(WAYPOINT_STEPS, dtype=np.float32) * FRAME_DT


def load_cache(names: list[str] | None = None) -> dict[str, dict[str, np.ndarray]]:
    data = {}
    for f in sorted(CACHE_DIR.glob("DurLAR_*.npz")):
        if names and f.stem not in names:
            continue
        with np.load(f) as z:
            data[f.stem] = {k: z[k] for k in z.files}
    if not data:
        raise SystemExit("No cache under data/_vam_cache - run `python3 -m vam.build_dataset` first")
    return data


def concat(data: dict, names: list[str]) -> dict[str, np.ndarray]:
    keys = ["tokens", "bev", "waypoints", "mask", "meas", "command"]
    return {k: np.concatenate([data[n][k] for n in names]) for k in keys}


def to_device(d: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {
        "tokens": torch.from_numpy(d["tokens"]).to(device),  # fp16
        "bev": torch.from_numpy(d["bev"]).to(device),  # fp16
        "waypoints": torch.from_numpy(d["waypoints"]).to(device),
        "mask": torch.from_numpy(d["mask"]).to(device),
        "meas": torch.from_numpy(d["meas"]).to(device),
        "command": torch.from_numpy(d["command"]).to(device),
    }


def baseline_cv(meas: np.ndarray) -> np.ndarray:
    v = meas[:, :1]
    return np.stack([v * TIMES, np.zeros_like(v * TIMES)], axis=-1)


def baseline_ctrv(meas: np.ndarray) -> np.ndarray:
    v, w = meas[:, :1], meas[:, 1:2]
    th = w * TIMES
    small = np.abs(w) < 1e-3
    safe_w = np.where(small, 1.0, w)
    x = np.where(small, v * TIMES, v / safe_w * np.sin(th))
    y = np.where(small, 0.5 * v * w * TIMES**2, v / safe_w * (1 - np.cos(th)))
    return np.stack([x, y], axis=-1)


def metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, subset: np.ndarray | None = None) -> dict:
    full = mask.min(axis=1) > 0
    if subset is not None:
        full &= subset
    if not full.any():
        return {"n": 0}
    err = np.linalg.norm(pred[full] - gt[full], axis=-1)
    return {
        "n": int(full.sum()),
        "ade": float(err.mean()),
        "fde": float(err[:, -1].mean()),
        "l2_1s": float(err[:, 1].mean()),
        "l2_2s": float(err[:, 3].mean()),
        "l2_3s": float(err[:, 5].mean()),
    }


def turning_subset(gt: np.ndarray) -> np.ndarray:
    d = gt[:, -1] - gt[:, -2]
    heading = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return np.abs(heading) > 15.0


@torch.no_grad()
def predict(model: VAMHead, d: dict[str, torch.Tensor], command: torch.Tensor | None = None, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    cmd_all = d["command"] if command is None else command
    for i in range(0, len(d["meas"]), bs):
        sl = slice(i, i + bs)
        cmd = F.one_hot(cmd_all[sl], len(COMMANDS)).float()
        out.append(model(d["tokens"][sl].float(), d["bev"][sl].float(), d["meas"][sl], cmd).cpu().numpy())
    return np.concatenate(out)


def train_head(train: dict[str, torch.Tensor], device, epochs: int, seed: int, log_every: int = 10,
               val: dict[str, torch.Tensor] | None = None, val_np: dict | None = None,
               history: list | None = None, eval_every: int = 0) -> VAMHead:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VAMHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(train["meas"])
    bs = 64
    steps_per_epoch = math.ceil(n / bs)
    total = epochs * steps_per_epoch
    warm = 2 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )

    horizon_w = torch.from_numpy(1.0 / TIMES).to(device)
    horizon_w = horizon_w / horizon_w.mean()

    # Rare turns get oversampled so the command signal is learned.
    cmd = train["command"].cpu().numpy()
    w = np.where(cmd == COMMANDS.index("straight"), 1.0, 4.0)
    w *= train["mask"].cpu().numpy().max(axis=1) > 0
    probs = torch.from_numpy(w / w.sum())

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for _ in range(steps_per_epoch):
            idx = torch.multinomial(probs, bs, replacement=True).to(device)
            tok = train["tokens"][idx].float()
            bev = train["bev"][idx].float()
            meas = train["meas"][idx].clone()
            gt = train["waypoints"][idx]
            m = train["mask"][idx]
            c = F.one_hot(train["command"][idx], len(COMMANDS)).float()

            # augmentation: token / cell dropout, whole-modality dropout, sensor noise
            tok = tok * (torch.rand(bs, tok.shape[1], 1, device=device) > 0.15)
            bev = bev * (torch.rand(bs, 1, *bev.shape[2:], device=device) > 0.10)
            drop = torch.rand(bs, device=device)
            tok = tok * (drop >= 0.10).view(-1, 1, 1)
            bev = bev * ((drop < 0.10) | (drop >= 0.20)).view(-1, 1, 1, 1)
            meas[:, 0] *= 1 + 0.05 * torch.randn(bs, device=device)
            meas[:, 1] += 0.02 * torch.randn(bs, device=device)

            pred = model(tok, bev, meas, c)
            # error per second of lookahead, so the near-term path isn't drowned out
            loss = ((pred - gt).abs().sum(-1) * m * horizon_w).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()

        if history is not None and eval_every and (ep + 1) % eval_every == 0:
            r = metrics(predict(model, val), val_np["waypoints"], val_np["mask"])
            history.append((ep + 1, r["ade"]))
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            msg = f"  epoch {ep + 1:3d}/{epochs} loss {loss_sum / steps_per_epoch:.3f} ({time.time() - t0:.1f}s/ep)"
            if val is not None and val_np is not None:
                r = metrics(predict(model, val), val_np["waypoints"], val_np["mask"])
                msg += f" | val ADE {r['ade']:.2f} FDE {r['fde']:.2f}"
            print(msg, flush=True)
    model.eval()
    return model


def select_epochs(data: dict, names: list[str], device, max_epochs: int, seed: int) -> int:
    """Nested validation: hold the last training drive out, return the best epoch budget."""
    inner_val, inner_train = names[-1], names[:-1]
    print(f"  selecting epochs: train {len(inner_train)} drives, validate on {inner_val}", flush=True)
    history: list = []
    val_np = data[inner_val]
    train_head(to_device(concat(data, inner_train), device), device, max_epochs, seed, log_every=max_epochs,
               val=to_device(val_np, device), val_np=val_np, history=history, eval_every=2)
    best_ep, best_ade = min(history, key=lambda h: h[1])
    print("  inner ADE by epoch: " + " ".join(f"{e}:{a:.2f}" for e, a in history), flush=True)
    print(f"  -> {best_ep} epochs (inner ADE {best_ade:.2f})", flush=True)
    return max(4, best_ep)


def fmt(r: dict) -> str:
    if not r.get("n"):
        return "n=0"
    return f"ADE {r['ade']:.2f}  FDE {r['fde']:.2f}  L2@1s {r['l2_1s']:.2f}  @2s {r['l2_2s']:.2f}  @3s {r['l2_3s']:.2f}  (n={r['n']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=0, help="fixed epoch budget (0 = nested selection)")
    ap.add_argument("--max-epochs", type=int, default=30, help="search range for nested selection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-folds", action="store_true", help="only train the all-drives head")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = load_cache()
    names = list(data)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"epoch_selection": "fixed" if args.epochs else "nested", "seed": args.seed, "folds": {}, "summary": {}}

    if not args.skip_folds:
        pooled = {k: [] for k in ("vam", "cv", "ctrv", "gt", "mask", "turn", "vam_straight")}
        for hold in names:
            train_names = [n for n in names if n != hold]
            print(f"\n== fold: hold out {hold} (train on {len(train_names)} drives)", flush=True)
            epochs = args.epochs or select_epochs(data, train_names, device, args.max_epochs, args.seed)
            tr = to_device(concat(data, train_names), device)
            va_np = data[hold]
            va = to_device(va_np, device)
            model = train_head(tr, device, epochs, args.seed, log_every=epochs)
            torch.save(model.state_dict(), OUT_DIR / f"head_holdout_{hold}.pt")

            gt, mask, meas = va_np["waypoints"], va_np["mask"], va_np["meas"]
            pred = predict(model, va)
            pred_straight = predict(model, va, command=torch.full_like(va["command"], COMMANDS.index("straight")))
            turn = turning_subset(gt)
            fold = {
                "frames": int(len(gt)),
                "epochs": int(epochs),
                "vam": metrics(pred, gt, mask),
                "cv": metrics(baseline_cv(meas), gt, mask),
                "ctrv": metrics(baseline_ctrv(meas), gt, mask),
                "vam_turning": metrics(pred, gt, mask, turn),
                "ctrv_turning": metrics(baseline_ctrv(meas), gt, mask, turn),
            }
            report["folds"][hold] = fold
            print(f"  VAM   {fmt(fold['vam'])}\n  CTRV  {fmt(fold['ctrv'])}\n  CV    {fmt(fold['cv'])}", flush=True)
            for k, v in (("vam", pred), ("cv", baseline_cv(meas)), ("ctrv", baseline_ctrv(meas)),
                         ("gt", gt), ("mask", mask), ("turn", turn), ("vam_straight", pred_straight)):
                pooled[k].append(v)
            del tr, va
            if device.type == "mps":
                torch.mps.empty_cache()

        P = {k: np.concatenate(v) for k, v in pooled.items()}
        cmd = np.concatenate([data[n]["command"] for n in names])
        turn_cmd = cmd != COMMANDS.index("straight")
        summary = {
            "vam": metrics(P["vam"], P["gt"], P["mask"]),
            "ctrv": metrics(P["ctrv"], P["gt"], P["mask"]),
            "cv": metrics(P["cv"], P["gt"], P["mask"]),
            "vam_turning": metrics(P["vam"], P["gt"], P["mask"], P["turn"]),
            "ctrv_turning": metrics(P["ctrv"], P["gt"], P["mask"], P["turn"]),
            "cv_turning": metrics(P["cv"], P["gt"], P["mask"], P["turn"]),
            "vam_turn_command": metrics(P["vam"], P["gt"], P["mask"], turn_cmd),
            "vam_turn_command_forced_straight": metrics(P["vam_straight"], P["gt"], P["mask"], turn_cmd),
        }
        report["summary"] = summary
        print("\n== pooled leave-one-drive-out results (all held-out frames)")
        for k, v in summary.items():
            print(f"  {k:34s} {fmt(v)}")

    print("\n== final head on all drives", flush=True)
    epochs = args.epochs or select_epochs(data, names, device, args.max_epochs, args.seed)
    report["final_epochs"] = int(epochs)
    model = train_head(to_device(concat(data, names), device), device, epochs, args.seed, log_every=epochs)
    torch.save(model.state_dict(), OUT_DIR / "head_all.pt")
    report["drives"] = names
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved heads + metrics to {OUT_DIR}")


if __name__ == "__main__":
    main()
