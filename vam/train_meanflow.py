#!/usr/bin/env python3
"""Train MeanFlow planning heads with the same leave-one-drive-out protocol.

MeanFlow (Geng et al., 2025) trains a network u(z, r, t) to output the average
velocity of a flow between data and noise, using the identity

    u(z_t, r, t) = v(z_t, t) - (t - r) * d/dt u(z_t, r, t),   v = eps - x,

so a single evaluation maps noise to a sample. Here the "data" is the driver's
future path, expressed as a per-waypoint-normalised residual on the CTRV rollout.
The total derivative d/dt u is taken by central finite differences along
(dz/dt, dt/dt) = (v, 1); it only enters the stop-gradient target.

Each frame is scored on K=6 one-step samples (sample 0 uses zero noise):
  * centre ADE  - the deterministic zero-noise plan the viewer drives with
  * minADE@6    - best of the 6 samples (does the fan contain the driver's path?)

    python3 -m vam.train_meanflow       # -> models/vam/head_flow_*.pt + metrics_meanflow.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from vam.common import COMMANDS, NUM_WAYPOINTS
from vam.model import MeanFlowHead
from vam.train import (
    OUT_DIR,
    TIMES,
    baseline_ctrv,
    concat,
    fmt,
    load_cache,
    metrics,
    to_device,
    turning_subset,
)

K_SAMPLES = 6
FD_STEP = 1e-3
R_NEQ_T = 0.25  # fraction of (r, t) pairs with r != t


def flow_noise(k: int = K_SAMPLES, seed: int = 7) -> np.ndarray:
    """Fixed noise shared by evaluation, export and the Rust server; sample 0 is zero."""
    g = np.random.default_rng(seed)
    z = g.standard_normal((k, NUM_WAYPOINTS, 2)).astype(np.float32)
    z[0] = 0.0
    return z


def residual_scale(train: dict[str, np.ndarray]) -> np.ndarray:
    """Per-waypoint std of (driver path - CTRV rollout), floored to avoid blow-ups."""
    res = train["waypoints"] - baseline_ctrv(train["meas"])
    m = train["mask"][..., None] > 0
    std = np.sqrt((np.where(m, res, 0.0) ** 2).sum(0) / np.maximum(m.sum(0), 1))
    return np.maximum(std, 0.05).astype(np.float32)


@torch.no_grad()
def sample(model: MeanFlowHead, d: dict[str, torch.Tensor], noise: np.ndarray, command=None, bs: int = 64) -> np.ndarray:
    model.eval()
    z = torch.from_numpy(noise).to(d["meas"].device)
    cmd_all = d["command"] if command is None else command
    out = []
    for i in range(0, len(d["meas"]), bs):
        sl = slice(i, i + bs)
        b = len(d["meas"][sl])
        cmd = F.one_hot(cmd_all[sl], len(COMMANDS)).float()
        out.append(model(d["tokens"][sl].float(), d["bev"][sl].float(), d["meas"][sl], cmd,
                         z.unsqueeze(0).expand(b, -1, -1, -1)).cpu().numpy())
    return np.concatenate(out)  # (N, K, 6, 2)


def min_ade(samples: np.ndarray, gt: np.ndarray, mask: np.ndarray, subset=None) -> dict:
    full = mask.min(axis=1) > 0
    if subset is not None:
        full &= subset
    err = np.linalg.norm(samples[full] - gt[full][:, None], axis=-1)  # (n, K, 6)
    ade_k = err.mean(-1)
    best = ade_k.argmin(1)
    fde_best = err[np.arange(len(best)), best, -1]
    return {"n": int(full.sum()), "min_ade": float(ade_k.min(1).mean()), "min_fde": float(err[:, :, -1].min(1).mean()),
            "fde_of_min_ade": float(fde_best.mean()),
            "spread_3s": float(np.linalg.norm(samples[full][:, :, -1] - samples[full][:, :, -1].mean(1, keepdims=True), axis=-1).mean())}


def train_flow(train: dict[str, torch.Tensor], scale: np.ndarray, device, epochs: int, seed: int,
               val=None, val_np=None, history=None, eval_every: int = 0) -> MeanFlowHead:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MeanFlowHead().to(device)
    model.res_scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    n, bs = len(train["meas"]), 64
    spe = math.ceil(n / bs)
    total, warm = epochs * spe, 2 * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    cmd = train["command"].cpu().numpy()
    w = np.where(cmd == COMMANDS.index("straight"), 1.0, 4.0) * (train["mask"].cpu().numpy().max(1) > 0)
    probs = torch.from_numpy(w / w.sum())
    horizon_w = torch.from_numpy(1.0 / TIMES).to(device)
    horizon_w = (horizon_w / horizon_w.mean()).view(1, -1)
    noise = flow_noise()

    for ep in range(epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for _ in range(spe):
            idx = torch.multinomial(probs, bs, replacement=True).to(device)
            tok = train["tokens"][idx].float()
            bev = train["bev"][idx].float()
            meas = train["meas"][idx].clone()
            m = train["mask"][idx]
            c = F.one_hot(train["command"][idx], len(COMMANDS)).float()
            tok = tok * (torch.rand(bs, tok.shape[1], 1, device=device) > 0.15)
            bev = bev * (torch.rand(bs, 1, *bev.shape[2:], device=device) > 0.10)
            drop = torch.rand(bs, device=device)
            tok = tok * (drop >= 0.10).view(-1, 1, 1)
            bev = bev * ((drop < 0.10) | (drop >= 0.20)).view(-1, 1, 1, 1)
            # targets use the clean measurement so the residual is consistent
            x = model.to_normalised(train["waypoints"][idx], meas) * m.unsqueeze(-1)
            meas_in = meas.clone()
            meas_in[:, 0] *= 1 + 0.05 * torch.randn(bs, device=device)
            meas_in[:, 1] += 0.02 * torch.randn(bs, device=device)

            # (r, t) ~ logit-normal(-0.4, 1); 75% of pairs collapse to r = t (plain flow matching)
            a = torch.sigmoid(torch.randn(bs, device=device) - 0.4)
            b = torch.sigmoid(torch.randn(bs, device=device) - 0.4)
            t, r = torch.maximum(a, b), torch.minimum(a, b)
            r = torch.where(torch.rand(bs, device=device) < R_NEQ_T, r, t)
            t = t.clamp(FD_STEP, 1 - FD_STEP)
            r = torch.minimum(r, t)

            eps = torch.randn_like(x)
            tt = t.view(-1, 1, 1)
            z = (1 - tt) * x + tt * eps
            v = eps - x

            memory, ego = model.encode(tok, bev, meas_in, c)
            u = model.velocity(memory, ego, c, z, r, t)
            with torch.no_grad():
                mem_d, ego_d = memory.detach(), ego.detach()
                up = model.velocity(mem_d, ego_d, c, z + FD_STEP * v, r, t + FD_STEP)
                um = model.velocity(mem_d, ego_d, c, z - FD_STEP * v, r, t - FD_STEP)
                dudt = (up - um) / (2 * FD_STEP)
                u_tgt = v - (t - r).view(-1, 1, 1) * dudt

            err = ((u - u_tgt) ** 2).sum(-1) * m * horizon_w  # (B, 6)
            per = err.sum(-1) / m.sum(-1).clamp(min=1)
            weight = 1.0 / (per.detach() + 1e-3)  # MeanFlow adaptive loss weighting (p = 1)
            loss = (weight * per).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += per.mean().item()

        if history is not None and eval_every and (ep + 1) % eval_every == 0:
            s = sample(model, val, noise[:1])[:, 0]
            history.append((ep + 1, metrics(s, val_np["waypoints"], val_np["mask"])["ade"]))
        if ep == epochs - 1:
            print(f"  epoch {ep + 1:3d}/{epochs} mse {loss_sum / spe:.3f} ({time.time() - t0:.1f}s/ep)", flush=True)
    model.eval()
    return model


def select_epochs(data, names, device, max_epochs, seed) -> int:
    inner_val, inner_train = names[-1], names[:-1]
    print(f"  selecting epochs: train {len(inner_train)} drives, validate on {inner_val}", flush=True)
    tr_np = concat(data, inner_train)
    history: list = []
    train_flow(to_device(tr_np, device), residual_scale(tr_np), device, max_epochs, seed,
               val=to_device(data[inner_val], device), val_np=data[inner_val], history=history, eval_every=3)
    best_ep, best = min(history, key=lambda h: h[1])
    print("  inner centre-ADE by epoch: " + " ".join(f"{e}:{a:.2f}" for e, a in history), flush=True)
    print(f"  -> {best_ep} epochs (inner centre ADE {best:.2f})", flush=True)
    return max(6, best_ep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-epochs", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = load_cache()
    names = list(data)
    noise = flow_noise()
    reg_report = json.loads((OUT_DIR / "metrics.json").read_text()) if (OUT_DIR / "metrics.json").is_file() else {}
    report = {"method": "MeanFlow (one-step, K=6, sample 0 = zero noise)", "folds": {}, "summary": {}}
    pooled = {k: [] for k in ("samples", "straight", "gt", "mask", "meas", "turn", "cmd")}

    for hold in names:
        train_names = [n for n in names if n != hold]
        print(f"\n== MeanFlow fold: hold out {hold}", flush=True)
        epochs = select_epochs(data, train_names, device, args.max_epochs, args.seed)
        tr_np = concat(data, train_names)
        model = train_flow(to_device(tr_np, device), residual_scale(tr_np), device, epochs, args.seed)
        torch.save(model.state_dict(), OUT_DIR / f"head_flow_holdout_{hold}.pt")
        va_np, va = data[hold], to_device(data[hold], device)
        s = sample(model, va, noise)
        s_straight = sample(model, va, noise[:1],
                            command=torch.full_like(va["command"], COMMANDS.index("straight")))
        gt, mask = va_np["waypoints"], va_np["mask"]
        fold = {"epochs": int(epochs), "centre": metrics(s[:, 0], gt, mask), "best_of_6": min_ade(s, gt, mask),
                "ctrv": metrics(baseline_ctrv(va_np["meas"]), gt, mask)}
        reg = reg_report.get("folds", {}).get(hold, {}).get("vam")
        if reg:
            fold["regression"] = reg
        report["folds"][hold] = fold
        b6 = fold["best_of_6"]
        print(f"  centre     {fmt(fold['centre'])}\n  best-of-6  minADE {b6['min_ade']:.2f}  minFDE {b6['min_fde']:.2f}"
              f"  spread@3s {b6['spread_3s']:.2f} m" + (f"\n  regression ADE {reg['ade']:.2f}  FDE {reg['fde']:.2f}" if reg else ""),
              flush=True)
        for k, v in (("samples", s), ("straight", s_straight[:, 0]), ("gt", gt), ("mask", mask), ("meas", va_np["meas"]),
                     ("turn", turning_subset(gt)), ("cmd", va_np["command"])):
            pooled[k].append(v)
        del va
        if device.type == "mps":
            torch.mps.empty_cache()

    P = {k: np.concatenate(v) for k, v in pooled.items()}
    turn_cmd = P["cmd"] != COMMANDS.index("straight")
    report["summary"] = {
        "centre": metrics(P["samples"][:, 0], P["gt"], P["mask"]),
        "best_of_6": min_ade(P["samples"], P["gt"], P["mask"]),
        "centre_turning": metrics(P["samples"][:, 0], P["gt"], P["mask"], P["turn"]),
        "best_of_6_turning": min_ade(P["samples"], P["gt"], P["mask"], P["turn"]),
        "centre_turn_command": metrics(P["samples"][:, 0], P["gt"], P["mask"], turn_cmd),
        "centre_turn_command_forced_straight": metrics(P["straight"], P["gt"], P["mask"], turn_cmd),
        "regression": reg_report.get("summary", {}).get("vam"),
    }
    print("\n== pooled MeanFlow leave-one-drive-out results")
    for k, v in report["summary"].items():
        if v:
            print(f"  {k:38s} " + (fmt(v) if "ade" in v else f"minADE {v['min_ade']:.2f} minFDE {v['min_fde']:.2f} spread@3s {v['spread_3s']:.2f} (n={v['n']})"))

    print("\n== final MeanFlow head on all drives", flush=True)
    epochs = select_epochs(data, names, device, args.max_epochs, args.seed)
    all_np = concat(data, names)
    model = train_flow(to_device(all_np, device), residual_scale(all_np), device, epochs, args.seed)
    torch.save(model.state_dict(), OUT_DIR / "head_flow_all.pt")
    report["final_epochs"] = int(epochs)
    report["noise_seed"] = 7
    (OUT_DIR / "metrics_meanflow.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved MeanFlow heads + metrics to {OUT_DIR}")


if __name__ == "__main__":
    main()
