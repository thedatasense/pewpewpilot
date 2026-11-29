#!/usr/bin/env python3
"""Publish the PewPew Pilot VAM to the Hugging Face Hub.

Stages the exported ONNX graphs, PyTorch heads, metadata, model card, licences
and reference code into ``models/hf_stage/``, then uploads that folder. The repo
is created PRIVATE unless ``--public`` is passed; access is gated behind the
non-commercial terms in the model card either way.

    hf auth login                                   # once
    python3 -m vam.upload_hf --repo <user>/pewpew-pilot --dry-run   # stage + list only
    python3 -m vam.upload_hf --repo <user>/pewpew-pilot             # private upload
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from vam.common import MODELS_DIR, ROOT

STAGE = MODELS_DIR / "hf_stage"
CARD_DIR = ROOT / "vam" / "hf"
CODE_FILES = ["__init__.py", "common.py", "model.py", "odometry.py", "build_dataset.py", "train.py", "train_meanflow.py", "export.py"]


def stage(include_pytorch: bool) -> list[Path]:
    meta_path = MODELS_DIR / "pewpew_vam.json"
    if not meta_path.is_file():
        raise SystemExit("models/pewpew_vam.json missing - run `python3 -m vam.export` first")
    meta = json.loads(meta_path.read_text())

    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "code" / "vam").mkdir(parents=True)

    files = [meta["backbone"], *sorted(set(meta["heads"].values())),
             *sorted(set(meta.get("flow_heads", {}).values())), "pewpew_vam.json"]
    for name in files:
        src = MODELS_DIR / name
        if not src.is_file():
            raise SystemExit(f"{src} missing - run `python3 -m vam.export`")
        shutil.copy2(src, STAGE / name)
    shutil.copy2(MODELS_DIR / "vam" / "metrics.json", STAGE / "metrics.json")
    if (MODELS_DIR / "vam" / "metrics_meanflow.json").is_file():
        shutil.copy2(MODELS_DIR / "vam" / "metrics_meanflow.json", STAGE / "metrics_meanflow.json")

    if include_pytorch:
        (STAGE / "pytorch").mkdir()
        for pt in sorted((MODELS_DIR / "vam").glob("head_*.pt")):
            shutil.copy2(pt, STAGE / "pytorch" / pt.name)

    for name in ("README.md", "LICENSE", "LICENSE-Depth-Anything-V2"):
        shutil.copy2(CARD_DIR / name, STAGE / name)
    for name in CODE_FILES:
        shutil.copy2(ROOT / "vam" / name, STAGE / "code" / "vam" / name)

    return sorted(p for p in STAGE.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="Hub repo id, e.g. your-name/pewpew-pilot")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    ap.add_argument("--no-pytorch", action="store_true", help="skip the PyTorch .pt heads")
    ap.add_argument("--dry-run", action="store_true", help="stage and list files without uploading")
    args = ap.parse_args()

    files = stage(include_pytorch=not args.no_pytorch)
    total = sum(f.stat().st_size for f in files)
    for f in files:
        print(f"  {f.relative_to(STAGE)}  ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"{len(files)} files, {total / 1e6:.0f} MB staged in {STAGE}")
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()["name"]
    print(f"Logged in as {who}. Creating {'public' if args.public else 'private'} repo {args.repo}...")
    url = api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=str(STAGE),
        commit_message="Upload PewPew Pilot camera + LiDAR vision-action planner",
    )
    print(f"Done: {url}")


if __name__ == "__main__":
    main()
