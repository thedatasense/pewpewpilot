---
license: cc-by-nc-4.0
library_name: onnx
pipeline_tag: robotics
tags:
  - autonomous-driving
  - imitation-learning
  - motion-planning
  - lidar
  - sensor-fusion
  - vision-action
  - meanflow
  - flow-matching
  - onnx
  - durlar
base_model: depth-anything/Depth-Anything-V2-Small-hf
datasets:
  - l1997i/DurLAR
extra_gated_prompt: >-
  The planning heads were trained on the DurLAR dataset, which may be used only
  for non-commercial research and educational purposes. By downloading, you
  agree to use this model under the same terms.
extra_gated_fields:
  I will use this model only for non-commercial research or education: checkbox
---

# PewPew Pilot · camera + LiDAR vision-action planner

PewPew Pilot is a small end-to-end driving policy learned by imitation from the
[DurLAR](https://huggingface.co/datasets/l1997i/DurLAR) drives. Each frame it looks at
the forward camera and a 128-channel Ouster LiDAR scan, takes the car's current speed
and yaw rate plus a navigation command (turn left, follow the lane, turn right), and
predicts where the car will be at 0.5, 1.0, … 3.0 s. A pure-pursuit controller can turn
that path into a steering angle and a target speed.

<p align="center">
  <img src="source/docs/pewpew-meanflow.gif" alt="PewPew Pilot driving an unseen DurLAR drive: forward camera with projected LiDAR, the predicted 3-second path with time ticks, the driver's actual path, and the Pilot card with steering, target speed and action" width="680">
</p>
<p align="center"><sub><a href="source/docs/pewpew-meanflow.mp4">Full video (MP4)</a> · Full project source, including the Rust server and WebGL cockpit, is in <code>source/</code> and on <a href="https://github.com/thedatasense/pewpewpilot">GitHub</a>.</sub></p>

> **Research demo, not a driving system.** It was evaluated open-loop on recorded drives
> only: its plans never controlled a vehicle. Do not use it to control a real vehicle.

## Files

| File | What it is |
| --- | --- |
| `pewpew_vam_backbone.onnx` | Frozen DINOv2 ViT-S/14 encoder from Depth Anything V2 Small, re-exported for a fixed 1×3×224×420 input (position embeddings pre-interpolated). Output `tokens` 1×481×384. |
| `pewpew_vam_head_all.onnx` | Planning head trained on all five drives. Use this for new data. |
| `pewpew_vam_head_holdout_<drive>.onnx` | Five cross-validation heads, each trained without `<drive>`. Use them to reproduce the held-out numbers below. |
| `pewpew_vam_flow_all.onnx`, `pewpew_vam_flow_holdout_<drive>.onnx` | MeanFlow generative heads (one-step sampling), same routing as above. Extra input `noise` 1×K×6×2, output `samples` 1×K×6×2. Use the fixed `flow_noise` from `pewpew_vam.json`; sample 0 is zero noise and gives the deterministic plan. |
| `pytorch/head_*.pt`, `pytorch/head_flow_*.pt` | The same heads as PyTorch state dicts (`vam.model.VAMHead`, `vam.model.MeanFlowHead`). |
| `pewpew_vam.json` | Preprocessing constants, head routing, and metrics. Read by the reference Rust server. |
| `metrics.json` | Full cross-validation report. |
| `code/` | Reference Python pipeline: preprocessing, model, odometry, training, export. |

## Inputs and output

Head inputs (all float32, batch 1):

| Name | Shape | Meaning |
| --- | --- | --- |
| `tokens` | 1×481×384 | Backbone output for the forward camera (CLS + 16×30 patches) |
| `bev` | 1×4×128×128 | LiDAR bird's-eye view, 48×48 m at 0.375 m per cell (x −12…36 m forward, y −24…24 m left). Channels: obstacle density, obstacle max height, ground density, ground reflectance. |
| `meas` | 1×2 | Ego speed (m/s) and yaw rate (rad/s), from the last 0.3 s |
| `command` | 1×3 | One-hot `[left, straight, right]` |

Output `waypoints`, 1×6×2: ego positions in metres (+x forward, +y left) at
0.5 s, 1.0 s, … 3.0 s. The head predicts a learned residual on top of a constant
turn-rate and velocity (CTRV) rollout of `meas`.

**Camera preprocessing:** RGB, bilinear resize to 224×420 (half-pixel centres, no
antialiasing), /255, ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
**LiDAR preprocessing:** see `build_bev` in `code/vam/common.py`. The constants are in
`pewpew_vam.json`. Both pipelines assume the DurLAR sensor setup (roof OS1-128, road at about
z = −1.70 m in the LiDAR frame). Other vehicles or sensor heights need retraining.

```python
import numpy as np, onnxruntime as ort
from PIL import Image
from vam.common import build_bev, preprocess_image   # from code/

backbone = ort.InferenceSession("pewpew_vam_backbone.onnx")
head = ort.InferenceSession("pewpew_vam_head_all.onnx")

rgb = np.asarray(Image.open("frame.png").convert("RGB"))
points = np.fromfile("frame.bin", dtype=np.float32).reshape(-1, 4)   # x, y, z, intensity

tokens = backbone.run(None, {"pixel_values": preprocess_image(rgb)[None]})[0]
waypoints = head.run(None, {
    "tokens": tokens,
    "bev": build_bev(points)[None],
    "meas": np.array([[6.0, 0.0]], np.float32),            # 6 m/s, driving straight
    "command": np.array([[0, 1, 0]], np.float32),          # follow the lane
})[0][0]                                                   # (6, 2) metres
```

## Training

- **Data:** five DurLAR_S exemplar drives, 600 frames each at 10 Hz (3,000 frames, about 5 minutes).
- **Labels:** DurLAR_S has no GNSS/IMU, so the driver's path was recovered with
  frame-to-frame point-to-plane ICP on the LiDAR (about 8 cm residual). Timestamps were
  inferred from dropped scans. The command is the turn the recorded path makes over the
  next 25 m (≥ 30°).
- **Model:** the frozen encoder supplies 120 camera tokens (learned 2×2 pooling), a small CNN
  turns the LiDAR grid into 64 tokens, and an ego token carries speed, yaw rate and the
  command. They are fused by a 3-layer transformer, and 6 waypoint queries feed a 2-layer
  decoder. The head has 5.7M trainable parameters.
- **Recipe:** L1 loss weighted by 1/horizon, AdamW (lr 3e-4, wd 0.05), cosine schedule,
  turn frames oversampled 4×, token/cell/modality dropout. Epoch budget chosen by nested
  validation inside the training drives.

## Evaluation

Leave-one-drive-out: each head is scored on the drive it never saw. Pooled over the five
held-out drives (2,852 frames with a full 3 s future). Errors in metres, lower is better:

| Planner | ADE | L2 @ 1 s | L2 @ 2 s | L2 @ 3 s |
| --- | --- | --- | --- | --- |
| **PewPew Pilot (camera + LiDAR)** | **0.79** | **0.35** | **0.69** | **1.88** |
| CTRV extrapolation | 1.33 | 0.37 | 1.38 | 3.16 |
| Constant velocity | 1.69 | 0.51 | 1.82 | 3.85 |

On turning frames (heading change > 15° by 3 s, n = 873): ADE 0.85 vs 1.53 for CTRV.
Forcing "follow the lane" where the route actually turns raises the 3 s error from
2.31 m to 3.71 m, so the command is used.

| Held-out drive | PewPew Pilot ADE / 3 s | CTRV ADE / 3 s |
| --- | --- | --- |
| DurLAR_20210716_S | 1.19 / 2.80 | 1.62 / 3.86 |
| DurLAR_20210901_S | 0.77 / 1.79 | 1.43 / 3.37 |
| DurLAR_20211012_S | 0.67 / 1.64 | 1.25 / 2.96 |
| DurLAR_20211208_S | 0.60 / 1.50 | 1.17 / 2.82 |
| DurLAR_20211209_S | 0.73 / 1.66 | 1.17 / 2.79 |

### MeanFlow head

The **MeanFlow** head shares the same encoder design but is generative ([Geng et al., 2025](https://arxiv.org/abs/2505.13447)). It learns the *average* velocity of a flow from the driver's path to Gaussian noise, so one network pass turns a noise vector into a plan. The viewer draws 6 samples per command in one batched pass (≈ 80–100 ms per frame including the backbone). Sample 0 uses zero noise and is the deterministic plan the HUD drives with; the other five show the fan of plausible futures. Training is in `code/vam/train_meanflow.py`, with the same leave-one-drive-out folds and nested epoch selection.

| Head (held-out, 2852 frames) | ADE | L2 @ 1 s | L2 @ 2 s | L2 @ 3 s |
| --- | --- | --- | --- | --- |
| Regression | 0.79 | 0.35 | 0.69 | 1.88 |
| **MeanFlow, zero-noise plan** | **0.73** | **0.20** | 0.75 | **1.76** |
| MeanFlow, best of 6 samples | 0.61 | | | 1.20 |

MeanFlow's single plan is better on average and much better at 1 s, but regression wins on two of the five drives. The best of its 6 samples lands within 1.20 m of the driver at 3 s; the samples spread about 0.83 m there. On turning frames the zero-noise plan scores 0.75 ADE (best of 6: 0.61). Forcing "follow the lane" where the route turns raises its 3 s error from 2.16 m to 2.95 m.

| Held-out drive | Regression ADE / 3 s | MeanFlow plan ADE / 3 s | Best of 6 minADE / minFDE |
| --- | --- | --- | --- |
| `DurLAR_20210716_S` | 1.19 / 2.80 | 0.75 / 1.81 | 0.65 / 1.39 |
| `DurLAR_20210901_S` | 0.77 / 1.79 | 0.92 / 2.18 | 0.75 / 1.57 |
| `DurLAR_20211012_S` | 0.67 / 1.64 | 0.75 / 1.90 | 0.58 / 1.11 |
| `DurLAR_20211208_S` | 0.60 / 1.50 | 0.64 / 1.44 | 0.55 / 0.93 |
| `DurLAR_20211209_S` | 0.73 / 1.66 | 0.61 / 1.47 | 0.50 / 0.99 |

## Limitations

- Very little data: five one-minute drives on one campus in Durham, UK (left-hand traffic).
  Expect it to fail on other roads, countries, weather, or sensors.
- Open-loop only. Errors that compound when a policy drives itself are not measured.
- Labels inherit LiDAR-odometry error, and the evaluation "route" command is derived from the recorded future.
- It ignores traffic rules and gives no safety guarantees.

## Licence

- **This model (planning heads, exported graphs, code): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).**
  The heads were trained on DurLAR, whose terms allow only non-commercial research and
  educational use. Follow the [DurLAR terms](https://huggingface.co/datasets/l1997i/DurLAR) as well.
- **Image encoder:** `pewpew_vam_backbone.onnx` contains the encoder of
  [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf),
  licensed Apache-2.0 (see `LICENSE-Depth-Anything-V2`). It was re-exported here for a
  fixed 224×420 input. No weights were changed.

## Citation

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
```
