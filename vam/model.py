"""PewPew Pilot VAM network.

Two pieces, exported as two ONNX graphs so the 22M-parameter image encoder is
shared while each cross-validation fold gets its own small planning head:

* ``FrozenDinoBackbone``: the DINOv2 ViT-S/14 encoder from Depth Anything V2
  Small (already in the local Hugging Face cache), kept frozen. Position
  embeddings are pre-interpolated for the fixed 224x420 input, so the exported
  graph has no bicubic resize.
* ``VAMHead``: fuses 120 camera tokens, 64 LiDAR-BEV tokens and one ego token
  (speed, yaw rate, navigation command) with a transformer encoder, then six
  waypoint queries cross-attend to the fused scene and regress the next 3 s
  of ego motion as a residual on a constant-turn-rate kinematic rollout.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vam.common import BEV_C, BEV_H, BEV_W, COMMANDS, FRAME_DT, IMG_H, IMG_W, NUM_WAYPOINTS, WAYPOINT_STEPS

DEPTH_ANYTHING_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PATCH = 14
GRID_H, GRID_W = IMG_H // PATCH, IMG_W // PATCH  # 16 x 30
TOKEN_DIM = 384
SPEED_SCALE = 10.0  # m/s
YAW_RATE_SCALE = 0.5  # rad/s


class FrozenDinoBackbone(nn.Module):
    def __init__(self, dinov2_backbone: nn.Module):
        super().__init__()
        emb = dinov2_backbone.embeddings
        self.patch_embeddings = emb.patch_embeddings
        self.cls_token = nn.Parameter(emb.cls_token.detach().clone(), requires_grad=False)
        with torch.no_grad():
            probe = torch.zeros(1, 1 + GRID_H * GRID_W, TOKEN_DIM)
            pos = emb.interpolate_pos_encoding(probe, IMG_H, IMG_W)
        self.register_buffer("pos", pos.detach().clone())
        self.layers = dinov2_backbone.encoder.layer
        self.norm = dinov2_backbone.layernorm
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        t = self.patch_embeddings(pixel_values)
        t = torch.cat([self.cls_token.expand(b, -1, -1), t], dim=1) + self.pos
        for layer in self.layers:
            t = layer(t)
        return self.norm(t)  # (B, 1 + 16*30, 384)


def load_backbone(local_only: bool = True) -> FrozenDinoBackbone:
    from transformers import AutoModelForDepthEstimation
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_ANYTHING_ID, local_files_only=local_only)
    return FrozenDinoBackbone(depth.backbone).eval()


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


class VAMHead(nn.Module):
    def __init__(self, d: int = 256, enc_layers: int = 3, dec_layers: int = 2, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        n_cmd = len(COMMANDS)
        self.img_norm = nn.LayerNorm(TOKEN_DIM)
        self.img_pool = nn.Conv2d(TOKEN_DIM, d, kernel_size=2, stride=2)  # 16x30 -> 8x15
        self.cls_proj = nn.Linear(TOKEN_DIM, d)
        self.bev = nn.Sequential(
            _conv(BEV_C, 32, 2), _conv(32, 32),  # 64
            _conv(32, 64, 2), _conv(64, 64),  # 32
            _conv(64, 128, 2), _conv(128, 128),  # 16
            _conv(128, d, 2),  # 8
        )
        n_img = (GRID_H // 2) * (GRID_W // 2)
        n_bev = (BEV_H // 16) * (BEV_W // 16)
        self.pos_img = nn.Parameter(torch.randn(1, n_img, d) * 0.02)
        self.pos_bev = nn.Parameter(torch.randn(1, n_bev, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)  # ego, cls, camera, lidar
        self.ego = nn.Sequential(nn.Linear(2 + n_cmd, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(1, NUM_WAYPOINTS, d) * 0.02)
        self.cmd_query = nn.Linear(n_cmd, d, bias=False)
        dec = nn.TransformerDecoderLayer(d, nhead, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        self.register_buffer("meas_scale", torch.tensor([1.0 / SPEED_SCALE, 1.0 / YAW_RATE_SCALE]))
        self.register_buffer("times", torch.tensor([s * FRAME_DT for s in WAYPOINT_STEPS]).view(1, -1))

    def kinematic_prior(self, meas: torch.Tensor) -> torch.Tensor:
        """Constant turn-rate & velocity rollout of the measured ego state, (B, 6, 2)."""
        v, w = meas[:, :1], meas[:, 1:2]
        w_safe = torch.where(w.abs() < 1e-4, torch.full_like(w, 1e-4), w)
        th = w_safe * self.times
        return torch.stack([v * torch.sin(th) / w_safe, v * (1 - torch.cos(th)) / w_safe], dim=-1)

    def encode(self, tokens: torch.Tensor, bev: torch.Tensor, meas: torch.Tensor, command: torch.Tensor):
        """Fuse camera, LiDAR and ego state -> (memory (B,185,d), ego token (B,1,d))."""
        b = tokens.shape[0]
        t = self.img_norm(tokens)
        cls = self.cls_proj(t[:, :1])
        grid = t[:, 1:].reshape(b, GRID_H, GRID_W, TOKEN_DIM).permute(0, 3, 1, 2).contiguous()
        img = self.img_pool(grid).flatten(2).transpose(1, 2)
        lid = self.bev(bev).flatten(2).transpose(1, 2)
        ego = self.ego(torch.cat([meas * self.meas_scale, command], dim=-1)).unsqueeze(1)
        scene = torch.cat(
            [
                ego + self.type_emb[0],
                cls + self.type_emb[1],
                img + self.pos_img + self.type_emb[2],
                lid + self.pos_bev + self.type_emb[3],
            ],
            dim=1,
        )
        return self.encoder(scene), ego

    def forward(self, tokens: torch.Tensor, bev: torch.Tensor, meas: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        """tokens (B,481,384) | bev (B,4,128,128) | meas (B,2) [m/s, rad/s] | command (B,3) one-hot.

        Returns (B, 6, 2) waypoints in metres (+x forward, +y left) at 0.5 s steps.
        """
        b = tokens.shape[0]
        memory, ego = self.encode(tokens, bev, meas, command)
        q = self.queries.expand(b, -1, -1) + self.cmd_query(command).unsqueeze(1) + ego
        steps = self.out(self.decoder(q, memory))  # per-0.5 s correction
        # Vision + LiDAR only have to explain how the driver deviates from physics.
        return self.kinematic_prior(meas) + torch.cumsum(steps, dim=1)


def _sinusoid(x: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=x.device, dtype=torch.float32) * (9.21034 / half))  # 1 .. 1e-4
    ang = (x * 1000.0).unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MeanFlowHead(VAMHead):
    """Generative planning head trained with MeanFlow (Geng et al., 2025).

    It learns the *average* velocity u(z, r, t) of the flow that carries a
    trajectory x (residual on the CTRV rollout, normalised per waypoint) to
    Gaussian noise: z_t = (1 - t) x + t eps. One network evaluation maps noise to
    a trajectory, x = eps - u(eps, 0, 1), so K diverse plans cost one batched pass.
    The all-zero noise sample gives a deterministic "central" plan.
    """

    def __init__(self, d: int = 256, enc_layers: int = 3, dec_layers: int = 2, nhead: int = 8, dropout: float = 0.0):
        super().__init__(d, enc_layers, dec_layers, nhead, dropout)
        self.time_dim = 128
        self.traj_in = nn.Linear(2, d)
        self.time_mlp = nn.Sequential(nn.Linear(2 * self.time_dim, d), nn.GELU(), nn.Linear(d, d))
        nn.init.normal_(self.out[1].weight, std=0.02)  # velocity head must not start at zero
        # Per-waypoint scale of the driver's deviation from CTRV (set from training data).
        self.register_buffer("res_scale", torch.ones(NUM_WAYPOINTS, 2))

    def velocity(self, memory, ego, command, z, r, t):
        temb = self.time_mlp(torch.cat([_sinusoid(t, self.time_dim), _sinusoid(t - r, self.time_dim)], dim=-1))
        q = self.queries + self.cmd_query(command).unsqueeze(1) + ego + self.traj_in(z) + temb.unsqueeze(1)
        return self.out(self.decoder(q, memory))

    def to_normalised(self, waypoints: torch.Tensor, meas: torch.Tensor) -> torch.Tensor:
        return (waypoints - self.kinematic_prior(meas)) / self.res_scale

    def forward(self, tokens, bev, meas, command, noise):  # noqa: D401 - ONNX entry point
        """noise (B,K,6,2) -> K one-step samples (B,K,6,2) in metres."""
        b, k = noise.shape[0], noise.shape[1]
        memory, ego = self.encode(tokens, bev, meas, command)
        mem = memory.unsqueeze(1).expand(-1, k, -1, -1).reshape(b * k, memory.shape[1], memory.shape[2])
        eg = ego.unsqueeze(1).expand(-1, k, -1, -1).reshape(b * k, 1, ego.shape[2])
        cmd = command.unsqueeze(1).expand(-1, k, -1).reshape(b * k, command.shape[1])
        z = noise.reshape(b * k, NUM_WAYPOINTS, 2)
        ones = torch.ones(b * k, device=z.device)
        x = z - self.velocity(mem, eg, cmd, z, torch.zeros_like(ones), ones)
        prior = self.kinematic_prior(meas).unsqueeze(1)
        return prior + x.reshape(b, k, NUM_WAYPOINTS, 2) * self.res_scale
