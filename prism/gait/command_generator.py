"""Command generator M: (gait, v_x, v_y, yaw rate, stride phase psi) -> FLD latent command.

The latent command has the layout used everywhere in the repo (see LatentCodec):
    [phase_1..c (cycles), f_norm_1..c, a_norm_1..c, b_norm_1..c]      (4c values)
M is a small MLP regressed on the dataset: every labelled frame provides (gait, cmd_vel, psi) and the FLD
encoding of the window ending at that frame.  Phases are regressed as (sin, cos) pairs.

The stride clock psi is *not* produced by M: it is advanced by the caller at the gait's stride frequency
f_g(v) = a_g + b_g * v (fit on the dog data), which is exactly the timing that the controller preserves.
"""
import json
import math
import os
from typing import Dict, List

import torch
import torch.nn as nn

from prism.gait.labeling import GAIT_ID, GAIT_NAMES

# command gait vocabulary: the commandable gaits + stand
CMD_GAITS = ["walk", "pace", "trot", "stand"]
CMD_GAIT_ID = {g: i for i, g in enumerate(CMD_GAITS)}


class CommandGenerator(nn.Module):
    def __init__(self, num_channels: int, num_gaits: int = len(CMD_GAITS), hidden=(256, 256)):
        super().__init__()
        self.c = num_channels
        self.num_gaits = num_gaits
        self.in_dim = num_gaits + 3 + 2
        layers, d = [], self.in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, 5 * num_channels))  # sin, cos, f, a, b per channel
        self.net = nn.Sequential(*layers)
        # per-gait stride-frequency regression f = a + b * v and command envelopes (filled from gait_info)
        self.register_buffer("freq_fit", torch.zeros(num_gaits, 2))
        self.register_buffer("speed_range", torch.zeros(num_gaits, 2))
        self.register_buffer("yaw_range", torch.zeros(num_gaits, 2))

    def set_gait_info(self, gait_info: dict):
        for g, i in CMD_GAIT_ID.items():
            if g in gait_info["templates"]:
                t = gait_info["templates"][g]
                self.freq_fit[i] = torch.tensor(t["freq_fit"])
                self.speed_range[i] = torch.tensor(t["speed_range"])
                self.yaw_range[i] = torch.tensor(t["yaw_rate_range"])
            else:  # stand
                self.freq_fit[i] = torch.tensor([0.0, 0.0])
                self.speed_range[i] = torch.tensor([0.0, 0.0])
                self.yaw_range[i] = torch.tensor([0.0, 0.0])

    def features(self, gait: torch.Tensor, cmd_vel: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        onehot = torch.nn.functional.one_hot(gait.long(), self.num_gaits).float()
        return torch.cat([onehot, cmd_vel, torch.sin(2 * math.pi * psi).unsqueeze(-1), torch.cos(2 * math.pi * psi).unsqueeze(-1)], dim=-1)

    def forward(self, gait, cmd_vel, psi) -> torch.Tensor:
        """Returns the raw head (N, 5c): [sin phi, cos phi, f_norm, a_norm, b_norm]."""
        return self.net(self.features(gait, cmd_vel, psi))

    def latent_cmd(self, gait, cmd_vel, psi) -> torch.Tensor:
        """Latent command (N, 4c) in codec layout [phase (cycles), f_norm, a_norm, b_norm]."""
        out = self.forward(gait, cmd_vel, psi)
        c = self.c
        phase = torch.atan2(out[:, :c], out[:, c:2 * c]) / (2 * math.pi)
        return torch.cat([phase, out[:, 2 * c:]], dim=-1)

    def stride_frequency(self, gait, v_x) -> torch.Tensor:
        fit = self.freq_fit[gait.long()]
        return (fit[:, 0] + fit[:, 1] * v_x).clamp(min=0.0)


def gait_to_cmd_gait(gait_id: torch.Tensor) -> torch.Tensor:
    """Dataset gait id -> command gait id (-1 where not commandable)."""
    out = torch.full_like(gait_id, -1)
    for g, i in CMD_GAIT_ID.items():
        out[gait_id == GAIT_ID[g]] = i
    return out


def train_command_generator(fld, codec, data, device, iterations: int = 4000, batch: int = 4096, lr: float = 1e-3, log_every: int = 500):
    """Fit M on all labelled frames of the dataset (commandable gaits + stand)."""
    from prism.envs.skill.latent import encode_dataset
    cmd_all, valid_latent = encode_dataset(fld, codec, data)
    cmd_gait = gait_to_cmd_gait(data.gait_id)
    mask = valid_latent & (cmd_gait >= 0) & (data.gait_valid | (cmd_gait == CMD_GAIT_ID["stand"]))
    idx_all = mask.nonzero().flatten()
    c = codec.num_channels
    targets = torch.cat([torch.sin(2 * math.pi * cmd_all[:, :c]), torch.cos(2 * math.pi * cmd_all[:, :c]), cmd_all[:, c:]], dim=-1)
    psi = data.stride_phase.clone()
    psi[cmd_gait == CMD_GAIT_ID["stand"]] = 0.0
    model = CommandGenerator(c).to(device)
    model.set_gait_info(data.gait_info)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    print(f"[command generator] {len(idx_all)} training frames; per gait:",
          {g: int((cmd_gait[idx_all] == i).sum()) for g, i in CMD_GAIT_ID.items()})
    for it in range(iterations):
        idx = idx_all[torch.randint(0, len(idx_all), (batch,), device=device)]
        pred = model(cmd_gait[idx], data.cmd_vel[idx], psi[idx])
        loss = torch.mean((pred - targets[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % log_every == 0 or it == iterations - 1:
            with torch.no_grad():
                ph_err = torch.atan2(pred[:, :c], pred[:, c:2 * c]) / (2 * math.pi) - cmd_all[idx, :c]
                ph_err = torch.abs((ph_err + 0.5) % 1.0 - 0.5).mean()
            print(f"  it {it:5d} loss {loss.item():.4f}  phase err {ph_err.item():.3f} cycles  params rmse {torch.sqrt(torch.mean((pred[:, 2*c:] - targets[idx, 2*c:])**2)).item():.3f}")
    model.eval()
    return model, {"num_frames": int(len(idx_all))}


def load_command_generator(path: str, device: str) -> CommandGenerator:
    ck = torch.load(path, map_location=device)
    model = CommandGenerator(ck["num_channels"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model
