"""Helpers shared by the skill and terrain environments: loading a trained FLD, encoding reference windows and
converting latent parameters (phase, frequency, amplitude, offset) into the policy observation."""
import math
import os
from typing import Tuple

import torch

from prism.fld import FLD, MotionDataset


class LatentCodec:
    """Normalisation of the FLD latent parameters and conversion to / from the policy observation.

    latent parameters: phase [cycles], frequency [Hz], amplitude, offset, each (N, c)
    latent command (16): [phase, freq_norm, amp_norm, off_norm] (c each)   -- what the command generator outputs
    latent observation (20): [sin 2*pi*phase, cos 2*pi*phase, freq_norm, amp_norm, off_norm]  -- what the skill policy sees
    """

    def __init__(self, statistics: dict, device: str):
        self.param_mean = statistics["param_mean"].to(device)  # (3, c): frequency, amplitude, offset
        self.param_std = statistics["param_std"].to(device)
        self.param_min = statistics["param_min"].to(device)
        self.param_max = statistics["param_max"].to(device)
        self.state_mean = statistics["state_mean"].to(device)
        self.state_std = statistics["state_std"].to(device)
        self.num_channels = self.param_mean.shape[1]

    def params_to_cmd(self, phase, freq, amp, offset) -> torch.Tensor:
        p = torch.stack([freq, amp, offset], dim=1)  # (N, 3, c)
        p_norm = (p - self.param_mean) / self.param_std
        return torch.cat([phase, p_norm.reshape(p.shape[0], -1)], dim=-1)

    def cmd_to_params(self, cmd: torch.Tensor):
        c = self.num_channels
        phase = cmd[:, :c]
        p_norm = cmd[:, c:].reshape(-1, 3, c)
        p = p_norm * self.param_std + self.param_mean
        return phase, p[:, 0], p[:, 1], p[:, 2]

    def cmd_to_obs(self, cmd: torch.Tensor) -> torch.Tensor:
        c = self.num_channels
        phase = cmd[:, :c]
        return torch.cat([torch.sin(2 * math.pi * phase), torch.cos(2 * math.pi * phase), cmd[:, c:]], dim=-1)

    def propagate(self, cmd: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance the phase of a latent command by one step: phi <- phi + f * dt."""
        c = self.num_channels
        freq = cmd[:, c:2 * c] * self.param_std[0] + self.param_mean[0]
        out = cmd.clone()
        out[:, :c] = torch.remainder(cmd[:, :c] + freq * dt + 0.5, 1.0) - 0.5
        return out


def load_fld(fld_dir: str, device: str) -> Tuple[FLD, dict]:
    ckpt = torch.load(os.path.join(fld_dir, "model.pt"), map_location=device)
    cfg = ckpt["config"]
    fld = FLD(cfg["observation_dim"], cfg["history_horizon"], cfg["latent_channel"], cfg["dt"]).to(device)
    fld.load_state_dict(ckpt["model_state_dict"])
    fld.eval()
    stats = torch.load(os.path.join(fld_dir, "statistics.pt"), map_location=device)
    return fld, stats


@torch.no_grad()
def encode_dataset(fld: FLD, codec: LatentCodec, data: MotionDataset, batch: int = 8192):
    """Latent command for every frame of the dataset whose history window is complete.

    Returns cmd (num_frames, 16) (zeros where undefined) and a boolean mask of defined frames.
    """
    H = fld.history_horizon
    win = data.windows(H, stride=1)
    win = (win - codec.state_mean[None, :, None]) / codec.state_std[None, :, None]
    end_idx = data.window_end_indices(H)
    cmds = []
    for i in range(0, win.shape[0], batch):
        _, ph, fr, am, of = fld.encode(win[i:i + batch])
        cmds.append(codec.params_to_cmd(ph, fr, am, of))
    cmd_all = torch.zeros(data.num_frames, cmds[0].shape[1], device=data.device)
    valid = torch.zeros(data.num_frames, dtype=torch.bool, device=data.device)
    cmd_all[end_idx] = torch.cat(cmds)
    valid[end_idx] = True
    return cmd_all, valid
