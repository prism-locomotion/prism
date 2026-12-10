"""Loading of the retargeted Go2 clips and construction of FLD training windows."""
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

# the state groups encoded by FLD / tracked by the skill policy: 3 + 3 + 3 + 12 = 21 dims
FLD_STATE_GROUPS = ["base_lin_vel", "base_ang_vel", "projected_gravity", "dof_pos"]


class MotionDataset:
    """All clips concatenated on one device.

    Attributes
        states      (N, 40) full reference states (see reference_state_idx_dict.json)
        foot_pos    (N, 12) foot positions in the base frame
        foot_contact(N, 4)
        clip_start  (num_clips,) first frame of each clip, clip_end exclusive
        dt          sampling period
    """

    def __init__(self, dataset_dir: str, device: str = "cpu", clip_filter: Optional[List[str]] = None, include_mirrored: bool = True):
        with open(os.path.join(dataset_dir, "dataset_info.json")) as f:
            self.info = json.load(f)
        self.state_idx: Dict[str, List[int]] = self.info["state_idx"]
        self.dt: float = self.info["dt"]
        self.device = device
        names = [c["name"] for c in self.info["clips"]]
        if not include_mirrored:
            names = [n for n in names if not n.endswith("_mir")]
        if clip_filter:
            names = [n for n in names if any(k in n for k in clip_filter)]
        states, feet, contacts, starts, lengths = [], [], [], [], []
        labels = {"gait_id": [], "stride_phase": [], "stride_freq": [], "cmd_vel": [], "gait_valid": []}
        n = 0
        for name in names:
            d = torch.load(os.path.join(dataset_dir, name + ".pt"))
            states.append(d["states"])
            feet.append(d["foot_pos"])
            contacts.append(d["foot_contact"])
            for k in labels:
                if k in d:
                    labels[k].append(d[k])
            starts.append(n)
            lengths.append(d["states"].shape[0])
            n += d["states"].shape[0]
        self.names = names
        self.states = torch.cat(states).to(device)
        self.foot_pos = torch.cat(feet).to(device)
        self.foot_contact = torch.cat(contacts).to(device)
        # gait semantics (written by scripts/label_gaits.py); absent if the dataset was not labelled
        self.has_gait_labels = len(labels["gait_id"]) == len(names) and len(names) > 0
        if self.has_gait_labels:
            self.gait_id = torch.cat(labels["gait_id"]).to(device)
            self.stride_phase = torch.cat(labels["stride_phase"]).to(device)
            self.stride_freq = torch.cat(labels["stride_freq"]).to(device)
            self.cmd_vel = torch.cat(labels["cmd_vel"]).to(device)
            self.gait_valid = torch.cat(labels["gait_valid"]).to(device)
            gi_path = os.path.join(dataset_dir, "gait_info.json")
            self.gait_info = json.load(open(gi_path)) if os.path.exists(gi_path) else None
        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_length = torch.tensor(lengths, dtype=torch.long, device=device)
        self.clip_end = self.clip_start + self.clip_length
        self.num_frames = n
        self.num_clips = len(names)

    # ------------------------------------------------------------------------------------------------------------------
    def group_slices(self, groups: List[str]) -> List[slice]:
        return [slice(*self.state_idx[g]) for g in groups]

    def select(self, states: torch.Tensor, groups: List[str] = FLD_STATE_GROUPS) -> torch.Tensor:
        return torch.cat([states[..., s] for s in self.group_slices(groups)], dim=-1)

    def fld_states(self) -> torch.Tensor:
        return self.select(self.states)

    def windows(self, window: int, stride: int = 1, groups: List[str] = FLD_STATE_GROUPS) -> torch.Tensor:
        """All windows of ``window`` consecutive frames that do not cross clip boundaries -> (num_windows, obs_dim, window)."""
        x = self.select(self.states, groups)
        out = []
        for s, l in zip(self.clip_start.tolist(), self.clip_length.tolist()):
            if l < window:
                continue
            clip = x[s:s + l]
            w = clip.unfold(0, window, stride)  # (num, obs_dim, window)
            out.append(w)
        return torch.cat(out, dim=0)

    def window_end_indices(self, window: int) -> torch.Tensor:
        """Indices of the last frame of every window of length ``window`` (stride 1), aligned with windows(window, 1)."""
        idx = []
        for s, l in zip(self.clip_start.tolist(), self.clip_length.tolist()):
            if l < window:
                continue
            idx.append(torch.arange(s + window - 1, s + l, device=self.device))
        return torch.cat(idx)

    def summary(self) -> str:
        secs = self.num_frames * self.dt
        return f"{self.num_clips} clips, {self.num_frames} frames = {secs / 60:.1f} min @ {1 / self.dt:.0f} Hz"


def compute_normalization(x: torch.Tensor):
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp_min(1e-3)
    return mean, std
