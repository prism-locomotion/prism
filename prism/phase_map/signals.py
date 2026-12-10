"""Part signals of the per-part phase map.

Five parts: four legs (FL, FR, RL, RR) and the torso.
  leg  (12): q (3), dq (3), foot position in the base frame relative to the nominal stance (3), foot velocity (3)
  torso (9): terrain-relative base height (1), gravity in the local support frame (x, y) (2),
             base linear velocity (3), base angular velocity (3)
Foot positions / velocities are computed from the joint angles with the analytic Go2 FK (identical on the dog data
and on the robot, and computable on the real robot).  Right legs are mirrored into the left-leg convention (lateral
components negated) so that front legs share one projection and rear legs share another.

Every part is reduced to one curve by a fixed linear projection (first principal component of the window-demeaned,
z-scored part signal, fitted once on the training split).  The statistics are fixed after fitting; windows are NOT
demeaned before projection (the offset keeps posture / mean-speed information).  With ``leg_inputs="foot_pos"`` the
projection of a leg uses only its foot position, which is the setting of the paper.
"""
from typing import Dict, Optional

import torch

from prism.go2_kinematics import HIP_POS, L_CALF, L_HIP, L_THIGH, SIDE_SIGN, DEFAULT_DOF_POS

LEG_NAMES = ["FL", "FR", "RL", "RR"]
PART_NAMES = LEG_NAMES + ["torso"]
LEG_DIM, TORSO_DIM = 12, 9
# lateral components of a leg signal (negated for right legs): hip q, hip dq, foot y, foot vy
LEG_LATERAL_IDX = [0, 3, 7, 10]


def leg_fk_torch(q: torch.Tensor, side: float) -> torch.Tensor:
    """Foot position in the hip-joint frame, q (..., 3) = (hip, thigh, calf). Same as go2_kinematics.leg_fk."""
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    x = -L_THIGH * torch.sin(q2) - L_CALF * torch.sin(q2 + q3)
    zp = -L_THIGH * torch.cos(q2) - L_CALF * torch.cos(q2 + q3)
    yp = side * L_HIP
    y = yp * torch.cos(q1) - zp * torch.sin(q1)
    z = yp * torch.sin(q1) + zp * torch.cos(q1)
    return torch.stack([x, y, z], dim=-1)


def feet_fk_torch(dof_pos: torch.Tensor) -> torch.Tensor:
    """dof_pos (..., 12) -> foot positions in the base frame (..., 4, 3)."""
    hip = torch.tensor(HIP_POS, dtype=dof_pos.dtype, device=dof_pos.device)
    out = [leg_fk_torch(dof_pos[..., 3 * i:3 * i + 3], float(SIDE_SIGN[i])) + hip[i] for i in range(4)]
    return torch.stack(out, dim=-2)


def _finite_diff(x: torch.Tensor, dt: float, seq_start: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Backward difference along dim 0 (time); the first frame of every sequence copies the next difference."""
    d = torch.zeros_like(x)
    d[1:] = (x[1:] - x[:-1]) / dt
    starts = torch.tensor([0], device=x.device) if seq_start is None else seq_start
    nxt = (starts + 1).clamp(max=x.shape[0] - 1)
    d[starts] = d[nxt]
    return d


def build_part_signals(dof_pos, dof_vel, lin_vel, ang_vel, support_gravity_xy, rel_height, dt, seq_start=None) -> Dict[str, torch.Tensor]:
    """Raw part signals for a time series (T, ...) that may contain several sequences (``seq_start`` = first frame of each).

    Returns {part: (T, D_part)} with right legs already mirrored into the left convention.
    """
    feet = feet_fk_torch(dof_pos)                                       # (T, 4, 3)
    nominal = feet_fk_torch(torch.tensor(DEFAULT_DOF_POS, dtype=dof_pos.dtype, device=dof_pos.device))
    feet_rel = feet - nominal
    feet_vel = _finite_diff(feet, dt, seq_start)
    out = {}
    for i, leg in enumerate(LEG_NAMES):
        s = torch.cat([dof_pos[:, 3 * i:3 * i + 3] - torch.tensor(DEFAULT_DOF_POS[3 * i:3 * i + 3], dtype=dof_pos.dtype, device=dof_pos.device),
                       dof_vel[:, 3 * i:3 * i + 3], feet_rel[:, i], feet_vel[:, i]], dim=-1)
        if SIDE_SIGN[i] < 0:
            s = s.clone()
            s[:, LEG_LATERAL_IDX] *= -1.0
        out[leg] = s
    out["torso"] = torch.cat([rel_height.unsqueeze(-1), support_gravity_xy, lin_vel, ang_vel], dim=-1)
    return out


class PartSignalBuilder:
    """Fixed normalisation + one-curve projection per part (front legs share, rear legs share)."""

    GROUPS = {"front": ["FL", "FR"], "rear": ["RL", "RR"], "torso": ["torso"]}

    LEG_INPUTS = {"all": list(range(12)), "foot_pos": [6, 7, 8]}

    def __init__(self, device="cpu", leg_inputs: str = "all"):
        self.device = device
        self.leg_inputs = leg_inputs
        self.mean: Dict[str, torch.Tensor] = {}
        self.std: Dict[str, torch.Tensor] = {}
        self.direction: Dict[str, torch.Tensor] = {}
        self.explained: Dict[str, float] = {}

    @staticmethod
    def group_of(part: str) -> str:
        return "front" if part in ("FL", "FR") else "rear" if part in ("RL", "RR") else "torso"

    def fit(self, signals: Dict[str, torch.Tensor], windows_idx: torch.Tensor, H: int):
        """signals {part: (T, D)}; windows_idx (W,) last frame of training windows (complete windows of length H)."""
        for g, parts in self.GROUPS.items():
            x = torch.cat([signals[p] for p in parts], dim=0)
            # feature-group z-score: one scale per physical quantity (3-vectors share the scale)
            mean = x.mean(0)
            std = x.std(0)
            if g == "torso":
                blocks = [[0], [1, 2], [3, 4, 5], [6, 7, 8]]
            else:
                blocks = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
            for b in blocks:
                std[b] = std[b].pow(2).mean().sqrt()
            std = std.clamp_min(1e-4)
            self.mean[g], self.std[g] = mean, std
            # principal direction of the window-demeaned oscillation
            covs = 0
            n = 0
            for p in parts:
                z = (signals[p] - mean) / std
                w = self._windows(z, windows_idx, H)               # (W, H, D)
                w = w - w.mean(1, keepdim=True)
                covs = covs + torch.einsum("whd,whe->de", w, w)
                n += w.shape[0] * w.shape[1]
            cov = covs / n
            if g != "torso" and self.leg_inputs != "all":
                keep = torch.tensor(self.LEG_INPUTS[self.leg_inputs], device=cov.device)
                sub = cov[keep][:, keep]
                evals, evc = torch.linalg.eigh(sub)
                d = torch.zeros(cov.shape[0], device=cov.device)
                d[keep] = evc[:, -1]
            else:
                evals, evecs = torch.linalg.eigh(cov)
                d = evecs[:, -1]
            # sign convention: positive weight on the largest-magnitude component (stable across refits)
            d = d * torch.sign(d[torch.argmax(d.abs())])
            self.direction[g] = d
            self.explained[g] = float(evals[-1] / evals.sum())
        return self

    @staticmethod
    def _windows(x: torch.Tensor, end_idx: torch.Tensor, H: int, chunk: int = 65536) -> torch.Tensor:
        offs = torch.arange(-(H - 1), 1, device=x.device)
        out = []
        for i in range(0, len(end_idx), chunk):
            out.append(x[end_idx[i:i + chunk, None] + offs[None, :]])
        return torch.cat(out, 0)

    def project(self, signals: Dict[str, torch.Tensor]) -> torch.Tensor:
        """{part: (T, D)} -> curves (T, 5) in PART_NAMES order."""
        cols = []
        for p in PART_NAMES:
            g = self.group_of(p)
            cols.append(((signals[p] - self.mean[g]) / self.std[g]) @ self.direction[g])
        return torch.stack(cols, dim=-1)

    def windows(self, curves: torch.Tensor, end_idx: torch.Tensor, H: int) -> torch.Tensor:
        """curves (T, 5) -> (W, 5, H) windows ending at end_idx."""
        return self._windows(curves, end_idx, H).transpose(1, 2).contiguous()

    def state_dict(self):
        return {"mean": self.mean, "std": self.std, "direction": self.direction, "explained": self.explained, "leg_inputs": self.leg_inputs}

    def load_state_dict(self, d):
        self.mean, self.std, self.direction, self.explained = d["mean"], d["std"], d["direction"], d.get("explained", {})
        self.leg_inputs = d.get("leg_inputs", "all")
        return self
