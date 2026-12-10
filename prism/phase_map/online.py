"""Online per-part phase map for the simulator: ring buffer of the robot's own leg / torso signals and batched Fourier
extraction of the last H frames.  It provides the phase-relation reward during training and is never deployed."""
import math

import torch

from .harmonic import HarmonicExtractor, aligned_relative_phase, wrap
from .signals import PartSignalBuilder, PART_NAMES, feet_fk_torch, LEG_LATERAL_IDX
from prism.go2_kinematics import DEFAULT_DOF_POS, SIDE_SIGN


class OnlinePhaseScorer:
    def __init__(self, phase_map_path: str, num_envs: int, dt: float, device: str):
        """phase_map_path: file written by scripts/build_phase_map.py (projection, gait templates, gate statistics)."""
        ck = torch.load(phase_map_path, map_location=device)
        self.builder = PartSignalBuilder(device).load_state_dict(ck["builder"])
        self.H = ck["H"]
        assert abs(ck["dt"] - dt) < 1e-6, "scorer and environment time steps differ"
        self.ex = HarmonicExtractor(H=self.H, dt=dt, device=device)
        self.gaits = ck["gaits"]                                       # ["walk", "pace", "trot"]
        self.templates = torch.stack([ck["templates"][g] for g in self.gaits]).to(device).float()   # (3, 4)
        self.amp_typical = torch.stack([ck["amp_typical"][g] for g in self.gaits]).to(device).float()  # (3, P, 2)
        self.res_q95 = ck["ood_rel_residual_q95"].to(device).float()  # (4,)
        self.n, self.dt, self.device = num_envs, dt, device
        self.default = torch.tensor(DEFAULT_DOF_POS, dtype=torch.float, device=device)
        self.nominal_feet = feet_fk_torch(self.default)
        self.q = torch.zeros(num_envs, self.H + 1, 12, device=device)   # one extra frame for the foot velocity
        self.dq = torch.zeros(num_envs, self.H, 12, device=device)
        self.torso = torch.zeros(num_envs, self.H, 9, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.count[env_ids] = 0

    def push(self, dof_pos, dof_vel, torso_signal):
        """Append one frame (new tensors, no in-place writes into the observation)."""
        self.q = torch.cat([self.q[:, 1:], dof_pos.unsqueeze(1)], 1)
        self.dq = torch.cat([self.dq[:, 1:], dof_vel.unsqueeze(1)], 1)
        self.torso = torch.cat([self.torso[:, 1:], torso_signal.unsqueeze(1)], 1)
        self.count += 1

    def ready(self):
        return self.count >= self.H + 1

    def curves(self, env_ids=None):
        q = self.q if env_ids is None else self.q[env_ids]
        dq = self.dq if env_ids is None else self.dq[env_ids]
        torso = self.torso if env_ids is None else self.torso[env_ids]
        feet = feet_fk_torch(q)                                            # (B, H+1, 4, 3)
        fvel = (feet[:, 1:] - feet[:, :-1]) / self.dt
        feet = feet[:, 1:] - self.nominal_feet
        qq = q[:, 1:] - self.default
        cols = []
        for i, p in enumerate(PART_NAMES[:4]):
            s = torch.cat([qq[..., 3 * i:3 * i + 3], dq[..., 3 * i:3 * i + 3], feet[:, :, i], fvel[:, :, i]], -1)
            if SIDE_SIGN[i] < 0:
                s = s.clone()
                s[..., LEG_LATERAL_IDX] *= -1.0
            g = self.builder.group_of(p)
            cols.append(((s - self.builder.mean[g]) / self.builder.std[g]) @ self.builder.direction[g])
        g = "torso"
        cols.append(((torso - self.builder.mean[g]) / self.builder.std[g]) @ self.builder.direction[g])
        return torch.stack(cols, 1)                                       # (B, 5, H)

    @torch.no_grad()
    def score(self, gait: torch.Tensor, env_ids=None):
        """gait (B,) command gait ids (0 walk, 1 pace, 2 trot; others ignored).  Returns dict with leg errors,
        OOD gate, f0 and the raw parameters."""
        par = self.ex.extract(self.curves(env_ids))
        g = gait.clamp(0, 2)
        ali = aligned_relative_phase(par["phase"][:, :4, 0], self.templates[g], phi2=par["phase"][:, :, 1])
        amp_ok = (par["amp"][:, :4, 0] > 0.2 * self.amp_typical[g, :4, 0]).all(1)
        res_ok = (par["rel_residual"][:, :4] <= self.res_q95).all(1)
        return {"err": ali["err"], "psi1": ali["psi1"], "psi2": ali["psi2"], "f0": par["f0"], "amp": par["amp"],
                "offset": par["offset"], "in_dist": amp_ok & res_ok, "phase": par["phase"]}


def torso_signal(rel_height, support_gravity_xy, lin_vel, ang_vel):
    return torch.cat([rel_height.unsqueeze(-1), support_gravity_xy, lin_vel, ang_vel], -1)
