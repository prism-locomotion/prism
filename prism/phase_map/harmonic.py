"""Fourier parameter extraction of the per-part phase map, batched torch.

Window of H samples, dt seconds, end-referenced time grid tau_i = -(H-1-i) dt (the last sample is t = 0, so every
phase is the phase *at the end of the window* and online use has no future information), end-emphasis weights
w_i = 0.5 + 0.5 i/(H-1).

  1. shared fundamental f0 of the four leg curves: 0.02 Hz grid power peak in [0.6, 4.0] Hz -> log-power parabolic
     interpolation -> Newton steps on the joint two-harmonic weighted least-squares residual (summed over legs)
  2. per part joint two-harmonic WLS  z(tau) ~ c + sum_{n=1,2} A_n sin(2 pi n f0 tau + 2 pi phi_n)

Phases are in cycles, wrapped to [-0.5, 0.5).

Relative phases.  The circular mean of the four leg phases cannot serve as the phase reference: for every symmetric
gait (walk, pace, trot) the four unit vectors sum to about zero, so that reference is undefined exactly where it is
needed (scripts/check_phase_map.py prints this).  Two reference-free / well-posed quantities are used instead:
  * pairwise_phase_features: all six leg-pair phase differences (time-shift invariant, no reference); used to
    classify unknown windows and as the gait-identity code
  * aligned_relative_phase: for a known target gait psi*, the reference is the global time shift that best aligns
    the legs to the target, phi_bar = arg sum_l exp(j 2 pi (phi_l - psi*_l)); then psi_l = wrap(phi_l - phi_bar).
"""
import math
from typing import Dict

import torch

LEG_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + 0.5, 1.0) - 0.5


def circ_mean(x: torch.Tensor, dim: int = 0, weights: torch.Tensor = None) -> torch.Tensor:
    z = torch.exp(2j * math.pi * x.to(torch.float64))
    if weights is not None:
        z = z * weights
    return torch.angle(z.sum(dim)) / (2 * math.pi)


def resultant_length(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    return torch.abs(torch.exp(2j * math.pi * x.to(torch.float64)).mean(dim))


class HarmonicExtractor:
    def __init__(self, H: int = 51, dt: float = 0.02, f_min: float = 0.6, f_max: float = 4.0, f_step: float = 0.02,
                 newton_iters: int = 3, num_harmonics: int = 2, device="cpu", dtype=torch.float32):
        self.H, self.dt, self.K = H, dt, num_harmonics
        self.device, self.dtype = device, dtype
        self.tau = (-(H - 1 - torch.arange(H, dtype=dtype, device=device)) * dt)
        self.w = 0.5 + 0.5 * torch.arange(H, dtype=dtype, device=device) / (H - 1)
        self.fgrid = torch.arange(f_min, f_max + 1e-9, f_step, dtype=dtype, device=device)
        self.f_step = f_step
        self.newton_iters = newton_iters
        ang = 2 * math.pi * self.fgrid[:, None] * self.tau[None, :]          # (M, H)
        self.grid_cos = (torch.cos(ang) * self.w).T.contiguous()             # (H, M)
        self.grid_sin = (torch.sin(ang) * self.w).T.contiguous()

    # ------------------------------------------------------------------------------------------------------------------
    def _design(self, f: torch.Tensor) -> torch.Tensor:
        """f (B,) -> design matrix (B, H, 2K+1): [sin(2 pi n f tau), cos(2 pi n f tau)]_n, 1."""
        cols = []
        for n in range(1, self.K + 1):
            th = 2 * math.pi * n * f[:, None] * self.tau[None, :]
            cols += [torch.sin(th), torch.cos(th)]
        cols.append(torch.ones(f.shape[0], self.H, dtype=f.dtype, device=f.device))
        return torch.stack(cols, dim=-1)

    def fit_at(self, z: torch.Tensor, f: torch.Tensor):
        """Joint K-harmonic WLS of every curve. z (B, P, H), f (B,) -> coef (B, P, 2K+1), weighted residual (B, P)."""
        M = self._design(f)                                                   # (B, H, C)
        Mw = M * self.w[None, :, None]
        A = Mw.transpose(1, 2) @ M                                            # (B, C, C)
        rhs = Mw.transpose(1, 2) @ z.transpose(1, 2)                          # (B, C, P)
        coef = torch.linalg.solve(A, rhs).transpose(1, 2)                     # (B, P, C)
        r = z - coef @ M.transpose(1, 2)                                      # (B, P, H)
        res = (r * r * self.w).sum(-1)
        return coef, res

    def fundamental(self, z_legs: torch.Tensor) -> torch.Tensor:
        """Shared fundamental frequency of the leg curves z_legs (B, L, H) -> f0 (B,)."""
        zc = z_legs - z_legs.mean(-1, keepdim=True)
        re = zc @ self.grid_cos                                               # (B, L, M)
        im = zc @ self.grid_sin
        P = (re * re + im * im).sum(1)                                        # (B, M)
        m = P.argmax(-1).clamp(1, len(self.fgrid) - 2)
        idx = torch.arange(P.shape[0], device=P.device)
        y0, y1, y2 = (torch.log(P[idx, m + k] + 1e-12) for k in (-1, 0, 1))
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)
        f = self.fgrid[m] + delta.clamp(-1, 1) * self.f_step
        h = 1e-3
        for _ in range(self.newton_iters):
            r0 = self.fit_at(z_legs, f)[1].sum(-1)
            rp = self.fit_at(z_legs, f + h)[1].sum(-1)
            rm = self.fit_at(z_legs, f - h)[1].sum(-1)
            g, c2 = (rp - rm) / (2 * h), (rp - 2 * r0 + rm) / h ** 2
            step = torch.where(c2 > 0, (g / c2.clamp_min(1e-12)).clamp(-0.05, 0.05), torch.zeros_like(f))
            f = f - step
        return f.clamp(self.fgrid[0], self.fgrid[-1])

    def extract(self, z: torch.Tensor, num_legs: int = 4, chunk: int = 32768) -> Dict[str, torch.Tensor]:
        """z (B, P, H) with the leg curves first. Returns f0 (B,), amp (B, P, K), phase (B, P, K) [cycles],
        offset (B, P), rel_residual (B, P) = weighted residual / weighted energy of the demeaned curve."""
        outs = []
        for i in range(0, z.shape[0], chunk):
            zz = z[i:i + chunk].to(self.dtype)
            f0 = self.fundamental(zz[:, :num_legs])
            coef, res = self.fit_at(zz, f0)
            a = coef[..., 0:2 * self.K:2]
            b = coef[..., 1:2 * self.K:2]
            amp = torch.sqrt(a * a + b * b)
            phase = torch.atan2(b, a) / (2 * math.pi)
            zc = zz - (zz * self.w).sum(-1, keepdim=True) / self.w.sum()
            energy = (zc * zc * self.w).sum(-1).clamp_min(1e-12)
            outs.append({"f0": f0, "amp": amp, "phase": phase, "offset": coef[..., -1], "rel_residual": res / energy})
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


# ----------------------------------------------------------------------------------------------------------------------
# relative phase codes
# ----------------------------------------------------------------------------------------------------------------------
def pairwise_phase_features(phi_legs: torch.Tensor) -> torch.Tensor:
    """phi_legs (B, 4) fundamental phases -> (B, 12) [sin, cos] of the six pairwise differences (reference-free)."""
    d = torch.stack([phi_legs[:, j] - phi_legs[:, i] for i, j in LEG_PAIRS], dim=-1)
    return torch.cat([torch.sin(2 * math.pi * d), torch.cos(2 * math.pi * d)], dim=-1)


def aligned_relative_phase(phi1: torch.Tensor, target_legs: torch.Tensor, phi2: torch.Tensor = None, extra: torch.Tensor = None):
    """Relative phases w.r.t. the best global alignment to a target gait.

    phi1 (B, 4) leg fundamental phases, target_legs (B, 4) target relative phases psi*.
    Returns dict: ref (B,), psi1 (B, 4) leg relative phases, err (B, 4) = wrap(psi1 - psi*),
    optionally psi_extra (B, E) = wrap(extra - ref) (e.g. torso fundamental) and psi2 (B, P) = wrap(phi2 - 2 ref).
    """
    z = torch.exp(2j * math.pi * (phi1 - target_legs).to(torch.float64)).sum(-1)
    ref = (torch.angle(z) / (2 * math.pi)).to(phi1.dtype)
    out = {"ref": ref, "align_strength": (torch.abs(z) / 4).to(phi1.dtype)}
    out["psi1"] = wrap(phi1 - ref[:, None])
    out["err"] = wrap(out["psi1"] - target_legs)
    if extra is not None:
        out["psi_extra"] = wrap(extra - ref[:, None])
    if phi2 is not None:
        out["psi2"] = wrap(phi2 - 2 * ref[:, None])
    return out


def template_from_windows(phi_legs: torch.Tensor) -> torch.Tensor:
    """Target relative phases of a gait from (clean) demonstration windows (N, 4): circular mean of phi_l - phi_FL."""
    rel = wrap(phi_legs - phi_legs[:, :1])
    return wrap(circ_mean(rel, dim=0)).to(phi_legs.dtype)
