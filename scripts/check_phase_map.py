"""Numerical self-check of the per-part phase map on synthetic signals (CPU, no simulator and no data needed).

  1. accuracy of the shared frequency and of the end-of-window phase (four leg curves with a second harmonic,
     5 % noise, 0.9 to 2.5 Hz)
  2. invariance of the pairwise and of the target-aligned relative phases to a time shift of the window
  3. why the circular mean of the leg phases is not used as the phase reference: for the gait templates of the
     dogs its resultant is about zero
  4. phase of a channel that mixes two joints: with a hip oscillation of 0.3 rad at 0 deg and a knee oscillation at
     90 deg, raising the knee amplitude from 0.4 to 0.6 rad moves the phase of the sum from 53.1 deg to 63.4 deg
     although neither joint has changed its timing

    python scripts/check_phase_map.py [--out logs/phase_map/check_phase_map.json]
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prism import PRISM_LOGS_DIR  # noqa: E402
from prism.gait.templates import GAITS, dog_template  # noqa: E402
from prism.phase_map.harmonic import HarmonicExtractor, aligned_relative_phase, pairwise_phase_features, wrap  # noqa: E402


def gait_like(tau, f, phi, amp=1.0, skew=0.25, offset=0.3):
    th = 2 * math.pi * (f[:, None] * tau[None, :] + phi[:, None])
    return amp[:, None] * (torch.sin(th) + skew * torch.sin(2 * th + 0.7)) + offset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(PRISM_LOGS_DIR, "phase_map", "check_phase_map.json"))
    p.add_argument("--n", type=int, default=4000)
    args = p.parse_args()
    torch.manual_seed(0)
    ex = HarmonicExtractor(device="cpu", dtype=torch.float64)
    tau = ex.tau
    n = args.n
    res = {}

    # 1 + 2: four "legs" with gait-like phase offsets
    f = 0.9 + 1.6 * torch.rand(n, dtype=torch.float64)
    phi0 = torch.rand(n, dtype=torch.float64)
    offs = torch.tensor([0.0, 0.5, 0.75, 0.25], dtype=torch.float64)       # lateral-sequence walk
    amp = 0.5 + torch.rand(n, 4, dtype=torch.float64)

    def make(shift_s):
        legs = [gait_like(tau, f, phi0 + offs[l] + f * shift_s, amp[:, l]) for l in range(4)]
        return torch.stack(legs, 1)

    clean = make(torch.zeros(n, dtype=torch.float64))
    noisy = clean + 0.05 * torch.randn_like(clean)
    out = ex.extract(noisy)
    ferr = (out["f0"] - f).abs()
    perr = wrap(out["phase"][:, 0, 0] - wrap(phi0)).abs()
    res["f0_abs_err_median_hz"] = float(ferr.median())
    res["f0_abs_err_p95_hz"] = float(ferr.quantile(0.95))
    res["end_phase_err_median_cycles"] = float(perr.median())
    res["end_phase_err_p95_cycles"] = float(perr.quantile(0.95))

    d = (torch.rand(n, dtype=torch.float64) - 0.5) * 0.6                    # time shifts in seconds
    shifted = make(d)

    def params_at(z, freq):
        coef, _ = ex.fit_at(z, freq)
        a, b = coef[..., 0:4:2], coef[..., 1:4:2]
        return torch.atan2(b, a) / (2 * math.pi)

    tgt = offs[None].expand(n, 4)
    for name, (ph0, ph1) in {"true_f": (params_at(clean, f), params_at(shifted, f)),
                             "estimated_f": (ex.extract(clean)["phase"], ex.extract(shifted)["phase"])}.items():
        pf0, pf1 = pairwise_phase_features(ph0[:, :, 0]), pairwise_phase_features(ph1[:, :, 0])
        r0 = aligned_relative_phase(ph0[:, :, 0], tgt, phi2=ph0[:, :, 1])
        r1 = aligned_relative_phase(ph1[:, :, 0], tgt, phi2=ph1[:, :, 1])
        e_al = wrap(r0["psi1"] - r1["psi1"]).abs().max(-1).values
        res[f"{name}_pairwise_shift_invariance_max_abs"] = float((pf0 - pf1).abs().max())
        res[f"{name}_aligned_psi1_shift_err_median_p99_max"] = [float(e_al.median()), float(e_al.quantile(0.99)), float(e_al.max())]
        res[f"{name}_aligned_psi2_shift_err_max"] = float(wrap(r0["psi2"] - r1["psi2"]).abs().max())
        res[f"{name}_end_phase_equivariance_max"] = float(wrap(ph1[:, 0, 0] - ph0[:, 0, 0] - f * d).abs().max())
    fe = (ex.extract(clean)["f0"] - f).abs()
    res["clean_f0_abs_err_median_p99_max_hz"] = [float(fe.median()), float(fe.quantile(0.99)), float(fe.max())]

    # 3: resultant of the circular mean of the leg phases for the gait templates of the dogs
    deg = {}
    for g in GAITS:
        td = torch.tensor(dog_template(g).touchdown, dtype=torch.float64)
        deg[g] = float(torch.abs(torch.exp(2j * math.pi * td).mean()))
    res["circular_mean_resultant_of_templates"] = deg

    # 4: phase of a channel that mixes two joints
    leak = {}
    for a2 in (0.4, 0.6):
        z = 0.3 * torch.sin(2 * math.pi * 1.5 * tau) + a2 * torch.sin(2 * math.pi * 1.5 * tau + math.pi / 2)
        o = ex.extract(torch.stack([z] * 4)[None].expand(1, 4, -1).clone())
        leak[f"knee_amp_{a2}"] = float(math.degrees(2 * math.pi * float(o["phase"][0, 0, 0])) % 360)
    res["mixed_channel_phase_deg"] = leak

    for k, v in res.items():
        print(f"{k:45s} {v}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
