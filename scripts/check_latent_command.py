"""Check of the Fourier latent command on synthetic signals, without data, trained weights or a simulator.

1. The spectral parameterisation of FLD: a latent curve with a known frequency, amplitude and offset is generated with
   FLD.latent_signal and read back with FLD.fft.
2. The split between gait identity and motion shape: a latent command from the command generator is modulated in the
   same way as in TerrainEnv.step. The phases and frequencies must stay unchanged and only the amplitudes and offsets
   may move.

    python scripts/check_latent_command.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prism.fld import FLD  # noqa: E402
from prism.envs.skill.latent import LatentCodec  # noqa: E402
from prism.gait.command_generator import CommandGenerator, CMD_GAIT_ID  # noqa: E402

C, H, DT, OBS_DIM = 4, 31, 0.02, 21     # latent channels, window, time step, FLD state (3 + 3 + 3 + 12)
SHAPE_MOD_CLIP = 2.0                    # TerrainCfg.mode.shape_mod_clip


def check_spectral_parameters():
    torch.manual_seed(0)
    fld = FLD(OBS_DIM, H, C, DT).eval()
    n = 256
    k = torch.randint(1, 4, (n, C))                              # frequencies on the bins of the window
    freq = fld.freqs[k - 1]
    amp = 0.2 + torch.rand(n, C)
    offset = torch.randn(n, C) * 0.3
    phase = torch.rand(n, C) - 0.5
    z = fld.latent_signal(phase, freq, amp, offset)              # (n, C, H)
    f_hat, a_hat, b_hat = fld.fft(z)
    err = {"freq_hz": float((f_hat - freq).abs().max()), "amp": float((a_hat - amp).abs().max()),
           "offset": float((b_hat - offset).abs().max())}
    print("spectral parameters, worst error            ", {k: f"{v:.2e}" for k, v in err.items()})
    assert max(err.values()) < 1e-4
    x = torch.randn(8, OBS_DIM, H)
    _, ph, fr, am, of = fld.encode(x)
    assert ph.shape == fr.shape == am.shape == of.shape == (8, C)
    assert bool(((ph >= -0.5) & (ph <= 0.5)).all())


def check_identity_and_shape():
    torch.manual_seed(1)
    stats = {"param_mean": torch.rand(3, C) + 0.5, "param_std": torch.rand(3, C) + 0.2,
             "param_min": torch.zeros(3, C), "param_max": 3 * torch.ones(3, C),
             "state_mean": torch.zeros(OBS_DIM), "state_std": torch.ones(OBS_DIM)}
    codec = LatentCodec(stats, "cpu")
    gen = CommandGenerator(C).eval()                             # untrained weights are enough for this check
    n = 512
    gait = torch.randint(0, 3, (n,))                             # walk, pace, trot
    cmd_vel = torch.stack([0.3 + torch.rand(n), torch.zeros(n), torch.rand(n) - 0.5], 1)
    psi = torch.rand(n)                                          # stride clock
    with torch.no_grad():
        base = gen.latent_cmd(gait, cmd_vel, psi)                # (n, 4C): phase, f_norm, a_norm, b_norm
    # terrain-policy action: amplitude and offset modulation (2C values), as in TerrainEnv.step
    action = 3.0 * torch.randn(n, 2 * C)
    latent = base.clone()
    latent[:, 2 * C:4 * C] += action.clamp(-SHAPE_MOD_CLIP, SHAPE_MOD_CLIP)

    ph0, f0, a0, b0 = codec.cmd_to_params(base)
    ph1, f1, a1, b1 = codec.cmd_to_params(latent)
    d = {"phase": float((ph1 - ph0).abs().max()), "frequency": float((f1 - f0).abs().max()),
         "amplitude": float((a1 - a0).abs().max()), "offset": float((b1 - b0).abs().max())}
    print("change after the shape modulation           ", {k: f"{v:.3f}" for k, v in d.items()})
    assert d["phase"] == 0.0 and d["frequency"] == 0.0
    assert d["amplitude"] > 0.0 and d["offset"] > 0.0
    # the modulation is bounded in normalised latent units
    bound = SHAPE_MOD_CLIP * stats["param_std"][1:].max() + 1e-5
    assert d["amplitude"] <= bound and d["offset"] <= bound
    obs = codec.cmd_to_obs(latent)
    assert obs.shape == (n, 5 * C)
    # stride frequency f_g(v) = a_g + b_g v of the dog data drives the stride clock, not the terrain policy
    gen.freq_fit[CMD_GAIT_ID["pace"]] = torch.tensor([0.85, 0.71])
    f = gen.stride_frequency(torch.tensor([CMD_GAIT_ID["pace"]]), torch.tensor([0.7]))
    print("stride frequency of the pace at 0.7 m/s      ", f"{float(f):.3f} Hz")
    assert abs(float(f) - (0.85 + 0.71 * 0.7)) < 1e-6


if __name__ == "__main__":
    check_spectral_parameters()
    check_identity_and_shape()
    print("check passed")
