"""Fourier Latent Dynamics (Li et al., ICLR 2024) re-implemented for the Go2 dog dataset.

Differences to the reference implementation (mit-biomimetics/fld):
  * frequencies are expressed in Hz (``torch.fft.rfftfreq(H, d=dt)``) so that the phase propagation
    ``phi_{t+i} = phi_t + f * i * dt`` is consistent for any window length H (the original code mixes
    "cycles per window" with seconds and is only correct when H * dt ~= 1 s)
  * phase is returned in cycles (range [-0.5, 0.5)).
Input tensors are (batch, obs_dim, H) windows of *normalized* states.
"""
import math
from typing import List, Tuple

import torch
import torch.nn as nn


class FLD(nn.Module):
    def __init__(self, observation_dim: int, history_horizon: int, latent_channel: int, dt: float,
                 encoder_shape: List[int] = (64, 64), decoder_shape: List[int] = (64, 64)):
        super().__init__()
        assert history_horizon % 2 == 1, "history_horizon must be odd for 'same' padding"
        self.observation_dim = observation_dim
        self.history_horizon = history_horizon
        self.latent_channel = latent_channel
        self.dt = dt
        H = history_horizon
        self.register_buffer("args", torch.linspace(-(H - 1) * dt / 2, (H - 1) * dt / 2, H))  # seconds
        self.register_buffer("freqs", torch.fft.rfftfreq(H, d=dt)[1:])  # Hz, without the DC bin
        # explicit real-DFT matrices (H x H//2+1); avoids cuFFT, which is broken for sm_89 with torch 1.13 / cu117
        n = torch.arange(H, dtype=torch.float32)
        k = torch.arange(H // 2 + 1, dtype=torch.float32)
        ang = 2 * math.pi * n[:, None] * k[None, :] / H
        self.register_buffer("dft_cos", torch.cos(ang))
        self.register_buffer("dft_sin", torch.sin(ang))

        pad = (H - 1) // 2
        enc = []
        in_ch = observation_dim
        for ch in list(encoder_shape) + [latent_channel]:
            enc += [nn.Conv1d(in_ch, ch, H, padding=pad, padding_mode="zeros"), nn.BatchNorm1d(ch), nn.ELU()]
            in_ch = ch
        self.encoder = nn.Sequential(*enc)
        self.phase_encoder = nn.ModuleList([nn.Sequential(nn.Linear(H, 2), nn.BatchNorm1d(2)) for _ in range(latent_channel)])
        dec = []
        in_ch = latent_channel
        for ch in decoder_shape:
            dec += [nn.Conv1d(in_ch, ch, H, padding=pad, padding_mode="zeros"), nn.BatchNorm1d(ch), nn.ELU()]
            in_ch = ch
        dec += [nn.Conv1d(in_ch, observation_dim, H, padding=pad, padding_mode="zeros")]
        self.decoder = nn.Sequential(*dec)

    # ------------------------------------------------------------------------------------------------------------------
    def fft(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """z (B, c, H) -> frequency [Hz], amplitude, offset, each (B, c)."""
        re = z @ self.dft_cos   # (B, c, H//2+1)
        im = -(z @ self.dft_sin)
        power = (re ** 2 + im ** 2)[:, :, 1:]
        freq = (power * self.freqs).sum(dim=2) / (power.sum(dim=2) + 1e-8)
        amp = 2.0 * torch.sqrt(power.sum(dim=2) + 1e-8) / self.history_horizon
        offset = re[:, :, 0] / self.history_horizon
        return freq, amp, offset

    def encode(self, x: torch.Tensor):
        """x (B, obs_dim, H) -> latent signal z (B, c, H), phase [cycles], frequency [Hz], amplitude, offset (B, c)."""
        z = self.encoder(x)
        # spectral quantities in fp32 even under autocast (the power spectrum overflows fp16)
        with torch.autocast(device_type="cuda", enabled=False):
            z = z.float()
            freq, amp, offset = self.fft(z)
            phase = torch.stack([torch.atan2(v[:, 1], v[:, 0] + 1e-8) / (2 * math.pi) for v in
                                 (self.phase_encoder[i](z[:, i, :]) for i in range(self.latent_channel))], dim=1)
        return z, phase, freq, amp, offset

    def latent_signal(self, phase, freq, amp, offset, step: int = 0) -> torch.Tensor:
        """Parametric latent (B, c, H) at ``step`` policy steps ahead of the encoded window."""
        t = self.args[None, None, :] + step * self.dt
        return amp[..., None] * torch.sin(2 * math.pi * (freq[..., None] * t + phase[..., None])) + offset[..., None]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, k: int):
        """Encode x and decode the k+1 windows ending at t, t+1, ..., t+k.

        Returns pred (k+1, B, obs_dim, H), latent z (B, c, H), params (phase, freq, amp, offset) each (B, c).
        """
        z, phase, freq, amp, offset = self.encode(x)
        B = x.shape[0]
        signals = torch.stack([self.latent_signal(phase, freq, amp, offset, i) for i in range(k + 1)], dim=0)  # (k+1,B,c,H)
        pred = self.decode(signals.reshape((k + 1) * B, self.latent_channel, self.history_horizon).to(x.dtype))
        pred = pred.reshape(k + 1, B, self.observation_dim, self.history_horizon)
        return pred, z, (phase, freq, amp, offset)

    @torch.no_grad()
    def dynamics_error(self, x: torch.Tensor, k: int = 1) -> torch.Tensor:
        """Mean prediction error of the k-step-ahead windows (used as a fallback / in-distribution indicator)."""
        pred, _, _ = self.forward(x[:, :, :self.history_horizon], k)
        err = 0.0
        for i in range(k + 1):
            err = err + ((pred[i] - x[:, :, i:i + self.history_horizon]) ** 2).mean(dim=(1, 2))
        return err / (k + 1)
