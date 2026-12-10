"""Gait semantics extracted from the reference foot contacts.

For every clip:
  * strides = intervals between consecutive FL touchdowns (duration within [min, max])
  * per stride: touchdown phase of FR / RL / RR relative to FL, duty factor of each leg, stride frequency,
    mean base velocity command (v_x, v_y, yaw rate)
  * Hildebrand-style classification -> gait class
  * per-frame labels: gait id, stride phase psi in [0, 1), stride frequency, command velocity

The per-gait *footfall template* (touchdown phase + duty of every leg as a function of the stride phase) and the
speed -> stride-frequency regression are what the controller later treats as the *timing* of a gait (to be
preserved), everything else (amplitudes, posture, clearance) is *shape* (allowed to adapt).
"""
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Tuple

import numpy as np

LEGS = ["FL", "FR", "RL", "RR"]

# gait vocabulary (ids are stable; "stand" and "other" are not commandable gaits)
GAIT_NAMES = ["walk", "pace", "trot", "diag_walk", "irregular", "stand", "other"]
GAIT_ID = {n: i for i, n in enumerate(GAIT_NAMES)}
COMMANDABLE_GAITS = ["walk", "pace", "trot", "diag_walk"]


def circ_mean(x: np.ndarray) -> float:
    return float(np.angle(np.mean(np.exp(2j * np.pi * x))) / (2 * np.pi) % 1.0)


def circ_std(x: np.ndarray) -> float:
    r = np.abs(np.mean(np.exp(2j * np.pi * x)))
    return float(np.sqrt(max(-2 * np.log(max(r, 1e-9)), 0.0)) / (2 * np.pi))


def circ_dist(a, b):
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


# Contact and flight intervals shorter than this many frames are removed before strides are extracted. The dog data
# are labelled with 3 frames (60 ms at 50 Hz). The evaluation of the controllers uses 5 frames (100 ms) for the
# simulated foot contacts (set labeling.CONTACT_MIN_LEN = 5).
CONTACT_MIN_LEN = 3


def clean_contacts(c: np.ndarray, min_len: Optional[int] = None) -> np.ndarray:
    """Remove contact / flight islands shorter than min_len frames (default CONTACT_MIN_LEN). c (T, 4) bool."""
    min_len = CONTACT_MIN_LEN if min_len is None else min_len
    c = c.copy().astype(bool)
    for leg in range(c.shape[1]):
        col = c[:, leg]
        for val in (True, False):
            start = 0
            for t in range(1, len(col) + 1):
                if t == len(col) or col[t] != col[start]:
                    if col[start] == val and (t - start) < min_len:
                        col[start:t] = not val
                    start = t
        c[:, leg] = col
    return c


def classify_stride(phases: np.ndarray, duty: np.ndarray) -> str:
    """phases: touchdown phase of (FR, RL, RR) relative to FL; duty: (4,) duty factors. Hildebrand-style."""
    rf, lh, rh = phases
    symmetric = circ_dist(rf, 0.5) < 0.12 and circ_dist(rh, (lh + 0.5) % 1.0) < 0.15
    if not symmetric:
        return "irregular"
    lag = (1.0 - lh) % 1.0  # hind-fore lag (Hildebrand)
    if circ_dist(lag, 0.0) < 0.12:
        return "pace"
    if circ_dist(lag, 0.5) < 0.12:
        return "trot"
    if 0.12 <= lag < 0.38:
        return "walk"  # lateral sequence
    return "diag_walk"  # diagonal sequence


@dataclass
class Stride:
    start: int
    end: int
    phases: List[float]      # FL, FR, RL, RR touchdown phases (FL = 0)
    duty: List[float]
    freq: float
    cmd: List[float]         # mean v_x, v_y, yaw rate over the stride
    gait: str


def extract_strides(contact: np.ndarray, states: np.ndarray, dt: float, min_dur: float = 0.25, max_dur: float = 1.6) -> List[Stride]:
    c = clean_contacts(contact > 0.5)
    T = c.shape[0]
    td = {leg: np.where((~c[:-1, leg]) & c[1:, leg])[0] + 1 for leg in range(4)}  # touchdown frames
    strides = []
    fl = td[0]
    for a, b in zip(fl[:-1], fl[1:]):
        dur = (b - a) * dt
        if not (min_dur <= dur <= max_dur):
            continue
        phases = [0.0]
        ok = True
        for leg in range(1, 4):
            inside = td[leg][(td[leg] >= a) & (td[leg] < b)]
            if len(inside) == 0:
                ok = False
                break
            phases.append(float((inside[0] - a) / (b - a)))
        if not ok:
            continue
        duty = [float(c[a:b, leg].mean()) for leg in range(4)]
        if min(duty) < 0.05 or max(duty) > 0.98:
            continue
        cmd = [float(states[a:b, 7].mean()), float(states[a:b, 8].mean()), float(states[a:b, 12].mean())]
        gait = classify_stride(np.array(phases[1:]), np.array(duty))
        strides.append(Stride(int(a), int(b), phases, duty, 1.0 / dur, cmd, gait))
    return strides


def frame_labels(T: int, strides: List[Stride], states: np.ndarray, dt: float, stand_speed: float = 0.15):
    """Per-frame gait id, stride phase, stride frequency and smoothed command velocity."""
    gait = np.full(T, GAIT_ID["other"], dtype=np.int64)
    psi = np.zeros(T, dtype=np.float32)
    freq = np.zeros(T, dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    for s in strides:
        gait[s.start:s.end] = GAIT_ID[s.gait]
        psi[s.start:s.end] = (np.arange(s.end - s.start) / (s.end - s.start)).astype(np.float32)
        freq[s.start:s.end] = s.freq
        valid[s.start:s.end] = True
    # 1 s moving-average command velocity
    k = int(round(1.0 / dt))
    kernel = np.ones(k) / k
    cmd = np.stack([np.convolve(np.pad(states[:, i], (k // 2, k - 1 - k // 2), mode="edge"), kernel, mode="valid") for i in (7, 8, 12)], axis=1).astype(np.float32)
    speed = np.linalg.norm(cmd[:, :2], axis=1)
    stand = (~valid) & (speed < stand_speed) & (np.abs(cmd[:, 2]) < 0.3)
    gait[stand] = GAIT_ID["stand"]
    return gait, psi, freq, cmd, valid


@dataclass
class GaitTemplate:
    name: str
    touchdown: List[float]        # circular mean touchdown phase per leg (FL = 0)
    touchdown_std: List[float]
    duty: List[float]
    # summary statistics of the strides behind the template (not needed by the gait metrics)
    duty_std: List[float] = field(default_factory=list)
    num_strides: int = 0
    seconds: float = 0.0
    speed_range: List[float] = field(default_factory=list)      # forward speeds at which the gait is commanded
    yaw_rate_range: List[float] = field(default_factory=list)
    freq_fit: List[float] = field(default_factory=list)         # stride frequency = a + b * speed
    freq_range: List[float] = field(default_factory=list)


def command_speed_range(v: np.ndarray, bin_width: float = 0.3, min_strides: int = 30) -> List[float]:
    """Forward speeds at which a gait is commanded, from the mean forward speed v of its strides.

    Only forward strides (v > 0.1 m/s) count. The upper bound is their 95th percentile. The lower bound is their 5th
    percentile, raised to the lower edge of the first speed bin that holds at least min_strides strides, so that the
    commanded speeds stay where the dogs provide enough data."""
    fwd = v[v > 0.1]
    if len(fwd) < 5:
        return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]
    lo = float(np.percentile(fwd, 5))
    for b in np.arange(0.0, 2.1, bin_width):
        if ((fwd >= b) & (fwd < b + bin_width)).sum() >= min_strides:
            lo = max(lo, float(b))
            break
    return [lo, float(np.percentile(fwd, 95))]


def build_templates(strides: List[Stride], dt: float) -> Dict[str, GaitTemplate]:
    out = {}
    for name in COMMANDABLE_GAITS:
        ss = [s for s in strides if s.gait == name]
        if len(ss) < 5:
            continue
        ph = np.array([s.phases for s in ss])
        du = np.array([s.duty for s in ss])
        v = np.array([s.cmd[0] for s in ss])
        w = np.array([s.cmd[2] for s in ss])
        f = np.array([s.freq for s in ss])
        if np.std(v) > 0.05:
            b, a = np.polyfit(v, f, 1)
        else:
            a, b = float(f.mean()), 0.0
        out[name] = GaitTemplate(
            name=name,
            touchdown=[0.0] + [circ_mean(ph[:, i]) for i in range(1, 4)],
            touchdown_std=[0.0] + [circ_std(ph[:, i]) for i in range(1, 4)],
            duty=[float(du[:, i].mean()) for i in range(4)],
            duty_std=[float(du[:, i].std()) for i in range(4)],
            num_strides=len(ss),
            seconds=float(sum((s.end - s.start) * dt for s in ss)),
            speed_range=command_speed_range(v),
            yaw_rate_range=[float(np.percentile(w, 5)), float(np.percentile(w, 95))],
            freq_fit=[float(a), float(b)],
            freq_range=[float(np.percentile(f, 5)), float(np.percentile(f, 95))],
        )
    return out


def template_contact(template: GaitTemplate, psi: np.ndarray) -> np.ndarray:
    """Desired contact state (…, 4) for stride phases psi (…)."""
    td = np.array(template.touchdown)
    du = np.array(template.duty)
    rel = (psi[..., None] - td) % 1.0
    return rel < du
