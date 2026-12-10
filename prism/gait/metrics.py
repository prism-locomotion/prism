"""Behaviour-level gait metrics computed from the robot's own foot contacts (never from internal variables)."""
from typing import Dict, List, Optional

import numpy as np

from .labeling import GaitTemplate, classify_stride, circ_dist, extract_strides


MATCH_TOLERANCE = 0.125   # cycles: a stride "matches" the commanded gait if every leg's touchdown phase is this close to the template
TF_TOLERANCE = 0.08       # cycles: mean touchdown-phase deviation of a stride that still counts for TF_phase
JOINT_SUCCESS_TF = 0.8    # TF_phase that a successful trial needs for JointSuccess


def stride_metrics(contact: np.ndarray, states_like: np.ndarray, dt: float, template: Optional[GaitTemplate],
                   gait_name: str, cmd_freq: float, start_frame: int = 0) -> Dict:
    """contact (T, 4) robot foot contacts, states_like (T, >=13) with base lin vel at [7:10] and yaw rate at [12]
    (only used for the per-stride velocity summary).  Returns stride-level statistics against the commanded gait:
    gait_match      fraction of strides whose footfall phases are all within MATCH_TOLERANCE of the template
    hildebrand_match fraction of strides whose Hildebrand class equals the commanded gait (reference only; the dog's
                    pace sits on the pace / walk class boundary)
    """
    strides = extract_strides(contact[start_frame:], states_like[start_frame:], dt)
    out = {"num_strides": len(strides)}
    if len(strides) == 0 or template is None:
        out.update({"gait_match": float("nan"), "hildebrand_match": float("nan"), "phase_err": float("nan"), "duty_err": float("nan"),
                    "freq_rel_err": float("nan"), "strides": []})
        return out
    td = np.array(template.touchdown)
    du = np.array(template.duty)
    matches, hmatches, ph_err, du_err, f_err, rows = [], [], [], [], [], []
    for s in strides:
        ph = np.array(s.phases)
        dist = circ_dist(ph[1:], td[1:])
        pe = float(np.mean(dist))
        de = float(np.mean(np.abs(np.array(s.duty) - du)))
        fe = float(abs(s.freq - cmd_freq) / max(cmd_freq, 1e-3)) if cmd_freq > 0 else float("nan")
        matches.append(bool(np.all(dist < MATCH_TOLERANCE)))
        hmatches.append(s.gait == gait_name)
        ph_err.append(pe); du_err.append(de); f_err.append(fe)
        rows.append({"start": int(s.start + start_frame), "end": int(s.end + start_frame), "phases": [round(float(x), 3) for x in ph],
                     "duty": [round(float(x), 3) for x in s.duty], "freq": round(float(s.freq), 3), "gait": s.gait,
                     "phase_err": round(pe, 3), "match": matches[-1]})
    out.update({"gait_match": float(np.mean(matches)), "hildebrand_match": float(np.mean(hmatches)), "phase_err": float(np.median(ph_err)),
                "phase_err_mean": float(np.mean(ph_err)), "duty_err": float(np.mean(du_err)), "freq_rel_err": float(np.nanmean(f_err)), "strides": rows})
    return out


def tf_phase(strides: List[Dict], tolerance: float = TF_TOLERANCE) -> float:
    """TF_phase: fraction of the stride time whose mean touchdown-phase deviation from the template is at most
    ``tolerance`` cycles. strides = the "strides" rows returned by stride_metrics."""
    dur = np.array([s["end"] - s["start"] for s in strides], dtype=float)
    err = np.array([s["phase_err"] for s in strides], dtype=float)
    return float((dur * (err <= tolerance)).sum() / dur.sum()) if len(dur) else 0.0


def trial_success(fell: bool, distance: float, commanded_distance: float, min_fraction: float = 0.7) -> bool:
    """A trial is successful if the robot does not fall and covers at least 70 % of the commanded distance."""
    return bool((not fell) and distance >= min_fraction * commanded_distance)


def joint_success(success: bool, tf: float, threshold: float = JOINT_SUCCESS_TF) -> bool:
    """JointSuccess: the trial is successful and keeps the commanded gait (TF_phase of at least 0.8)."""
    return bool(success and tf >= threshold)


def cost_of_transport(power: np.ndarray, forward_speed: np.ndarray, mass: float, g: float = 9.81) -> float:
    """power (T,) = sum over the joints of |torque * joint velocity| [W], forward_speed (T,) [m/s], on the same time
    grid, mass [kg].  Mechanical energy per unit weight and unit distance."""
    return float(np.sum(power) / (mass * g * max(float(np.abs(forward_speed).sum()), 1e-3)))


def swing_clearance(contact: np.ndarray, foot_height: np.ndarray, start_frame: int = 0) -> float:
    """Mean over swings of the maximum foot height above the terrain. contact (T, 4), foot_height (T, 4) [m]."""
    c = contact[start_frame:] > 0.5
    h = foot_height[start_frame:]
    peaks = []
    for leg in range(4):
        col = c[:, leg]
        start = None
        for t in range(len(col) + 1):
            in_swing = t < len(col) and not col[t]
            if in_swing and start is None:
                start = t
            elif not in_swing and start is not None:
                if t - start >= 3:
                    peaks.append(h[start:t, leg].max())
                start = None
    return float(np.mean(peaks)) if peaks else float("nan")
