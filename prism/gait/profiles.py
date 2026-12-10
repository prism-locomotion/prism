"""Per-leg motion-shape profiles: each leg's own cycle (touch-down to next touch-down) resampled to a fixed number of
bins, for comparing how every leg moves with the dog (independent of inter-leg timing and of any learned
representation).

profile channels per leg (5): hip, thigh, calf angle [rad], foot x, foot z [m] (base frame, or support-plane frame on
terrain), at NB phase bins.
"""
import numpy as np

from .labeling import clean_contacts

NB = 50


def leg_cycles(contact, dof_pos, feet, dt, min_dur=0.25, max_dur=1.6):
    """contact (T, 4), dof_pos (T, 12), feet (T, 4, 3) -> {leg: [(start, profile (NB, 5)), ...]}"""
    c = clean_contacts(contact > 0.5)
    out = {}
    u = np.linspace(0, 1, NB, endpoint=False)
    for leg in range(4):
        td = np.where((~c[:-1, leg]) & c[1:, leg])[0] + 1
        rows = []
        for a, b in zip(td[:-1], td[1:]):
            if not (min_dur <= (b - a) * dt <= max_dur):
                continue
            t = np.arange(a, b + 1)
            tt = (t - a) / (b - a)
            sig = np.concatenate([dof_pos[a:b + 1, 3 * leg:3 * leg + 3], feet[a:b + 1, leg][:, [0, 2]]], 1)
            prof = np.stack([np.interp(u, tt, sig[:, k]) for k in range(5)], 1)
            rows.append((int(a), prof))
        out[leg] = rows
    return out


def compare(robot_profiles, dog_profile):
    """robot_profiles (n, 4, NB, 5) per-cycle (leg-wise means already taken), dog_profile (4, NB, 5) ->
    joint RMSE [rad], foot-path RMSE [m], mean joint correlation, swing height ratio robot/dog."""
    r = robot_profiles.mean(0)
    d = dog_profile
    j_rmse = float(np.sqrt(((r[..., :3] - d[..., :3]) ** 2).mean()))
    # foot path: compare shape about the cycle mean (absolute posture offsets are a separate, allowed shape change)
    rf = r[..., 3:] - r[..., 3:].mean(1, keepdims=True)
    df = d[..., 3:] - d[..., 3:].mean(1, keepdims=True)
    f_rmse = float(np.sqrt(((rf - df) ** 2).mean()))
    corr = []
    for leg in range(4):
        for k in range(3):
            a, b = r[leg, :, k], d[leg, :, k]
            if a.std() > 1e-6 and b.std() > 1e-6:
                corr.append(np.corrcoef(a, b)[0, 1])
    h_r = (r[..., 4].max(1) - r[..., 4].min(1)).mean()
    h_d = (d[..., 4].max(1) - d[..., 4].min(1)).mean()
    return {"joint_rmse": j_rmse, "foot_path_rmse": f_rmse, "joint_corr": float(np.mean(corr)) if corr else float("nan"),
            "swing_height_ratio": float(h_r / max(h_d, 1e-6))}
