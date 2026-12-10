"""Gait metrics of recorded rollouts (scripts/collect_rollouts.py).

The metrics are computed from the foot contacts and the measured motion of the robot, never from the reward signals.
Only phase_relation_err, an additional diagnostic, uses the per-part phase map.
Per (level, terrain, gait, speed):
  success              fraction of trials without a fall that cover at least 70 % of the commanded distance
  gait_match           fraction of strides whose touchdown phases all lie within 0.125 cycles of the gait template
  tf_phase             fraction of stride time with a mean touchdown-phase deviation of at most 0.08 cycles
  joint_success        fraction of trials that are successful and have tf_phase >= 0.8
  phase_err, duty_err  deviation of the touchdown phases / duty factors from the gait template
  stride_freq_rel_err  relative deviation of the measured stride frequency from that of the dogs at this gait and speed
  cot                  cost of transport: sum |tau * dq| dt / (m g distance)
  torque_peak          largest absolute joint torque
  shape_similarity     motion of each leg over one of its cycles against the mean cycle of the dogs (same gait, nearest
                       speed): error of the foot path, correlation of the joint trajectories
  phase_relation_err   deviation of the hind-fore phase relations of the per-part phase map from the gait template

    python scripts/gait_metrics.py --rollouts logs/rollouts/terrain [--phase_map logs/phase_map/default/phase_map.pt]
Writes <rollouts>/gait_metrics.json and prints the means over all conditions of every level.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prism import PRISM_DATASETS_DIR, PRISM_ROOT_DIR  # noqa: E402
from prism.fld import MotionDataset  # noqa: E402
from prism.gait import labeling  # noqa: E402
from prism.gait.command_generator import gait_to_cmd_gait  # noqa: E402
from prism.gait.labeling import GaitTemplate, extract_strides  # noqa: E402
from prism.gait.metrics import stride_metrics, TF_TOLERANCE, JOINT_SUCCESS_TF  # noqa: E402
from prism.gait.profiles import leg_cycles, compare as compare_profiles  # noqa: E402
from prism.phase_map.signals import PartSignalBuilder, build_part_signals  # noqa: E402
from prism.phase_map.harmonic import HarmonicExtractor, wrap  # noqa: E402
from prism.go2_kinematics import feet_fk  # noqa: E402

GAITS = ["walk", "pace", "trot"]
SPEED_BIN = 0.2              # m/s, bins of the dog reference cycles


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(PRISM_ROOT_DIR, p)


def to_support_frame(feet_b, n_b):
    """Rotate base-frame foot positions (T, 4, 3) so that the support-plane normal n_b (T, 3) becomes +z."""
    n = n_b / np.linalg.norm(n_b, axis=1, keepdims=True)
    v = np.stack([n[:, 1], -n[:, 0], np.zeros(len(n))], 1)          # n x z
    s2 = (v ** 2).sum(1).clip(min=1e-12)
    c_ = n[:, 2]
    vx = np.zeros((len(n), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0], vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    Rm = np.eye(3)[None] + vx + vx @ vx * ((1 - c_) / s2)[:, None, None]
    return np.einsum("tij,tlj->tli", Rm, feet_b)


def dog_leg_cycles(data, dt):
    """Mean cycle of every leg of the dogs per (gait, speed bin): {(gait id, bin): (4, NB, 5)}."""
    si = data.state_idx
    sn, cn = data.states.cpu().numpy(), data.foot_contact.cpu().numpy()
    dq = sn[:, si["dof_pos"][0]:si["dof_pos"][1]]
    feet = feet_fk(dq)
    gait = gait_to_cmd_gait(data.gait_id).cpu().numpy()
    speed = data.cmd_vel[:, 0].cpu().numpy()
    prof = {}
    for s, e in zip(data.clip_start.tolist(), data.clip_end.tolist()):
        for leg, rows in leg_cycles(cn[s:e], dq[s:e], feet[s:e], dt).items():
            for a, p in rows:
                gid = int(gait[s + a])
                if 0 <= gid < 3:
                    prof.setdefault((gid, int(round(speed[s + a] / SPEED_BIN))), [[], [], [], []])[leg].append(p)
    return {k: np.stack([np.mean(v[l], 0) for l in range(4)]) for k, v in prof.items() if all(len(v[l]) >= 5 for l in range(4))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rollouts", required=True)
    p.add_argument("--phase_map", default="logs/phase_map/default/phase_map.pt")
    p.add_argument("--dataset", default=os.path.join(PRISM_DATASETS_DIR, "go2_dog"))
    p.add_argument("--settle", type=float, default=1.0, help="seconds ignored at the beginning of each trial")
    p.add_argument("--contact_min_len", type=int, default=5, help="frames; shorter contact / flight intervals are removed before strides are extracted")
    p.add_argument("--stride", type=int, default=5, help="policy steps between two windows of the phase map")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    labeling.CONTACT_MIN_LEN = args.contact_min_len
    dev = args.device
    roll_dir = abspath(args.rollouts)
    meta = json.load(open(os.path.join(roll_dir, "meta.json")))
    terrains, dt = meta["terrains"], meta["dt"]
    gait_info = json.load(open(os.path.join(args.dataset, "gait_info.json")))
    templ_contact = {g: GaitTemplate(**gait_info["templates"][g]) for g in GAITS}
    R = {"config": vars(args), "contact_metrics": {}, "shape_similarity": {}, "phase_relation": {}}

    # per-part phase map (optional) and the mean leg cycles of the dogs
    pm, H = None, 51
    if args.phase_map and os.path.exists(abspath(args.phase_map)):
        pm = torch.load(abspath(args.phase_map), map_location=dev)
        builder = PartSignalBuilder(dev).load_state_dict(pm["builder"])
        H = pm["H"]
        ex = HarmonicExtractor(H=H, dt=pm["dt"], device=dev)
        templates = torch.stack([pm["templates"][g] for g in GAITS]).to(dev).float()
    else:
        print("no phase map found, the phase relations of the phase map are skipped")
    data = MotionDataset(args.dataset, device=dev)
    dog_mean = dog_leg_cycles(data, dt)

    def dog_reference(gid, speed):
        ks = [k for k in dog_mean if k[0] == gid]
        return dog_mean[min(ks, key=lambda k_: abs(k_[1] * SPEED_BIN - speed))] if ks else None

    shape_rows, rel_rows = {}, {}
    for f in sorted(glob.glob(os.path.join(roll_dir, "L*_*.pt"))):
        r = torch.load(f)
        g, gi, lvl = r["gait"], GAITS.index(r["gait"]), r["level"]
        N, T = r["dof_pos"].shape[:2]
        settle = int(args.settle / dt)
        per_t = {}
        for i in range(N):
            tname = terrains[int(r["terrain"][i])]
            T_ok = int(r["fell_step"][i])
            fell = bool(r["fell"][i])
            prog = float(r["pos"][i, min(T - 1, T_ok - 1), 0] - r["pos"][i, settle, 0])
            expected = r["speed"] * (T - settle) * dt
            succ = (not fell) and prog >= 0.7 * expected
            states_like = np.zeros((T_ok, 13), dtype=np.float32)
            states_like[:, 7:10] = r["lin_vel"][i, :T_ok].numpy()
            states_like[:, 12] = r["ang_vel"][i, :T_ok, 2].numpy()
            sm = stride_metrics(r["contact"][i, :T_ok].numpy(), states_like, dt, templ_contact[g], g, r["stride_freq"], settle)
            row = per_t.setdefault(tname, {"success": [], "gait_match": [], "phase_err": [], "duty_err": [], "tf_phase": [], "joint_success": [],
                                           "gvec": [], "cot": [], "res_rms": [], "torque_max": [], "freq_err": [], "gvec_dist": []})
            row["success"].append(succ)
            # TF_phase: fraction of stride time whose touchdown phases deviate from the template by at most TF_TOLERANCE
            dur = np.array([s["end"] - s["start"] for s in sm["strides"]], dtype=float)
            errs = np.array([s["phase_err"] for s in sm["strides"]], dtype=float)
            tf = float((dur * (errs <= TF_TOLERANCE)).sum() / dur.sum()) if len(dur) else 0.0
            row["tf_phase"].append(tf)
            row["joint_success"].append(bool(succ and tf >= JOINT_SUCCESS_TF))
            # continuous metrics with a permissive stride filter (fast gaits can have strides of 0.2 s)
            st_all = extract_strides(r["contact"][i, settle:T_ok].numpy(), states_like[settle:], dt, min_dur=0.1)
            if st_all and r["stride_freq"] > 0:
                f_mean = float(np.mean([s.freq for s in st_all]))
                row["freq_err"].append(abs(f_mean - r["stride_freq"]) / r["stride_freq"])
                ph = np.angle(np.exp(2j * np.pi * np.array([s.phases[1:] for s in st_all])).mean(0)) / (2 * np.pi)
                tdv = np.array(templ_contact[g].touchdown[1:])
                row["gvec_dist"].append(float(np.mean(np.abs((ph - tdv + 0.5) % 1.0 - 0.5))))
            if not fell:
                row["gait_match"].append(sm["gait_match"])
                row["phase_err"].append(sm["phase_err"])
                row["duty_err"].append(sm["duty_err"])
                if sm["strides"]:
                    row["gvec"].append(np.angle(np.exp(2j * np.pi * np.array([s["phases"][1:] for s in sm["strides"]])).mean(0)) / (2 * np.pi))
                vx = r["lin_vel"][i, settle:, 0].numpy()
                pw = r["power"][i, settle:, 0].numpy()
                row["cot"].append(float(pw.sum() / (float(r["mass"][i]) * 9.81 * max(np.abs(vx).sum(), 1e-3))))
                row["res_rms"].append(float(np.sqrt((r["residual"][i, settle:].numpy() ** 2).mean())))
                row["torque_max"].append(float(r["torque_abs_max"][i, settle:, 0].max()))
            if fell or T_ok <= settle + H:
                continue
            # mean cycle of every leg in the support-plane frame
            dq_r = r["dof_pos"][i, settle:T_ok].numpy()
            fb = to_support_frame(feet_fk(dq_r), r["support_normal"][i, settle:T_ok].numpy())
            cyc = leg_cycles(r["contact"][i, settle:T_ok].numpy(), dq_r, fb, dt)
            if all(len(cyc[l]) for l in range(4)):
                shape_rows.setdefault((lvl, tname, g, round(r["speed"], 2)), []).append(
                    np.stack([np.mean([p_ for _, p_ in cyc[l]], 0) for l in range(4)]))
            # hind-fore phase relations of the per-part phase map on windows every args.stride steps
            if pm is not None:
                dev_t = lambda k: r[k][i, :T_ok].to(dev)  # noqa: E731
                sig_r = build_part_signals(dev_t("dof_pos"), dev_t("dof_vel"), dev_t("lin_vel"), dev_t("ang_vel"), -dev_t("support_normal")[:, :2],
                                           dev_t("rel_height")[:, 0], dt)
                ends = torch.arange(settle + H - 1, T_ok, args.stride, device=dev)
                ph = ex.extract(builder.windows(builder.project(sig_r), ends, H))["phase"][:, :4, 0]
                t = templates[gi]
                err = torch.stack([wrap(ph[:, 2] - ph[:, 0] - (t[2] - t[0])), wrap(ph[:, 3] - ph[:, 1] - (t[3] - t[1]))], 1)
                rel_rows.setdefault((lvl, tname, g), []).append(err.abs().mean().item())
        for tname, row in per_t.items():
            gv = np.array(row["gvec"]) if row["gvec"] else np.zeros((0, 3))

            def mean(key, fn=np.mean):
                return float(fn(row[key])) if row[key] else None

            R["contact_metrics"][f"L{lvl}|{tname}|{g}|v{r['speed']:.2f}"] = {
                "success": float(np.mean(row["success"])), "gait_match": mean("gait_match", np.nanmean), "phase_err": mean("phase_err", np.nanmean),
                "duty_err": mean("duty_err", np.nanmean), "tf_phase": float(np.mean(row["tf_phase"])),
                "joint_success": float(np.mean(row["joint_success"])),
                "gait_vector_mean": (np.angle(np.exp(2j * np.pi * gv).mean(0)) / (2 * np.pi)).tolist() if len(gv) else None,
                "gait_vector_dist": mean("gvec_dist"), "stride_freq_rel_err": mean("freq_err"), "cot": mean("cot"),
                "residual_rms": mean("res_rms"), "torque_peak": mean("torque_max", np.max)}
        print("analysed", os.path.basename(f), flush=True)

    for (lvl, tname, g, v), profs in shape_rows.items():
        ref = dog_reference(GAITS.index(g), v)
        if ref is not None:
            m_ = compare_profiles(np.stack(profs), ref)
            m_["robots_with_cycles"] = len(profs)
            R["shape_similarity"][f"L{lvl}|{tname}|{g}|v{v:.2f}"] = m_
    for (lvl, tname, g), rows in rel_rows.items():
        R["phase_relation"][f"L{lvl}|{tname}|{g}"] = {"hind_fore_abs_err_cycles": float(np.mean(rows)), "robots": len(rows)}

    # means over all conditions (terrain x gait x speed) of every level
    R["summary"] = {}
    keys = ["success", "gait_match", "tf_phase", "joint_success", "phase_err", "duty_err", "stride_freq_rel_err", "cot", "torque_peak"]
    for lvl in sorted({int(k.split("|")[0][1:]) for k in R["contact_metrics"]}):
        rows = [v for k, v in R["contact_metrics"].items() if k.startswith(f"L{lvl}|")]
        s = {key: float(np.nanmean([x[key] for x in rows if x[key] is not None])) if any(x[key] is not None for x in rows) else None for key in keys}
        sims = [v for k, v in R["shape_similarity"].items() if k.startswith(f"L{lvl}|")]
        if sims:
            s["foot_path_rmse_m"] = float(np.mean([x["foot_path_rmse"] for x in sims]))
            s["joint_corr"] = float(np.nanmean([x["joint_corr"] for x in sims]))
        rel = [v["hind_fore_abs_err_cycles"] for k, v in R["phase_relation"].items() if k.startswith(f"L{lvl}|")]
        if rel:
            s["phase_relation_err"] = float(np.mean(rel))
        R["summary"][f"L{lvl}"] = s
        print(f"level {lvl}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if v is not None))
    out = os.path.join(roll_dir, "gait_metrics.json")
    json.dump(R, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
