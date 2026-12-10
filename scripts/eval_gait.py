"""Behaviour-level evaluation of a terrain policy.

For every (gait, speed, terrain type, difficulty) a batch of robots walks for `--seconds` with a fixed command
(heading +x).  Metrics are computed from the robots' actual behaviour: command tracking, progress / falls,
stride-level footfall phases vs. the gait template, duty factor, stride frequency, gait match, swing clearance and
the magnitude of the terrain-policy actions.  A separate corridor test (flat -> stairs -> flat) measures the gait
on the steps and how quickly it recovers after them.

    python scripts/eval_gait.py --task terrain --headless --load_run <terrain run> --skill_path logs/skill/<run>/model_4000.pt \
        [--levels 0,3,6,9] [--trials 50] [--seconds 12] [--part main|corridor] [--tag name]

    # student controller: the retrained-teacher environment with the student terrain policy in the loop
    python scripts/eval_gait.py --task terrain_retrained --headless --skill_path logs/student_skill/<run>/model_1500.pt \
        --student_path logs/student_terrain/<run>/model_5000.pt
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import isaacgym  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from prism import PRISM_LOGS_DIR  # noqa: E402
from prism.envs.registry import task_registry  # noqa: E402
from prism.gait.command_generator import CMD_GAIT_ID, CMD_GAITS  # noqa: E402
from prism.gait import labeling  # noqa: E402
from prism.gait.labeling import GaitTemplate  # noqa: E402
from prism.gait.metrics import stride_metrics, swing_clearance  # noqa: E402
from prism.utils.helpers import get_args, get_load_path  # noqa: E402
from train import EXTRA_ARGS, apply_extra_args  # noqa: E402

EVAL_ARGS = EXTRA_ARGS + [
    {"name": "--levels", "type": str, "default": "0,3,6,9"},
    {"name": "--trials", "type": int, "default": 50, "help": "robots per (gait, speed, terrain, level)"},
    {"name": "--seconds", "type": float, "default": 12.0},
    {"name": "--settle", "type": float, "default": 1.0, "help": "seconds ignored at the beginning of each trial"},
    {"name": "--contact_min_len", "type": int, "default": 5, "help": "frames; shorter contact / flight intervals are removed before strides are extracted"},
    {"name": "--tag", "type": str, "default": None},
    {"name": "--part", "type": str, "default": "main", "help": "main (terrain grid + yaw tests) | corridor (flat->stairs->flat recovery); "
                                                            "Isaac Gym cannot create two simulations in one process"},
    {"name": "--skip_yaw", "action": "store_true", "default": False},
    {"name": "--speed_mode", "type": str, "default": "core", "help": "core (inner 3 of 5 points of the data speed range) | edge (unseen: 0.7 x lower bound and 1.15 x upper bound, capped at 1.75 m/s)"},
    {"name": "--robust", "type": str, "default": "", "help": "disturbance: push (1.0 m/s every 3 s) | push05 (0.5 m/s every 3 s) | friction (0.3) | load (+3 kg) | delay (20 ms)"},
    {"name": "--student_path", "type": str, "default": "", "help": "student terrain policy checkpoint (scripts/distill_terrain.py)"},
    {"name": "--zero_policy", "action": "store_true", "default": False, "help": "skill policy and command generator only (terrain-policy actions = 0)"},
]
TERRAINS = ["slope_up", "slope_down", "rough_slope", "stairs_up", "stairs_down", "blocks", "rough", "flat"]
TERRAIN_PROPORTIONS = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0, 0.125]
GAITS = ["walk", "pace", "trot"]


def make_eval_env(args, num_envs, num_cols, proportions, num_rows=10, terrain_length=None):
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    env_cfg = apply_extra_args(env_cfg, args)
    env_cfg.env.num_envs = num_envs
    if terrain_length is not None:
        env_cfg.terrain.terrain_length = terrain_length
    env_cfg.terrain.num_cols = num_cols
    env_cfg.terrain.num_rows = num_rows
    env_cfg.terrain.terrain_proportions = proportions
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.max_init_terrain_level = 0
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_com = False
    env_cfg.domain_rand.randomize_gains = False
    env_cfg.domain_rand.randomize_motor_strength = False
    env_cfg.domain_rand.randomize_motor_offset = False
    env_cfg.domain_rand.action_delay = False
    dr = env_cfg.domain_rand
    robust = getattr(args, "robust", "")
    if robust == "push":
        dr.push_robots, dr.push_interval_s, dr.max_push_vel_xy = True, 3.0, 1.0
    elif robust == "push05":                       # the training push strength (0.5 m/s), every 3 s
        dr.push_robots, dr.push_interval_s, dr.max_push_vel_xy = True, 3.0, 0.5
    elif robust == "friction":
        dr.randomize_friction, dr.friction_range = True, [0.3, 0.3]
    elif robust == "load":
        dr.randomize_base_mass, dr.added_mass_range = True, [3.0, 3.0]
    elif robust == "delay":
        dr.action_delay, dr.action_delay_steps = True, [4]
    elif robust:
        raise ValueError(robust)
    env, _ = task_registry.make_env(args.task, args, env_cfg)
    env._update_terrain_curriculum = lambda env_ids: None
    env.fixed_commands = True
    env.fixed_heading = 0.0
    return env, train_cfg


def load_policy(env, args, train_cfg):
    if args.student_path:
        from prism.rl.student import StudentPolicy
        return StudentPolicy(env, args.student_path), args.student_path
    if args.zero_policy:
        zero = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        out_dir = os.path.join(PRISM_LOGS_DIR, "terrain", "zero_policy")
        os.makedirs(out_dir, exist_ok=True)
        return (lambda obs: zero), os.path.join(out_dir, "none.pt")
    log_root = os.path.join(PRISM_LOGS_DIR, train_cfg.runner.experiment_name)
    load_path = get_load_path(log_root, load_run=args.load_run or -1, checkpoint=args.checkpoint if args.checkpoint is not None else -1)
    runner, _ = task_registry.make_alg_runner(env, args.task, args, train_cfg=train_cfg, log_root=None)
    runner.load(load_path, load_optimizer=False)
    print("policy:", load_path)
    return runner.get_inference_policy(device=env.device), load_path


def run_trial(env, policy, steps, settle_steps):
    """Roll out with the current (fixed) commands.  Returns per-env histories and summaries."""
    n = env.num_envs
    device = env.device
    obs, _, _, _, _ = env.step(torch.zeros(n, env.num_actions, device=device))
    contacts = torch.zeros(steps, n, 4, device=device)
    states = torch.zeros(steps, n, 13, device=device)
    foot_h = torch.zeros(steps, n, 4, device=device)
    pos_xy = torch.zeros(steps, n, 2, device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    shape_mag = torch.zeros(n, device=device)
    res_mag = torch.zeros(n, device=device)
    v_err = torch.zeros(n, device=device)
    w_err = torch.zeros(n, device=device)
    cnt = 0
    for t in range(steps):
        with torch.no_grad():
            actions = policy(obs)
        obs, _, _, dones, _ = env.step(actions)
        fell |= dones.bool() & ~env.time_out_buf
        contacts[t] = env.feet_contact.float()
        states[t, :, 7:10] = env.base_lin_vel
        states[t, :, 12] = env.base_ang_vel[:, 2]
        pos_xy[t] = env.root_states[:, :2]
        if env.cfg.terrain.mesh_type in ("heightfield", "trimesh"):
            ground = env._heights_at(env.feet_pos.clone())
        else:
            ground = torch.zeros(n, 4, device=device)
        foot_h[t] = env.feet_pos[:, :, 2] - ground
        if t >= settle_steps:
            shape_mag += torch.sqrt(torch.mean(env.shape_mod ** 2, dim=1))
            res_mag += torch.sqrt(torch.mean(env.residual ** 2, dim=1))
            v_err += torch.abs(env.base_lin_vel[:, 0] - env.commands[:, 0])
            w_err += torch.abs(env.base_ang_vel[:, 2] - env.commands[:, 2])
            cnt += 1
    k = max(cnt, 1)
    return {"contacts": contacts.cpu().numpy(), "states": states.cpu().numpy(), "foot_h": foot_h.cpu().numpy(), "pos_xy": pos_xy.cpu().numpy(),
            "fell": fell.cpu().numpy(), "shape_mag": (shape_mag / k).cpu().numpy(), "res_mag": (res_mag / k).cpu().numpy(),
            "v_err": (v_err / k).cpu().numpy(), "w_err": (w_err / k).cpu().numpy()}


def summarise(hist, env, gait_name, v_cmd, w_cmd, settle_steps, template, cmd_freq, seconds):
    n = hist["contacts"].shape[1]
    rows = []
    for i in range(n):
        heading = np.array([1.0, 0.0])
        progress = float((hist["pos_xy"][-1, i] - hist["pos_xy"][settle_steps, i]) @ heading)
        expected = v_cmd * (seconds - settle_steps * env.dt)
        sm = stride_metrics(hist["contacts"][:, i], hist["states"][:, i], env.dt, template, gait_name, cmd_freq, settle_steps)
        rows.append({
            "fell": bool(hist["fell"][i]),
            "progress_ratio": progress / expected if abs(expected) > 0.3 else float("nan"),
            "v_err": float(hist["v_err"][i]), "w_err": float(hist["w_err"][i]),
            "gait_match": sm["gait_match"], "hildebrand_match": sm["hildebrand_match"], "phase_err": sm["phase_err"], "duty_err": sm["duty_err"], "freq_rel_err": sm["freq_rel_err"],
            "num_strides": sm["num_strides"],
            "clearance": swing_clearance(hist["contacts"][:, i], hist["foot_h"][:, i], settle_steps),
            "shape_mag": float(hist["shape_mag"][i]), "res_mag": float(hist["res_mag"][i]),
        })
    fell = np.array([r["fell"] for r in rows])
    prog = np.array([r["progress_ratio"] for r in rows])
    success = (~fell) & (np.isnan(prog) | (prog >= 0.7))
    agg = {"n": n, "fall_rate": float(fell.mean()), "success_rate": float(success.mean()),
           "v_err": float(np.mean([r["v_err"] for r in rows])), "w_err": float(np.mean([r["w_err"] for r in rows])),
           "progress_ratio": float(np.nanmean(prog)) if not np.all(np.isnan(prog)) else float("nan")}
    for key in ("gait_match", "hildebrand_match", "phase_err", "duty_err", "freq_rel_err", "clearance", "shape_mag", "res_mag"):
        vals = np.array([r[key] for r in rows if not r["fell"]], dtype=float)
        agg[key] = float(np.nanmean(vals)) if len(vals) and not np.all(np.isnan(vals)) else float("nan")
    strides = [r["num_strides"] for r in rows if not r["fell"]]
    agg["strides_per_robot"] = float(np.mean(strides)) if strides else 0.0
    return agg


def main(args):
    labeling.CONTACT_MIN_LEN = args.contact_min_len
    levels = [int(x) for x in args.levels.split(",")]
    steps = int(args.seconds / 0.02)
    settle = int(args.settle / 0.02)
    results = {"terrain": {}, "yaw": {}, "corridor": {}, "config": {"levels": levels, "trials": args.trials, "seconds": args.seconds, "contact_min_len": args.contact_min_len}}
    env_cfg0, _ = task_registry.get_cfgs(args.task)
    gait_info = json.load(open(os.path.join(env_cfg0.motion.dataset_dir, "gait_info.json")))
    templates = {g: GaitTemplate(**gait_info["templates"][g]) for g in GAITS}
    speeds = {g: [float(x) for x in np.linspace(*gait_info["templates"][g]["speed_range"], 5)[1:4]] for g in GAITS}
    speeds = {g: [min(max(v, 0.25), 1.5) for v in vs] for g, vs in speeds.items()}   # forward tests only, within the training command clip
    if args.speed_mode == "edge":                       # speeds outside the commanded training range
        speeds = {g: [round(0.7 * gait_info["templates"][g]["speed_range"][0], 2), round(min(1.15 * gait_info["templates"][g]["speed_range"][1], 1.75), 2)] for g in GAITS}
        print("edge speeds:", speeds)

    # ------------------------------------------------------------------ terrain x gait x speed x level ------------
    if args.part == "main":
        env, train_cfg = make_eval_env(args, args.trials * len(TERRAINS), len(TERRAINS), TERRAIN_PROPORTIONS)
        policy, load_path = load_policy(env, args, train_cfg)
        device = env.device
        types = torch.arange(env.num_envs, device=device) // args.trials
        ids = torch.arange(env.num_envs, device=device)
    for level in (levels if args.part == "main" else []):
        env.terrain_levels[:] = level
        env.terrain_types[:] = types
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        for g in GAITS:
            for v in speeds[g]:
                env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device),
                                 torch.zeros(env.num_envs, device=device))
                env.reset_idx(ids)
                env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device),
                                 torch.zeros(env.num_envs, device=device))
                hist = run_trial(env, policy, steps, settle)
                cmd_freq = float(env.stride_freq[0].item())
                for k, tname in enumerate(TERRAINS):
                    m = (types == k).cpu().numpy()
                    sub = {key: (val[:, m] if val.ndim >= 2 and val.shape[1] == env.num_envs else val[m]) for key, val in hist.items()}
                    agg = summarise(sub, env, g, v, 0.0, settle, templates[g], cmd_freq, args.seconds)
                    agg.update({"gait": g, "speed": v, "terrain": tname, "level": level, "cmd_freq": cmd_freq})
                    results["terrain"][f"{tname}|L{level}|{g}|v{v:.2f}"] = agg
                    print(f"L{level} {tname:12s} {g:5s} v={v:.2f}: success {agg['success_rate']:.2f} fall {agg['fall_rate']:.2f} "
                          f"v_err {agg['v_err']:.2f} match {agg['gait_match']:.2f} (hild {agg['hildebrand_match']:.2f}) phase_err {agg['phase_err']:.3f} "
                          f"freq_err {agg['freq_rel_err']:.2f} clear {agg['clearance']:.3f} shape {agg['shape_mag']:.2f} res {agg['res_mag']:.2f}", flush=True)
    # ------------------------------------------------------------------ yaw-rate tests on flat ----------------------
    if args.part == "main" and not args.skip_yaw:
        flat = (types == TERRAINS.index("flat"))
        env.terrain_levels[:] = 0
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        for g in GAITS:
            v = speeds[g][1]
            for w in (-0.6, 0.6):
                env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device),
                                 torch.full((env.num_envs,), w, device=device))
                env.reset_idx(ids)
                env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device),
                                 torch.full((env.num_envs,), w, device=device))
                hist = run_trial(env, policy, steps, settle)
                m = flat.cpu().numpy()
                sub = {key: (val[:, m] if val.ndim >= 2 and val.shape[1] == env.num_envs else val[m]) for key, val in hist.items()}
                agg = summarise(sub, env, g, v, w, settle, templates[g], float(env.stride_freq[0].item()), args.seconds)
                agg.update({"gait": g, "speed": v, "yaw_rate": w})
                results["yaw"][f"{g}|v{v:.2f}|w{w:+.1f}"] = agg
                print(f"flat yaw {w:+.1f} {g:5s} v={v:.2f}: fall {agg['fall_rate']:.2f} v_err {agg['v_err']:.2f} w_err {agg['w_err']:.2f} match {agg['gait_match']:.2f}", flush=True)
    # ------------------------------------------------------------------ corridor: flat -> stairs -> flat ------------
    if args.part == "corridor":
        env, train_cfg = make_eval_env(args, args.trials, 1, [0, 0, 0, 0, 0, 0, 1.0, 0.0], num_rows=10, terrain_length=20.0)
        policy, load_path = load_policy(env, args, train_cfg)
        device = env.device
        ids = torch.arange(env.num_envs, device=device)
        level = 5  # step height 0.05 + 0.1 * 5/9 ~= 0.106 m
        env.terrain_levels[:] = level
        env.terrain_types[:] = 0
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        stairs_x0 = env.terrain_origins[level, 0, 0].item() + 2.5
        stairs_x1 = stairs_x0 + 4 * 0.31
        for g in GAITS:
            v = speeds[g][1]
            env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device), torch.zeros(env.num_envs, device=device))
            env.reset_idx(ids)
            env.set_commands(ids, torch.full((env.num_envs,), CMD_GAIT_ID[g], device=device), torch.full((env.num_envs,), v, device=device), torch.zeros(env.num_envs, device=device))
            hist = run_trial(env, policy, steps, settle)
            cmd_freq = float(env.stride_freq[0].item())
            rec_times, before, on, after, reached = [], [], [], [], 0
            for i in range(env.num_envs):
                if hist["fell"][i]:
                    continue
                x = hist["pos_xy"][:, i, 0]
                sm = stride_metrics(hist["contacts"][:, i], hist["states"][:, i], env.dt, templates[g], g, cmd_freq, settle)
                phase = {"before": [], "on": [], "after": []}
                t_leave = None
                for s in sm["strides"]:
                    xm = x[(s["start"] + s["end"]) // 2]
                    if xm < stairs_x0 - 0.3:
                        phase["before"].append(s["phase_err"])
                    elif xm < stairs_x1 + 0.3:
                        phase["on"].append(s["phase_err"])
                    else:
                        phase["after"].append(s["phase_err"])
                        if t_leave is None:
                            t_leave = s["start"]
                if phase["after"]:
                    reached += 1
                    # recovery time: first stride after leaving the stairs with phase error < 0.12 cycles
                    t_rec = None
                    for s in sm["strides"]:
                        xm = x[(s["start"] + s["end"]) // 2]
                        if xm >= stairs_x1 + 0.3 and s["phase_err"] < 0.12:
                            t_rec = s["end"]
                            break
                    if t_rec is not None and t_leave is not None:
                        rec_times.append((t_rec - t_leave) * env.dt)
                    else:
                        rec_times.append(float("nan"))
                    before.append(np.mean(phase["before"]) if phase["before"] else np.nan)
                    on.append(np.mean(phase["on"]) if phase["on"] else np.nan)
                    after.append(np.mean(phase["after"]))
            agg = {"gait": g, "speed": v, "fall_rate": float(hist["fell"].mean()), "reached_plateau": reached / env.num_envs,
                   "phase_err_before": float(np.nanmean(before)) if before else float("nan"),
                   "phase_err_on_stairs": float(np.nanmean(on)) if on else float("nan"),
                   "phase_err_after": float(np.nanmean(after)) if after else float("nan"),
                   "recovery_time_median": float(np.nanmedian(rec_times)) if rec_times else float("nan"),
                   "recovery_time_p90": float(np.nanpercentile(rec_times, 90)) if rec_times else float("nan"),
                   "recovered_fraction": float(np.mean(~np.isnan(rec_times))) if rec_times else float("nan")}
            results["corridor"][g] = agg
            print(f"corridor {g:5s} v={v:.2f}: fall {agg['fall_rate']:.2f} reached {agg['reached_plateau']:.2f} phase err before/on/after "
                  f"{agg['phase_err_before']:.3f}/{agg['phase_err_on_stairs']:.3f}/{agg['phase_err_after']:.3f} recovery median {agg['recovery_time_median']:.2f} s", flush=True)

    tag = args.tag or args.task
    out = os.path.join(os.path.dirname(load_path), f"eval_gait_{tag}_{args.part}.json")
    results["policy"] = load_path
    json.dump(results, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main(get_args(EVAL_ARGS))
