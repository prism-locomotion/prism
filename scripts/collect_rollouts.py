"""Roll out a terrain policy with fixed user commands and record the motion of the robot.

For every (level, gait, speed) a batch of robots per terrain type walks for --seconds with heading +x.  Recorded per
policy step (50 Hz): joint positions / velocities, base linear / angular velocity, projected gravity, the normal of the
support plane in the base frame, base height above the ground under the feet, foot contacts, foot heights, base
position, mechanical power, peak torque, joint residual and falls.  One .pt file per (level, gait, speed);
scripts/gait_metrics.py computes the gait metrics from these files.

    python scripts/collect_rollouts.py --task terrain --headless --skill_path logs/skill/<run>/model_4000.pt \
        --policy logs/terrain/<run>/model_6000.pt --levels 0,6 --trials 32 --seconds 15 --out logs/rollouts/terrain

    # student controller
    python scripts/collect_rollouts.py --task terrain_retrained --headless --skill_path logs/student_skill/<run>/model_1500.pt \
        --student_path logs/student_terrain/<run>/model_5000.pt --levels 0,6 --out logs/rollouts/student
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isaacgym  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from prism import PRISM_ROOT_DIR  # noqa: E402
from prism.envs.registry import task_registry  # noqa: E402
from prism.gait.command_generator import CMD_GAIT_ID  # noqa: E402
from prism.utils.helpers import get_args  # noqa: E402
from train import EXTRA_ARGS  # noqa: E402
from eval_gait import make_eval_env, TERRAINS, TERRAIN_PROPORTIONS  # noqa: E402

ARGS = EXTRA_ARGS + [
    {"name": "--policy", "type": str, "default": "", "help": "terrain policy checkpoint"},
    {"name": "--zero_policy", "action": "store_true", "default": False, "help": "skill policy and command generator only (terrain-policy actions = 0)"},
    {"name": "--student_path", "type": str, "default": "", "help": "student terrain policy checkpoint (scripts/distill_terrain.py)"},
    {"name": "--levels", "type": str, "default": "0,6"},
    {"name": "--trials", "type": int, "default": 32, "help": "robots per (gait, speed, terrain, level)"},
    {"name": "--seconds", "type": float, "default": 15.0},
    {"name": "--gaits", "type": str, "default": "walk,pace,trot"},
    {"name": "--out", "type": str, "default": "logs/rollouts/default"},
    {"name": "--contact_pairs_pow", "type": int, "default": 23, "help": "log2 of the PhysX contact-pair buffer"},
]


def main(args):
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(PRISM_ROOT_DIR, args.out)
    os.makedirs(out_dir, exist_ok=True)
    levels = [int(x) for x in args.levels.split(",")]
    gaits = args.gaits.split(",")
    from prism.envs.base.legged_robot_config import LeggedRobotCfg
    LeggedRobotCfg.sim.physx.max_gpu_contact_pairs = 2 ** args.contact_pairs_pow
    env, train_cfg = make_eval_env(args, args.trials * len(TERRAINS), len(TERRAINS), TERRAIN_PROPORTIONS)
    dev = env.device
    if args.student_path:
        from prism.rl.student import StudentPolicy
        policy = StudentPolicy(env, args.student_path)
    elif args.zero_policy:
        policy = lambda obs: torch.zeros(env.num_envs, env.num_actions, device=dev)  # noqa: E731
    else:
        runner, _ = task_registry.make_alg_runner(env, args.task, args, train_cfg=train_cfg, log_root=None)
        path = args.policy if os.path.isabs(args.policy) else os.path.join(PRISM_ROOT_DIR, args.policy)
        runner.load(path, load_optimizer=False)
        policy = runner.get_inference_policy(device=dev)
    gait_info = json.load(open(os.path.join(env.cfg.motion.dataset_dir, "gait_info.json")))
    speeds = {g: [min(max(float(v), 0.25), 1.5) for v in np.linspace(*gait_info["templates"][g]["speed_range"], 5)[1:4]] for g in gaits}
    types = torch.arange(env.num_envs, device=dev) // args.trials
    ids = torch.arange(env.num_envs, device=dev)
    steps = int(args.seconds / env.dt)
    # total robot mass per env (for the cost of transport)
    mass = torch.tensor([sum(p.mass for p in env.gym.get_actor_rigid_body_properties(env.envs[i], env.actor_handles[i]))
                         for i in range(env.num_envs)], device=dev)
    meta = {"terrains": TERRAINS, "trials": args.trials, "dt": env.dt, "policy": args.student_path or args.policy,
            "zero_policy": args.zero_policy, "runs": []}
    for level in levels:
        env.terrain_levels[:] = level
        env.terrain_types[:] = types
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        for g in gaits:
            for v in speeds[g]:
                gid = torch.full((env.num_envs,), CMD_GAIT_ID[g], device=dev)
                vx = torch.full((env.num_envs,), v, device=dev)
                yaw = torch.zeros(env.num_envs, device=dev)
                env.set_commands(ids, gid, vx, yaw)
                env.reset_idx(ids)
                env.set_commands(ids, gid, vx, yaw)
                obs, _, _, _, _ = env.step(torch.zeros(env.num_envs, env.num_actions, device=dev))
                rec = {k: torch.zeros(steps, env.num_envs, d, device=dev) for k, d in
                       [("dof_pos", 12), ("dof_vel", 12), ("lin_vel", 3), ("ang_vel", 3), ("gravity", 3), ("support_normal", 3),
                        ("rel_height", 1), ("contact", 4), ("pos", 3), ("foot_height", 4), ("power", 1), ("torque_abs_max", 1),
                        ("residual", 12)]}
                fell = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
                fell_step = torch.full((env.num_envs,), steps, dtype=torch.long, device=dev)
                for t in range(steps):
                    with torch.no_grad():
                        obs, _, _, dones, _ = env.step(policy(obs))
                    new_fall = dones.bool() & ~env.time_out_buf & ~fell
                    fell_step[new_fall] = t
                    fell |= new_fall
                    n_b, ground = env._support_frame()
                    rec["dof_pos"][t] = env.dof_pos
                    rec["dof_vel"][t] = env.dof_vel
                    rec["lin_vel"][t] = env.base_lin_vel
                    rec["ang_vel"][t] = env.base_ang_vel
                    rec["gravity"][t] = env.projected_gravity
                    rec["support_normal"][t] = n_b
                    rec["rel_height"][t, :, 0] = env.root_states[:, 2] - ground.mean(1)
                    rec["contact"][t] = env.feet_contact.float()
                    rec["pos"][t] = env.root_states[:, :3]
                    rec["foot_height"][t] = env.feet_pos[:, :, 2] - ground
                    rec["power"][t, :, 0] = torch.sum(torch.abs(env.torques * env.dof_vel), dim=1)
                    rec["torque_abs_max"][t, :, 0] = torch.abs(env.torques).max(dim=1).values
                    rec["residual"][t] = env.residual
                name = f"L{level}_{g}_v{v:.2f}.pt"
                save = {k: x.transpose(0, 1).contiguous().cpu() for k, x in rec.items()}
                save.update({"fell": fell.cpu(), "fell_step": fell_step.cpu(), "terrain": types.cpu(), "gait": g, "speed": v, "level": level, "mass": mass.cpu(),
                             "stride_freq": float(env.stride_freq[0].item())})
                torch.save(save, os.path.join(out_dir, name))
                meta["runs"].append(name)
                print(f"L{level} {g} v={v:.2f}: falls {fell.float().mean().item():.2f} -> {name}", flush=True)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(get_args(ARGS))
