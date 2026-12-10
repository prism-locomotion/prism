"""Configuration of the terrain policy.

The user command is (gait, v_x, v_y, yaw rate).  A stride clock psi runs at the stride frequency f_g(v) of the commanded
gait (fitted on the dog data), the command generator turns (gait, command, psi) into the Fourier latent command, and the
terrain policy may only modulate the *shape* part of that command (amplitudes and offsets) and add a bounded joint
residual.  The phases and frequencies, which carry the gait identity, reach the frozen skill policy unchanged.

TerrainCfg           terrain policy on the skill policy (teacher controller)
TerrainRetrainedCfg  terrain policy retrained on the student skill policy (retrained teacher)
"""
import os

from prism import PRISM_DATASETS_DIR, PRISM_LOGS_DIR
from prism.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
from prism.envs.skill.skill_config import ACTION_DELAY_STEPS_STUDENT, STUDENT_SKILL_HISTORY

NUM_HEIGHT_POINTS = 17 * 11
NUM_PRIV = 11
NUM_CMD_GAITS = 4   # walk, pace, trot, stand


class TerrainCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_actions = None            # 2c + 12, filled at construction (c latent channels)
        observe_lin_vel = True
        num_observations = None       # filled at construction
        num_privileged_obs = None
        episode_length_s = 20.0

    class mode:
        shape_mod_clip = 2.0          # clip of the amplitude / offset modulation (normalised latent units)
        residual_clip = 2.0           # clip of the joint residual (action units, x0.25 rad -> +-0.5 rad)
        gait_tolerance = 0.06         # cycles around template transitions where contact mismatches are not penalised

    class motion:
        fld_dir = os.path.join(PRISM_LOGS_DIR, "fld", "fld_c4_h31")
        dataset_dir = os.path.join(PRISM_DATASETS_DIR, "go2_dog")

    class skill:
        checkpoint = ""               # frozen skill policy, --skill_path
        actor_hidden_dims = [512, 256, 128]
        activation = "elu"

    class phase_reward:
        # per-part phase map fitted on the dog data (scripts/build_phase_map.py)
        phase_map_path = os.path.join(PRISM_LOGS_DIR, "phase_map", "default", "phase_map.pt")
        sigma = 0.06                  # width of the reward, cycles
        ood_weight = 0.2              # reward multiplier when the window is outside the range seen on the motion data
        score_every = 2               # policy steps between two extractions

    class commands(LeggedRobotCfg.commands):
        num_commands = 3
        resampling_time = 8.0
        gait_probs = [0.35, 0.3, 0.3, 0.05]     # walk, pace, trot, stand
        speed_clip = [-0.6, 1.5]                # global clip of the commanded forward speed (m/s)
        yaw_rate_range = [-1.0, 1.0]
        lateral_speed = 0.0
        zero_yaw_prob = 0.3

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "trimesh"
        curriculum = True
        measure_heights = True
        max_init_terrain_level = 2
        num_rows = 10
        num_cols = 20
        # slope, rough slope, stairs up, stairs down, discrete blocks, continuous rough, (corridor, flat)
        terrain_proportions = [0.15, 0.15, 0.2, 0.2, 0.15, 0.15, 0.0, 0.0]
        max_slope = 0.4
        max_step_height = 0.15
        max_obstacle_height = 0.12
        max_rough_height = 0.06

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.34]

    class domain_rand(LeggedRobotCfg.domain_rand):
        push_robots = True
        push_interval_s = 8.0
        max_push_vel_xy = 0.5

    class rewards(LeggedRobotCfg.rewards):
        class scales:
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.0
            contact_template = 1.0        # measured foot contacts against the contact schedule of the commanded gait
            phase_relation = 1.0          # hind-fore phase relations of the per-part phase map against the gait template
            shape_mod = -0.05             # sum of the squared amplitude / offset modulation
            joint_residual = -0.1
            action_rate = -0.005
            collision = -1.0
            torque_limits = -0.2
            termination = -200.0
            torques = -0.00002
            dof_acc = -2.5e-7
            feet_acc = -0.0001
            feet_contact_forces = -0.005

        only_positive_rewards = False
        tracking_sigma = 0.25
        max_contact_force = 150.0

    class termination:
        gravity_z_threshold = -0.3

    class noise(LeggedRobotCfg.noise):
        add_noise = False


class TerrainCfgPPO(LeggedRobotCfgPPO):
    seed = 1

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.6
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.002
        num_mini_batches = 4
        num_learning_epochs = 5

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 48
        max_iterations = 3000
        save_interval = 250
        experiment_name = "terrain"
        run_name = ""


class TerrainRetrainedCfg(TerrainCfg):
    """Same task on top of the frozen student skill policy, with the action delay of the deployed controller."""
    class skill(TerrainCfg.skill):
        history_len = STUDENT_SKILL_HISTORY

    class domain_rand(TerrainCfg.domain_rand):
        action_delay_steps = ACTION_DELAY_STEPS_STUDENT


class TerrainRetrainedCfgPPO(TerrainCfgPPO):
    class runner(TerrainCfgPPO.runner):
        experiment_name = "terrain_retrained"
