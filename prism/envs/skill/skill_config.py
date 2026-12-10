"""Configuration of the skill policy (flat ground).

The skill policy tracks the retargeted dog motion, conditioned on the Fourier latent of the current reference window.
The latent observation comes either from encoding the reference window or from the command generator evaluated on the
reference's own (gait, velocity, stride phase) labels, so that the policy accepts generated commands later on.

SkillCfg         skill policy (observes the base linear velocity)
SkillStudentCfg  student skill policy (0.4 s of proprioception only), distilled with scripts/distill_skill.py
"""
import os

from prism import PRISM_DATASETS_DIR, PRISM_LOGS_DIR
from prism.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

NUM_PROPRIO = 42   # omega 3, gravity 3, q 12, dq 12, last action 12  (+3 base lin vel)
STUDENT_SKILL_HISTORY = 20                    # frames of proprioception of the student skill policy (0.4 s at 50 Hz)
ACTION_DELAY_STEPS_STUDENT = [0, 1, 2, 3, 4]  # physics sub-steps of 5 ms each -> action delay of 0 to 20 ms


class SkillCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_actions = 12
        observe_lin_vel = True
        num_observations = None       # NUM_PROPRIO + 3 + 5c, filled from the FLD at construction
        num_privileged_obs = None     # + 11 (friction, mass, com, push, contacts) + 12 (q_ref - q)
        episode_length_s = 20.0

    class motion:
        dataset_dir = os.path.join(PRISM_DATASETS_DIR, "go2_dog")
        fld_dir = os.path.join(PRISM_LOGS_DIR, "fld", "fld_c4_h31")
        include_mirrored = True
        clip_filter = None
        rsi_prob = 0.7
        switch_clip_at_end = True
        min_remaining_frames = 50
        rsi_height_offset = 0.02
        synth_latent_prob = 0.5       # probability (per episode) of the generated latent instead of the encoded one

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "plane"
        measure_heights = False
        curriculum = False

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.33]

    class domain_rand(LeggedRobotCfg.domain_rand):
        push_robots = True
        push_interval_s = 8.0
        max_push_vel_xy = 0.5

    class rewards(LeggedRobotCfg.rewards):
        class scales:
            tracking_lin_vel = 2.0
            tracking_ang_vel = 0.8
            tracking_dof_pos = 1.4
            tracking_gravity = 0.8
            feet_contact_match = 0.5      # fraction of legs whose contact state equals the reference's
            action_rate = -0.005
            collision = -1.0
            torque_limits = -0.2
            torques = -0.00002
            dof_acc = -2.5e-7
            feet_acc = -0.0001
            feet_contact_forces = -0.005

        only_positive_rewards = False
        soft_torque_limit = 1.0
        max_contact_force = 150.0
        lin_vel_scale = 1.0
        ang_vel_scale = 0.8
        dof_pos_scale = 2.0
        gravity_scale = 3.0

    class termination:
        gravity_z_threshold = -0.3

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0


class SkillCfgPPO(LeggedRobotCfgPPO):
    seed = 1

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.002
        num_mini_batches = 4
        num_learning_epochs = 5

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 48
        max_iterations = 4000
        save_interval = 250
        experiment_name = "skill"
        run_name = ""


class SkillStudentCfg(SkillCfg):
    """The actor observes only what the robot measures: a history of proprioception and the latent command."""
    class env(SkillCfg.env):
        observe_lin_vel = False
        history_len = STUDENT_SKILL_HISTORY

    class domain_rand(SkillCfg.domain_rand):
        action_delay_steps = ACTION_DELAY_STEPS_STUDENT


class SkillStudentCfgPPO(SkillCfgPPO):
    class runner(SkillCfgPPO.runner):
        experiment_name = "student_skill"
