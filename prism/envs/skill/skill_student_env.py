"""Environment of the student skill policy: the actor observes only what the robot measures.

actor:  K frames of [base angular velocity, projected gravity, q - q0, dq, last action] (42 each, newest last)
        + the latent observation of the reference      -> no base linear velocity, no contacts
critic: current proprioception WITH base linear velocity + latent + privileged terms
The first entries of the privileged observation are the observation of the skill policy, so that the skill policy can
label the states of the student during the distillation (scripts/distill_skill.py).
"""
import torch

from prism.envs.base.legged_robot import LeggedRobot
from .skill_env import SkillEnv
from .skill_config import NUM_PROPRIO
from .proprio import ProprioHistory, proprio_noise_vec  # noqa: F401  (re-exported)


class SkillStudentEnv(SkillEnv):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        self._load_motion(cfg, sim_device)
        c = self.codec.num_channels
        K = cfg.env.history_len
        cfg.env.observe_lin_vel = False
        cfg.env.num_observations = NUM_PROPRIO * K + 5 * c
        cfg.env.num_privileged_obs = NUM_PROPRIO + 3 + 5 * c + 11 + 12
        LeggedRobot.__init__(self, cfg, sim_params, physics_engine, sim_device, headless)

    def _init_buffers(self):
        super()._init_buffers()
        self.hist = ProprioHistory(self.num_envs, self.cfg.env.history_len, self.device)
        self.prop_noise = proprio_noise_vec(self.cfg, self.obs_scales, self.device)

    def compute_observations(self):
        prop = self._proprio_obs(include_lin_vel=False)
        if self.cfg.noise.add_noise:
            prop = prop + (2 * torch.rand_like(prop) - 1) * self.prop_noise
        latent = self.codec.cmd_to_obs(self.latent_cmd)
        hist = self.hist.push(prop, self.episode_length_buf <= 1)
        self.obs_buf = torch.cat([hist, latent], dim=-1)
        self.privileged_obs_buf = torch.cat([self._proprio_obs(include_lin_vel=True), latent, self.friction_coeffs, self.added_masses,
                                             self.com_offsets, self.push_vel, self.feet_contact.float(), self.ref_dof_pos - self.dof_pos], dim=-1)
        self.extras["tracking"] = {
            "dof_pos_rmse": torch.sqrt(torch.mean((self.dof_pos - self.ref_dof_pos) ** 2)),
            "lin_vel_err": torch.mean(torch.norm(self.base_lin_vel - self.ref_lin_vel, dim=-1)),
            "ang_vel_err": torch.mean(torch.norm(self.base_ang_vel - self.ref_ang_vel, dim=-1)),
            "contact_match": torch.mean((self.feet_contact.float() == self.ref_contact).float()),
            "synth_fraction": self.use_synth.float().mean(),
        }
