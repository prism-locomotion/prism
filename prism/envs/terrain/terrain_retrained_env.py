"""Terrain policy retrained on top of the frozen student skill policy (the retrained teacher).

The frozen skill network sees only a history of proprioception and the latent command, exactly what it sees on the
robot.  The terrain policy is still a teacher here (base velocity, height scan and privileged terms); it is distilled
into the student terrain policy afterwards (scripts/distill_terrain.py).
"""
import torch

from prism.envs.skill.skill_config import NUM_PROPRIO
from prism.envs.skill.proprio import ProprioHistory
from .terrain_env import TerrainEnv


class TerrainRetrainedEnv(TerrainEnv):
    def _load_modules(self, cfg, device):
        self._load_command_modules(cfg, device)
        c = self.codec.num_channels
        self.skill_obs_dim = NUM_PROPRIO * cfg.skill.history_len + 5 * c
        self._load_skill_policy(cfg, device)

    def _init_buffers(self):
        super()._init_buffers()
        self.skill_hist = ProprioHistory(self.num_envs, self.cfg.skill.history_len, self.device)
        self.skill_hist_flat = self.skill_hist.push(self._proprio_obs(include_lin_vel=False, last_action=self.joint_actions),
                                                    torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def _skill_observation(self):
        return torch.cat([self.skill_hist_flat, self.codec.cmd_to_obs(self.latent_cmd)], dim=-1)

    def compute_observations(self):
        super().compute_observations()
        prop = self._proprio_obs(include_lin_vel=False, last_action=self.joint_actions)
        self.skill_hist_flat = self.skill_hist.push(prop, self.episode_length_buf <= 1)
