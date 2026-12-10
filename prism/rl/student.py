"""Student terrain policy.

The retrained terrain policy sees the base velocity, the height scan and privileged terms.  The student sees only a 1 s
history of proprioception, the user command (gait, velocity, stride clock, generated latent) and its own last action.
The history is encoded by a 1D convolutional network as in RMA (Kumar et al. 2021), with an auxiliary estimate of the
base velocity (Ji et al. 2022)."""
import torch
import torch.nn as nn

from prism.envs.skill.skill_config import NUM_PROPRIO
from prism.envs.skill.proprio import ProprioHistory, proprio_noise_vec
from prism.envs.terrain.terrain_config import NUM_CMD_GAITS
from prism.rl.actor_critic import mlp

HIST = 50
LATENT = 64


class StudentTerrainPolicy(nn.Module):
    def __init__(self, extra_dim, num_actions, hist=HIST):
        super().__init__()
        self.hist = hist
        self.encoder = nn.Sequential(
            nn.Conv1d(NUM_PROPRIO, 64, 6, stride=2), nn.ELU(),
            nn.Conv1d(64, 64, 4, stride=2), nn.ELU(),
            nn.Conv1d(64, 64, 3, stride=2), nn.ELU(),
            nn.Flatten(), nn.LazyLinear(LATENT), nn.ELU())
        self.vel_head = nn.Linear(LATENT, 3)
        self.actor = mlp(NUM_PROPRIO + LATENT + extra_dim, [512, 256, 128], num_actions, "elu")
        self.encoder(torch.zeros(1, NUM_PROPRIO, hist))     # materialise the lazy layer

    def forward(self, hist, extra):
        """hist (N, HIST * NUM_PROPRIO) newest last; extra (N, extra_dim) -> actions, base velocity estimate"""
        h = hist.view(-1, self.hist, NUM_PROPRIO)
        z = self.encoder(h.transpose(1, 2))
        return self.actor(torch.cat([h[:, -1], z, extra], -1)), self.vel_head(z)


def extra_obs(env):
    gait = torch.nn.functional.one_hot(env.gait, NUM_CMD_GAITS).float()
    clock = torch.stack([torch.sin(2 * torch.pi * env.psi), torch.cos(2 * torch.pi * env.psi)], dim=-1)
    return torch.cat([gait, env.commands[:, :3] * env.commands_scale, clock, env.codec.cmd_to_obs(env.base_latent), env.actions], dim=-1)


class StudentInput:
    """History of the student's own (optionally noisy) proprioception, advanced once per policy call."""

    def __init__(self, env, noise, hist=HIST):
        self.env = env
        self.hist = ProprioHistory(env.num_envs, hist, env.device)
        self.noise = proprio_noise_vec(env.cfg, env.obs_scales, env.device) if noise else None

    def __call__(self):
        e = self.env
        prop = e._proprio_obs(include_lin_vel=False, last_action=e.joint_actions)
        if self.noise is not None:
            prop = prop + (2 * torch.rand_like(prop) - 1) * self.noise
        return self.hist.push(prop, e.episode_length_buf <= 1), extra_obs(e)


class StudentPolicy:
    """Drop-in for runner.get_inference_policy(): ignores the teacher observation."""

    def __init__(self, env, path):
        ck = torch.load(path, map_location=env.device)
        h = ck.get("hist", HIST)
        self.model = StudentTerrainPolicy(ck["extra_dim"], env.num_actions, h).to(env.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.input = StudentInput(env, noise=False, hist=h)

    def __call__(self, obs):
        with torch.no_grad():
            return self.model(*self.input())[0]
