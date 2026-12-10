"""Gaussian MLP actor-critic (rsl_rl style)."""
from typing import List, Optional

import torch
import torch.nn as nn
from torch.distributions import Normal


def get_activation(name: str):
    return {"elu": nn.ELU(), "selu": nn.SELU(), "relu": nn.ReLU(), "crelu": nn.ReLU(), "lrelu": nn.LeakyReLU(),
            "tanh": nn.Tanh(), "sigmoid": nn.Sigmoid()}[name]


def mlp(in_dim: int, hidden: List[int], out_dim: int, activation: str) -> nn.Sequential:
    layers = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), get_activation(activation)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs: int, num_critic_obs: int, num_actions: int, actor_hidden_dims=(512, 256, 128),
                 critic_hidden_dims=(512, 256, 128), activation: str = "elu", init_noise_std: float = 1.0,
                 init_noise_std_vec: Optional[List[float]] = None, **kwargs):
        super().__init__()
        self.actor = mlp(num_actor_obs, list(actor_hidden_dims), num_actions, activation)
        self.critic = mlp(num_critic_obs, list(critic_hidden_dims), 1, activation)
        if init_noise_std_vec is not None:
            assert len(init_noise_std_vec) == num_actions
            std0 = torch.tensor(init_noise_std_vec, dtype=torch.float)
        else:
            std0 = init_noise_std * torch.ones(num_actions)
        self.std = nn.Parameter(std0)
        self.distribution = None
        Normal.set_default_validate_args = False

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def reset(self, dones=None):
        pass

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.std.clamp_min(1e-3))

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)
