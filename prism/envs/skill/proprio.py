"""History of proprioception shared by the student skill policy, the retrained terrain policy and the student terrain
policy.  Needs no simulator."""
import torch

from .skill_config import NUM_PROPRIO


def proprio_noise_vec(cfg, obs_scales, device):
    ns, lvl = cfg.noise.noise_scales, cfg.noise.noise_level
    v = torch.zeros(NUM_PROPRIO, device=device)
    v[0:3] = ns.ang_vel * lvl * obs_scales.ang_vel
    v[3:6] = ns.gravity * lvl
    v[6:18] = ns.dof_pos * lvl * obs_scales.dof_pos
    v[18:30] = ns.dof_vel * lvl * obs_scales.dof_vel
    return v


class ProprioHistory:
    def __init__(self, num_envs, K, device):
        self.K = K
        self.buf = torch.zeros(num_envs, K, NUM_PROPRIO, device=device)

    def push(self, prop, fresh):
        """prop (N, 42); fresh (N,) bool -> envs whose history is (re)filled with the current frame."""
        buf = torch.cat([self.buf[:, 1:], prop.unsqueeze(1)], 1)
        buf = torch.where(fresh[:, None, None], prop.unsqueeze(1).expand(-1, self.K, -1), buf)
        self.buf = buf                                  # new tensor every step (rollout storage keeps references)
        return buf.reshape(buf.shape[0], -1)