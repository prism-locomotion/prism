"""Skill-policy environment (flat ground, tracking of the retargeted dog motion, conditioned on the FLD latent)."""
import os

import torch
from isaacgym.torch_utils import quat_from_euler_xyz, quat_rotate, torch_rand_float, get_euler_xyz

from prism.envs.base.legged_robot import LeggedRobot
from prism.fld import MotionDataset
from prism.gait.command_generator import gait_to_cmd_gait, load_command_generator, CMD_GAIT_ID
from prism.utils.math import yaw_quat
from .latent import LatentCodec, encode_dataset, load_fld
from .skill_config import SkillCfg, NUM_PROPRIO


class SkillEnv(LeggedRobot):
    cfg: SkillCfg

    def __init__(self, cfg: SkillCfg, sim_params, physics_engine, sim_device, headless):
        self._load_motion(cfg, sim_device)
        c = self.codec.num_channels
        cfg.env.num_observations = NUM_PROPRIO + 3 + 5 * c
        cfg.env.num_privileged_obs = cfg.env.num_observations + 11 + 12
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    # ------------------------------------------------------------------------------------------------------------------
    def _load_motion(self, cfg, device):
        m = cfg.motion
        self.motion = MotionDataset(m.dataset_dir, device=device, clip_filter=m.clip_filter, include_mirrored=m.include_mirrored)
        assert self.motion.has_gait_labels, "dataset must be labelled (scripts/label_gaits.py)"
        print("[SkillEnv] motion dataset:", self.motion.summary())
        self.fld, stats = load_fld(m.fld_dir, device)
        self.codec = LatentCodec(stats, device)
        self.ref_cmd, self.ref_cmd_valid = encode_dataset(self.fld, self.codec, self.motion)
        cg_path = os.path.join(m.fld_dir, "command_generator.pt")
        self.command_generator = load_command_generator(cg_path, device) if os.path.exists(cg_path) else None
        if self.command_generator is None:
            print("[SkillEnv] no command generator found, synthesized latents disabled")
        # synthesized latents for every frame with a commandable gait (or stand)
        self.cmd_gait = gait_to_cmd_gait(self.motion.gait_id)
        self.synth_ok = (self.cmd_gait >= 0) & (self.motion.gait_valid | (self.cmd_gait == CMD_GAIT_ID["stand"]))
        if self.command_generator is not None:
            with torch.no_grad():
                psi = self.motion.stride_phase.clone()
                psi[self.cmd_gait == CMD_GAIT_ID["stand"]] = 0.0
                g = self.cmd_gait.clamp(min=0)
                self.ref_cmd_synth = torch.cat([self.command_generator.latent_cmd(g[i:i + 65536], self.motion.cmd_vel[i:i + 65536], psi[i:i + 65536])
                                                for i in range(0, self.motion.num_frames, 65536)])
        else:
            self.ref_cmd_synth = self.ref_cmd
            self.synth_ok[:] = False
        idx = self.motion.state_idx
        self.idx_lin_vel = slice(*idx["base_lin_vel"])
        self.idx_ang_vel = slice(*idx["base_ang_vel"])
        self.idx_gravity = slice(*idx["projected_gravity"])
        self.idx_dof_pos = slice(*idx["dof_pos"])
        self.idx_dof_vel = slice(*idx["dof_vel"])
        self.idx_base_pos = slice(*idx["base_pos"])
        self.idx_base_quat = slice(*idx["base_quat"])
        self.history_horizon = self.fld.history_horizon

    def _init_buffers(self):
        super()._init_buffers()
        self.ref_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ref_clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ref_state = torch.zeros(self.num_envs, self.motion.states.shape[1], device=self.device)
        self.ref_contact = torch.zeros(self.num_envs, 4, device=self.device)
        self.latent_cmd = torch.zeros(self.num_envs, self.ref_cmd.shape[1], device=self.device)
        self.use_synth = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sample_reference(torch.arange(self.num_envs, device=self.device))

    # ------------------------------------------------------------------------------------------------------------------
    # reference handling
    # ------------------------------------------------------------------------------------------------------------------
    def _sample_reference(self, env_ids):
        n = len(env_ids)
        H = self.history_horizon
        lengths = self.motion.clip_length
        eligible = (lengths >= H + self.cfg.motion.min_remaining_frames).nonzero().flatten()
        clip = eligible[torch.randint(0, len(eligible), (n,), device=self.device)]
        lo = self.motion.clip_start[clip] + H - 1
        hi = self.motion.clip_end[clip] - self.cfg.motion.min_remaining_frames
        frame = lo + (torch.rand(n, device=self.device) * (hi - lo).float()).long()
        self.ref_clip[env_ids] = clip
        self.ref_frame[env_ids] = frame
        self.use_synth[env_ids] = torch.rand(n, device=self.device) < self.cfg.motion.synth_latent_prob
        self._update_reference(env_ids)

    def _update_reference(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        f = self.ref_frame[env_ids]
        self.ref_state[env_ids] = self.motion.states[f]
        self.ref_contact[env_ids] = self.motion.foot_contact[f]
        synth = self.use_synth[env_ids] & self.synth_ok[f]
        self.latent_cmd[env_ids] = torch.where(synth.unsqueeze(1), self.ref_cmd_synth[f], self.ref_cmd[f])

    def _advance_reference(self):
        self.ref_frame += 1
        ended = self.ref_frame >= self.motion.clip_end[self.ref_clip]
        if ended.any():
            ids = ended.nonzero().flatten()
            if self.cfg.motion.switch_clip_at_end:
                self._sample_reference(ids)
            else:
                self.ref_frame[ids] -= 1
                self.time_out_buf[ids] = True
        self._update_reference()

    @property
    def ref_lin_vel(self):
        return self.ref_state[:, self.idx_lin_vel]

    @property
    def ref_ang_vel(self):
        return self.ref_state[:, self.idx_ang_vel]

    @property
    def ref_gravity(self):
        return self.ref_state[:, self.idx_gravity]

    @property
    def ref_dof_pos(self):
        return self.ref_state[:, self.idx_dof_pos]

    @property
    def ref_dof_vel(self):
        return self.ref_state[:, self.idx_dof_vel]

    # ------------------------------------------------------------------------------------------------------------------
    # episode flow
    # ------------------------------------------------------------------------------------------------------------------
    def post_physics_step(self):
        self.time_out_buf[:] = False
        self._advance_reference()
        super().post_physics_step()

    def check_termination(self):
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0, dim=1)
        self.reset_buf |= self.projected_gravity[:, 2] > self.cfg.termination.gravity_z_threshold
        self.time_out_buf |= self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    def _reset_task(self, env_ids):
        self._sample_reference(env_ids)
        use_rsi = torch.rand(len(env_ids), device=self.device) < self.cfg.motion.rsi_prob
        self._reference_state_init(env_ids[use_rsi])

    def _reference_state_init(self, rsi_ids):
        if len(rsi_ids) == 0:
            return
        ref = self.ref_state[rsi_ids]
        self.dof_pos[rsi_ids] = ref[:, self.idx_dof_pos]
        self.dof_vel[rsi_ids] = ref[:, self.idx_dof_vel]
        roll, pitch, _ = get_euler_xyz(ref[:, self.idx_base_quat])
        roll = torch.remainder(roll + torch.pi, 2 * torch.pi) - torch.pi
        pitch = torch.remainder(pitch + torch.pi, 2 * torch.pi) - torch.pi
        yaw = torch_rand_float(-torch.pi, torch.pi, (len(rsi_ids), 1), device=self.device).squeeze(1)
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[rsi_ids, 3:7] = quat
        height = ref[:, self.idx_base_pos][:, 2].clamp(min=0.22) + self.cfg.motion.rsi_height_offset
        self.root_states[rsi_ids, 2] = self.env_origins[rsi_ids, 2] + height
        self.root_states[rsi_ids, 7:10] = quat_rotate(quat, ref[:, self.idx_lin_vel])
        self.root_states[rsi_ids, 10:13] = quat_rotate(quat, ref[:, self.idx_ang_vel])

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos + torch_rand_float(-0.1, 0.1, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.0

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        yaw = torch_rand_float(-torch.pi, torch.pi, (len(env_ids), 1), device=self.device).squeeze(1)
        self.root_states[env_ids, 3:7] = yaw_quat(yaw)
        self.root_states[env_ids, 7:13] = 0.0

    # ------------------------------------------------------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------------------------------------------------------
    def compute_observations(self):
        proprio = self._proprio_obs(include_lin_vel=self.cfg.env.observe_lin_vel)
        obs = torch.cat([proprio, self.codec.cmd_to_obs(self.latent_cmd)], dim=-1)
        privileged = torch.cat([obs, self.friction_coeffs, self.added_masses, self.com_offsets, self.push_vel,
                                self.feet_contact.float(), self.ref_dof_pos - self.dof_pos], dim=-1)
        if self.cfg.noise.add_noise:
            obs = obs + (2 * torch.rand_like(obs) - 1) * self.noise_scale_vec
        self.obs_buf = obs
        self.privileged_obs_buf = privileged
        self.extras["tracking"] = {
            "dof_pos_rmse": torch.sqrt(torch.mean((self.dof_pos - self.ref_dof_pos) ** 2)),
            "lin_vel_err": torch.mean(torch.norm(self.base_lin_vel - self.ref_lin_vel, dim=-1)),
            "ang_vel_err": torch.mean(torch.norm(self.base_ang_vel - self.ref_ang_vel, dim=-1)),
            "contact_match": torch.mean((self.feet_contact.float() == self.ref_contact).float()),
            "synth_fraction": self.use_synth.float().mean(),
        }

    def _get_noise_scale_vec(self, cfg):
        vec = torch.zeros(self.num_obs, device=self.device)
        ns, lvl, sc = cfg.noise.noise_scales, cfg.noise.noise_level, self.obs_scales
        i = 0
        if cfg.env.observe_lin_vel:
            vec[i:i + 3] = ns.lin_vel * lvl * sc.lin_vel
            i += 3
        vec[i:i + 3] = ns.ang_vel * lvl * sc.ang_vel
        vec[i + 3:i + 6] = ns.gravity * lvl
        vec[i + 6:i + 18] = ns.dof_pos * lvl * sc.dof_pos
        vec[i + 18:i + 30] = ns.dof_vel * lvl * sc.dof_vel
        return vec

    # ------------------------------------------------------------------------------------------------------------------
    # rewards
    # ------------------------------------------------------------------------------------------------------------------
    def _reward_tracking_lin_vel(self):
        return torch.exp(-self.cfg.rewards.lin_vel_scale * torch.sum(torch.square(self.base_lin_vel - self.ref_lin_vel), dim=1))

    def _reward_tracking_ang_vel(self):
        return torch.exp(-self.cfg.rewards.ang_vel_scale * torch.sum(torch.square(self.base_ang_vel - self.ref_ang_vel), dim=1))

    def _reward_tracking_dof_pos(self):
        return torch.exp(-self.cfg.rewards.dof_pos_scale * torch.sum(torch.square(self.dof_pos - self.ref_dof_pos), dim=1))

    def _reward_tracking_gravity(self):
        return torch.exp(-self.cfg.rewards.gravity_scale * torch.sum(torch.square(self.projected_gravity - self.ref_gravity), dim=1))

    def _reward_feet_contact_match(self):
        return torch.mean((self.feet_contact.float() == self.ref_contact).float(), dim=1)
