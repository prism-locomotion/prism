"""Terrain-policy environment: user command (gait, speed, yaw rate) on rough terrain with a frozen skill policy.

gait identity (preserved)  stride clock psi at f_g(v), phases and frequencies of the latent command from the command
                           generator; they reach the skill policy unchanged
motion shape (adapted)     modulation of the latent amplitudes and offsets and a bounded joint residual, both chosen by
                           the terrain policy

Two gait rewards make the executed motion realise the commanded gait:
  contact_template  measured foot contacts against the contact schedule of the commanded gait
  phase_relation    r = m_t * exp(-mean_s d_s^2 / sigma^2), where d_s are the deviations of the two hind-fore phase
                    relations (per-part phase map of the robot's own last H frames) from the gait template of the dog
                    data, and the gate m_t is 1 inside the range seen on the motion data and ood_weight otherwise
"""
import json
import os

import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse, torch_rand_float

from prism import PRISM_ROOT_DIR
from prism.envs.base.legged_robot import LeggedRobot
from prism.envs.skill.latent import LatentCodec
from prism.envs.skill.skill_config import NUM_PROPRIO
from prism.gait.command_generator import CMD_GAIT_ID, load_command_generator
from prism.phase_map.harmonic import wrap
from prism.phase_map.online import OnlinePhaseScorer, torso_signal
from prism.rl.actor_critic import mlp
from prism.utils.math import yaw_quat
from .terrain_config import TerrainCfg, NUM_HEIGHT_POINTS, NUM_PRIV, NUM_CMD_GAITS


class TerrainEnv(LeggedRobot):
    cfg: TerrainCfg

    def __init__(self, cfg: TerrainCfg, sim_params, physics_engine, sim_device, headless):
        self._load_modules(cfg, sim_device)
        c = self.codec.num_channels
        cfg.env.num_actions = 2 * c + 12
        cfg.env.num_observations = NUM_PROPRIO + 3 + NUM_CMD_GAITS + 3 + 2 + 5 * c + cfg.env.num_actions + NUM_HEIGHT_POINTS + NUM_PRIV
        cfg.env.num_privileged_obs = None
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    # ------------------------------------------------------------------------------------------------------------------
    def _load_modules(self, cfg, device):
        self._load_command_modules(cfg, device)
        c = self.codec.num_channels
        self.skill_obs_dim = NUM_PROPRIO + 3 + 5 * c
        self._load_skill_policy(cfg, device)

    def _load_command_modules(self, cfg, device):
        """Latent normalisation, command generator and the contact templates of the command gaits."""
        stats = torch.load(os.path.join(cfg.motion.fld_dir, "statistics.pt"), map_location=device)
        self.codec = LatentCodec(stats, device)
        self.command_generator = load_command_generator(os.path.join(cfg.motion.fld_dir, "command_generator.pt"), device)
        gait_info = json.load(open(os.path.join(cfg.motion.dataset_dir, "gait_info.json")))
        self.command_generator.set_gait_info(gait_info)
        # footfall templates (touchdown phase, duty factor) per command gait; stand = always in contact
        td = torch.zeros(NUM_CMD_GAITS, 4, device=device)
        du = torch.ones(NUM_CMD_GAITS, 4, device=device)
        self.gait_freq_range = torch.zeros(NUM_CMD_GAITS, 2, device=device)
        self.gait_speed_range = torch.zeros(NUM_CMD_GAITS, 2, device=device)
        for g, i in CMD_GAIT_ID.items():
            if g in gait_info["templates"]:
                t = gait_info["templates"][g]
                td[i] = torch.tensor(t["touchdown"])
                du[i] = torch.tensor(t["duty"])
                self.gait_freq_range[i] = torch.tensor(t["freq_range"])
                self.gait_speed_range[i] = torch.tensor(t["speed_range"])
        self.template_td, self.template_duty = td, du

    def _load_skill_policy(self, cfg, device):
        """Frozen skill policy (actor of a checkpoint written by scripts/train.py or scripts/distill_skill.py)."""
        sk = cfg.skill
        if not sk.checkpoint or not os.path.exists(sk.checkpoint):
            raise FileNotFoundError(f"skill checkpoint not found: '{sk.checkpoint}' (use --skill_path)")
        self.skill_policy = mlp(self.skill_obs_dim, list(sk.actor_hidden_dims), 12, sk.activation).to(device)
        ck = torch.load(sk.checkpoint, map_location=device)
        self.skill_policy.load_state_dict({k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")})
        self.skill_policy.eval()
        for p in self.skill_policy.parameters():
            p.requires_grad_(False)
        print(f"[{type(self).__name__}] skill policy {sk.checkpoint}")

    def _init_buffers(self):
        super()._init_buffers()
        n, c = self.num_envs, self.codec.num_channels
        self.gait = torch.zeros(n, dtype=torch.long, device=self.device)
        self.psi = torch.zeros(n, device=self.device)
        self.stride_freq = torch.zeros(n, device=self.device)
        self.base_latent = torch.zeros(n, 4 * c, device=self.device)   # generated latent command
        self.latent_cmd = torch.zeros(n, 4 * c, device=self.device)    # after the shape modulation
        self.shape_mod = torch.zeros(n, 2 * c, device=self.device)
        self.residual = torch.zeros(n, 12, device=self.device)
        self.skill_actions = torch.zeros(n, 12, device=self.device)
        self.joint_actions = torch.zeros(n, 12, device=self.device)
        self.last_joint_actions = torch.zeros(n, 12, device=self.device)
        self.desired_contact = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
        self.contact_tolerance = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
        self.gait_probs = torch.tensor(self.cfg.commands.gait_probs, device=self.device)
        self._resample_commands(torch.arange(n, device=self.device))
        self._update_latent()
        # per-part phase map of the robot's own motion (training signal only)
        p = self.cfg.phase_reward
        path = p.phase_map_path if os.path.isabs(p.phase_map_path) else os.path.join(PRISM_ROOT_DIR, p.phase_map_path)
        self.phase_scorer = OnlinePhaseScorer(path, n, self.dt, self.device)
        self.phase_rew = torch.zeros(n, device=self.device)
        self.phase_err = torch.zeros(n, device=self.device)
        self.phase_valid = torch.zeros(n, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------------------------------------------------------
    # commands and clock
    # ------------------------------------------------------------------------------------------------------------------
    def _resample_commands(self, env_ids):
        n = len(env_ids)
        g = torch.multinomial(self.gait_probs, n, replacement=True)
        lo = self.gait_speed_range[g, 0].clamp(min=self.cfg.commands.speed_clip[0])
        hi = self.gait_speed_range[g, 1].clamp(max=self.cfg.commands.speed_clip[1])
        v = lo + torch.rand(n, device=self.device) * (hi - lo)
        yaw = torch_rand_float(self.cfg.commands.yaw_rate_range[0], self.cfg.commands.yaw_rate_range[1], (n, 1), device=self.device).squeeze(1)
        yaw = torch.where(torch.rand(n, device=self.device) < self.cfg.commands.zero_yaw_prob, torch.zeros_like(yaw), yaw)
        stand = g == CMD_GAIT_ID["stand"]
        v = torch.where(stand, torch.zeros_like(v), v)
        yaw = torch.where(stand, torch.zeros_like(yaw), yaw)
        self.gait[env_ids] = g
        self.commands[env_ids, 0] = v
        self.commands[env_ids, 1] = self.cfg.commands.lateral_speed
        self.commands[env_ids, 2] = yaw
        self._update_stride_frequency(env_ids)

    def set_commands(self, env_ids, gait, v_x, yaw_rate, v_y=0.0):
        """External command interface (evaluation / teleoperation)."""
        self.gait[env_ids] = gait
        self.commands[env_ids, 0] = v_x
        self.commands[env_ids, 1] = v_y
        self.commands[env_ids, 2] = yaw_rate
        self._update_stride_frequency(env_ids)

    def _update_stride_frequency(self, env_ids):
        g = self.gait[env_ids]
        f = self.command_generator.stride_frequency(g, self.commands[env_ids, 0])
        f = torch.minimum(torch.maximum(f, self.gait_freq_range[g, 0]), self.gait_freq_range[g, 1])
        f = torch.where(g == CMD_GAIT_ID["stand"], torch.zeros_like(f), f)
        self.stride_freq[env_ids] = f

    def _advance_clock(self):
        self.psi = torch.remainder(self.psi + self.stride_freq * self.dt, 1.0)

    @torch.no_grad()
    def _update_latent(self):
        self.base_latent[:] = self.command_generator.latent_cmd(self.gait, self.commands[:, :3], self.psi)
        rel = torch.remainder(self.psi.unsqueeze(1) - self.template_td[self.gait], 1.0)
        duty = self.template_duty[self.gait]
        self.desired_contact[:] = rel < duty
        tol = self.cfg.mode.gait_tolerance
        dist = torch.minimum(torch.minimum(rel, (duty - rel).abs()), 1.0 - rel)
        self.contact_tolerance[:] = dist < tol

    # ------------------------------------------------------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------------------------------------------------------
    def _skill_observation(self):
        """Observation of the frozen skill policy for the modulated latent command."""
        return torch.cat([self._proprio_obs(include_lin_vel=self.cfg.env.observe_lin_vel, last_action=self.joint_actions),
                          self.codec.cmd_to_obs(self.latent_cmd)], dim=-1)

    def step(self, actions):
        clip = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip, clip).to(self.device)
        c = self.codec.num_channels
        m = self.cfg.mode
        # action = [amplitude modulation (c), offset modulation (c), joint residual (12)]
        latent = self.base_latent.clone()
        self.shape_mod[:] = self.actions[:, :2 * c].clamp(-m.shape_mod_clip, m.shape_mod_clip)
        self.residual[:] = self.actions[:, 2 * c:].clamp(-m.residual_clip, m.residual_clip)
        latent[:, 2 * c:4 * c] += self.shape_mod          # phases and frequencies (first 2c entries) stay untouched
        self.latent_cmd[:] = latent

        with torch.no_grad():
            self.skill_actions[:] = self.skill_policy(self._skill_observation())
        self.last_joint_actions[:] = self.joint_actions
        self.joint_actions[:] = self.skill_actions + self.residual

        self.render()
        for k in range(self.cfg.control.decimation):
            if self.cfg.domain_rand.action_delay:
                applied = torch.where((self.action_delay_steps > k).unsqueeze(1), self.last_joint_actions, self.joint_actions)
            else:
                applied = self.joint_actions
            self.torques = self._compute_torques(applied).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _post_physics_step_callback(self):
        self._advance_clock()
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0).nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0 and not getattr(self, "fixed_commands", False):
            self._resample_commands(env_ids)
        self._update_latent()
        super()._post_physics_step_callback()
        self._update_phase_relation()

    def check_termination(self):
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0, dim=1)
        self.reset_buf |= self.projected_gravity[:, 2] > self.cfg.termination.gravity_z_threshold
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    def _reset_task(self, env_ids):
        self.joint_actions[env_ids] = 0.0
        self.last_joint_actions[env_ids] = 0.0
        self.skill_actions[env_ids] = 0.0
        self.shape_mod[env_ids] = 0.0
        self.residual[env_ids] = 0.0
        self.psi[env_ids] = torch.rand(len(env_ids), device=self.device)
        if not getattr(self, "fixed_commands", False):
            self._resample_commands(env_ids)
        self.phase_scorer.reset(env_ids)
        self.phase_rew[env_ids] = 0.0
        self.phase_valid[env_ids] = False

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        if self.custom_origins:
            self.root_states[env_ids, :2] += torch_rand_float(-1.0, 1.0, (len(env_ids), 2), device=self.device)
        yaw = torch_rand_float(-torch.pi, torch.pi, (len(env_ids), 1), device=self.device).squeeze(1)
        if getattr(self, "fixed_heading", None) is not None:
            yaw[:] = self.fixed_heading
            self.root_states[env_ids, :2] = self.env_origins[env_ids, :2]
        self.root_states[env_ids, 3:7] = yaw_quat(yaw)
        self.root_states[env_ids, 7:13] = 0.0

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos + torch_rand_float(-0.1, 0.1, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.0

    # ------------------------------------------------------------------------------------------------------------------
    # per-part phase map of the robot's own motion
    # ------------------------------------------------------------------------------------------------------------------
    def _support_frame(self):
        """Normal of the plane through the ground under the four feet (base frame) and the ground heights."""
        feet = self.feet_pos
        ground = self._heights_at(feet.clone())
        A = torch.stack([feet[:, :, 0] - feet[:, :, 0].mean(1, keepdim=True), feet[:, :, 1] - feet[:, :, 1].mean(1, keepdim=True),
                         torch.ones_like(ground)], dim=-1)
        sol = torch.linalg.lstsq(A, ground.unsqueeze(-1)).solution.squeeze(-1)
        n = torch.stack([-sol[:, 0], -sol[:, 1], torch.ones_like(sol[:, 0])], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True)
        return quat_rotate_inverse(self.base_quat, n), ground

    def _update_phase_relation(self):
        n_b, ground = self._support_frame()
        self.phase_scorer.push(self.dof_pos.clone(), self.dof_vel.clone(),
                               torso_signal(self.root_states[:, 2] - ground.mean(1), -n_b[:, :2], self.base_lin_vel, self.base_ang_vel))
        p = self.cfg.phase_reward
        if self.common_step_counter % p.score_every != 0:
            return
        moving = self.gait <= 2
        ready = self.phase_scorer.ready() & moving
        if not ready.any():
            self.phase_rew[:] = 0.0
            self.phase_valid[:] = False
            return
        ids = ready.nonzero().flatten()
        s = self.phase_scorer.score(self.gait[ids], ids)
        # hind-fore phase relations (phi_RL - phi_FL) and (phi_RR - phi_FR) against the gait template; they need no
        # phase reference and are invariant to a time shift of the window
        t = self.phase_scorer.templates[self.gait[ids].clamp(0, 2)]
        ph = s["phase"][:, :4, 0]
        err = torch.stack([wrap(ph[:, 2] - ph[:, 0] - (t[:, 2] - t[:, 0])), wrap(ph[:, 3] - ph[:, 1] - (t[:, 3] - t[:, 1]))], 1)
        err2 = (err ** 2).mean(1)
        gate = torch.where(s["in_dist"], torch.ones_like(err2), torch.full_like(err2, p.ood_weight))
        self.phase_rew[:] = 0.0
        self.phase_err[:] = 0.0
        self.phase_rew[ids] = gate * torch.exp(-err2 / p.sigma ** 2)
        self.phase_err[ids] = err.abs().mean(1)
        self.phase_valid[:] = False
        self.phase_valid[ids] = True

    # ------------------------------------------------------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------------------------------------------------------
    def compute_observations(self):
        proprio = self._proprio_obs(include_lin_vel=self.cfg.env.observe_lin_vel, last_action=self.joint_actions)
        gait_onehot = torch.nn.functional.one_hot(self.gait, NUM_CMD_GAITS).float()
        clock = torch.stack([torch.sin(2 * torch.pi * self.psi), torch.cos(2 * torch.pi * self.psi)], dim=-1)
        heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.0) * self.obs_scales.height_measurements
        priv = torch.cat([self.friction_coeffs, self.added_masses, self.com_offsets, self.push_vel, self.feet_contact.float()], dim=-1)
        obs = torch.cat([proprio, gait_onehot, self.commands[:, :3] * self.commands_scale, clock, self.codec.cmd_to_obs(self.base_latent),
                         self.actions, heights, priv], dim=-1)
        if self.cfg.noise.add_noise:
            obs = obs + (2 * torch.rand_like(obs) - 1) * self.noise_scale_vec
        self.obs_buf = obs
        match = (self.feet_contact == self.desired_contact) | self.contact_tolerance
        moving = self.gait != CMD_GAIT_ID["stand"]
        v = self.phase_valid
        self.extras["tracking"] = {
            "lin_vel_err": torch.mean(torch.abs(self.base_lin_vel[:, 0] - self.commands[:, 0])),
            "yaw_rate_err": torch.mean(torch.abs(self.base_ang_vel[:, 2] - self.commands[:, 2])),
            "contact_match": (match.float().mean(dim=1) * moving).sum() / moving.sum().clamp(min=1),
            "shape_mod_rms": torch.sqrt(torch.mean(self.shape_mod ** 2)),
            "residual_rms": torch.sqrt(torch.mean(self.residual ** 2)),
            "phase_relation_reward": (self.phase_rew * v).sum() / v.sum().clamp(min=1),
            "phase_relation_err": (self.phase_err * v).sum() / v.sum().clamp(min=1),
        }
        if self.cfg.terrain.curriculum:
            self.extras["tracking"]["terrain_level"] = torch.mean(self.terrain_levels.float())

    # ------------------------------------------------------------------------------------------------------------------
    # rewards
    # ------------------------------------------------------------------------------------------------------------------
    def _reward_tracking_lin_vel(self):
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / self.cfg.rewards.tracking_sigma)

    def _reward_contact_template(self):
        match = (self.feet_contact == self.desired_contact) | self.contact_tolerance
        return torch.mean(match.float(), dim=1)

    def _reward_phase_relation(self):
        return self.phase_rew

    def _reward_shape_mod(self):
        return torch.sum(torch.square(self.shape_mod), dim=1)

    def _reward_joint_residual(self):
        return torch.sum(torch.square(self.residual), dim=1)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.joint_actions - self.last_joint_actions), dim=1)
