#!/usr/bin/env python3
"""
V19 Phase 2 — Pure-Flat Long-Horizon BPTT Recurrent PPO (Thermal-Minimum Slow Cadence)
  - Warm-starts from Phase 1 checkpoint (ckpt_v19_p1_flat_bc.pt).
  - Removes cmd_envelope hard gate at cmd==0 so GRU learns s10calm's t2~62.5 zero-drift upright stand
    (anchored via L_zero_stand to s10calm + zero-command hidden contraction h0).
  - Long-horizon Truncated BPTT (chunk_len=64 = 1.28 s) with 0.60 s sliding velocity window
    and relaxed stale_t=1.20 s so GRU can discover true lower-frequency thermal-minimum cadence (gap 0.45-0.70 s).
  - Preserves medium/high-speed performance via L_hi_official anchor (test-only benchmark).
"""
import math
import shutil
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    HIST_LEN, OBS_DIM, HIST_OBS_DIM, GRU_HIDDEN,
    ROBOT2POLICY, POLICY2ROBOT,
    DOF_DEFAULT_POLICY_NP, DOF_DEFAULT_ROBOT_NP,
    ACTION_SCALE_ROBOT_NP, KP_BASE_NP, KD_BASE_NP, IS_WHEEL_NP, TAU_LIM_NP,
    _quat_rot_inv_t, MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    build_mirror, mirror_obs_seq, mirror_act_seq,
)

WHEEL_RADIUS = 0.081


class V19P2RecurrentActor(nn.Module):
    """Unified Gate-Free GRU-128 Policy over Frozen Official MLP Base (NO cmd=0 hard gate)."""
    def __init__(self, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.hidden_size = hidden_size
        self.base = MLPExpert()
        self.gru = nn.GRU(OBS_DIM + 3, hidden_size, num_layers=1, batch_first=False)
        self.z_to_h1 = nn.Linear(hidden_size, 512)
        self.z_to_h2 = nn.Linear(hidden_size, 256)
        self.z_to_h3 = nn.Linear(hidden_size, 128)
        self.z_to_act = nn.Linear(hidden_size, 16)

    def _aug(self, obs: torch.Tensor) -> torch.Tensor:
        cmd_amp = torch.tanh(obs[..., 6:9] * 20.0)
        return torch.cat([obs, cmd_amp], dim=-1)

    def forward_step(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        z, h_out = self.gru(self._aug(obs_cur).unsqueeze(0), h_in)
        z = z.squeeze(0)
        h1 = F.elu(self.base.net[0](obs_cur) + self.z_to_h1(z))
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z))
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z))
        act = self.base.net[6](h3) + self.z_to_act(z)
        return act, h_out

    def forward_seq_fused(self, obs_seq: torch.Tensor, h_init: torch.Tensor, h_noise: float = 0.008):
        gru_in = self._aug(obs_seq)
        if h_noise > 0.0:
            h_init = h_init + torch.randn_like(h_init) * h_noise
            gru_in = gru_in + torch.randn_like(gru_in) * (0.5 * h_noise)
        z_seq, h_out = self.gru(gru_in, h_init)
        h1 = F.elu(self.base.net[0](obs_seq) + self.z_to_h1(z_seq))
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z_seq))
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z_seq))
        act_seq = self.base.net[6](h3) + self.z_to_act(z_seq)
        return act_seq, z_seq, h_out


class V19P2ActorCritic(nn.Module):
    def __init__(self, critic_dim: int = 77, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.actor_net = V19P2RecurrentActor(hidden_size=hidden_size)
        init_stds = torch.tensor([0.075] * 12 + [0.025] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + hidden_size, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(hidden_size, 3)
        self.terr_head = nn.Linear(hidden_size, 4)

    def get_std(self):
        max_std = torch.tensor([0.12] * 12 + [0.04] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class V19P2OnnxWrapper(nn.Module):
    def __init__(self, actor: V19P2RecurrentActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_v19p2_onnx(actor: V19P2RecurrentActor, out_path: Path):
    actor_cpu = V19P2RecurrentActor(actor.hidden_size).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = V19P2OnnxWrapper(actor_cpu).eval()
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, OBS_DIM), torch.zeros(1, 1, actor.hidden_size)),
        str(out_path),
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )


class PureFlatSlowCadenceEnv:
    def __init__(self, xml_path: Path, nworld: int = 256, device: str = "cuda", seed: int = 1902):
        self.nworld = nworld
        self.device = torch.device(device)
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_model.opt.timestep = 0.002
        self.base_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.wheel_bids = [
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, nm)
            for nm in ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        ]
        self.wheel_bids_t = torch.tensor(self.wheel_bids, dtype=torch.long, device=self.device)

        self.m_wp = mjw.put_model(self.mj_model)
        self.d_wp = mjw.make_data(self.mj_model, nworld=nworld, nconmax=12288, njmax=48)

        self.r2p = torch.tensor(ROBOT2POLICY, dtype=torch.long, device=self.device)
        self.p2r = torch.tensor(POLICY2ROBOT, dtype=torch.long, device=self.device)
        self.dof_def_pol = torch.tensor(DOF_DEFAULT_POLICY_NP, device=self.device)
        self.dof_def_rob = torch.tensor(DOF_DEFAULT_ROBOT_NP, device=self.device)
        self.act_scale_rob = torch.tensor(ACTION_SCALE_ROBOT_NP, device=self.device)
        self.kp_base = torch.tensor(KP_BASE_NP, device=self.device)
        self.kd_base = torch.tensor(KD_BASE_NP, device=self.device)
        self.is_wheel = torch.tensor(IS_WHEEL_NP, device=self.device)
        self.tau_lim = torch.tensor(TAU_LIM_NP, device=self.device)
        self.grav_vec = torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand(nworld, 3)

        self.cmd = torch.zeros(nworld, 3, device=self.device)
        self.last_act = torch.zeros(nworld, 16, device=self.device)
        self.prev_dq_leg = torch.zeros(nworld, 12, device=self.device)
        self.obs_hist = torch.zeros(nworld, HIST_LEN, OBS_DIM, device=self.device)
        self.ep_step = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.next_switch = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.seg_xy0 = torch.zeros(nworld, 2, device=self.device)
        self.seg_yaw0 = torch.zeros(nworld, device=self.device)

        # 0.60s (30-step) sliding velocity window for smooth slow-cadence velocity tracking
        self.win_len = 30
        self.vel_win = torch.zeros(nworld, self.win_len, 3, device=self.device)
        self.win_ptr = 0

        # Diagonal gait state tracker (relaxed stale_t = 1.20 s = 60 steps)
        self.last_pair = torch.zeros(nworld, dtype=torch.long, device=self.device)  # 0=none, 1=D1, 2=D2
        self.since_step = torch.zeros(nworld, device=self.device)
        self.air_ema = torch.zeros(nworld, 4, device=self.device)

        self._apply_dr(seed)
        self.reset_idx(torch.arange(nworld, device=self.device))

    def _apply_dr(self, seed: int):
        rng = np.random.default_rng(seed)
        m = self.mj_model
        nw = self.nworld
        bid = self.base_id
        ipos_np = np.repeat(m.body_ipos[None, :, :], nw, axis=0).astype(np.float32)
        mass_np = np.repeat(m.body_mass[None, :], nw, axis=0).astype(np.float32)
        fric_np = np.repeat(m.geom_friction[None, :, :], nw, axis=0).astype(np.float32)
        n_nom = nw // 4  # 25% exact nominal S10.xml
        n_dr = nw - n_nom
        nom_ipos = m.body_ipos[bid].astype(np.float32)
        nom_mass = float(m.body_mass[bid])
        ipos_np[n_nom:, bid, 0] = rng.uniform(-0.020, +0.020, size=n_dr).astype(np.float32)
        ipos_np[n_nom:, bid, 1] = rng.uniform(-0.015, +0.068, size=n_dr).astype(np.float32)
        ipos_np[n_nom:, bid, 2] = nom_ipos[2] + rng.uniform(-0.008, +0.008, size=n_dr).astype(np.float32)
        mass_scale = np.ones(nw, dtype=np.float32)
        mass_scale[n_nom:] = rng.uniform(0.93, 1.07, size=n_dr).astype(np.float32)
        mass_np[:, bid] = nom_mass * mass_scale
        fric_scale = np.ones(nw, dtype=np.float32)
        fric_scale[n_nom:] = rng.uniform(0.80, 1.30, size=n_dr).astype(np.float32)
        fric_np[:, :, 0] *= fric_scale[:, None]
        self.m_wp.body_ipos = wp.array(ipos_np, dtype=wp.vec3, device="cuda")
        self.m_wp.body_mass = wp.array(mass_np, dtype=wp.float32, device="cuda")
        self.m_wp.geom_friction = wp.array(fric_np, dtype=wp.vec3, device="cuda")

        kp_s = np.ones((nw, 16), dtype=np.float32)
        kd_s = np.ones((nw, 16), dtype=np.float32)
        kp_s[n_nom:] = rng.uniform(0.94, 1.06, size=(n_dr, 16)).astype(np.float32)
        kd_s[n_nom:] = rng.uniform(0.94, 1.06, size=(n_dr, 16)).astype(np.float32)
        self.kp_world = self.kp_base.unsqueeze(0) * torch.from_numpy(kp_s).to(self.device)
        self.kd_world = self.kd_base.unsqueeze(0) * torch.from_numpy(kd_s).to(self.device)

    def _yaw(self, q: torch.Tensor) -> torch.Tensor:
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _sample_commands(self, ids: torch.Tensor):
        n = ids.numel()
        u = torch.rand(n, device=self.device)
        cmd = torch.zeros(n, 3, device=self.device)
        signs = torch.where(torch.rand(n, 3, device=self.device) < 0.5, -1.0, 1.0)

        # 14% Zero, 10% Low Vx, 30% Low Vy, 30% Low Wz, 6% Low Comb, 10% Med/High
        m_vx = (u >= 0.14) & (u < 0.24)
        m_vy = (u >= 0.24) & (u < 0.54)
        m_wz = (u >= 0.54) & (u < 0.84)
        m_cb = (u >= 0.84) & (u < 0.90)
        m_hi = (u >= 0.90)

        if m_vx.any():
            cmd[m_vx, 0] = signs[m_vx, 0] * torch.empty(int(m_vx.sum()), device=self.device).uniform_(0.03, 0.08)
        if m_vy.any():
            cmd[m_vy, 1] = signs[m_vy, 1] * torch.empty(int(m_vy.sum()), device=self.device).uniform_(0.035, 0.075)
        if m_wz.any():
            cmd[m_wz, 2] = signs[m_wz, 2] * torch.empty(int(m_wz.sum()), device=self.device).uniform_(0.035, 0.075)
        if m_cb.any():
            nc = int(m_cb.sum())
            cmd[m_cb, 1] = signs[m_cb, 1] * torch.empty(nc, device=self.device).uniform_(0.025, 0.06)
            cmd[m_cb, 2] = signs[m_cb, 2] * torch.empty(nc, device=self.device).uniform_(0.025, 0.06)
        if m_hi.any():
            nh = int(m_hi.sum())
            cmd[m_hi, 0] = torch.empty(nh, device=self.device).uniform_(-0.5, 1.0)
            cmd[m_hi, 1] = torch.empty(nh, device=self.device).uniform_(-0.45, 0.45)
            cmd[m_hi, 2] = torch.empty(nh, device=self.device).uniform_(-0.9, 0.9)
            sp = torch.sqrt((cmd[m_hi] ** 2).sum(dim=-1) + 1e-8)
            low_sp = sp < 0.35
            if low_sp.any():
                hi_idx = torch.nonzero(m_hi, as_tuple=False).squeeze(-1)[low_sp]
                cmd[hi_idx, 0] = torch.empty(hi_idx.numel(), device=self.device).uniform_(0.50, 1.00)

        self.cmd[ids] = cmd
        self.next_switch[ids] = self.ep_step[ids] + torch.randint(180, 300, (n,), device=self.device)
        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[ids] = qpos[ids, 0:2]
        self.seg_yaw0[ids] = self._yaw(qpos[ids, 3:7])

    def reset_idx(self, ids: torch.Tensor):
        if ids.numel() == 0:
            return
        n = ids.numel()
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        qpos[ids, 0:2] = 0.0
        qpos[ids, 2] = 0.435
        yaw = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        qpos[ids, 3] = torch.cos(0.5 * yaw)
        qpos[ids, 4] = 0.0
        qpos[ids, 5] = 0.0
        qpos[ids, 6] = torch.sin(0.5 * yaw)
        qpos[ids, 7:23] = self.dof_def_rob.unsqueeze(0) + torch.empty(n, 16, device=self.device).uniform_(-0.015, 0.015)
        qvel[ids] = 0.0
        self.last_act[ids] = 0.0
        self.prev_dq_leg[ids] = 0.0
        self.ep_step[ids] = 0
        self.vel_win[ids] = 0.0
        self.last_pair[ids] = 0
        self.since_step[ids] = 0.0
        self.air_ema[ids] = 0.0
        mjw.forward(self.m_wp, self.d_wp)
        self._sample_commands(ids)
        obs_cur = self._obs_cur()
        self.obs_hist[ids] = obs_cur[ids].unsqueeze(1).expand(-1, HIST_LEN, -1)

    def _obs_cur(self) -> torch.Tensor:
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        obs = torch.zeros(self.nworld, OBS_DIM, device=self.device)
        obs[:, 0:3] = qvel[:, 3:6] * 0.25
        obs[:, 3:6] = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        obs[:, 6:9] = self.cmd
        jp = qpos[:, 7:23][:, self.r2p].clone()
        jp[:, 12:16] = 0.0
        obs[:, 9:25] = jp - self.dof_def_pol.unsqueeze(0)
        obs[:, 25:41] = qvel[:, 6:22][:, self.r2p] * 0.05
        obs[:, 41:57] = self.last_act
        return obs

    def get_state(self):
        obs_cur = self._obs_cur()
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        xpos = wp.to_torch(self.d_wp.xpos)
        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS).clamp(min=0.0)
        v_win = self.vel_win.mean(dim=1)
        vel_tgt = torch.cat([v_b[:, 0:2], qvel[:, 5:6]], dim=-1)
        # Critic obs = 57 + 3 (v_b) + 3 (v_win - cmd) + 4 (clr*10) + 4 (air_ema) + 6 (zero pad for future terr/dr) = 77D
        cobs = torch.cat([
            obs_cur, v_b, v_win - self.cmd, clr * 10.0, self.air_ema,
            torch.zeros(self.nworld, 6, device=self.device)
        ], dim=-1)
        return self.obs_hist.reshape(self.nworld, HIST_OBS_DIM).clone(), obs_cur, cobs, vel_tgt

    def step(self, action: torch.Tensor):
        act_c = action.clamp(-10.0, 10.0)
        tmp = act_c[:, self.p2r] * self.act_scale_rob.unsqueeze(0) + self.dof_def_rob.unsqueeze(0)
        gpos = torch.where(~self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))
        gvel = torch.where(self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))

        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        ctrl = wp.to_torch(self.d_wp.ctrl)
        tau2_acc = torch.zeros(self.nworld, device=self.device)
        for _ in range(10):
            tau = self.kp_world * (gpos - qpos[:, 7:23]) + self.kd_world * (gvel - qvel[:, 6:22])
            tau = torch.clamp(tau, -self.tau_lim.unsqueeze(0), self.tau_lim.unsqueeze(0))
            ctrl.copy_(tau)
            mjw.step(self.m_wp, self.d_wp)
            tau2_acc += torch.sum(tau * tau, dim=-1) * 0.1

        self.ep_step += 1
        dq_leg = qvel[:, 6:22][:, ~self.is_wheel]
        ddq = torch.sqrt(((dq_leg - self.prev_dq_leg) / 0.02).pow(2).mean(dim=-1) + 1e-8)
        self.prev_dq_leg = dq_leg.clone()
        act_rate = (act_c - self.last_act).pow(2).mean(dim=-1)
        self.last_act = act_c.clone()

        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        wz = qvel[:, 5]
        v_inst = torch.stack([v_b[:, 0], v_b[:, 1], wz], dim=-1)
        self.vel_win[:, self.win_ptr, :] = v_inst
        self.win_ptr = (self.win_ptr + 1) % self.win_len
        v_win = self.vel_win.mean(dim=1)

        xpos = wp.to_torch(self.d_wp.xpos)
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS).clamp(min=0.0)  # [N, 4]
        air = (clr > 0.004).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.96 * self.air_ema + 0.04 * air

        # Update diagonal switch timer (seconds)
        self.since_step += 0.02
        switched_to_1 = d1_air & (~d2_air) & (self.last_pair != 1)
        switched_to_2 = d2_air & (~d1_air) & (self.last_pair != 2)
        switched = switched_to_1 | switched_to_2
        self.last_pair = torch.where(switched_to_1, torch.ones_like(self.last_pair), self.last_pair)
        self.last_pair = torch.where(switched_to_2, torch.full_like(self.last_pair, 2), self.last_pair)
        self.since_step = torch.where(switched, torch.zeros_like(self.since_step), self.since_step)

        # Command regime masks
        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_zero = (cmd_mag < 1e-4).float()
        is_hi = (cmd_mag >= 0.30).float()
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()
        is_low_vx = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & (self.cmd[:, 0].abs() > 0.01) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()

        # 1. Velocity tracking (0.60s window for slow-cadence smoothness + light inst)
        err_win = (v_win - self.cmd)
        r_vel_low = (
            3.5 * torch.exp(-((err_win[:, 0] / 0.025) ** 2))
            + 5.0 * torch.exp(-((err_win[:, 1] / 0.018) ** 2))
            + 5.0 * torch.exp(-((err_win[:, 2] / 0.018) ** 2))
            - 22.0 * (err_win[:, 1].pow(2) + err_win[:, 2].pow(2))
            - 10.0 * err_win[:, 0].pow(2)
        )
        r_vel_hi = (
            2.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 2.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 2.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Drift suppression (seg_xy0 in body-aligned frame)
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        r_drift = (
            -8.0 * is_pure_vy * (dx_seg.pow(2).clamp(max=0.25) + (self._yaw(qpos[:, 3:7]) - self.seg_yaw0).pow(2).clamp(max=0.25))
            -10.0 * is_pure_wz * (dx_seg.pow(2) + dy_seg.pow(2)).clamp(max=0.25)
            -12.0 * is_zero * (v_inst.pow(2).sum(dim=-1).clamp(max=0.5) + (dx_seg.pow(2) + dy_seg.pow(2)).clamp(max=0.25))
        )

        # 3. Thermal-minimum heating + smoothness (dominant driver for lower frequency!)
        r_heat = -0.018 * tau2_acc * (1.0 - 0.7 * is_hi) - 0.020 * ddq * (1.0 - 0.7 * is_hi) - 0.15 * act_rate

        # 4. Clean 2/2 diagonal gait with RELAXED cadence (stale_t = 1.20s, NO high-freq bonus!)
        # Gently reward balanced 4-wheel participation and moderate flat clearance (18-24mm) during swing
        clr_clip = clr.clamp(max=0.025) / 0.025  # saturates at 25mm on flat
        # Equal diagonal lift only when strictly single diagonal pair is airborne
        d1_lift = (0.5 * (clr_clip[:, 0] + clr_clip[:, 3])) * (d1_air & (~d2_air)).float()
        d2_lift = (0.5 * (clr_clip[:, 1] + clr_clip[:, 2])) * (d2_air & (~d1_air)).float()
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        # Only nudge a switch if robot has been stale > 1.20 s without stepping on vy/wz
        stale_pen = -3.0 * (self.since_step - 1.20).clamp(min=0.0)
        # Penalize lifting on flat_zero or flat_vx+
        p_idle_air = -12.0 * (is_zero + is_low_vx) * air.sum(dim=-1)

        r_gait = (
            is_low_step * (1.6 * (d1_lift + d2_lift) - 18.0 * both_air - 8.0 * air_imbal + stale_pen)
            + p_idle_air
        )

        # 5. Upright posture
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        r_post = -6.0 * (grav_b[:, 0].pow(2) + grav_b[:, 1].pow(2))

        rew = (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + r_heat + r_gait + r_post

        # Mid-episode command switching
        sw = self.ep_step >= self.next_switch
        if sw.any():
            self._sample_commands(torch.nonzero(sw, as_tuple=False).squeeze(-1))

        g_z = grav_b[:, 2]
        fell = (qpos[:, 2] < 0.16) | (g_z > -0.35) | torch.isnan(qpos).any(dim=-1)
        rew = torch.where(fell, torch.full_like(rew, -25.0), rew)
        timeout = self.ep_step >= 700
        done = fell | timeout

        obs_cur = self._obs_cur()
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs_cur

        if done.any():
            self.reset_idx(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return rew, done.float(), fell.float(), tau2_acc, both_air


def main():
    t0 = time.time()
    wp.init()
    device = torch.device("cuda")
    torch.manual_seed(1902)

    print("[V19-P2] Building Pure-Flat 256-world Slow-Cadence Warp env...", flush=True)
    env = PureFlatSlowCadenceEnv(S10_XML, nworld=256, device="cuda", seed=1902)

    # Load frozen teachers for Zero-Stand (s10calm) and High-Speed (Official) anchors
    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters():
        p.requires_grad_(False)

    # Warm-start V19P2ActorCritic from Phase 1 checkpoint
    ac = V19P2ActorCritic(critic_dim=77, hidden_size=GRU_HIDDEN).to(device)
    p1_sd = torch.load(OUT_DRIVE / "ckpt_v19_p1_flat_bc.pt", map_location=device)
    ac.load_state_dict(p1_sd, strict=True)
    for p in ac.actor_net.base.parameters():
        p.requires_grad_(False)
    print("[V19-P2] Warm-started from ckpt_v19_p1_flat_bc.pt (cmd=0 hard gate removed)!", flush=True)

    # Reset log_std to tight exploration after loading Phase 1 checkpoint
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.075] * 12 + [0.025] * 4, device=device).log())

    hh_params, act_params, crit_params = [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_params.append(p)
        elif "weight_hh" in name:
            hh_params.append(p)
        else:
            act_params.append(p)
    opt_act = torch.optim.AdamW([
        {"params": hh_params, "lr": 1.0e-4, "weight_decay": 3.0e-3},
        {"params": act_params, "lr": 1.0e-4, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_params, lr=6.0e-4, weight_decay=1.0e-4)

    warmup_iters = 4
    n_iters = 24
    T = 64  # 1.28 s Truncated BPTT!
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=3.0e-5)
    p16, s16, s_ang, s_g, s_cmd = build_mirror(device)

    h_roll = torch.zeros(1, env.nworld, GRU_HIDDEN, device=device)

    print(f"[V19-P2] Starting Long-Horizon BPTT Recurrent PPO ({n_iters} iters x {T} steps = 1.28s chunks)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, env.nworld, OBS_DIM, device=device)
        obsh_buf = torch.zeros(T, env.nworld, HIST_OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, env.nworld, 77, device=device)
        vel_buf = torch.zeros(T, env.nworld, 3, device=device)
        act_buf = torch.zeros(T, env.nworld, 16, device=device)
        logp_buf = torch.zeros(T, env.nworld, device=device)
        val_buf = torch.zeros(T, env.nworld, device=device)
        rew_buf = torch.zeros(T, env.nworld, device=device)
        done_buf = torch.zeros(T, env.nworld, device=device)
        t2_sum, both_sum, fell_sum = 0.0, 0.0, 0.0

        std_cur = ac.get_std().detach()
        with torch.no_grad():
            for t in range(T):
                obs_h, obs_c, cobs, vel_t = env.get_state()
                obs_buf[t] = obs_c
                obsh_buf[t] = obs_h
                cobs_buf[t] = cobs
                vel_buf[t] = vel_t

                mean, h_next = ac.actor_net.forward_step(obs_c, h_roll)
                v = ac.critic(torch.cat([cobs, h_next.squeeze(0)], dim=-1)).squeeze(-1)
                dist = torch.distributions.Normal(mean, std_cur)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)

                rew, done, fell, t2, b_air = env.step(act)
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = v
                rew_buf[t] = rew
                done_buf[t] = done
                t2_sum += float(t2.mean().item())
                both_sum += float(b_air.mean().item())
                fell_sum += float(fell.sum().item())
                h_roll = h_next * (1.0 - done).view(1, env.nworld, 1)

            # Bootstrap value
            _, obs_c, cobs, _ = env.get_state()
            _, h_last = ac.actor_net.forward_step(obs_c, h_roll)
            v_last = ac.critic(torch.cat([cobs, h_last.squeeze(0)], dim=-1)).squeeze(-1)

        # GAE
        adv = torch.zeros(T, env.nworld, device=device)
        last_gae = torch.zeros(env.nworld, device=device)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(T)):
            next_v = v_last if t == T - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * next_v * mask - val_buf[t]
            last_gae = delta + gamma * lam * mask * last_gae
            adv[t] = last_gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Valid mask up to first done per chunk (exact fused cuDNN GRU)
        valid = torch.ones_like(done_buf)
        valid[1:] = (torch.cumsum(done_buf[:-1], dim=0) == 0).float()

        # Precompute teacher anchors on zero & high-speed frames
        cmd_all = obs_buf[:, :, 6:9]
        cmd_mag = torch.sqrt((cmd_all ** 2).sum(dim=-1))
        is_zero = (cmd_mag < 1e-4).float() * valid
        is_hi = (cmd_mag >= 0.30).float() * valid
        with torch.no_grad():
            a_zero_ref = stand_ref(obsh_buf.reshape(-1, HIST_OBS_DIM)).view(T, env.nworld, 16)
            a_hi_ref = official(obs_buf.reshape(-1, OBS_DIM)).view(T, env.nworld, 16)

        # PPO update with Critic warm-up (first 4 iters) + KL-guarded fused 64-step BPTT
        bs = 64
        kl_stop = False
        loss_zero = torch.tensor(0.0, device=device)
        loss_hi = torch.tensor(0.0, device=device)
        loss_h0 = torch.tensor(0.0, device=device)
        approx_kl = 0.0
        for _ep in range(3):
            if kl_stop:
                break
            perm = torch.randperm(env.nworld, device=device)
            for s in range(0, env.nworld, bs):
                idx = perm[s : s + bs]
                vm = valid[:, idx]
                if it <= warmup_iters:
                    with torch.no_grad():
                        _, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx], h_noise=0.0)
                    v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq], dim=-1)).squeeze(-1)
                    loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)
                    opt_crit.zero_grad(set_to_none=True)
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(crit_params, 1.0)
                    opt_crit.step()
                    continue

                mean_seq, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx], h_noise=0.0)
                std = ac.get_std()
                dist = torch.distributions.Normal(mean_seq, std)
                logp_new = dist.log_prob(act_buf[:, idx]).sum(dim=-1)
                log_ratio = (logp_new - logp_buf[:, idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float((((ratio - 1.0) - log_ratio) * vm).sum().item() / (vm.sum().item() + 1.0))
                if _ep >= 1 and approx_kl > 0.035:
                    kl_stop = True
                    break

                surr1 = ratio * adv[:, idx]
                surr2 = ratio.clamp(0.85, 1.15) * adv[:, idx]
                loss_pi = -(torch.minimum(surr1, surr2) * vm).sum() / (vm.sum() + 1.0)
                ent = (dist.entropy().sum(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq.detach()], dim=-1)).squeeze(-1)
                loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)

                zm = is_zero[:, idx]
                hm = is_hi[:, idx]
                loss_zero = ((mean_seq - a_zero_ref[:, idx]).pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                loss_hi = ((mean_seq - a_hi_ref[:, idx]).pow(2).mean(dim=-1) * hm).sum() / (hm.sum() + 1.0)

                z_norm2 = (z_seq.pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                z_diff2 = ((z_seq[1:] - z_seq[:-1]).pow(2).mean(dim=-1) * zm[1:]).sum() / (zm[1:].sum() + 1.0)
                loss_h0 = 0.06 * z_norm2 + 0.12 * z_diff2

                obs_m = mirror_obs_seq(obs_buf[:, idx], p16, s16, s_ang, s_g, s_cmd)
                mean_m, _, _ = ac.actor_net.forward_seq_fused(obs_m, torch.zeros_like(h_init[:, idx]), h_noise=0.0)
                sym_tgt = mirror_act_seq(mean_m.detach(), p16, s16)
                loss_sym = ((mean_seq[16:] - sym_tgt[16:]).pow(2).mean(dim=-1) * vm[16:]).sum() / (vm[16:].sum() + 1.0)

                v_est = ac.vel_head(z_seq)
                loss_vel = ((v_est - vel_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                loss_act = (
                    loss_pi - 0.001 * ent
                    + 3.0 * loss_zero + 3.0 * loss_hi
                    + loss_h0 + 0.15 * loss_sym + 0.05 * loss_vel
                )
                opt_act.zero_grad(set_to_none=True)
                opt_crit.zero_grad(set_to_none=True)
                (loss_act + 0.5 * loss_v).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.8)
                opt_act.step()
                opt_crit.step()
        if it > warmup_iters:
            sched_act.step()

        if it % 4 == 0 or it == 1 or it == n_iters:
            mode = "WARM" if it <= warmup_iters else "PPO "
            print(
                f"[{mode}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+.2f} "
                f"t2={t2_sum/T:5.1f} both={both_sum/T*100:4.1f}% kl={approx_kl:.4f} "
                f"l_z={loss_zero.item():.4f} l_hi={loss_hi.item():.4f} h0={loss_h0.item():.5f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (14, n_iters):
            tag = f"v19_p2c_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_v19p2_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P2] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P2] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
