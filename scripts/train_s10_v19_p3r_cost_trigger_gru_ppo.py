#!/usr/bin/env python3
"""
V19 Phase 3r — Cost-Comparison Event-Triggered Stepping GRU-128 (C_hold vs C_step(terr))
User-approved architecture with 100% identical ONNX I/O ((1,57)+(1,1,128) -> (1,16)+(1,1,128))
and exact L-R Mirror Equivariance:
  1. Built-in L-R invariant heads (kept inside ONNX graph, <5 KB overhead):
     - terr_head_in(h_sym) -> 4D terrain estimate [rough, sx, sy, noncop]
     - c_hold_head(obs_sym, h_sym) -> estimated cost C_hold of holding current stance
       (supervised by real physical holding cost: tau2_norm + vel_err + hipx_strain)
     - c_step_head(terr_inv) -> estimated single-step cost C_step(terr) (learned end-to-end by PPO)
     - in_swing_head(h_sym) -> probability in_swing that a diagonal step is currently in progress
       (supervised by real any_leg_in_air)
  2. GRU-controlled step completion latch:
     - trigger = sigmoid(beta * (C_hold - C_step(terr)))
     - active  = 1 - (1 - trigger) * (1 - in_swing)   # Once step starts (in_swing->1), GRU has 100% control!
     - alpha   = 0.35 + 0.65 * active                 # Slows GRU in stance when C_hold < C_step; 1.0 in swing!
     - h_out   = (1 - alpha) * h_prev + alpha * h_gru
  3. Targeted reward refinements:
     - Separate Flat wz± cadence/lift targets: wz slow-gap ramp 0.42->0.72s (target_clr 14mm, cap 20mm)
       vs vy slow-gap ramp 0.36->0.58s (target_clr 18mm, cap 24mm), Flat win_len=60 (1.20s).
     - D/3 wz± 4-leg balanced lift & anti-jam: extend pair-balance penalty to rough wz± to raise
       FL/HL from 17-19mm -> 25-32mm and eliminate brief ridge-wall snagging, while preserving D/3 vy- & Track.
"""
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
import mujoco_warp as mjw

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    MIRROR_PERM_16, MIRROR_SIGN_16,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    cmd_envelope, _quat_rot_inv_t,
)
from train_s10_v19_p2f_equiv_gru import HALF_H, FULL_H, EquivariantGRUCore
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3q_terrain_cadence_vyminus_ppo import TerrainCadenceVyMinusEnv


class CostTriggeredEquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 Actor with built-in C_hold vs C_step(terr) + in_swing latch."""

    def __init__(self, half_h: int = HALF_H):
        super().__init__()
        self.half_h = half_h
        self.hidden_size = 2 * half_h
        self.core = EquivariantGRUCore(half_h=half_h)
        self.register_buffer("p16", torch.tensor(MIRROR_PERM_16, dtype=torch.long))
        self.register_buffer("s16", torch.tensor(MIRROR_SIGN_16, dtype=torch.float32))
        self.register_buffer("s_ang", torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32))
        self.register_buffer("s_g", torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32))
        self.register_buffer("s_cmd", torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32))

        # Built-in L-R symmetric heads (kept inside ONNX graph!)
        # 1. Terrain head from h_sym = 0.5*(h_a + h_b): [rough, sx, |sy|, noncop]
        self.terr_head_in = nn.Sequential(
            nn.Linear(half_h, 32), nn.ELU(),
            nn.Linear(32, 4),
        )
        # 2. C_hold head: estimates cost of holding current stance from symmetric obs+h features
        self.obs_sym_enc = nn.Linear(OBS_DIM + half_h, 32)
        self.c_hold_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(32, 1),
        )
        # 3. C_step head: estimates single-step cost from terrain estimate (4D)
        self.c_step_head = nn.Sequential(
            nn.Linear(4, 16), nn.ELU(),
            nn.Linear(16, 1),
        )
        # 4. in_swing head: detects if a step is currently underway (GRU completion latch)
        self.in_swing_head = nn.Sequential(
            nn.Linear(half_h, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        # Smooth sharpness beta for sigmoid(beta * (C_hold - C_step))
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.5)))

        # Zero-shock initialization: start with c_step slightly below c_hold so alpha ~ 0.85-0.95 at iter 1
        nn.init.zeros_(self.c_step_head[-1].weight)
        nn.init.constant_(self.c_step_head[-1].bias, 0.35)
        nn.init.normal_(self.c_hold_head[-1].weight, std=0.05)
        nn.init.constant_(self.c_hold_head[-1].bias, 0.80)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            obs[..., 0:3] * self.s_ang,
            obs[..., 3:6] * self.s_g,
            obs[..., 6:9] * self.s_cmd,
            obs[..., 9:25][..., self.p16] * self.s16,
            obs[..., 25:41][..., self.p16] * self.s16,
            obs[..., 41:57][..., self.p16] * self.s16,
        ], dim=-1)

    def mirror_act(self, act: torch.Tensor) -> torch.Tensor:
        return act[..., self.p16] * self.s16

    def _compute_alpha_and_aux(self, obs_cur: torch.Tensor, obs_m: torch.Tensor, ha: torch.Tensor, hb: torch.Tensor):
        # ha, hb: [1, B, 64] -> squeeze to [B, 64]
        ha_s = ha.squeeze(0)
        hb_s = hb.squeeze(0)
        h_sym = 0.5 * (ha_s + hb_s)  # strictly L-R mirror-invariant!

        terr_pred = self.terr_head_in(h_sym)  # [B, 4]
        terr_inv = torch.stack([
            terr_pred[:, 0],
            terr_pred[:, 1],
            terr_pred[:, 2].abs(),
            terr_pred[:, 3],
        ], dim=-1)

        # Strictly L-R invariant C_hold from current obs + hidden state
        e_a = self.obs_sym_enc(torch.cat([obs_cur, ha_s], dim=-1))
        e_b = self.obs_sym_enc(torch.cat([obs_m, hb_s], dim=-1))
        c_hold = F.softplus(self.c_hold_head(0.5 * (e_a + e_b)))  # [B, 1] >= 0

        # Terrain-conditioned single-step cost C_step(terr)
        c_step = F.softplus(self.c_step_head(terr_inv))  # [B, 1] >= 0

        # Step-in-progress latch from GRU state (guarantees full step completion once triggered)
        in_swing_logit = self.in_swing_head(h_sym)  # [B, 1]
        in_swing = torch.sigmoid(in_swing_logit)

        beta = self.log_beta.exp().clamp(0.5, 8.0)
        trigger = torch.sigmoid(beta * (c_hold - c_step))
        # Smooth OR: active = 1 - (1 - trigger) * (1 - in_swing)
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        # On high-speed commands (|cmd| >= 0.25), keep alpha = 1.0 for instant Official tracking
        cmd_mag = torch.sqrt((obs_cur[:, 6:9] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        hi_blend = torch.sigmoid((cmd_mag - 0.25) * 20.0)
        alpha_low = 0.35 + 0.65 * active
        alpha = alpha_low * (1.0 - hi_blend) + 1.0 * hi_blend  # [B, 1] in [0.35, 1.0]
        return alpha, terr_pred, c_hold, c_step, in_swing_logit, active

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor):
        g = cmd_envelope(obs_cur)  # [B, 1]
        h1 = F.elu(self.core.base.net[0](obs_cur) + self.core.z_to_h1(z) * g)
        h2 = F.elu(self.core.base.net[2](h1) + self.core.z_to_h2(z) * g)
        h3 = F.elu(self.core.base.net[4](h2) + self.core.z_to_h3(z) * g)
        act = self.core.base.net[6](h3) + self.core.z_to_act(z) * g + (1.0 - g) * self.core.zero_act_bias
        return act, g

    def forward_step_with_aux(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        ha = h_in[..., :self.half_h].contiguous()
        hb = h_in[..., self.half_h:].contiguous()
        obs_m = self.mirror_obs(obs_cur)

        alpha, terr_pred, c_hold, c_step, in_swing_logit, active = self._compute_alpha_and_aux(obs_cur, obs_m, ha, hb)

        _, ha_raw = self.core.gru(self.core._aug(obs_cur).unsqueeze(0), ha)
        _, hb_raw = self.core.gru(self.core._aug(obs_m).unsqueeze(0), hb)

        a_u = alpha.unsqueeze(0)  # [1, B, 1]
        ha_eff = (1.0 - a_u) * ha + a_u * ha_raw
        hb_eff = (1.0 - a_u) * hb + a_u * hb_raw

        a1, g1 = self._branch_from_z(obs_cur, ha_eff.squeeze(0))
        a2, g2 = self._branch_from_z(obs_m, hb_eff.squeeze(0))
        act = 0.5 * (a1 + self.mirror_act(a2))

        ha_out = ha_eff * (0.85 + 0.15 * g1.unsqueeze(0))
        hb_out = hb_eff * (0.85 + 0.15 * g2.unsqueeze(0))
        h_out = torch.cat([ha_out, hb_out], dim=-1)
        return act, h_out, terr_pred, c_hold, c_step, in_swing_logit, alpha

    def forward_step(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        act, h_out, *_ = self.forward_step_with_aux(obs_cur, h_in)
        return act, h_out

    def forward_seq_with_aux(self, obs_seq: torch.Tensor, h_init: torch.Tensor):
        T, B, _ = obs_seq.shape
        acts, zs, terrs, cholds, csteps, swlogits, alphas = [], [], [], [], [], [], []
        h = h_init
        for t in range(T):
            act, h_next, tp, ch, cs, swl, al = self.forward_step_with_aux(obs_seq[t], h)
            acts.append(act)
            zs.append(h_next.squeeze(0))
            terrs.append(tp)
            cholds.append(ch)
            csteps.append(cs)
            swlogits.append(swl)
            alphas.append(al)
            h = h_next
        return (
            torch.stack(acts, dim=0),
            torch.stack(zs, dim=0),
            h,
            torch.stack(terrs, dim=0),
            torch.stack(cholds, dim=0),
            torch.stack(csteps, dim=0),
            torch.stack(swlogits, dim=0),
            torch.stack(alphas, dim=0),
        )


class CostTriggeredV19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = CostTriggeredEquivV19Actor(half_h=HALF_H)
        init_stds = torch.tensor([0.075] * 12 + [0.035] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(FULL_H, 3)

    def get_std(self):
        max_std = torch.tensor([0.12] * 12 + [0.04] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class CostTriggeredOnnxWrapper(nn.Module):
    def __init__(self, actor: CostTriggeredEquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_cost_triggered_onnx(actor: CostTriggeredEquivV19Actor, out_path: Path):
    actor_cpu = CostTriggeredEquivV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = CostTriggeredOnnxWrapper(actor_cpu).eval()
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, OBS_DIM), torch.zeros(1, 1, FULL_H)),
        str(out_path),
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )


class CostTriggerEnv(TerrainCadenceVyMinusEnv):
    """TerrainCadenceVyMinusEnv with split Flat wz/vy slow-cadence & lift targets, D/3 wz pair balance, and physical C_hold/in_swing targets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Wider 1.20s velocity window on Flat to match slow wz cadence (0.50-0.65s half-period)
        if self.H <= 0.0:
            self.win_len = 60
            self.vel_win = torch.zeros(self.nworld, self.win_len, 3, device=self.device)
            self.win_ptr = 0

    def _sample_commands(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        r = torch.rand(m, device=self.device)
        cmd = torch.zeros(m, 3, device=self.device)
        mag = 0.042 + 0.036 * torch.rand(m, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
        sgn_vy = torch.where(torch.rand(m, device=self.device) < 0.65, -1.0, 1.0)

        if self.H <= 0.0:
            # Flat: zero(14%) + vx(6%) + vy±(34%) + wz±(32%) + mix(4%) + hi(10%)
            m_vx = (r >= 0.14) & (r < 0.20)
            m_vy = (r >= 0.20) & (r < 0.54)
            m_wz = (r >= 0.54) & (r < 0.86)
            m_mix = (r >= 0.86) & (r < 0.90)
            m_hi = r >= 0.90
        else:
            # Rough (D/5 & D/3): zero(4%) + vx(4%) + vy±(50%, 65% vy-) + wz±(42%)
            m_vx = (r >= 0.04) & (r < 0.08)
            m_vy = (r >= 0.08) & (r < 0.58)
            m_wz = r >= 0.58
            m_mix = torch.zeros(m, dtype=torch.bool, device=self.device)
            m_hi = torch.zeros(m, dtype=torch.bool, device=self.device)

        cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
        cmd[m_vy, 1] = mag[m_vy] * sgn_vy[m_vy]
        cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
        if m_mix.any():
            nm = int(m_mix.sum())
            cmd[m_mix, 0] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_mix, 1] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.65, -1.0, 1.0)
        if m_hi.any():
            n_hi = int(m_hi.sum())
            r_h = torch.rand(n_hi, device=self.device)
            hi_c = torch.zeros(n_hi, 3, device=self.device)
            hi_c[r_h < 0.45, 0] = 0.50 + 0.55 * torch.rand(int((r_h < 0.45).sum()), device=self.device)
            m_hy = (r_h >= 0.45) & (r_h < 0.72)
            hi_c[m_hy, 1] = (0.30 + 0.25 * torch.rand(int(m_hy.sum()), device=self.device)) * torch.where(torch.rand(int(m_hy.sum()), device=self.device) < 0.5, 1.0, -1.0)
            m_hw = r_h >= 0.72
            hi_c[m_hw, 2] = (0.50 + 0.55 * torch.rand(int(m_hw.sum()), device=self.device)) * torch.where(torch.rand(int(m_hw.sum()), device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_hi] = hi_c

        self.cmd[idx] = cmd
        self.next_switch[idx] = self.ep_step[idx] + torch.randint(150, 260, (m,), device=self.device)
        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[idx] = qpos[idx, 0:2]
        self.seg_yaw0[idx] = self._yaw(qpos[idx, 3:7])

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
        dq_all = qvel[:, 6:22]
        dq_leg = dq_all[:, ~self.is_wheel]
        dq_wheel = dq_all[:, self.is_wheel]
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

        self.terr_vec = self.compute_terr_vec(qpos)
        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        is_rough = 1.0 - is_flat

        xpos = wp.to_torch(self.d_wp.xpos)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        h_w, sec_w = self.sample_height_and_sec(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_w) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        air_th = torch.where(rough_h < 0.15, 0.005, 0.012).unsqueeze(-1)
        air = (clr > air_th).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        any_air = (d1_air | d2_air).float()
        self.air_ema = 0.95 * self.air_ema + 0.05 * air
        self.clr_ema = 0.95 * self.clr_ema + 0.05 * clr

        self.since_step += 0.02
        switched_to_1 = d1_air & (~d2_air) & (self.last_pair != 1)
        switched_to_2 = d2_air & (~d1_air) & (self.last_pair != 2)
        switched = switched_to_1 | switched_to_2
        self.prev_gap = torch.where(switched, self.since_step, self.prev_gap)
        self.last_pair = torch.where(switched_to_1, torch.ones_like(self.last_pair), self.last_pair)
        self.last_pair = torch.where(switched_to_2, torch.full_like(self.last_pair, 2), self.last_pair)
        self.since_step = torch.where(switched, torch.zeros_like(self.since_step), self.since_step)

        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_zero = (cmd_mag < 1e-4).float()
        is_hi = (cmd_mag >= 0.30).float()
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()

        # Ground-truth physical holding cost target C_hold_tgt & swing target
        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)
        hipy_exc = q_cur[:, [1, 5, 9, 13]].abs().mean(dim=-1)
        err_win = v_win - self.cmd
        vel_err_norm = torch.sqrt(err_win[:, 1].pow(2) + err_win[:, 2].pow(2) + 1e-8)
        c_hold_tgt = (
            ((tau2_acc - 65.0) / 90.0).clamp(0.0, 2.0)
            + 1.5 * (vel_err_norm / 0.05).clamp(0.0, 2.0)
            + 1.2 * (hipx_exc / 0.12).clamp(0.0, 2.0)
        )

        # 1. Velocity tracking + stronger rough anti-jam + rough vx-trough anti-slide
        rough_boost = 1.0 + 0.95 * rough_h.clamp(max=1.0)
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        jam_deficit = ((0.82 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.035).clamp(max=1.5)
        p_jam = -(45.0 * is_rough + 14.0 * is_flat) * is_low_step * jam_deficit
        p_trough_slide = -80.0 * is_rough * is_pure_vy * v_win[:, 0].abs().clamp(max=0.20)

        r_vel_low = (
            12.0 * torch.exp(-((err_win[:, 0] / 0.012) ** 2))
            + 34.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.014) ** 2))
            + 28.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.014) ** 2))
            - 190.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 160.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 100.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            + p_jam
            + p_trough_slide
        )
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Drift lock (unchanged; deferred to final polish pass)
        flat_w = 1.0 - 0.70 * rough_h.clamp(max=1.0)
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(self._yaw(qpos[:, 3:7]) - self.seg_yaw0),
                           torch.cos(self._yaw(qpos[:, 3:7]) - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + (-sy * dxy_w[:, 0] + cy * dxy_w[:, 1]).pow(2) + 1e-8)
        w_roll_mean = dq_wheel.mean(dim=-1).abs()

        r_drift = flat_w * (
            is_zero * (-30.0 * v_win[:, 0].abs().clamp(max=0.15) - 8.0 * dq_wheel.abs().mean(dim=-1).clamp(max=1.0))
            + is_pure_vy * (
                7.0 * torch.exp(-((dx_seg / 0.020) ** 2))
                + 5.0 * torch.exp(-((dyaw / 0.025) ** 2))
                - 45.0 * dx_seg.abs().clamp(max=0.40)
                - 25.0 * dyaw.abs().clamp(max=0.40)
                - 55.0 * v_win[:, 0].abs().clamp(max=0.15)
                - 8.0 * w_roll_mean.clamp(max=1.0)
            )
            + is_pure_wz * (
                10.0 * torch.exp(-((r_xy / 0.020) ** 2))
                - 55.0 * r_xy.clamp(max=0.40)
                - 45.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.20)
                - 8.0 * w_roll_mean.clamp(max=1.0)
            )
        )

        # 3. Base thermal penalty (Flat-focused)
        heat_scale = (1.0 - 0.75 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = -0.022 * tau2_acc * heat_scale - 0.020 * ddq * heat_scale - 0.12 * act_rate

        # 4. Split Flat wz/vy Lift + Cadence Targets + D/3 wz± 4-Leg Balance
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)

        # Flat wz: 14mm (cap 20mm) | Flat vy: 18mm (cap 24mm) | D/3: 64mm (cap 105mm)
        flat_target = 0.018 - 0.004 * is_pure_wz
        flat_cap = 0.024 - 0.004 * is_pure_wz
        target_clr = flat_target + (0.064 - flat_target) * rough_h
        excess_cap = flat_cap + (0.105 - flat_cap) * rough_h

        wz_rough_boost = 1.0 + 1.2 * is_pure_wz * is_rough

        d1_only = (d1_air & (~d2_air)).float()
        d2_only = (d2_air & (~d1_air)).float()
        r_pair_min = (8.0 + 18.0 * rough_h) * wz_rough_boost * lift_gate * (
            d1_only * (torch.minimum(clr[:, 0], clr[:, 3]) / target_clr).clamp(max=1.0)
            + d2_only * (torch.minimum(clr[:, 1], clr[:, 2]) / target_clr).clamp(max=1.0)
        )
        r_all4_ema = (6.0 + 18.0 * rough_h) * wz_rough_boost * lift_gate * (
            (self.clr_ema / (0.40 * target_clr.unsqueeze(-1))).clamp(max=1.0).mean(dim=-1)
        )
        min4_clr = self.clr_ema.min(dim=-1).values
        r_min4_ema = (10.0 + 30.0 * rough_h) * wz_rough_boost * lift_gate * (min4_clr / (0.42 * target_clr)).clamp(max=1.0)
        left_clr = 0.5 * (self.clr_ema[:, 0] + self.clr_ema[:, 2])
        r_left_ema = (6.0 + 20.0 * rough_h) * wz_rough_boost * lift_gate * (left_clr / (0.42 * target_clr)).clamp(max=1.0)

        knee_flex = q_cur[:, [2, 6, 10, 14]].abs()
        knee_norm = (knee_flex / 0.25).clamp(max=1.0)
        r_rough_knee = (16.0 * is_pure_wz + 10.0 * is_pure_vy) * is_rough * lift_gate * (
            0.5 * knee_norm.mean(dim=-1) + 0.5 * knee_norm.min(dim=-1).values
        )

        # Split Flat slow-cadence bonus: wz gets stronger, slower ramp (0.42->0.72s) than vy (0.36->0.58s)!
        genuinely_lifted = ((d1_only + d2_only) > 0.5).float() * (clr.max(dim=-1).values > 0.010).float()

        r_wide_stride = (
            16.0 * is_pure_vy * progress_gate * genuinely_lifted * ((hipx_exc - 0.05).clamp(0.0, 0.14) / 0.14)
            + 12.0 * is_pure_wz * is_flat * progress_gate * genuinely_lifted * (((hipx_exc + hipy_exc) - 0.08).clamp(0.0, 0.16) / 0.16)
        )
        r_slow_gap_vy = 18.0 * is_flat * (1.0 - is_pure_wz) * progress_gate * genuinely_lifted * (
            (self.prev_gap - 0.36).clamp(0.0, 0.22) / 0.22
        )
        r_slow_gap_wz = 24.0 * is_flat * is_pure_wz * progress_gate * genuinely_lifted * (
            (self.prev_gap - 0.42).clamp(0.0, 0.30) / 0.30
        )
        r_low_heat = 24.0 * is_flat * progress_gate * genuinely_lifted * (
            (165.0 - tau2_acc).clamp(0.0, 95.0) / 95.0
        )

        # Pair balance on Flat AND on Rough wz± (fixes D3ev wz- HL=11mm / HR=68mm imbalance!)
        p_pair_diff = -(5.0 * is_flat + 4.0 * is_rough * is_pure_wz) * (
            d1_only * ((clr[:, 0] - clr[:, 3]).abs() / 0.015).clamp(max=2.0)
            + d2_only * ((clr[:, 1] - clr[:, 2]).abs() / 0.015).clamp(max=2.0)
        )
        excess_w = (12.0 * is_pure_wz + 10.0 * (1.0 - is_pure_wz)) * is_flat + 3.5 * is_rough
        p_excess_lift = -excess_w * ((clr - excess_cap.unsqueeze(-1)).clamp(min=0.0) / 0.010).sum(dim=-1)
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_pen = -5.0 * (self.since_step - 1.35).clamp(min=0.0)
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air

        r_gait = is_low_step * (
            r_pair_min + r_all4_ema + r_min4_ema + r_left_ema + r_rough_knee
            + r_wide_stride + r_slow_gap_vy + r_slow_gap_wz + r_low_heat
            + p_pair_diff + p_excess_lift + p_both - 16.0 * air_imbal + stale_pen
        )

        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        r_post = -6.0 * (grav_b[:, 0].pow(2) + grav_b[:, 1].pow(2))

        rew = (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + r_heat + r_gait + r_post

        sw = self.ep_step >= self.next_switch
        if sw.any():
            self._sample_commands(torch.nonzero(sw, as_tuple=False).squeeze(-1))

        g_z = grav_b[:, 2]
        h_base = self.sample_height(qpos[:, 0], qpos[:, 1])
        fell = ((qpos[:, 2] - h_base) < 0.16) | (g_z > -0.35) | torch.isnan(qpos).any(dim=-1)
        rew = torch.where(fell, torch.full_like(rew, -25.0), rew)
        timeout = self.ep_step >= 700
        done = fell | timeout

        obs_cur = self._obs_cur()
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs_cur

        if done.any():
            self.reset_idx(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return rew, done.float(), fell.float(), tau2_acc, both_air, self.prev_gap, clr.max(dim=-1).values, c_hold_tgt, any_air


def main():
    t0 = time.time()
    wp.init()
    device = torch.device("cuda")
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    OUT_DRIVE.mkdir(parents=True, exist_ok=True)
    tdir = OUT_LOCAL / "p3_terrain"
    tdir.mkdir(parents=True, exist_ok=True)

    d5_xml = tdir / "S10_p3_d5_45.xml"
    d3_xml = tdir / "S10_p3_d3_45.xml"
    build_sunk_capsule_45_xml(d5_xml, H_D5, R_D5, P_D5, n_half_ridges=14, tag="d5")
    build_sunk_capsule_45_xml(d3_xml, H_D3, R_D3, P_D3, n_half_ridges=8, tag="d3")

    print("[V19-P3r] Building 3 CostTrigger envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        CostTriggerEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=10001),
        CostTriggerEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=10002),
        CostTriggerEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=10003),
    ]
    n_tot = sum(e.nworld for e in envs)
    s0, s1 = envs[0].nworld, envs[0].nworld + envs[1].nworld
    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
    m_d5 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d5[s0:s1] = True
    m_d3 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d3[s1:] = True

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters():
        p.requires_grad_(False)

    ac = CostTriggeredV19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3q_it15.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    # Load all matching weights from P3q (core GRU, base MLP, critic, vel_head) with strict=False
    missing, unexpected = ac.load_state_dict(sd_old, strict=False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.075] * 12 + [0.035] * 4, device=device).log())
    print(f"[V19-P3r] Warm-started from {init_ckpt.name} (new cost-trigger params: {len(missing)}, dropped: {len(unexpected)})", flush=True)

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    head_kw = ("terr_head_in", "obs_sym_enc", "c_hold_head", "c_step_head", "in_swing_head", "log_beta")
    head_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
        elif any(k in name for k in head_kw):
            head_p.append(p)
        elif "bias_hh" in name:
            bias_p.append(p)
        elif "weight_hh" in name:
            hh_p.append(p)
        else:
            act_p.append(p)

    # Separate optimizer for supervised head pre-warming during warmup_iters
    opt_heads = torch.optim.AdamW(head_p, lr=1.2e-3, weight_decay=1e-4)
    opt_act = torch.optim.AdamW([
        {"params": head_p, "lr": 4.0e-4, "weight_decay": 1.0e-4},
        {"params": hh_p,   "lr": 6.5e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 4.0e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 6.5e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1.0e-4)

    warmup_iters = 2
    n_iters = 14
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r] Starting Cost-Triggered Event Stepping PPO ({n_iters} iters x {T} steps)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, n_tot, OBS_DIM, device=device)
        obsh_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, n_tot, 77, device=device)
        vel_buf = torch.zeros(T, n_tot, 3, device=device)
        terr_buf = torch.zeros(T, n_tot, 4, device=device)
        chold_buf = torch.zeros(T, n_tot, 1, device=device)
        swing_buf = torch.zeros(T, n_tot, 1, device=device)
        act_buf = torch.zeros(T, n_tot, 16, device=device)
        logp_buf = torch.zeros(T, n_tot, device=device)
        val_buf = torch.zeros(T, n_tot, device=device)
        rew_buf = torch.zeros(T, n_tot, device=device)
        done_buf = torch.zeros(T, n_tot, device=device)
        t2_f, t2_d3, gap_f, al_f, al_d3, clr_f, clr_d3, both_f, fell_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        std_cur = ac.get_std().detach()
        with torch.no_grad():
            for t in range(T):
                states = [e.get_state() for e in envs]
                obs_h = torch.cat([s[0] for s in states], dim=0)
                obs_c = torch.cat([s[1] for s in states], dim=0)
                cobs = torch.cat([s[2] for s in states], dim=0)
                vel_t = torch.cat([s[3] for s in states], dim=0)
                tv = torch.cat([s[4] for s in states], dim=0)

                obs_buf[t] = obs_c; obsh_buf[t] = obs_h; cobs_buf[t] = cobs
                vel_buf[t] = vel_t; terr_buf[t] = tv
                mean, h_next, _, _, _, _, alpha = ac.actor_net.forward_step_with_aux(obs_c, h_roll)
                v = ac.critic(torch.cat([cobs, h_next.squeeze(0)], dim=-1)).squeeze(-1)
                dist = torch.distributions.Normal(mean, std_cur)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)

                outs = [
                    envs[0].step(act[:s0]),
                    envs[1].step(act[s0:s1]),
                    envs[2].step(act[s1:]),
                ]
                rew = torch.cat([o[0] for o in outs], dim=0)
                done = torch.cat([o[1] for o in outs], dim=0)
                fell = torch.cat([o[2] for o in outs], dim=0)
                t2 = torch.cat([o[3] for o in outs], dim=0)
                b_air = torch.cat([o[4] for o in outs], dim=0)
                pgap = torch.cat([o[5] for o in outs], dim=0)
                clr_max = torch.cat([o[6] for o in outs], dim=0)
                ch_tgt = torch.cat([o[7] for o in outs], dim=0)
                sw_tgt = torch.cat([o[8] for o in outs], dim=0)

                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = v; rew_buf[t] = rew; done_buf[t] = done
                chold_buf[t, :, 0] = ch_tgt
                swing_buf[t, :, 0] = sw_tgt
                t2_f += float(t2[m_flat].mean().item()); t2_d3 += float(t2[m_d3].mean().item())
                gap_f += float(pgap[m_flat].mean().item())
                al_f += float(alpha[m_flat].mean().item()); al_d3 += float(alpha[m_d3].mean().item())
                clr_f += float(clr_max[m_flat].mean().item()); clr_d3 += float(clr_max[m_d3].mean().item())
                both_f += float(b_air[m_flat].mean().item())
                fell_sum += float(fell.sum().item())
                h_roll = h_next * (1.0 - done).view(1, n_tot, 1)

            states = [e.get_state() for e in envs]
            obs_c = torch.cat([s[1] for s in states], dim=0)
            cobs = torch.cat([s[2] for s in states], dim=0)
            _, h_last = ac.actor_net.forward_step(obs_c, h_roll)
            v_last = ac.critic(torch.cat([cobs, h_last.squeeze(0)], dim=-1)).squeeze(-1)

        adv = torch.zeros(T, n_tot, device=device)
        last_gae = torch.zeros(n_tot, device=device)
        for t in reversed(range(T)):
            next_v = v_last if t == T - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * next_v * mask - val_buf[t]
            last_gae = delta + 0.99 * 0.95 * mask * last_gae
            adv[t] = last_gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        valid = torch.ones_like(done_buf)
        valid[1:] = (torch.cumsum(done_buf[:-1], dim=0) == 0).float()

        cmd_all = obs_buf[:, :, 6:9]
        cmd_mag = torch.sqrt((cmd_all ** 2).sum(dim=-1))
        is_zero_flat = (cmd_mag < 1e-4).float() * valid * m_flat.float().unsqueeze(0)
        is_hi = (cmd_mag >= 0.30).float() * valid
        with torch.no_grad():
            a_zero_ref = stand_ref(obsh_buf.reshape(-1, HIST_OBS_DIM)).view(T, n_tot, 16)
            a_hi_ref = official(obs_buf.reshape(-1, OBS_DIM)).view(T, n_tot, 16)

        bs = 64
        kl_stop = False
        loss_zero = torch.tensor(0.0, device=device)
        loss_hi = torch.tensor(0.0, device=device)
        loss_terr = torch.tensor(0.0, device=device)
        loss_chold = torch.tensor(0.0, device=device)
        loss_swing = torch.tensor(0.0, device=device)
        approx_kl = 0.0
        for _ep in range(3):
            if kl_stop:
                break
            perm = torch.randperm(n_tot, device=device)
            for mb_i, s in enumerate(range(0, n_tot, bs)):
                idx = perm[s : s + bs]
                vm = valid[:, idx]
                if it <= warmup_iters:
                    # Warmup critic AND pre-train built-in terr_head_in, c_hold_head, in_swing_head!
                    _, z_seq, _, tp_seq, ch_seq, _, swl_seq, _ = ac.actor_net.forward_seq_with_aux(obs_buf[:, idx], h_init[:, idx])
                    v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq.detach()], dim=-1)).squeeze(-1)
                    loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)
                    loss_terr = ((tp_seq - terr_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)
                    loss_chold = ((ch_seq - chold_buf[:, idx]).pow(2).squeeze(-1) * vm).sum() / (vm.sum() + 1.0)
                    loss_swing = (F.binary_cross_entropy_with_logits(swl_seq, swing_buf[:, idx], reduction="none").squeeze(-1) * vm).sum() / (vm.sum() + 1.0)
                    opt_crit.zero_grad(set_to_none=True)
                    opt_heads.zero_grad(set_to_none=True)
                    (loss_v + loss_terr + loss_chold + 0.5 * loss_swing).backward()
                    nn.utils.clip_grad_norm_(crit_p, 1.0)
                    nn.utils.clip_grad_norm_(head_p, 1.0)
                    opt_crit.step()
                    opt_heads.step()
                    continue

                mean_seq, z_seq, _, tp_seq, ch_seq, _, swl_seq, _ = ac.actor_net.forward_seq_with_aux(obs_buf[:, idx], h_init[:, idx])
                std = ac.get_std()
                dist = torch.distributions.Normal(mean_seq, std)
                logp_new = dist.log_prob(act_buf[:, idx]).sum(dim=-1)
                log_ratio = (logp_new - logp_buf[:, idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float((((ratio - 1.0) - log_ratio) * vm).sum().item() / (vm.sum().item() + 1.0))
                if (_ep >= 1 or mb_i >= 1) and approx_kl > 0.035:
                    kl_stop = True
                    break

                surr1 = ratio * adv[:, idx]
                surr2 = ratio.clamp(0.88, 1.12) * adv[:, idx]
                loss_pi = -(torch.minimum(surr1, surr2) * vm).sum() / (vm.sum() + 1.0)
                ent = (dist.entropy().sum(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq.detach()], dim=-1)).squeeze(-1)
                loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)

                zm = is_zero_flat[:, idx]
                hm = is_hi[:, idx]
                loss_zero = ((mean_seq - a_zero_ref[:, idx]).pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                loss_hi = ((mean_seq - a_hi_ref[:, idx]).pow(2).mean(dim=-1) * hm).sum() / (hm.sum() + 1.0)
                loss_vel = ((ac.vel_head(z_seq) - vel_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)
                loss_terr = ((tp_seq - terr_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)
                loss_chold = ((ch_seq - chold_buf[:, idx]).pow(2).squeeze(-1) * vm).sum() / (vm.sum() + 1.0)
                loss_swing = (F.binary_cross_entropy_with_logits(swl_seq, swing_buf[:, idx], reduction="none").squeeze(-1) * vm).sum() / (vm.sum() + 1.0)

                loss_act = (
                    loss_pi
                    - 0.0004 * ent
                    + 16.0 * loss_zero
                    + 12.0 * loss_hi
                    + 0.10 * loss_vel
                    + 0.50 * loss_terr
                    + 0.40 * loss_chold
                    + 0.30 * loss_swing
                )
                opt_act.zero_grad(set_to_none=True)
                opt_crit.zero_grad(set_to_none=True)
                (loss_act + 0.5 * loss_v).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt_act.step()
                opt_crit.step()
        if it > warmup_iters:
            sched_act.step()

        if it % 2 == 0 or it == 1 or it == n_iters:
            mode = "WARM" if it <= warmup_iters else "PPO "
            print(
                f"[{mode}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} gapF={gap_f/T:.2f}s al(F/D3)={al_f/T:.2f}/{al_d3/T:.2f} "
                f"clr(F/D3)={clr_f/T*1000:4.1f}/{clr_d3/T*1000:4.1f}mm bothF={both_f/T*100:4.1f}% "
                f"kl={approx_kl:.4f} l_t={loss_terr.item():.3f} l_ch={loss_chold.item():.3f} l_sw={loss_swing.item():.3f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (8, n_iters):
            tag = f"v19_p3r_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_cost_triggered_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P3r] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
