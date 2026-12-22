#!/usr/bin/env python3
"""
V19 Phase 2f — Exact Mirror-Equivariant GRU-128 (h = [h_L(64), h_R(64)])
  - ONNX I/O unchanged: (obs: [1, 57], h_in: [1, 1, 128]) -> (actions: [1, 16], h_out: [1, 1, 128])
  - Exact L-R Mirror Equivariance:
      h_a, h_b = h_in[..., :64], h_in[..., 64:]
      a1, h_a_out = core(obs, h_a)
      a2, h_b_out = core(mirror_obs(obs), h_b)
      act = 0.5 * (a1 + mirror_act(a2))
      h_out = cat([h_a_out, h_b_out], dim=-1)
  - Zero-Tap Guarantee inside core:
      act = base(obs) + (1 - g) * zero_act_bias + g * gru_res(z)
      h_out = h_raw * (0.85 + 0.15 * g)
  - Supports:
      --stage bc  : 24-round closed-loop DAgger from s10calm + Official (~3.5 min on T4)
      --stage ppo : 26-iter Progress-Gated Slow-Cadence 64-step BPTT PPO (~8.5 min on T4)
"""
import argparse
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
    HIST_LEN, OBS_DIM, HIST_OBS_DIM,
    MIRROR_PERM_16, MIRROR_SIGN_16,
    _quat_rot_inv_t, MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    cmd_envelope, PureFlatWarpEnv,
)
from train_s10_v19_p2_flat_ppo import WHEEL_RADIUS
from train_s10_v19_p2d_slow_clean import SlowCadenceSpacedEnv

HALF_H = 64
FULL_H = 128  # [h_a(64), h_b(64)]


class EquivariantGRUCore(nn.Module):
    def __init__(self, half_h: int = HALF_H):
        super().__init__()
        self.half_h = half_h
        self.base = MLPExpert()
        self.gru = nn.GRU(OBS_DIM + 3, half_h, num_layers=1, batch_first=False)
        self.z_to_h1 = nn.Linear(half_h, 512)
        self.z_to_h2 = nn.Linear(half_h, 256)
        self.z_to_h3 = nn.Linear(half_h, 128)
        self.z_to_act = nn.Linear(half_h, 16)
        self.zero_act_bias = nn.Parameter(torch.zeros(16))
        for lin in (self.z_to_h1, self.z_to_h2, self.z_to_h3, self.z_to_act):
            nn.init.normal_(lin.weight, std=4e-3)
            nn.init.zeros_(lin.bias)

    def _aug(self, obs: torch.Tensor) -> torch.Tensor:
        cmd_amp = torch.tanh(obs[..., 6:9] * 20.0)
        return torch.cat([obs, cmd_amp], dim=-1)

    def step_branch(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        g = cmd_envelope(obs_cur)  # [B, 1]
        z, h_raw = self.gru(self._aug(obs_cur).unsqueeze(0), h_in)
        z = z.squeeze(0)
        h_out = h_raw * (0.85 + 0.15 * g.unsqueeze(0))
        h1 = F.elu(self.base.net[0](obs_cur) + self.z_to_h1(z) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z) * g)
        act = self.base.net[6](h3) + self.z_to_act(z) * g + (1.0 - g) * self.zero_act_bias
        return act, z, h_out

    def seq_branch(self, obs_seq: torch.Tensor, h_init: torch.Tensor):
        z_seq, h_out = self.gru(self._aug(obs_seq), h_init)
        g = cmd_envelope(obs_seq)  # [T, B, 1]
        h1 = F.elu(self.base.net[0](obs_seq) + self.z_to_h1(z_seq) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z_seq) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z_seq) * g)
        act_seq = self.base.net[6](h3) + self.z_to_act(z_seq) * g + (1.0 - g) * self.zero_act_bias
        return act_seq, z_seq, h_out


class EquivariantV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 Actor with standard (1,57)+(1,1,128) ONNX I/O."""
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

    def forward_step(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        ha, hb = h_in[..., :self.half_h].contiguous(), h_in[..., self.half_h:].contiguous()
        a1, z1, ha_out = self.core.step_branch(obs_cur, ha)
        a2, z2, hb_out = self.core.step_branch(self.mirror_obs(obs_cur), hb)
        act = 0.5 * (a1 + self.mirror_act(a2))
        h_out = torch.cat([ha_out, hb_out], dim=-1)
        return act, h_out

    def forward_seq_fused(self, obs_seq: torch.Tensor, h_init: torch.Tensor):
        ha0, hb0 = h_init[..., :self.half_h].contiguous(), h_init[..., self.half_h:].contiguous()
        a1, z1, ha_out = self.core.seq_branch(obs_seq, ha0)
        a2, z2, hb_out = self.core.seq_branch(self.mirror_obs(obs_seq), hb0)
        act_seq = 0.5 * (a1 + self.mirror_act(a2))
        z_seq = torch.cat([z1, z2], dim=-1)  # [T, B, 128]
        h_out = torch.cat([ha_out, hb_out], dim=-1)
        return act_seq, z_seq, h_out


class EquivariantV19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = EquivariantV19Actor(half_h=HALF_H)
        init_stds = torch.tensor([0.08] * 12 + [0.025] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(FULL_H, 3)
        self.terr_head = nn.Linear(FULL_H, 4)

    def get_std(self):
        max_std = torch.tensor([0.13] * 12 + [0.04] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class EquivOnnxWrapper(nn.Module):
    def __init__(self, actor: EquivariantV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_equiv_onnx(actor: EquivariantV19Actor, out_path: Path):
    actor_cpu = EquivariantV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = EquivOnnxWrapper(actor_cpu).eval()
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


class ProgressGatedSlowFlatEnv(SlowCadenceSpacedEnv):
    """NO unconditional r_rest! Strong velocity peak + progress-gated slow-switch reward."""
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
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS).clamp(min=0.0)
        air = (clr > 0.004).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.96 * self.air_ema + 0.04 * air

        self.since_step += 0.02
        switched_to_1 = d1_air & (~d2_air) & (self.last_pair != 1)
        switched_to_2 = d2_air & (~d1_air) & (self.last_pair != 2)
        switched = switched_to_1 | switched_to_2
        cur_gap = self.since_step.clone()
        self.prev_gap = torch.where(switched, cur_gap, self.prev_gap)
        self.last_pair = torch.where(switched_to_1, torch.ones_like(self.last_pair), self.last_pair)
        self.last_pair = torch.where(switched_to_2, torch.full_like(self.last_pair, 2), self.last_pair)
        self.since_step = torch.where(switched, torch.zeros_like(self.since_step), self.since_step)

        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_zero = (cmd_mag < 1e-4).float()
        is_hi = (cmd_mag >= 0.30).float()
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()

        # 1. Dominant Gaussian velocity peak (standing still loses -14/step -> IMPOSSIBLE to freeze!)
        err_win = v_win - self.cmd
        r_vel_low = (
            8.0 * torch.exp(-((err_win[:, 0] / 0.018) ** 2))
            + 14.0 * torch.exp(-((err_win[:, 1] / 0.015) ** 2))
            + 14.0 * torch.exp(-((err_win[:, 2] / 0.015) ** 2))
            - 60.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 60.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 40.0 * err_win[:, 0].pow(2).clamp(max=0.05)
        )
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Tight zero-drift suppression
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(self._yaw(qpos[:, 3:7]) - self.seg_yaw0),
                           torch.cos(self._yaw(qpos[:, 3:7]) - self.seg_yaw0))
        r_drift = (
            -30.0 * is_pure_vy * (dx_seg.pow(2).clamp(max=0.20) + dyaw.pow(2).clamp(max=0.20))
            -20.0 * is_pure_vy * v_inst[:, 0].pow(2).clamp(max=0.05)
            -35.0 * is_pure_wz * (dx_seg.pow(2) + dy_seg.pow(2)).clamp(max=0.20)
            -20.0 * is_pure_wz * (v_inst[:, 0].pow(2) + v_inst[:, 1].pow(2)).clamp(max=0.05)
        )

        # 3. Moderate thermal + smooth leg penalty (never outweighs r_vel_low!)
        r_heat = -0.012 * tau2_acc * (1.0 - 0.7 * is_hi) - 0.018 * ddq * (1.0 - 0.7 * is_hi) - 0.12 * act_rate

        # 4. Progress-gated slow-cadence switch + paired 2/2 lift equality
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        progress_gate = (v_proj / 0.035).clamp(min=0.0, max=1.0)

        sw_f = switched.float()
        r_switch = sw_f * (
            18.0 * progress_gate * ((cur_gap - 0.34) / 0.25).clamp(min=0.0, max=1.0)
            - 10.0 * ((0.36 - cur_gap) / 0.16).clamp(min=0.0, max=1.0)
        )

        clr_n = (clr / 0.020).clamp(max=1.0)
        d1_only = (d1_air & (~d2_air)).float()
        d2_only = (d2_air & (~d1_air)).float()
        r_pair_min = 2.4 * progress_gate * (
            d1_only * torch.minimum(clr_n[:, 0], clr_n[:, 3])
            + d2_only * torch.minimum(clr_n[:, 1], clr_n[:, 2])
        )
        p_pair_diff = -2.5 * (d1_only * (clr_n[:, 0] - clr_n[:, 3]).abs() + d2_only * (clr_n[:, 1] - clr_n[:, 2]).abs())
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_pen = -4.0 * (self.since_step - 1.10).clamp(min=0.0)

        r_gait = is_low_step * (r_switch + r_pair_min + p_pair_diff - 22.0 * both_air - 15.0 * air_imbal + stale_pen)

        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        r_post = -6.0 * (grav_b[:, 0].pow(2) + grav_b[:, 1].pow(2))

        rew = (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + r_heat + r_gait + r_post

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
        return rew, done.float(), fell.float(), tau2_acc, both_air, self.prev_gap


def run_bc(device: torch.device):
    t0 = time.time()
    print("[V19-P2f-BC] Building Pure-Flat 256-world Warp env...", flush=True)
    env = PureFlatWarpEnv(S10_XML, nworld=256, device="cuda", seed=1906)

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    teacher_low = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in teacher_low.parameters():
        p.requires_grad_(False)

    ac = EquivariantV19AC(critic_dim=77).to(device)
    load_official_onnx_into_mlp(ac.actor_net.core.base, OFFICIAL_ONNX)
    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        obs0 = torch.zeros(1, OBS_DIM, device=device)
        obs0[0, 5] = -1.0
        z_diff = teacher_low(obs0.repeat(1, HIST_LEN))[0] - official(obs0)[0]
        ac.actor_net.core.zero_act_bias.copy_(z_diff)

    hh_p, oth_p = [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        (hh_p if "weight_hh" in name else oth_p).append(p)
    opt = torch.optim.AdamW([
        {"params": hh_p, "lr": 1.8e-3, "weight_decay": 3.0e-3},
        {"params": oth_p, "lr": 1.8e-3, "weight_decay": 1.0e-4},
    ])
    n_rounds = 24
    T = 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_rounds, eta_min=2.0e-4)
    h_roll = torch.zeros(1, env.nworld, FULL_H, device=device)

    print(f"[V19-P2f-BC] Starting Equivariant GRU-128 DAgger ({n_rounds} rds x {T} steps)...", flush=True)
    for rd in range(1, n_rounds + 1):
        beta = max(0.0, 1.0 - (rd - 1) / 14.0)
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, env.nworld, OBS_DIM, device=device)
        tgt_buf = torch.zeros(T, env.nworld, 16, device=device)
        vel_buf = torch.zeros(T, env.nworld, 3, device=device)
        done_buf = torch.zeros(T, env.nworld, device=device)
        fells = 0.0

        with torch.no_grad():
            for t in range(T):
                obs_h, obs_c, vel_t = env.get_obs()
                obs_buf[t] = obs_c
                vel_buf[t] = vel_t
                cmd_mag = torch.sqrt((obs_c[:, 6:9] ** 2).sum(dim=-1))
                a_tea = torch.where((cmd_mag >= 0.30).unsqueeze(-1), official(obs_c), teacher_low(obs_h))
                tgt_buf[t] = a_tea
                a_stu, h_roll = ac.actor_net.forward_step(obs_c, h_roll)
                a_exec = torch.where((torch.rand(env.nworld, device=device) < beta).unsqueeze(-1), a_tea, a_stu)
                done, fell = env.step(a_exec)
                done_buf[t] = done
                fells += float(fell.sum().item())
                h_roll = h_roll * (1.0 - done).view(1, env.nworld, 1)

        valid = torch.ones_like(done_buf)
        valid[1:] = (torch.cumsum(done_buf[:-1], dim=0) == 0).float()
        cmd_all = obs_buf[:, :, 6:9]
        is_low = ((cmd_all.abs().sum(dim=-1) >= 1e-4) & (torch.sqrt((cmd_all ** 2).sum(dim=-1)) < 0.25)).float()
        w_step = (1.0 + 1.5 * is_low) * valid

        bs = 64
        bc_sum = 0.0
        for _ep in range(4):
            perm = torch.randperm(env.nworld, device=device)
            for s in range(0, env.nworld, bs):
                idx = perm[s : s + bs]
                pred, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
                loss_bc = ((pred - tgt_buf[:, idx]).pow(2).mean(dim=-1) * w_step[:, idx]).sum() / (w_step[:, idx].sum() + 1.0)
                loss_vel = ((ac.vel_head(z_seq) - vel_buf[:, idx]).pow(2).mean(dim=-1) * valid[:, idx]).sum() / (valid[:, idx].sum() + 1.0)
                loss = loss_bc + 0.05 * loss_vel
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                bc_sum += float(loss_bc.item())
        sched.step()
        if rd % 4 == 0 or rd == 1 or rd == n_rounds:
            print(f"[BC ] rd={rd:02d}/{n_rounds} beta={beta:.2f} bc={bc_sum/(4*(env.nworld//bs)):.5f} fells={int(fells)} t={time.time()-t0:.1f}s", flush=True)

    ckpt_loc = OUT_LOCAL / "ckpt_v19_p2f_bc.pt"
    onnx_loc = OUT_LOCAL / "policy_v19_p2f_bc.onnx"
    torch.save(ac.state_dict(), ckpt_loc)
    export_equiv_onnx(ac.actor_net, onnx_loc)
    shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
    shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
    print(f"[V19-P2f-BC] DONE in {time.time()-t0:.1f}s -> {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)


def run_ppo(device: torch.device):
    t0 = time.time()
    print("[V19-P2f-PPO] Building Progress-Gated Slow-Cadence 256-world Warp env...", flush=True)
    env = ProgressGatedSlowFlatEnv(S10_XML, nworld=256, device="cuda", seed=1907)

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters():
        p.requires_grad_(False)

    ac = EquivariantV19AC(critic_dim=77).to(device)
    ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v19_p2f_bc.pt", map_location=device), strict=True)
    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.08] * 12 + [0.025] * 4, device=device).log())

    hh_p, act_p, crit_p = [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
        elif "weight_hh" in name:
            hh_p.append(p)
        else:
            act_p.append(p)
    opt_act = torch.optim.AdamW([
        {"params": hh_p, "lr": 1.2e-4, "weight_decay": 3.0e-3},
        {"params": act_p, "lr": 1.2e-4, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1.0e-4)

    warmup_iters = 4
    n_iters = 26
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=3.0e-5)
    h_roll = torch.zeros(1, env.nworld, FULL_H, device=device)

    print(f"[V19-P2f-PPO] Starting Equivariant Progress-Gated Slow BPTT PPO ({n_iters} iters x {T} steps)...", flush=True)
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
        t2_sum, both_sum, fell_sum, gap_sum = 0.0, 0.0, 0.0, 0.0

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
                rew, done, fell, t2, b_air, pg = env.step(act)
                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = v; rew_buf[t] = rew; done_buf[t] = done
                t2_sum += float(t2.mean().item()); both_sum += float(b_air.mean().item())
                fell_sum += float(fell.sum().item()); gap_sum += float(pg.mean().item())
                h_roll = h_next * (1.0 - done).view(1, env.nworld, 1)

            _, obs_c, cobs, _ = env.get_state()
            _, h_last = ac.actor_net.forward_step(obs_c, h_roll)
            v_last = ac.critic(torch.cat([cobs, h_last.squeeze(0)], dim=-1)).squeeze(-1)

        adv = torch.zeros(T, env.nworld, device=device)
        last_gae = torch.zeros(env.nworld, device=device)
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
        is_zero = (cmd_mag < 1e-4).float() * valid
        is_hi = (cmd_mag >= 0.30).float() * valid
        with torch.no_grad():
            a_zero_ref = stand_ref(obsh_buf.reshape(-1, HIST_OBS_DIM)).view(T, env.nworld, 16)
            a_hi_ref = official(obs_buf.reshape(-1, OBS_DIM)).view(T, env.nworld, 16)

        bs = 64
        kl_stop = False
        loss_zero = torch.tensor(0.0, device=device)
        loss_hi = torch.tensor(0.0, device=device)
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
                        _, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
                    v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq], dim=-1)).squeeze(-1)
                    loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)
                    opt_crit.zero_grad(set_to_none=True)
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(crit_p, 1.0)
                    opt_crit.step()
                    continue

                mean_seq, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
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
                loss_vel = ((ac.vel_head(z_seq) - vel_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                loss_act = loss_pi - 0.001 * ent + 5.0 * loss_zero + 3.0 * loss_hi + 0.05 * loss_vel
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
                f"t2={t2_sum/T:5.1f} gap={gap_sum/T:.2f}s both={both_sum/T*100:4.1f}% "
                f"kl={approx_kl:.4f} l_z={loss_zero.item():.4f} l_hi={loss_hi.item():.4f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (16, n_iters):
            tag = f"v19_p2f_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_equiv_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P2f-PPO] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P2f-PPO] DONE in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bc", "ppo"], required=True)
    args = ap.parse_args()
    wp.init()
    device = torch.device("cuda")
    torch.manual_seed(1906 if args.stage == "bc" else 1907)
    if args.stage == "bc":
        run_bc(device)
    else:
        run_ppo(device)


if __name__ == "__main__":
    main()
