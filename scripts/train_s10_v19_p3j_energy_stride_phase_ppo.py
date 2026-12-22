#!/usr/bin/env python3
"""
V19 Phase 3j — Gated Low-Heat + Linear-Ramp Wide-Stride + Rough Yaw-Phase PPO
Warm-started from ckpt_v19_p3i_it14.pt (current best zero-jamming base):
  1. Gated Positive Low-Heat Bonus (r_low_heat):
     - Rewards lower copper loss (tau2 < 115 -> 70) ONLY when progress_gate AND genuinely_lifted
       are satisfied, directly incentivizing the low-frequency wide-stride energy sweet spot
       without allowing "no-lift ground-scrubbing" reward hacking.
  2. Linear-Ramp Slow-Cadence + Direct hipx Stride Guidance:
     - Replaces P3i's narrow Gaussian (near-zero gradient at 0.32s) with a steep linear ramp
       starting at 0.30s -> 0.60s plus an instantaneous single-diagonal hold ramp (0.25s -> 0.58s).
     - Baseline-shifted hipx lateral stride bonus ([0.05, 0.18] rad) gated on genuine lift.
  3. D/3 wz± 4-Leg Lift & Yaw-Phase Randomization:
     - Randomizes initial yaw in [-pi, pi] on rough terrain resets so FL/HL practice wz± from
       every ridge orientation and uphill/downhill trough flank (fixing D3ev wz+ FL=5.3mm).
     - Adds min-of-4-legs knee-flexion term (0.5*mean + 0.5*min) on rough wz±.
  4. Preserves Flat zero-tap (10.0*loss_zero), Track/High-speed (12.0*loss_hi), and 4D terr_head (0.45*loss_terr).
"""
import math
import shutil
import time

import torch
import torch.nn as nn
import warp as wp
import mujoco_warp as mjw

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    _quat_rot_inv_t,
)
from train_s10_v19_p2f_equiv_gru import FULL_H, EquivariantV19AC, export_equiv_onnx
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3i_pos_stride_d3wz_ppo import PosStrideD3WzEnv


class EnergyStridePhaseEnv(PosStrideD3WzEnv):
    """PosStrideD3WzEnv + gated low-heat bonus + linear-ramp cadence + rough yaw-phase randomization."""

    def reset_idx(self, idx: torch.Tensor):
        super().reset_idx(idx)
        m = idx.numel()
        if m > 0 and self.H > 0.0:
            qpos = wp.to_torch(self.d_wp.qpos)
            # Randomize initial yaw across [-pi, pi] so all 4 legs see uphill/downhill flanks on wz±
            yaw0 = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.pi
            half = 0.5 * yaw0
            qpos[idx, 3] = torch.cos(half)
            qpos[idx, 4] = 0.0
            qpos[idx, 5] = 0.0
            qpos[idx, 6] = torch.sin(half)
            self.seg_yaw0[idx] = yaw0
            mjw.forward(self.m_wp, self.d_wp)
            self.terr_vec = self.compute_terr_vec(qpos)
            obs_c = self._obs_cur()
            self.obs_hist[idx] = obs_c[idx].unsqueeze(1).expand(-1, self.obs_hist.shape[1], -1)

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

        # 1. Velocity tracking + rough anti-jam penalty
        rough_boost = 1.0 + 0.85 * rough_h.clamp(max=1.0)
        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        jam_deficit = ((0.75 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.035).clamp(max=1.5)
        p_jam = -26.0 * is_rough * is_low_step * jam_deficit

        r_vel_low = (
            12.0 * torch.exp(-((err_win[:, 0] / 0.012) ** 2))
            + 20.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.014) ** 2))
            + 22.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.014) ** 2))
            - 130.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 130.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 100.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            + p_jam
        )
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Drift lock (unchanged for now; deferred to final polish pass)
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

        # 3. Base thermal penalty (kept gentle so it never suppresses leg lift)
        heat_scale = (1.0 - 0.65 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = -0.013 * tau2_acc * heat_scale - 0.016 * ddq * heat_scale - 0.10 * act_rate

        # 4. Positive-Only 3-Tier Lift + D/3 wz± 4-Leg Lift + Linear-Ramp Wide-Stride + Gated Low-Heat!
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)

        target_clr = 0.024 + 0.040 * rough_h       # Flat: 24mm, D/5: 38mm, D/3: 64mm
        excess_cap = 0.036 + 0.074 * rough_h       # Flat: 36mm, D/5: 62mm, D/3: 110mm

        wz_rough_boost = 1.0 + 1.0 * is_pure_wz * is_rough

        d1_only = (d1_air & (~d2_air)).float()
        d2_only = (d2_air & (~d1_air)).float()
        r_pair_min = (10.0 + 14.0 * rough_h) * wz_rough_boost * lift_gate * (
            d1_only * (torch.minimum(clr[:, 0], clr[:, 3]) / target_clr).clamp(max=1.0)
            + d2_only * (torch.minimum(clr[:, 1], clr[:, 2]) / target_clr).clamp(max=1.0)
        )
        r_all4_ema = (8.0 + 16.0 * rough_h) * wz_rough_boost * lift_gate * (
            (self.clr_ema / (0.40 * target_clr.unsqueeze(-1))).clamp(max=1.0).mean(dim=-1)
        )
        min4_clr = self.clr_ema.min(dim=-1).values
        r_min4_ema = (12.0 + 24.0 * rough_h) * wz_rough_boost * lift_gate * (min4_clr / (0.38 * target_clr)).clamp(max=1.0)
        left_clr = 0.5 * (self.clr_ema[:, 0] + self.clr_ema[:, 2])
        r_left_ema = (8.0 + 16.0 * rough_h) * wz_rough_boost * lift_gate * (left_clr / (0.40 * target_clr)).clamp(max=1.0)

        # Rough wz± knee flexion: 50% mean + 50% min-of-4-legs to specifically lift FL/HL
        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        knee_flex = q_cur[:, [2, 6, 10, 14]].abs()
        knee_norm = (knee_flex / 0.25).clamp(max=1.0)
        r_wz_knee = 14.0 * is_pure_wz * is_rough * lift_gate * (
            0.5 * knee_norm.mean(dim=-1) + 0.5 * knee_norm.min(dim=-1).values
        )

        # Positive-only wide lateral stride + linear-ramp slow-cadence + gated low-heat bonus
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)
        genuinely_lifted = ((d1_only + d2_only) > 0.5).float() * (clr.max(dim=-1).values > 0.014).float()

        r_wide_stride = 14.0 * is_pure_vy * progress_gate * genuinely_lifted * (
            (hipx_exc - 0.05).clamp(0.0, 0.13) / 0.13
        )
        cadence_w = 1.0 - 0.50 * rough_h.clamp(max=1.0)
        slow_ramp = (self.prev_gap - 0.30).clamp(0.0, 0.30) / 0.30
        hold_ramp = ((self.since_step - 0.25).clamp(0.0, 0.33) / 0.33) * (self.since_step < 0.75).float()
        r_slow_gap = cadence_w * progress_gate * genuinely_lifted * (14.0 * slow_ramp + 6.0 * hold_ramp)

        # Gated positive low-heat reward (copper loss tau2 < 115 -> 70) ONLY when moving & genuinely lifting
        r_low_heat = 10.0 * is_flat * progress_gate * genuinely_lifted * (
            (115.0 - tau2_acc).clamp(0.0, 45.0) / 45.0
        )

        p_pair_diff = -4.0 * is_flat * (
            d1_only * ((clr[:, 0] - clr[:, 3]).abs() / 0.014).clamp(max=2.0)
            + d2_only * ((clr[:, 1] - clr[:, 2]).abs() / 0.014).clamp(max=2.0)
        )
        p_excess_lift = -3.0 * ((clr - excess_cap.unsqueeze(-1)).clamp(min=0.0) / 0.010).sum(dim=-1)
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_pen = -5.0 * (self.since_step - 1.25).clamp(min=0.0)
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air

        r_gait = is_low_step * (
            r_pair_min + r_all4_ema + r_min4_ema + r_left_ema + r_wz_knee
            + r_wide_stride + r_slow_gap + r_low_heat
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
        return rew, done.float(), fell.float(), tau2_acc, both_air, self.prev_gap, clr.max(dim=-1).values, hipx_exc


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

    print("[V19-P3j] Building 3 EnergyStridePhase envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        EnergyStridePhaseEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=3001),
        EnergyStridePhaseEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=3002),
        EnergyStridePhaseEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=3003),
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

    ac = EquivariantV19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3i_it14.pt"
    ac.load_state_dict(torch.load(init_ckpt, map_location=device), strict=True)
    print(f"[V19-P3j] Warm-started from {init_ckpt.name} (strict=True, low-heat + linear-ramp + rough yaw-phase!)", flush=True)

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.095] * 12 + [0.045] * 4, device=device).log())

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
        {"params": hh_p, "lr": 9.0e-5, "weight_decay": 3.0e-3},
        {"params": act_p, "lr": 9.0e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=7.0e-4, weight_decay=1.0e-4)

    warmup_iters = 2
    n_iters = 20
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3j] Starting Gated Low-Heat + Linear-Ramp Stride + Yaw-Phase PPO ({n_iters} iters x {T} steps)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, n_tot, OBS_DIM, device=device)
        obsh_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, n_tot, 77, device=device)
        vel_buf = torch.zeros(T, n_tot, 3, device=device)
        terr_buf = torch.zeros(T, n_tot, 4, device=device)
        act_buf = torch.zeros(T, n_tot, 16, device=device)
        logp_buf = torch.zeros(T, n_tot, device=device)
        val_buf = torch.zeros(T, n_tot, device=device)
        rew_buf = torch.zeros(T, n_tot, device=device)
        done_buf = torch.zeros(T, n_tot, device=device)
        t2_f, t2_d3, gap_f, hipx_f, clr_f, clr_d3, both_f, fell_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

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
                mean, h_next = ac.actor_net.forward_step(obs_c, h_roll)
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
                hipx = torch.cat([o[7] for o in outs], dim=0)

                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = v; rew_buf[t] = rew; done_buf[t] = done
                t2_f += float(t2[m_flat].mean().item()); t2_d3 += float(t2[m_d3].mean().item())
                gap_f += float(pgap[m_flat].mean().item())
                hipx_f += float(hipx[m_flat].mean().item())
                clr_f += float(clr_max[m_flat].mean().item())
                clr_d3 += float(clr_max[m_d3].mean().item())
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
        approx_kl = 0.0
        for _ep in range(3):
            if kl_stop:
                break
            perm = torch.randperm(n_tot, device=device)
            for mb_i, s in enumerate(range(0, n_tot, bs)):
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
                if (_ep >= 1 or mb_i >= 1) and approx_kl > 0.024:
                    kl_stop = True
                    break

                surr1 = ratio * adv[:, idx]
                surr2 = ratio.clamp(0.86, 1.14) * adv[:, idx]
                loss_pi = -(torch.minimum(surr1, surr2) * vm).sum() / (vm.sum() + 1.0)
                ent = (dist.entropy().sum(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq.detach()], dim=-1)).squeeze(-1)
                loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)

                zm = is_zero_flat[:, idx]
                hm = is_hi[:, idx]
                loss_zero = ((mean_seq - a_zero_ref[:, idx]).pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                loss_hi = ((mean_seq - a_hi_ref[:, idx]).pow(2).mean(dim=-1) * hm).sum() / (hm.sum() + 1.0)
                loss_vel = ((ac.vel_head(z_seq) - vel_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)
                loss_terr = ((ac.terr_head(z_seq) - terr_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                loss_act = (
                    loss_pi
                    - 0.0006 * ent
                    + 10.0 * loss_zero
                    + 12.0 * loss_hi
                    + 0.10 * loss_vel
                    + 0.45 * loss_terr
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
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} gapF={gap_f/T:.2f}s hipxF={hipx_f/T:.3f} "
                f"clr(F/D3)={clr_f/T*1000:4.1f}/{clr_d3/T*1000:4.1f}mm "
                f"bothF={both_f/T*100:4.1f}% kl={approx_kl:.4f} l_hi={loss_hi.item():.4f} l_t={loss_terr.item():.4f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (10, 16, n_iters):
            tag = f"v19_p3j_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_equiv_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P3j] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3j] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
