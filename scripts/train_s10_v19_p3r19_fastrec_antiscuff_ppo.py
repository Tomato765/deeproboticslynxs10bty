#!/usr/bin/env python3
"""
V19 Phase 3r19 — Fast 2-3 Cycle Terrain Recovery + Anti-Scuffing Flat Polish PPO

Warm-starts from ckpt_v19_p3r17b_it24.pt (strict=True, identical ONNX I/O & exact 0.00e+00 L-R equivariance)
to solve the two exact remaining refinements without regressing existing wins:
  1. Fast 2-3 Full-Cycle (~2.0-2.8s) Rough -> Flat Recovery (without slowing Flat -> Rough step-up!):
     - Balanced steady terrain weights (Flat=3.0, D/5=3.0, D/3=4.2) keep D/3 tp0 crisp at ~0.80-0.90
       so held-out 1/3 D step-up remains rapid (~15s).
     - Dedicated auxiliary-head mini-epochs (detached from GRU/PPO) ensure zero-lag `terr_inst_head(obs)`
       actually converges to ~0.48 * terr_gt (~+0.42 on D/3, 0.00 on Flat -> instantaneous 50% drop on
       the very first flat step!) while GRU `W_hh` learns fast 0.36s flush via 32% Rough->Flat & 24% Flat->Rough
       h-swaps (supervising tp0, foot_h AND Flat c_hold on swapped worlds!).
     - Smooth 6-iter curriculum moves D/3 cs_target from 0.08 -> Goldilocks 0.48 (Flat 0.82, D/5 0.70, D/3 0.48),
       preventing post-step-down alpha=0.97 / 2.0 Hz overshoot while keeping D/5 & D/3 cadence <= Flat.
  2. Flat Anti-Scuffing (lifting too low + applying lateral force while wheel is grounded):
     - Exact 4-wheel body-frame lateral velocity `v_w_lat` + grounded `dq_hipx` & `tau_hipx` penalty
       strictly on Flat low-speed (`is_flat * is_low_step * curr_prog`), zero interference on Rough/StepBlock.
     - Raises Flat per-leg minimum lift peak floor `20mm -> 24mm` & front-rear lift balance (still capped <46mm,
       strictly below complex terrain 55-95mm), eliminating 6-14mm front-wheel dragging.

Strict boundaries preserved:
  - Wave terrains (D/5 & D/3) train ONLY Y (body X || cylinder axis, yaw in {0, 180} deg) & Z (full 360 deg).
  - Pure-Flat synthetic ramp-pitch anchor preserves ramp symmetry without any wave vx.
  - 1/3 D (54mm) vertical step block is strictly HELD-OUT (test & video only, NEVER trained).
"""
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("WARP_CACHE_DIR", "/tmp/s10_v19_warp_cache")
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import warp as wp
wp.config.kernel_cache_dir = os.environ["WARP_CACHE_DIR"]

import torch
import torch.nn as nn
import torch.nn.functional as F
import mujoco_warp as mjw

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    _quat_rot_inv_t,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
)
from train_s10_v19_p2f_equiv_gru import FULL_H
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3r15_balanced_slow_d3wz_ppo import (
    R_FOOT_S10, K_STRIDE_FLAT, LEG_POL_IDX,
)
from train_s10_v19_p3r16_footh_action_ppo import (
    P3r16V19AC, export_p3r16_onnx, verify_equivariance,
)
from train_s10_v19_p3r18c_clean_polish_ppo import P3r18cEnv

D_FOOT_MIN_P19 = 0.0215
HIPX_ROB_IDX = [0, 4, 8, 12]


class P3r19Env(P3r18cEnv):
    """P3r18cEnv + exact 4-wheel grounded lateral velocity / hipx anti-scuffing & calibrated D/3 cs_target."""

    def __init__(self, *args, **kwargs):
        self._p3r19_ready = False
        super().__init__(*args, **kwargs)
        if self.H <= 0.0:
            self.is_cold_cohort.zero_()
            self.is_cold_cohort[:28] = True  # Preserve P3r17b's crisp 28/96 cold-start cohort
        self.prev_wpos = wp.to_torch(self.d_wp.xpos)[:, self.wheel_bids_t, :].clone()
        self._p3r19_ready = True

    def reset_idx(self, idx: torch.Tensor):
        super().reset_idx(idx)
        if getattr(self, "_p3r19_ready", False) and idx.numel() > 0:
            self.prev_wpos[idx] = wp.to_torch(self.d_wp.xpos)[idx][:, self.wheel_bids_t, :].clone()

    def step(self, action: torch.Tensor):
        act_c = action.clamp(-10.0, 10.0)
        tmp = act_c[:, self.p2r] * self.act_scale_rob.unsqueeze(0) + self.dof_def_rob.unsqueeze(0)
        gpos = torch.where(~self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))
        gvel = torch.where(self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))

        self._cg_gpos.copy_(gpos)
        self._cg_gvel.copy_(gvel)
        self._cg_tau2.zero_()
        for _ in range(10):
            wp.capture_launch(self._cg_graph)
        tau2_acc = self._cg_tau2.clone()

        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        xpos = wp.to_torch(self.d_wp.xpos)

        self.ep_step += 1
        self.seg_steps += 1
        dq_all = qvel[:, 6:22]
        dq_leg = dq_all[:, ~self.is_wheel]
        dq_wheel = dq_all[:, self.is_wheel]
        ddq = torch.sqrt(((dq_leg - self.prev_dq_leg) / 0.02).pow(2).mean(dim=-1) + 1e-8)
        self.prev_dq_leg = dq_leg.clone()
        act_rate = (act_c - self.last_act).pow(2).mean(dim=-1)
        self.last_act = act_c.clone()

        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        wz = qvel[:, 5]
        vz = qvel[:, 2]
        v_inst = torch.stack([v_b[:, 0], v_b[:, 1], wz], dim=-1)
        self.vel_win[:, self.win_ptr, :] = v_inst
        self.win_ptr = (self.win_ptr + 1) % self.win_len
        v_win = self.vel_win.mean(dim=1)

        self.terr_vec = self.compute_terr_vec(qpos)
        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        is_rough = 1.0 - is_flat

        # Exact 4-wheel positions, normal clearance, and body-frame lateral velocity (for anti-scuffing!)
        w_pos = xpos[:, self.wheel_bids_t, :]  # [N, 4, 3]
        w_vel_w = (w_pos - self.prev_wpos) / 0.02
        self.prev_wpos = w_pos.clone()
        q_exp = qpos[:, 3:7].unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4)
        w_vel_b = _quat_rot_inv_t(q_exp, w_vel_w.reshape(-1, 3)).reshape(self.nworld, 4, 3)
        v_w_lat = w_vel_b[:, :, 1].abs().clamp(max=0.60)  # [N, 4] m/s

        wx, wy = w_pos[:, :, 0], w_pos[:, :, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((w_pos[:, :, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        h_rel = (h_exact - h_exact.mean(dim=-1, keepdim=True)) / 0.030

        self.clr_win[:, self.clr_ptr, :] = clr
        self.clr_ptr = (self.clr_ptr + 1) % self.clr_win_len
        win_max_clr = self.clr_win.max(dim=1).values

        air_th = torch.where(rough_h < 0.15, 0.008, 0.012).unsqueeze(-1)
        air = (clr > air_th).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.95 * self.air_ema + 0.05 * air
        self.clr_ema = 0.95 * self.clr_ema + 0.05 * clr

        in_air_14 = (clr > 0.014).float()
        self.leg_air_ema = 0.975 * self.leg_air_ema + 0.025 * in_air_14
        self.leg_air_t = torch.where(clr > 0.012, self.leg_air_t + 0.02, torch.zeros_like(self.leg_air_t))

        clr_max = clr.max(dim=-1).values
        just_stepped_first = (~self.seg_stepped) & (clr_max > 0.015)
        self.first_step_t = torch.where(just_stepped_first, self.seg_steps.float() * 0.02, self.first_step_t)
        self.seg_stepped = self.seg_stepped | just_stepped_first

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
        is_pure_vx = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & (self.cmd[:, 0].abs() > 0.01) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()

        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, HIPX_ROB_IDX].abs().mean(dim=-1)
        dq_hipx = dq_all[:, HIPX_ROB_IDX]
        tau_hipx_abs = (80.0 * (gpos[:, HIPX_ROB_IDX] - qpos[:, 7:23][:, HIPX_ROB_IDX]) - 2.0 * dq_hipx).abs().clamp(max=50.0)

        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        v_foot_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (R_FOOT_S10 * self.cmd[:, 2]).pow(2) + 1e-8)
        d_foot_flat = torch.maximum(torch.full_like(v_foot_cmd, D_FOOT_MIN_P19), K_STRIDE_FLAT * v_foot_cmd)
        d_foot_tgt = d_foot_flat * (1.0 + 0.28 * self.curr_prog * rough_h.clamp(0.0, 1.2))
        v_foot_inst = is_pure_vy * (v_b[:, 1] * cmd_dir_y) + is_pure_wz * (R_FOOT_S10 * wz * cmd_dir_w)

        yaw_now = self._yaw(qpos[:, 3:7])
        dxy_step = qpos[:, 0:2] - self.step_start_xy
        c_st, s_st = torch.cos(self.step_start_yaw), torch.sin(self.step_start_yaw)
        dy_step = (-s_st * dxy_step[:, 0] + c_st * dxy_step[:, 1]) * cmd_dir_y
        dyaw_step = torch.atan2(torch.sin(yaw_now - self.step_start_yaw), torch.cos(yaw_now - self.step_start_yaw)) * cmd_dir_w
        cur_step_d = (is_pure_vy * dy_step + is_pure_wz * (R_FOOT_S10 * dyaw_step)).clamp(-0.02, 0.12)
        self.last_step_d = torch.where(switched, cur_step_d.clamp(min=0.0), self.last_step_d)
        self.step_start_xy = torch.where(switched.unsqueeze(-1), qpos[:, 0:2], self.step_start_xy)
        self.step_start_yaw = torch.where(switched, yaw_now, self.step_start_yaw)

        in_air_any = (clr_max > 0.010).float()
        in_stance = 1.0 - in_air_any
        lag_step_inc = (self.hold_lag + (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * 0.02).clamp(0.0, 0.09)
        self.hold_lag = torch.where(in_air_any > 0.5, self.hold_lag * 0.60, lag_step_inc) * is_low_step

        upd_step_m = (is_low_step > 0.5) & (in_air_any > 0.5)
        self.step_tau2_ema = torch.where(upd_step_m, 0.985 * self.step_tau2_ema + 0.015 * tau2_acc, self.step_tau2_ema)

        # ── 1. Primary Velocity Tracking & Cold-Start Protection ──
        rough_boost = 1.0 + 0.95 * rough_h.clamp(max=1.0)
        is_cold = self.is_cold_cohort.float()
        is_steady = 1.0 - is_cold
        is_onset = (self.seg_steps < 50).float()
        v_proj_inst = v_b[:, 1] * cmd_dir_y + wz * cmd_dir_w
        onset_def = ((0.85 * cmd_step_mag - v_proj_inst).clamp(min=0.0) / 0.028).clamp(max=1.6)
        vel_def = ((0.92 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.024).clamp(max=2.0)
        vel_over_wz = ((v_proj - 1.10 * cmd_step_mag).clamp(min=0.0) / 0.022).clamp(max=1.8)
        vel_over_rough = ((v_proj - 1.15 * cmd_step_mag).clamp(min=0.0) / 0.025).clamp(max=1.6)

        wait_unstepped = ((self.seg_steps - 12).clamp(min=0).float() / 25.0).clamp(max=2.2)
        p_onset_first_step = -(95.0 * is_cold + 45.0 * is_steady) * is_flat * is_low_step * (~self.seg_stepped).float() * wait_unstepped
        r_first_step_bonus = (90.0 * is_cold + 40.0 * is_steady) * is_flat * is_low_step * just_stepped_first.float() * (self.seg_steps <= 35).float()

        r_vel_low = (
            18.0 * torch.exp(-((err_win[:, 0] / 0.011) ** 2))
            + 56.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.012) ** 2))
            + 58.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.010) ** 2))
            - 260.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 280.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 110.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            - 115.0 * is_low_step * vel_def
            - 65.0 * is_flat * is_pure_wz * vel_over_wz
            - 35.0 * is_rough * is_low_step * vel_over_rough
            - 54.0 * is_flat * is_low_step * is_onset * onset_def
            + p_onset_first_step + r_first_step_bonus
        )

        is_hi_vx = ((self.cmd[:, 0].abs() >= 0.30) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        lr_asym = (
            (q_cur[:, 0] + q_cur[:, 4]).abs() + (q_cur[:, 8] + q_cur[:, 12]).abs()
            + (q_cur[:, 1] - q_cur[:, 5]).abs() + (q_cur[:, 9] - q_cur[:, 13]).abs()
            + (q_cur[:, 2] - q_cur[:, 6]).abs() + (q_cur[:, 10] - q_cur[:, 14]).abs()
        ) / 6.0
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
            - 14.0 * is_hi_vx * lr_asym
            - 2.5 * is_hi_vx * dq_leg.abs().mean(dim=-1).clamp(max=3.0)
            - 0.008 * is_hi * (tau2_acc - 220.0).clamp(min=0.0)
        )

        # ── 2. Anti-Parasitic Drift & Gentle Wheel Tidiness (NO hard wheel suppression fighting balance!) ──
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(yaw_now - self.seg_yaw0), torch.cos(yaw_now - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + dy_seg.pow(2) + 1e-8)

        wh_cmd_abs = (act_c[:, 12:16] * 5.0).abs().mean(dim=-1)
        wh_dq_abs = dq_wheel.abs().mean(dim=-1)
        r_wheel_still = (
            is_zero * (-12.0 * wh_dq_abs.clamp(max=1.5) - 8.0 * wh_cmd_abs.clamp(max=1.5))
            + (is_pure_vy + is_pure_wz) * (1.0 * is_flat + 0.40 * is_rough) * (
                -3.5 * wh_dq_abs.clamp(max=1.8) - 2.5 * wh_cmd_abs.clamp(max=1.8)
            )
        )

        r_drift = (
            is_flat * is_zero * (
                -40.0 * (v_win[:, 0].abs() + v_win[:, 1].abs() + v_win[:, 2].abs()).clamp(max=0.20)
                - 30.0 * r_xy.clamp(max=0.30) - 25.0 * dyaw.abs().clamp(max=0.30)
            )
            + is_flat * is_pure_vx * (
                -60.0 * (v_win[:, 1].abs() + v_win[:, 2].abs()).clamp(max=0.20)
                - 35.0 * dy_seg.abs().clamp(max=0.30) - 35.0 * dyaw.abs().clamp(max=0.30)
            )
            + is_pure_vy * (
                is_flat * (
                    9.0 * torch.exp(-((dx_seg / 0.018) ** 2)) + 7.0 * torch.exp(-((dyaw / 0.022) ** 2))
                    - 48.0 * dx_seg.abs().clamp(max=0.40) - 38.0 * dyaw.abs().clamp(max=0.40)
                    - 65.0 * v_win[:, 0].abs().clamp(max=0.18) - 65.0 * v_win[:, 2].abs().clamp(max=0.14)
                )
                + is_rough * (
                    -80.0 * v_win[:, 0].abs().clamp(max=0.22) - 55.0 * v_win[:, 2].abs().clamp(max=0.18)
                    - 25.0 * dx_seg.abs().clamp(max=0.40) - 20.0 * dyaw.abs().clamp(max=0.35)
                )
            )
            + is_pure_wz * (
                is_flat * (
                    10.0 * torch.exp(-((r_xy / 0.020) ** 2)) - 55.0 * r_xy.clamp(max=0.40)
                    - 55.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                )
                + is_rough * (
                    -65.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                    - 30.0 * r_xy.clamp(max=0.40)
                )
            )
        )

        p_vx_ground = is_flat * is_pure_vx * (
            -300.0 * clr.sum(dim=-1) - 20.0 * dq_leg.abs().mean(dim=-1) - 6.0 * q_cur[:, ~self.is_wheel].abs().mean(dim=-1)
        )

        # ── 3. Thermal / Action Smoothness ──
        heat_scale = (1.0 - 0.72 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = (
            -0.020 * tau2_acc * heat_scale
            - 0.032 * ddq * heat_scale
            - (0.18 * (1.0 - is_hi) + 0.12 * is_hi) * act_rate
        )

        # ── 4. Clearance, 4-Leg Lift Balance & SURGICAL FLAT ANTI-SCUFFING ──
        target_gap = (d_foot_tgt / v_foot_cmd.clamp(min=0.008)).clamp(0.45, 1.70)
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        vel_ok = ((v_proj - 0.78 * cmd_step_mag) / (0.18 * cmd_step_mag.clamp(min=0.03))).clamp(0.0, 1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)
        not_hover = (self.leg_air_t <= 0.34).float()
        seg_warm = (self.seg_steps >= 65).float()

        h_frac = (h_exact / 0.054).clamp(0.0, 1.2)
        clr_tgt_i = (0.028 + 0.030 * rough_h.unsqueeze(-1) + 0.016 * h_frac)
        min_peak_i = (0.024 + 0.028 * rough_h.unsqueeze(-1) + 0.014 * h_frac)
        crest_w = 1.0 + 1.5 * h_frac

        r_rel_clr = (24.0 + 52.0 * rough_h) * lift_gate * (
            (crest_w * not_hover * (clr > 0.006).float() * (clr / clr_tgt_i).clamp(0.0, 1.0)).sum(dim=-1)
            / (crest_w.sum(dim=-1) + 1e-4)
        )
        peak_def = (min_peak_i - win_max_clr).clamp(min=0.0) / min_peak_i
        p_peak_floor = -(24.0 * is_flat + 18.0 * is_rough) * seg_warm * (crest_w * peak_def).sum(dim=-1)
        p_rel_skim = -24.0 * is_rough * (
            (crest_w * (clr > 0.008).float() * (0.72 * clr_tgt_i - clr).clamp(min=0.0) / clr_tgt_i).sum(dim=-1)
        )

        # Flat-only surgical anti-scuffing: penalize sideways wheel dragging while grounded/skimming
        # AND applying lateral hipx push/motion while the foot is still planted!
        gnd_m = (1.0 - clr / 0.008).clamp(0.0, 1.0)
        low_skim_m = ((clr >= 0.002) & (clr < 0.015)).float()
        gnd_vlat_mean = (gnd_m * v_w_lat).mean(dim=-1)
        p_scuff_flat = is_flat * is_low_step * self.curr_prog * (
            -95.0 * (gnd_m * (v_w_lat - 0.016).clamp(min=0.0)).sum(dim=-1)
            - 35.0 * (low_skim_m * (v_w_lat - 0.025).clamp(min=0.0)).sum(dim=-1)
            - 14.0 * (gnd_m * (dq_hipx.abs() - 0.08).clamp(min=0.0)).sum(dim=-1)
            - 1.8 * (gnd_m * (tau_hipx_abs - 2.6).clamp(min=0.0)).sum(dim=-1)
        )

        air_floor_flat = (0.22 / (2.0 * target_gap)).clamp(0.09, 0.17)
        air_floor_rough = (0.32 / (2.0 * target_gap)).clamp(0.14, 0.21)
        air_floor = (air_floor_flat * is_flat + air_floor_rough * is_rough).unsqueeze(-1)
        starved_w = (crest_w * (air_floor - self.leg_air_ema).clamp(min=0.0) / air_floor).sum(dim=-1)
        left_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 2]
        right_s = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 3]
        diag1 = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 3]
        diag2 = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 2]
        front_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 1]
        rear_s = self.leg_air_ema[:, 2] + self.leg_air_ema[:, 3]
        p_balance = (
            -(28.0 * is_flat + 48.0 * is_rough) * starved_w
            - 22.0 * is_flat * (front_s - rear_s).abs()
            - 12.0 * is_flat * (left_s - right_s).abs()
            - 26.0 * is_rough * (left_s - right_s).abs()
            - 30.0 * is_rough * (diag1 - diag2).abs()
        )
        p_hover = -95.0 * is_rough * (((self.leg_air_t - 0.30).clamp(min=0.0) / 0.20).sum(dim=-1))
        wz_rev = (-(wz * cmd_dir_w)).clamp(min=0.0) / 0.05
        p_wz_rev = -58.0 * is_rough * is_pure_wz * wz_rev.clamp(max=2.5)

        flat_cap = (0.046 - 0.004 * is_pure_wz).unsqueeze(-1)
        excess_cap = flat_cap + (0.105 - flat_cap) * rough_h.unsqueeze(-1)
        p_excess = (
            -120.0 * is_flat * (clr - flat_cap).clamp(min=0.0).sum(dim=-1)
            - 3.5 * is_rough * ((clr - excess_cap).clamp(min=0.0) / 0.010).sum(dim=-1)
        )
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air
        stale_lim = (1.80 * target_gap).clamp(1.25, 2.90)
        stale_pen = -8.0 * (self.since_step - stale_lim).clamp(min=0.0)

        # ── 5. Steady-State Stride & Calm Stance Pause (STRICTLY gated by vel_ok!) ──
        post_first = self.seg_stepped.float()
        wz_cad_mult = 1.0 + 0.45 * is_pure_wz
        r_stride_flat = is_flat * post_first * (
            52.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.35 * d_foot_tgt)).pow(2))
            - 88.0 * wz_cad_mult * switched.float() * ((0.90 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 105.0 * wz_cad_mult * switched.float() * ((0.88 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 42.0 * wz_cad_mult * vel_ok * in_stance * (self.hold_lag < 0.84 * d_foot_tgt).float() * ((115.0 - tau2_acc).clamp(0.0, 65.0) / 65.0)
        )
        r_stride_rough = is_rough * post_first * self.curr_prog * (
            26.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.40 * d_foot_tgt)).pow(2))
            - 36.0 * wz_cad_mult * switched.float() * ((0.85 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 40.0 * wz_cad_mult * switched.float() * ((0.82 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 18.0 * vel_ok * in_stance * (self.hold_lag < 0.80 * d_foot_tgt).float() * ((165.0 - tau2_acc).clamp(0.0, 80.0) / 80.0)
        )
        r_stride = r_stride_flat + r_stride_rough

        r_gait = is_low_step * (
            r_rel_clr + p_peak_floor + p_rel_skim + p_scuff_flat + p_balance
            + p_hover + p_wz_rev + p_excess + p_both + stale_pen + r_stride
        )

        # ── 6. Body Smoothness, Levelness & Upright Zero-Cmd ──
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        gx, gy = grav_b[:, 0], grav_b[:, 1]
        tilt_sin = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-8))
        tilt_excess = (tilt_sin - 0.025).clamp(min=0.0)
        ang_xy2 = (qvel[:, 3].pow(2) + qvel[:, 4].pow(2)).clamp(max=4.0)
        wxy_norm = torch.sqrt(ang_xy2 + 1e-8)
        vz2 = vz.pow(2).clamp(max=1.0)
        stance_w = is_flat * (1.0 - 0.50 * in_air_any) + is_rough * (1.0 - 0.60 * in_air_any)
        r_level = (1.0 - 0.85 * is_hi) * (
            stance_w * (
                -(115.0 * is_flat + 180.0 * is_rough) * (gx * gx + gy * gy)
                - (30.0 * is_flat + 54.0 * is_rough) * tilt_excess
            )
            - (6.0 * is_flat + 4.5 * is_rough) * ang_xy2
            - (2.0 * is_flat + 1.5 * is_rough) * wxy_norm.clamp(max=1.5)
            - (9.0 * is_flat + 4.5 * is_rough) * vz2
            - (2.0 * is_flat + 1.5 * is_rough) * vz.abs().clamp(max=0.5)
        )
        p_zero_upright = is_flat * is_zero * (
            -45.0 * (hipx_exc - 0.025).clamp(min=0.0)
            - 55.0 * (tilt_sin - 0.020).clamp(min=0.0)
            - 0.015 * (tau2_acc - 62.0).clamp(min=0.0)
        )

        rew = (
            (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + r_wheel_still + p_vx_ground
            + r_heat + r_gait + r_level + p_zero_upright
        )

        # ── 7. Smooth Curriculum Physical C_hold vs C_step (D/3 Goldilocks cs_target = 0.48!) ──
        dt_pred = 0.14
        tilt_rate_out = ((tilt_sin - self.prev_tilt_sin) / 0.02).clamp(0.0, 1.5)
        hipx_rate_out = ((hipx_exc - self.prev_hipx_exc) / 0.02).clamp(0.0, 2.0)
        self.prev_tilt_sin = tilt_sin.clone()
        self.prev_hipx_exc = hipx_exc.clone()

        tilt_pred = (tilt_sin + tilt_rate_out * dt_pred).clamp(0.0, 0.35)
        hipx_pred = (hipx_exc + hipx_rate_out * dt_pred).clamp(0.0, 0.35)
        lag_pred = (self.hold_lag + in_stance * (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * dt_pred).clamp(0.0, 0.09)

        t_hold_exp = (d_foot_tgt / v_foot_cmd.clamp(min=0.008)).clamp(0.35, 1.65)
        dur_mult_step = (t_hold_exp / 0.72).clamp(0.75, 1.75)

        p_excess_step = in_stance * ((tau2_acc - 118.0) / 145.0).clamp(0.0, 1.0)
        s_tilt_step = in_stance * ((tilt_pred - 0.055) / 0.090).clamp(0.0, 1.0)
        s_hip_step = in_stance * ((hipx_pred - 0.075) / 0.120).clamp(0.0, 1.0)
        e_stance_step = dur_mult_step * (0.28 * p_excess_step + 0.18 * s_tilt_step + 0.12 * s_hip_step)

        lag_ratio_pred = (lag_pred / d_foot_tgt.clamp(min=0.012)).clamp(0.0, 1.30)
        ch_flat_step = (e_stance_step + 0.88 * lag_ratio_pred.pow(2.0)).clamp(0.0, 1.0)

        p_excess_z = ((tau2_acc - 62.0) / 135.0).clamp(0.0, 1.0)
        s_tilt_z = ((tilt_pred - 0.020) / 0.075).clamp(0.0, 1.0)
        s_hip_z = ((hipx_pred - 0.030) / 0.095).clamp(0.0, 1.0)
        ch_flat_zero = (2.8 * (0.34 * p_excess_z + 0.30 * s_tilt_z + 0.20 * s_hip_z)).clamp(0.0, 1.0)
        ch_flat_hi = ((tau2_acc - 90.0) / 130.0).clamp(0.75, 1.0)

        ch_flat = (
            is_low_step * ch_flat_step
            + is_zero * ch_flat_zero
            + is_hi * ch_flat_hi
            + (1.0 - is_low_step - is_zero - is_hi).clamp(min=0.0) * (0.25 * p_excess_step)
        )
        ch_rough_old = (0.35 * ((tau2_acc - 56.0) / 135.0).clamp(0.0, 1.0) + 0.25 * s_tilt_z + 0.20 * s_hip_z + 0.45 * lag_ratio_pred.clamp(0.0, 1.2)).clamp(0.55, 1.0)
        p_exc_r = in_stance * ((tau2_acc - 115.0) / 130.0).clamp(0.0, 1.0)
        s_tilt_r = in_stance * ((tilt_pred - 0.042) / 0.080).clamp(0.0, 1.0)
        s_hip_r = in_stance * ((hipx_pred - 0.060) / 0.110).clamp(0.0, 1.0)
        ch_rough_new = (0.22 + dur_mult_step * (0.36 * p_exc_r + 0.34 * s_tilt_r + 0.22 * s_hip_r) + 0.85 * lag_ratio_pred.pow(1.8)).clamp(0.22, 1.0)
        ch_rough = (1.0 - self.curr_prog) * ch_rough_old + self.curr_prog * ch_rough_new
        ch_target = is_flat * ch_flat + is_rough * ch_rough
        ch_weight = torch.where((is_flat > 0.5) & (is_low_step > 0.5) & (self.seg_steps < 15), torch.full_like(ch_target, 18.0), torch.ones_like(ch_target))

        e_step_meas = ((self.step_tau2_ema - 50.0) / 135.0).clamp(0.78, 0.86)
        cs_old = (e_step_meas / (1.0 + 11.0 * rough_h.clamp(0.0, 1.2).pow(1.4))).clamp(0.06, 0.88)
        # Goldilocks D/3 cs_new = ~0.48 (Flat 0.82, D/5 0.70, D/3 0.48): keeps step-up nimble & prevents post-down 2Hz spike!
        cs_new = (e_step_meas * (1.0 - 0.42 * rough_h.clamp(0.0, 1.2))).clamp(0.45, 0.86)
        cs_target = (1.0 - self.curr_prog) * cs_old + self.curr_prog * cs_new

        crisp_th = torch.where(rough_h < 0.15, 0.012, 0.016)
        crisp_swing = (clr_max > crisp_th).float()
        prev_gap_out = self.prev_gap.clone()
        is_upright_ok = ((tilt_sin < 0.032) & (hipx_exc < 0.045)).float()
        first_t_out = self.first_step_t.clone()
        par_v = is_pure_vy * (v_win[:, 0].abs() + v_win[:, 2].abs()) + is_pure_wz * (v_win[:, 0].abs() + v_win[:, 1].abs())
        min_peak_f = win_max_clr.min(dim=-1).values

        self.cold_h_reset.zero_()
        sw = self.ep_step >= self.next_switch
        if sw.any():
            self._sample_commands(torch.nonzero(sw, as_tuple=False).squeeze(-1))

        g_z = grav_b[:, 2]
        h_base = self.sample_height(qpos[:, 0], qpos[:, 1])
        fell = ((qpos[:, 2] - h_base) < 0.16) | (g_z > -0.35) | torch.isnan(qpos).any(dim=-1)
        rew = torch.where(fell, torch.full_like(rew, -25.0), rew)
        if self.H <= 0.0:
            ep_lim = torch.where(self.is_cold_cohort, torch.full_like(self.ep_step, 130), torch.full_like(self.ep_step, 600))
            timeout = self.ep_step >= ep_lim
        else:
            timeout = self.ep_step >= 700
        done = fell | timeout

        obs_cur = self._obs_cur()
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs_cur

        h_reset_mask = (done | self.cold_h_reset).float()
        if done.any():
            self.reset_idx(torch.nonzero(done, as_tuple=False).squeeze(-1))

        return (
            rew, h_reset_mask, fell.float(), tau2_acc, both_air,
            prev_gap_out, first_t_out, ch_target, crisp_swing, h_rel,
            cs_target, is_upright_ok, ch_weight, done.float(),
            gnd_vlat_mean, min_peak_f, par_v, v_proj,
        )


def main():
    t0 = time.time()
    torch.manual_seed(20261221)
    wp.init()
    device = torch.device("cuda")

    d5_xml = OUT_LOCAL / "s10_d5_45_p3r19.xml"
    d3_xml = OUT_LOCAL / "s10_d3_45_p3r19.xml"
    build_sunk_capsule_45_xml(d5_xml, H_D5, R_D5, P_D5, n_half_ridges=14, tag="d5")
    build_sunk_capsule_45_xml(d3_xml, H_D3, R_D3, P_D3, n_half_ridges=8, tag="d3")

    nw_flat, nw_d5, nw_d3 = 96, 64, 96
    envs = [
        P3r19Env(S10_XML, nw_flat, 0.0,  0.0,  1.0,  0,  "Flat", "cuda", seed=29901),
        P3r19Env(d5_xml,  nw_d5,   H_D5, R_D5, P_D5, 14, "D5",   "cuda", seed=29902),
        P3r19Env(d3_xml,  nw_d3,   H_D3, R_D3, P_D3, 8,  "D3",   "cuda", seed=29903),
    ]
    n_tot = sum(e.nworld for e in envs)
    s0, s1 = nw_flat, nw_flat + nw_d5

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device, weights_only=False))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters():
        p.requires_grad_(False)

    ac = P3r16V19AC(critic_dim=77).to(device)
    src_name = os.environ.get("P3R19_INIT", "ckpt_v19_p3r17b_it24.pt")
    ck = torch.load(OUT_DRIVE / src_name, map_location=device, weights_only=False)
    ac.load_state_dict(ck.get("ac", ck), strict=True)
    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    ac.actor_net.core.base.eval()
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.046] * 12 + [0.032] * 4, device=device).log())
    err_a, err_h = verify_equivariance(ac.actor_net, device)
    print(f"[V19-P3r19] Strictly warm-started from {src_name} | equiv_err=({err_a:.1e},{err_h:.1e})", flush=True)

    # Parameter groups: clean LR separation + dedicated aux-only optimizer for fast zero-shock head convergence
    inst_p, head_p, fh_mod_p, ih_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], [], [], []
    aux_only_p = []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic.") or name.startswith("vel_head."):
            crit_p.append(p)
        elif "terr_inst_" in name:
            inst_p.append(p)
            aux_only_p.append(p)
        elif any(k in name for k in ("terr_head_in", "c_hold_head", "chold_enc", "c_step_", "in_swing_head", "swing_enc", "foot_h_head")):
            head_p.append(p)
            aux_only_p.append(p)
        elif any(k in name for k in ("fh_to_", "foot_h_to_act", "log_beta", "logit_alpha_min", "logit_swing_ctr")):
            fh_mod_p.append(p)
        elif "weight_ih" in name or "bias_ih" in name:
            ih_p.append(p)
        elif "weight_hh" in name or "bias_hh" in name:
            hh_p.append(p)
        elif "zero_act_bias" in name:
            bias_p.append(p)
        else:
            act_p.append(p)

    opt_act = torch.optim.AdamW([
        {"params": fh_mod_p, "lr": 1.6e-4, "weight_decay": 1e-4},
        {"params": inst_p,   "lr": 8.0e-4, "weight_decay": 1e-4},
        {"params": head_p,   "lr": 4.2e-4, "weight_decay": 1e-4},
        {"params": ih_p,     "lr": 1.8e-4, "weight_decay": 1e-4},
        {"params": hh_p,     "lr": 6.5e-5, "weight_decay": 1.2e-3},
        {"params": bias_p,   "lr": 2.0e-5, "weight_decay": 0.0},
        {"params": act_p,    "lr": 1.0e-4, "weight_decay": 1e-4},
    ])
    opt_aux = torch.optim.AdamW([
        {"params": inst_p, "lr": 1.4e-3, "weight_decay": 1e-4},
        {"params": head_p, "lr": 5.5e-4, "weight_decay": 1e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=4.5e-4, weight_decay=1e-4)

    n_iters = int(os.environ.get("P3R19_ITERS", "20"))
    T = int(os.environ.get("P3R19_T", "112"))
    tag = os.environ.get("P3R19_TAG", "p3r19")
    save_iters = set(int(x) for x in os.environ.get("P3R19_SAVE", f"8,14,{n_iters}").split(",") if x.strip())
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters, eta_min=1.5e-5)
    sched_aux = torch.optim.lr_scheduler.CosineAnnealingLR(opt_aux, T_max=n_iters, eta_min=1.0e-4)

    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
    m_cold = torch.zeros(n_tot, dtype=torch.bool, device=device); m_cold[:28] = True
    m_steady = torch.zeros(n_tot, dtype=torch.bool, device=device); m_steady[28:s0] = True
    m_d5 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d5[s0:s1] = True
    m_d3 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d3[s1:] = True

    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)
    last_terr_gt = torch.zeros(n_tot, 4, device=device)

    print(f"[V19-{tag}] Starting PPO ({n_iters} iters x {T} steps = {T*0.02:.2f}s/rollout, saves={sorted(save_iters)})...", flush=True)
    for it in range(1, n_iters + 1):
        t_it = time.time()
        prog = min(1.0, (it - 1) / 6.0)  # Smooth 6-iter ramp (0.0 -> 1.0)
        for e in envs:
            e.curr_prog = prog

        # Crisp cross-terrain h-swaps starting at it >= 2 (after it=1 populates D/3 h_roll!)
        sw_r2f = torch.zeros(n_tot, dtype=torch.bool, device=device)
        sw_f2r = torch.zeros(n_tot, dtype=torch.bool, device=device)
        donor_terr = last_terr_gt.clone()
        if it >= 2:
            h_flat_pool = h_roll[:, 28:s0, :].clone()
            t_flat_pool = last_terr_gt[28:s0, :].clone()
            h_d3_pool = h_roll[:, s1:, :].clone()
            t_d3_pool = last_terr_gt[s1:, :].clone()
            f_idx = torch.arange(28, s0, device=device)
            r_idx = torch.arange(s1, n_tot, device=device)
            pick_f = torch.rand(f_idx.numel(), device=device) < 0.32  # 32% of Flat steady worlds start from D/3 h!
            pick_r = torch.rand(r_idx.numel(), device=device) < 0.24  # 24% of D/3 worlds start from Flat h!
            if pick_f.any():
                tf = f_idx[pick_f]
                sd = torch.randint(0, h_d3_pool.shape[1], (tf.numel(),), device=device)
                h_roll[:, tf, :] = h_d3_pool[:, sd, :]
                donor_terr[tf] = t_d3_pool[sd]
                sw_r2f[tf] = True
            if pick_r.any():
                tr = r_idx[pick_r]
                sf = torch.randint(0, h_flat_pool.shape[1], (tr.numel(),), device=device)
                h_roll[:, tr, :] = h_flat_pool[:, sf, :]
                donor_terr[tr] = t_flat_pool[sf]
                sw_f2r[tr] = True
        sw_r2f_act = sw_r2f.clone()
        sw_f2r_act = sw_f2r.clone()
        h_init = h_roll.detach().clone()

        obs_buf = torch.zeros(T, n_tot, OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, n_tot, 77, device=device)
        act_buf = torch.zeros(T, n_tot, 16, device=device)
        logp_buf = torch.zeros(T, n_tot, device=device)
        stds_buf = torch.ones(T, n_tot, 1, device=device)
        rew_buf = torch.zeros(T, n_tot, device=device)
        val_buf = torch.zeros(T, n_tot, device=device)
        done_buf = torch.zeros(T, n_tot, device=device)
        hreset_buf = torch.zeros(T, n_tot, device=device)
        vel_buf = torch.zeros(T, n_tot, 3, device=device)
        terr_buf = torch.zeros(T, n_tot, 4, device=device)
        terr_tgt_buf = torch.zeros(T, n_tot, 4, device=device)
        terr_w_buf = torch.ones(T, n_tot, 1, device=device)
        fh_w_buf = torch.ones(T, n_tot, 1, device=device)
        chold_buf = torch.zeros(T, n_tot, 1, device=device)
        chw_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_w_buf = torch.zeros(T, n_tot, 1, device=device)
        swing_buf = torch.zeros(T, n_tot, 1, device=device)
        footh_buf = torch.zeros(T, n_tot, 4, device=device)
        hobs_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)
        upright_buf = torch.zeros(T, n_tot, device=device)
        h_sym_buf = torch.zeros(T, n_tot, FULL_H // 2, device=device)
        h_ab_buf = torch.zeros(T, n_tot, FULL_H, device=device)

        (t2_f, t2_d3, gap_fvy, gap_fwz, gap_d3vy, gap_d3wz, t1_cold, fell_sum,
         scuff_f, minpk_f, par_f, par_d3, tp_stF, tp_stD3, ti_stF, ti_stD3,
         tp_r2f, tp_f2r, vp_f, vp_d3) = (0.0,) * 20
        n_fvy, n_fwz, n_d3vy, n_d3wz, n_fst, n_r2f, n_f2r = (1e-6,) * 7

        std_roll = ac.get_std().detach()
        with torch.no_grad():
            for t in range(T):
                states = [e.get_state() for e in envs]
                hobs = torch.cat([s[0] for s in states], dim=0)
                obs = torch.cat([s[1] for s in states], dim=0)
                cobs = torch.cat([s[2] for s in states], dim=0)
                vel_t = torch.cat([s[3] for s in states], dim=0)
                terr_gt = torch.cat([s[4] for s in states], dim=0)
                last_terr_gt.copy_(terr_gt)
                std_scale = torch.cat([e.get_std_scale() for e in envs], dim=0).unsqueeze(-1)

                h_ab_buf[t] = h_roll.squeeze(0)
                h_sym_buf[t] = 0.5 * (h_roll[0, :, :FULL_H // 2] + h_roll[0, :, FULL_H // 2:])
                e_ti_log = 0.5 * (ac.actor_net.terr_inst_enc(obs) + ac.actor_net.terr_inst_enc(ac.actor_net.mirror_obs(obs)))
                ti_cur = ac.actor_net.terr_inst_head(e_ti_log)[:, 0]

                mu, h_next, z, _, al, tp, ch, cs, swl, fh = ac.actor_net.forward_step_with_aux(obs, h_roll)
                dist = torch.distributions.Normal(mu, std_roll.unsqueeze(0) * std_scale)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = ac.critic(torch.cat([cobs, z], dim=-1)).squeeze(-1)

                obs_buf[t] = obs; cobs_buf[t] = cobs; hobs_buf[t] = hobs
                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = val; stds_buf[t] = std_scale
                vel_buf[t] = vel_t; terr_buf[t] = terr_gt

                # Crisp 0.36s ramp (18 steps) -> drives total Rough->Flat recovery into 2-3 gait cycles!
                lam = min(1.0, t / 18.0)
                is_sw = (sw_r2f_act | sw_f2r_act).unsqueeze(-1)
                terr_ramp = (1.0 - lam) * donor_terr + lam * terr_gt
                terr_tgt_buf[t] = torch.where(is_sw, terr_ramp, terr_gt)

                # Balanced steady terrain weights (D/3 = 4.2 >= Flat = 3.0 -> crisp ~0.85 D/3 tp0, zero sag!)
                tw = torch.full((n_tot,), 3.0, device=device)
                tw[m_d3] = 4.2
                fw = torch.where(m_flat, torch.full((n_tot,), 2.4, device=device), torch.full((n_tot,), 1.8, device=device))
                if t >= 18:
                    tw = torch.where(sw_r2f_act, torch.full((n_tot,), 8.0, device=device), tw)
                    tw = torch.where(sw_f2r_act, torch.full((n_tot,), 6.5, device=device), tw)
                    fw = torch.where(sw_r2f_act, torch.full((n_tot,), 4.5, device=device), fw)
                terr_w_buf[t] = tw.unsqueeze(-1)
                fh_w_buf[t] = fw.unsqueeze(-1)

                if t >= 45:
                    st_f = m_steady & (~sw_r2f_act)
                    st_d = m_d3 & (~sw_f2r_act)
                    if st_f.any():
                        tp_stF += tp[st_f, 0].mean().item()
                        ti_stF += ti_cur[st_f].mean().item()
                    if st_d.any():
                        tp_stD3 += tp[st_d, 0].mean().item()
                        ti_stD3 += ti_cur[st_d].mean().item()
                    if sw_r2f_act.any(): tp_r2f += tp[sw_r2f_act, 0].mean().item(); n_r2f += 1.0
                    if sw_f2r_act.any(): tp_f2r += tp[sw_f2r_act, 0].mean().item(); n_f2r += 1.0

                outs = [
                    envs[0].step(act[:s0]),
                    envs[1].step(act[s0:s1]),
                    envs[2].step(act[s1:]),
                ]
                rew = torch.cat([o[0] for o in outs], dim=0)
                hreset = torch.cat([o[1] for o in outs], dim=0)
                fell = torch.cat([o[2] for o in outs], dim=0)
                t2 = torch.cat([o[3] for o in outs], dim=0)
                pgap = torch.cat([o[5] for o in outs], dim=0)
                first_t = torch.cat([o[6] for o in outs], dim=0)
                ch_t = torch.cat([o[7] for o in outs], dim=0)
                sw_t = torch.cat([o[8] for o in outs], dim=0)
                h_rel = torch.cat([o[9] for o in outs], dim=0)
                cs_t = torch.cat([o[10] for o in outs], dim=0)
                up_ok = torch.cat([o[11] for o in outs], dim=0)
                ch_w = torch.cat([o[12] for o in outs], dim=0)
                done = torch.cat([o[13] for o in outs], dim=0)
                gvlat = torch.cat([o[14] for o in outs], dim=0)
                minpk = torch.cat([o[15] for o in outs], dim=0)
                parv = torch.cat([o[16] for o in outs], dim=0)
                vprj = torch.cat([o[17] for o in outs], dim=0)

                # Boost c_hold recovery supervision on Rough->Flat swapped worlds after 0.36s!
                if t >= 18:
                    ch_w = torch.where(sw_r2f_act, torch.maximum(ch_w, torch.full_like(ch_w, 4.5)), ch_w)

                rew_buf[t] = rew; done_buf[t] = done; hreset_buf[t] = hreset
                chold_buf[t] = ch_t.unsqueeze(-1); chw_buf[t] = ch_w.unsqueeze(-1)
                cstep_buf[t] = cs_t.unsqueeze(-1)
                swing_buf[t] = sw_t.unsqueeze(-1)
                footh_buf[t] = h_rel
                upright_buf[t] = up_ok

                c_w = torch.full((n_tot,), 3.5, device=device)
                c_w[s0:s1] = 2.0
                c_w[s1:] = 3.2
                cstep_w_buf[t] = c_w.unsqueeze(-1)

                t2_f += t2[m_steady].mean().item()
                t2_d3 += t2[m_d3].mean().item()
                t1_cold += first_t[m_cold].mean().item()
                fell_sum += fell.sum().item()
                par_d3 += parv[m_d3].mean().item()
                vp_d3 += vprj[m_d3].mean().item()

                cmd_s = obs[m_steady, 6:9]
                fvy_m = (cmd_s[:, 1].abs() > 0.01) & (cmd_s[:, 1].abs() < 0.25) & (cmd_s[:, 2].abs() < 1e-3)
                fwz_m = (cmd_s[:, 2].abs() > 0.01) & (cmd_s[:, 2].abs() < 0.25) & (cmd_s[:, 1].abs() < 1e-3)
                fst_m = fvy_m | fwz_m
                if fvy_m.any(): gap_fvy += pgap[m_steady][fvy_m].mean().item(); n_fvy += 1.0
                if fwz_m.any(): gap_fwz += pgap[m_steady][fwz_m].mean().item(); n_fwz += 1.0
                if fst_m.any():
                    scuff_f += gvlat[m_steady][fst_m].mean().item() * 1000.0
                    minpk_f += minpk[m_steady][fst_m].mean().item() * 1000.0
                    par_f += parv[m_steady][fst_m].mean().item()
                    vp_f += vprj[m_steady][fst_m].mean().item()
                    n_fst += 1.0

                cmd_d3 = obs[m_d3, 6:9]
                d3vy_m = (cmd_d3[:, 1].abs() > 0.01) & (cmd_d3[:, 2].abs() < 1e-3)
                d3wz_m = (cmd_d3[:, 2].abs() > 0.01) & (cmd_d3[:, 1].abs() < 1e-3)
                if d3vy_m.any(): gap_d3vy += pgap[m_d3][d3vy_m].mean().item(); n_d3vy += 1.0
                if d3wz_m.any(): gap_d3wz += pgap[m_d3][d3wz_m].mean().item(); n_d3wz += 1.0

                sw_r2f_act = sw_r2f_act & (hreset < 0.5)
                sw_f2r_act = sw_f2r_act & (hreset < 0.5)
                h_roll = h_next * (1.0 - hreset.view(1, -1, 1))

            states_last = [e.get_state() for e in envs]
            obs_last = torch.cat([s[1] for s in states_last], dim=0)
            cobs_last = torch.cat([s[2] for s in states_last], dim=0)
            _, _, z_last, *_ = ac.actor_net.forward_step_with_aux(obs_last, h_roll)
            next_v = ac.critic(torch.cat([cobs_last, z_last], dim=-1)).squeeze(-1)

        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(n_tot, device=device)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + 0.99 * nv * (1.0 - done_buf[t]) - val_buf[t]
            gae = delta + 0.99 * 0.95 * (1.0 - done_buf[t]) * gae
            adv[t] = gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        with torch.no_grad():
            obs_flat = obs_buf.reshape(-1, OBS_DIM)
            hobs_flat = hobs_buf.reshape(-1, HIST_OBS_DIM)
            terr_flat0 = terr_buf.reshape(-1, 4)[:, 0]
            cmd_flat = obs_flat[:, 6:9]
            cmag = torch.sqrt((cmd_flat ** 2).sum(dim=-1))
            is_hi = cmag >= 0.25
            is_zero = (cmag < 1e-4) & (upright_buf.reshape(-1) > 0.5)
            is_flat_vx = (
                (terr_flat0 < 0.15)
                & (cmd_flat[:, 0].abs() > 0.01) & (cmd_flat[:, 0].abs() < 0.25)
                & (cmd_flat[:, 1].abs() < 1e-4) & (cmd_flat[:, 2].abs() < 1e-4)
            )
            off_raw = official(obs_flat)
            off_mir = ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_flat)))
            off_tgt = 0.5 * (off_raw + off_mir)
            st_tgt = stand_ref(hobs_flat)

        # ── Phase A: Joint PPO + Aux BPTT Epochs (with per-dim KL guard!) ──
        kl_per_dim, n_ep_done = 0.0, 0
        stop_ppo = False
        for ep in range(4):
            if stop_ppo:
                break
            n_ep_done += 1
            perm = torch.randperm(n_tot, device=device)
            for b0 in range(0, n_tot, 64):
                bidx = perm[b0:b0 + 64]
                obs_b = obs_buf[:, bidx, :]
                cobs_b = cobs_buf[:, bidx, :]
                act_b = act_buf[:, bidx, :]
                logp_old = logp_buf[:, bidx]
                stds_b = stds_buf[:, bidx, :]
                adv_b = adv[:, bidx]
                ret_b = ret[:, bidx]
                hreset_b = hreset_buf[:, bidx]
                vel_b = vel_buf[:, bidx, :]
                terr_gt_b = terr_buf[:, bidx, :]
                terr_tgt_b = terr_tgt_buf[:, bidx, :]
                terr_w_b = terr_w_buf[:, bidx, :]
                fh_w_b = fh_w_buf[:, bidx, :]
                ch_b = chold_buf[:, bidx, :]
                chw_b = chw_buf[:, bidx, :]
                cs_b = cstep_buf[:, bidx, :]
                csw_b = cstep_w_buf[:, bidx, :]
                sw_b = swing_buf[:, bidx, :]
                fh_b = footh_buf[:, bidx, :]
                h0_b = h_init[:, bidx, :]

                mu_b, z_b, _, _, tp_b, ch_p, cs_p, swl_p, fh_p = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, hreset_b, detach_alpha=True)
                std = ac.get_std()
                dist = torch.distributions.Normal(mu_b, std.view(1, 1, -1) * stds_b)
                logp_new = dist.log_prob(act_b).sum(dim=-1)
                log_ratio = (logp_new - logp_old).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(0.85, 1.15) * adv_b
                loss_pi = -torch.min(surr1, surr2).mean()
                loss_ent = -0.0016 * dist.entropy().mean()
                approx_kl_pd = ((ratio - 1.0) - log_ratio).mean().item() / 16.0
                kl_per_dim = approx_kl_pd

                loss_vel = F.mse_loss(ac.vel_head(z_b), vel_b)
                loss_terr = ((tp_b - terr_tgt_b).pow(2) * terr_w_b).mean()

                # Balanced zero-lag terr_inst supervision (0.48 * terr_gt, equal flat/rough weight!)
                obs_bm = obs_b.reshape(-1, OBS_DIM)
                e_ti = 0.5 * (ac.actor_net.terr_inst_enc(obs_bm) + ac.actor_net.terr_inst_enc(ac.actor_net.mirror_obs(obs_bm)))
                ti_out = ac.actor_net.terr_inst_head(e_ti).reshape(T, -1, 4)
                ti_w = torch.where(terr_gt_b[..., 0:1] > 0.5, torch.full_like(terr_gt_b[..., 0:1], 2.8), torch.full_like(terr_gt_b[..., 0:1], 2.2))
                loss_terr_inst = ((ti_out - 0.48 * terr_gt_b).pow(2) * ti_w).mean()

                loss_fh = ((fh_p - fh_b).pow(2) * fh_w_b).mean()
                loss_ch = ((ch_p - ch_b).pow(2) * chw_b).mean()
                loss_cs = ((cs_p - cs_b).pow(2) * csw_b).mean()
                sw_w = torch.where(sw_b < 0.5, torch.full_like(sw_b, 2.5), torch.ones_like(sw_b))
                loss_sw = (F.binary_cross_entropy_with_logits(swl_p, sw_b, reduction="none") * sw_w).mean()

                flat_idx = (torch.arange(T, device=device).unsqueeze(1) * n_tot + bidx.unsqueeze(0)).reshape(-1)
                mu_f = mu_b.reshape(-1, 16)
                m_hi = is_hi[flat_idx]
                m_z = is_zero[flat_idx]
                m_vx = is_flat_vx[flat_idx]

                loss_hi = F.mse_loss(mu_f[m_hi], off_tgt[flat_idx][m_hi]) if m_hi.any() else mu_f.sum() * 0.0
                if m_hi.any():
                    obs_hi_s = obs_flat[flat_idx][m_hi][:96].clone()
                    pitch_r = (torch.rand(obs_hi_s.shape[0], device=device) * 2.0 - 1.0) * math.radians(9.0)
                    obs_hi_s[:, 3] = torch.sin(pitch_r)
                    obs_hi_s[:, 5] = -torch.cos(pitch_r)
                    h_zero_s = torch.zeros(1, obs_hi_s.shape[0], FULL_H, device=device)
                    mu_s, *_ = ac.actor_net.forward_step_with_aux(obs_hi_s, h_zero_s, detach_alpha=True)
                    with torch.no_grad():
                        os_raw = official(obs_hi_s)
                        os_mir = ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_hi_s)))
                        os_tgt = 0.5 * (os_raw + os_mir)
                    loss_hi_slope = F.mse_loss(mu_s, os_tgt)
                else:
                    loss_hi_slope = mu_f.sum() * 0.0

                loss_z = F.mse_loss(mu_f[m_z], st_tgt[flat_idx][m_z]) if m_z.any() else mu_f.sum() * 0.0
                loss_vx_leg = (
                    F.mse_loss(mu_f[m_vx][:, LEG_POL_IDX], st_tgt[flat_idx][m_vx][:, LEG_POL_IDX])
                    if m_vx.any() else mu_f.sum() * 0.0
                )

                loss_actor = (
                    (loss_pi + loss_ent)
                    + 0.30 * loss_vel + 7.50 * loss_terr + 10.0 * loss_terr_inst + 6.50 * loss_fh
                    + 16.00 * loss_ch + 24.00 * loss_cs + 5.00 * loss_sw
                    + 8.0 * loss_hi + 8.0 * loss_hi_slope + 4.0 * loss_z + 10.0 * loss_vx_leg
                )
                opt_act.zero_grad()
                loss_actor.backward()
                nn.utils.clip_grad_norm_(fh_mod_p + inst_p + head_p + ih_p + hh_p + bias_p + act_p, 0.7)
                opt_act.step()

                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

                if approx_kl_pd > 0.012 and ep >= 1:
                    stop_ppo = True
                    break

        # ── Phase B: Dedicated Auxiliary-Only Mini-Epochs (Detached from GRU/Policy -> ZERO KL shock!) ──
        # Guarantees zero-lag `terr_inst_head` & `c_step` / `c_hold` / `terr_head_in` converge sharply!
        N_all = T * n_tot
        obs_all = obs_buf.reshape(N_all, OBS_DIM)
        obs_all_m = ac.actor_net.mirror_obs(obs_all)
        hab_all = h_ab_buf.reshape(N_all, FULL_H)
        hsym_all = h_sym_buf.reshape(N_all, FULL_H // 2)
        ha_all, hb_all = hab_all[:, :FULL_H // 2], hab_all[:, FULL_H // 2:]
        t_gt_all = terr_buf.reshape(N_all, 4)
        t_tgt_all = terr_tgt_buf.reshape(N_all, 4)
        tw_all = terr_w_buf.reshape(N_all, 1)
        ch_all = chold_buf.reshape(N_all, 1)
        chw_all = chw_buf.reshape(N_all, 1)
        cs_all = cstep_buf.reshape(N_all, 1)
        csw_all = cstep_w_buf.reshape(N_all, 1)
        fh_all = footh_buf.reshape(N_all, 4)
        fhw_all = fh_w_buf.reshape(N_all, 1)
        sw_all = swing_buf.reshape(N_all, 1)

        for _ in range(2):
            idx_a = torch.randperm(N_all, device=device)
            for k0 in range(0, N_all, 2048):
                ki = idx_a[k0:k0 + 2048]
                oa, om = obs_all[ki], obs_all_m[ki]
                ha_k, hb_k, hs_k = ha_all[ki], hb_all[ki], hsym_all[ki]
                ina = torch.cat([oa, ha_k], dim=-1)
                inb = torch.cat([om, hb_k], dim=-1)

                e_ti = 0.5 * (ac.actor_net.terr_inst_enc(oa) + ac.actor_net.terr_inst_enc(om))
                ti_o = ac.actor_net.terr_inst_head(e_ti)
                th_o = ac.actor_net.terr_head_in(hs_k)
                tp_o = th_o + ti_o
                ti_inv = torch.stack([tp_o[:, 0], tp_o[:, 1], tp_o[:, 2].abs(), tp_o[:, 3]], dim=-1)

                fha = ac.actor_net.foot_h_head(ina)
                fhb = ac.actor_net.foot_h_head(inb)
                fhp = torch.stack([fha[:, 0], fhb[:, 0], fha[:, 1], fhb[:, 1]], dim=-1)
                fh_mag = torch.sqrt((fhp * fhp).mean(dim=-1, keepdim=True) + 1e-4)

                cs_in = torch.cat([ti_inv.detach(), fh_mag.detach()], dim=-1)
                csp = torch.sigmoid(ac.actor_net.c_step_lin(cs_in) + ac.actor_net.c_step_mlp(cs_in))
                ech = 0.5 * (ac.actor_net.chold_enc(ina) + ac.actor_net.chold_enc(inb))
                chp = torch.sigmoid(ac.actor_net.c_hold_head(ech))
                esw = 0.5 * (ac.actor_net.swing_enc(ina) + ac.actor_net.swing_enc(inb))
                swlp = ac.actor_net.in_swing_head(esw)

                tg = t_gt_all[ki]
                ti_w = torch.where(tg[:, 0:1] > 0.5, torch.full_like(tg[:, 0:1], 2.8), torch.full_like(tg[:, 0:1], 2.2))
                l_ti = ((ti_o - 0.48 * tg).pow(2) * ti_w).mean()
                l_tp = ((tp_o - t_tgt_all[ki]).pow(2) * tw_all[ki]).mean()
                l_fh = ((fhp - fh_all[ki]).pow(2) * fhw_all[ki]).mean()
                l_ch = ((chp - ch_all[ki]).pow(2) * chw_all[ki]).mean()
                l_cs = ((csp - cs_all[ki]).pow(2) * csw_all[ki]).mean()
                sw_wk = torch.where(sw_all[ki] < 0.5, torch.full_like(sw_all[ki], 2.5), torch.ones_like(sw_all[ki]))
                l_sw = (F.binary_cross_entropy_with_logits(swlp, sw_all[ki], reduction="none") * sw_wk).mean()

                loss_aux = 3.0 * l_ti + 2.5 * l_tp + 2.0 * l_fh + 3.0 * l_ch + 5.0 * l_cs + 1.5 * l_sw
                opt_aux.zero_grad()
                loss_aux.backward()
                nn.utils.clip_grad_norm_(aux_only_p, 1.0)
                opt_aux.step()

        sched_act.step()
        sched_aux.step()

        gvy = max(0.05, gap_fvy / n_fvy)
        gwz = max(0.05, gap_fwz / n_fwz)
        gd3vy = max(0.05, gap_d3vy / n_d3vy)
        gd3wz = max(0.05, gap_d3wz / n_d3wz)
        n_tail = max(1, T - 45)
        sw_r2f_s = f"{tp_r2f/n_r2f:.2f}" if n_r2f > 0.5 else " -- "
        sw_f2r_s = f"{tp_f2r/n_f2r:.2f}" if n_f2r > 0.5 else " -- "
        print(
            f"[{tag}] it={it:02d}/{n_iters} (p={prog:.2f},ep={n_ep_done}) rew={rew_buf.mean().item():+6.2f} "
            f"vp(F/D3)={vp_f/n_fst:.3f}/{vp_d3/T:.3f} t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} t1C={t1_cold/T:.2f}s "
            f"cyc(Fvy/Fwz/D3vy/D3wz)={0.5/gvy:.2f}/{0.5/gwz:.2f}/{0.5/gd3vy:.2f}/{0.5/gd3wz:.2f} "
            f"tp(F/D3)={tp_stF/n_tail:.2f}/{tp_stD3/n_tail:.2f} ti(F/D3)={ti_stF/n_tail:.2f}/{ti_stD3/n_tail:.2f} "
            f"tpSw={sw_r2f_s}/{sw_f2r_s} scuffV={scuff_f/n_fst:4.1f}mm/s minPkF={minpk_f/n_fst:4.1f}mm "
            f"par={par_f/n_fst:.3f}/{par_d3/T:.3f} kl={kl_per_dim:.4f} fells={int(fell_sum)} dt={time.time()-t_it:.1f}s",
            flush=True,
        )

        if it in save_iters:
            ckpt_p = OUT_LOCAL / f"ckpt_v19_{tag}_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_{tag}_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_p3r16_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-{tag}] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-{tag}] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
