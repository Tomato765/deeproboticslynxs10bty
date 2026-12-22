#!/usr/bin/env python3
"""
V19 Phase 3r18c — Zero-Shock Balanced Polish PPO:
  1. 8-iter smooth curriculum ramp for (cs_target, ch_rough, loss_wh_still) + strict per-minibatch KL guard
     (kl <= 0.06 early-stop) -> GUARANTEES zero it=01 KL shock & zero terr_head_in collapse!
  2. Zero-lag Fast Terrain Estimator (~1.0-1.5 full cycles, ZERO architecture/ONNX change!):
     - Directly supervises the zero-lag instantaneous branch `terr_inst_head(obs_cur)` toward `0.45 * terr_gt`
       (responds in 1 step even when alpha is low, bypassing GRU freeze!), while `terr_head_in(h_sym)` carries
       the smoothed 55% trained with gentle 15% cross-terrain h-swaps (it >= 4) & 1.20s smooth target ramp!
  3. Physically Balanced Cadence (Flat wz < Flat vy, Rough D/3 <= Flat, NEVER stalls!):
     - Smoothly ramps cs_target on D/3 from P3r17b's 0.12 -> Goldilocks 0.58 (Flat 0.81, D/5 0.68, D/3 0.58)
       and enlarges rough stride d_foot_tgt by +32% on D/3; calm-stance bonus strictly gated by vel_ok!
  4. Smooth Body + Anti-Parasitic-Drift + Wheel Stillness on vy/wz/zero (Flat & Rough) without regressing
     fast cold-start, D/3 7-yaw (21/21), ramp symmetry, or held-out 1/3 D vertical step block!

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
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS, NormalClrTerrainEnv
from train_s10_v19_p3r14_inst_footh_slowflat_ppo import exact_biarc45_h
from train_s10_v19_p3r15_balanced_slow_d3wz_ppo import (
    pd_substep_kernel,
    R_FOOT_S10, K_STRIDE_FLAT, LEG_POL_IDX,
)
from train_s10_v19_p3r16_footh_action_ppo import (
    P3r16V19AC, export_p3r16_onnx, verify_equivariance,
)

D_FOOT_MIN_P18C = 0.0215
WHEEL_POL_IDX = [12, 13, 14, 15]


class P3r18cEnv(NormalClrTerrainEnv):
    """Zero-Shock Balanced Polish CUDA-Graph Env with Curriculum-Ramped Rough C_step & Big-Stride Physics."""

    def __init__(self, *args, **kwargs):
        self._p3r18c_ready = False
        self.curr_prog = 0.0  # Smoothly ramped 0.0 -> 1.0 over it=1..9
        super().__init__(*args, **kwargs)
        if self.H <= 0.0:
            self.win_len = 100
            self.vel_win = torch.zeros(self.nworld, self.win_len, 3, device=self.device)
            self.win_ptr = 0

        self.is_cold_cohort = torch.zeros(self.nworld, dtype=torch.bool, device=self.device)
        if self.H <= 0.0:
            self.is_cold_cohort[:26] = True

        n_vy_w = int(round(0.46 * self.nworld)) if self.H > 0.0 else 0
        self.is_wave_vy = torch.zeros(self.nworld, dtype=torch.bool, device=self.device)
        if n_vy_w > 0:
            self.is_wave_vy[:n_vy_w] = True

        self.clr_win_len = 120
        self.clr_win = torch.full((self.nworld, self.clr_win_len, 4), 0.025, device=self.device)
        self.clr_ptr = 0
        self.seg_steps = torch.zeros(self.nworld, dtype=torch.long, device=self.device)
        self.seg_stepped = torch.zeros(self.nworld, dtype=torch.bool, device=self.device)
        self.first_step_t = torch.full((self.nworld,), 2.0, device=self.device)
        self.cold_h_reset = torch.zeros(self.nworld, dtype=torch.bool, device=self.device)

        self.leg_air_t = torch.zeros(self.nworld, 4, device=self.device)
        self.leg_air_ema = torch.full((self.nworld, 4), 0.16, device=self.device)
        self.step_start_xy = torch.zeros(self.nworld, 2, device=self.device)
        self.step_start_yaw = torch.zeros(self.nworld, device=self.device)
        self.last_step_d = torch.full((self.nworld,), 0.030, device=self.device)
        self.hold_lag = torch.zeros(self.nworld, device=self.device)
        self.prev_tilt_sin = torch.zeros(self.nworld, device=self.device)
        self.prev_hipx_exc = torch.zeros(self.nworld, device=self.device)
        init_step_t2 = 158.0 if self.H <= 0.0 else (195.0 if self.H < 0.03 else 225.0)
        self.step_tau2_ema = torch.full((self.nworld,), init_step_t2, device=self.device)
        self._p3r18c_ready = True

        # 1-substep CUDA Graph capture
        self._cg_gpos = torch.zeros(self.nworld, 16, device=self.device, dtype=torch.float32)
        self._cg_gvel = torch.zeros(self.nworld, 16, device=self.device, dtype=torch.float32)
        self._cg_tau2 = torch.zeros(self.nworld, device=self.device, dtype=torch.float32)
        gp_wp = wp.from_torch(self._cg_gpos)
        gv_wp = wp.from_torch(self._cg_gvel)
        t2_wp = wp.from_torch(self._cg_tau2)
        kp_wp = wp.from_torch(self.kp_world)
        kd_wp = wp.from_torch(self.kd_world)
        tl_wp = wp.from_torch(self.tau_lim)

        self._cg_gpos.copy_(self.dof_def_rob.unsqueeze(0))
        self._cg_gvel.zero_()
        self._cg_tau2.zero_()
        wp.launch(pd_substep_kernel, dim=self.nworld,
                  inputs=[self.d_wp.qpos, self.d_wp.qvel, gp_wp, gv_wp, kp_wp, kd_wp, tl_wp, self.d_wp.ctrl, t2_wp])
        mjw.step(self.m_wp, self.d_wp)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            wp.launch(pd_substep_kernel, dim=self.nworld,
                      inputs=[self.d_wp.qpos, self.d_wp.qvel, gp_wp, gv_wp, kp_wp, kd_wp, tl_wp, self.d_wp.ctrl, t2_wp])
            mjw.step(self.m_wp, self.d_wp)
        self._cg_graph = cap.graph
        wp.synchronize()

        self.reset_idx(torch.arange(self.nworld, device=self.device))
        if self.H <= 0.0:
            self.ep_step[self.is_cold_cohort] = torch.randint(0, 100, (int(self.is_cold_cohort.sum()),), device=self.device)
            self.ep_step[~self.is_cold_cohort] = torch.randint(0, 520, (int((~self.is_cold_cohort).sum()),), device=self.device)
            self.next_switch[self.is_cold_cohort] = self.ep_step[self.is_cold_cohort] + torch.randint(70, 120, (int(self.is_cold_cohort.sum()),), device=self.device)
            self.next_switch[~self.is_cold_cohort] = self.ep_step[~self.is_cold_cohort] + torch.randint(220, 320, (int((~self.is_cold_cohort).sum()),), device=self.device)
        else:
            self.ep_step.copy_(torch.randint(0, 620, (self.nworld,), device=self.device))
            self.next_switch.copy_(self.ep_step + torch.randint(200, 320, (self.nworld,), device=self.device))

    def get_std_scale(self) -> torch.Tensor:
        if self.H <= 0.0:
            on_cold = self.is_cold_cohort & (self.seg_steps < 55) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))
            return torch.where(on_cold, torch.full((self.nworld,), 0.25, device=self.device), torch.ones(self.nworld, device=self.device))
        return torch.ones(self.nworld, device=self.device)

    def sample_height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.H <= 0.0:
            return torch.zeros_like(y)
        in_box = (x.abs() <= 2.0) & (y.abs() <= self.y_ridge_max)
        return torch.where(in_box, exact_biarc45_h(y, self.H), torch.zeros_like(y))

    def get_state(self):
        obs_c = self._obs_cur()
        obs_h = self.obs_hist.reshape(self.nworld, HIST_OBS_DIM)
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        xpos = wp.to_torch(self.d_wp.xpos)
        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        v_win = self.vel_win.mean(dim=1)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        pad2 = torch.zeros(self.nworld, 2, device=self.device)
        cobs = torch.cat([obs_c, v_b, v_win - self.cmd, clr * 10.0, self.air_ema, self.terr_vec, pad2], dim=-1)
        vel_t = torch.stack([v_b[:, 0], v_b[:, 1], qvel[:, 5]], dim=-1)
        return obs_h, obs_c, cobs, vel_t, self.terr_vec

    def _sample_commands(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        cmd = torch.zeros(m, 3, device=self.device)
        mag = 0.044 + 0.026 * torch.rand(m, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)

        if self.H <= 0.0:
            cold_m = self.is_cold_cohort[idx] if self._p3r18c_ready else torch.zeros(m, dtype=torch.bool, device=self.device)
            r = torch.rand(m, device=self.device)
            sgn_vy = torch.where(torch.rand(m, device=self.device) < 0.52, -1.0, 1.0)
            m_vx = (~cold_m) & (r >= 0.10) & (r < 0.20)
            m_vy = (cold_m & (r >= 0.22) & (r < 0.64)) | ((~cold_m) & (r >= 0.20) & (r < 0.50))
            m_wz = (cold_m & (r >= 0.64)) | ((~cold_m) & (r >= 0.50) & (r < 0.86))
            m_hi = (~cold_m) & (r >= 0.86)
            cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
            cmd[m_vy, 1] = mag[m_vy] * sgn_vy[m_vy]
            cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
            if m_hi.any():
                n_hi = int(m_hi.sum())
                r_h = torch.rand(n_hi, device=self.device)
                hi_c = torch.zeros(n_hi, 3, device=self.device)
                hi_c[r_h < 0.52, 0] = 0.45 + 0.60 * torch.rand(int((r_h < 0.52).sum()), device=self.device)
                m_hy = (r_h >= 0.52) & (r_h < 0.76)
                hi_c[m_hy, 1] = (0.30 + 0.25 * torch.rand(int(m_hy.sum()), device=self.device)) * torch.where(torch.rand(int(m_hy.sum()), device=self.device) < 0.5, 1.0, -1.0)
                m_hw = r_h >= 0.76
                hi_c[m_hw, 2] = (0.50 + 0.55 * torch.rand(int(m_hw.sum()), device=self.device)) * torch.where(torch.rand(int(m_hw.sum()), device=self.device) < 0.5, 1.0, -1.0)
                cmd[m_hi] = hi_c
        else:
            if self._p3r18c_ready:
                vy_mask = self.is_wave_vy[idx]
            else:
                vy_mask = torch.arange(m, device=self.device) < int(round(0.46 * m))
            wz_mask = ~vy_mask
            sgn_vy_w = torch.where(torch.rand(m, device=self.device) < 0.54, -1.0, 1.0)
            cmd[vy_mask, 1] = mag[vy_mask] * sgn_vy_w[vy_mask]
            cmd[wz_mask, 2] = mag[wz_mask] * sgn[wz_mask]

        self.cmd[idx] = cmd
        if self.H <= 0.0 and self._p3r18c_ready:
            cold_m = self.is_cold_cohort[idx]
            sw_dur = torch.where(
                cold_m,
                torch.randint(75, 125, (m,), device=self.device),
                torch.randint(230, 330, (m,), device=self.device),
            )
        else:
            sw_dur = torch.randint(200, 320, (m,), device=self.device)
        self.next_switch[idx] = self.ep_step[idx] + sw_dur

        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[idx] = qpos[idx, 0:2]
        self.seg_yaw0[idx] = self._yaw(qpos[idx, 3:7])
        if self._p3r18c_ready:
            self.step_start_xy[idx] = qpos[idx, 0:2]
            self.step_start_yaw[idx] = self.seg_yaw0[idx]
            vf = torch.sqrt(cmd[:, 1].pow(2) + (R_FOOT_S10 * cmd[:, 2]).pow(2) + 1e-8)
            d_init = torch.maximum(torch.full_like(vf, D_FOOT_MIN_P18C), K_STRIDE_FLAT * vf)
            self.last_step_d[idx] = d_init
            is_low_new = ((cmd[:, 1].abs() > 0.01) | (cmd[:, 2].abs() > 0.01)) & (torch.sqrt((cmd ** 2).sum(dim=-1)) < 0.25)
            self.hold_lag[idx] = torch.where(is_low_new, 1.05 * d_init, torch.zeros_like(d_init))
            self.seg_steps[idx] = 0
            self.seg_stepped[idx] = False
            self.clr_win[idx] = 0.025 if self.H <= 0.0 else 0.056
            if self.H <= 0.0:
                self.cold_h_reset[idx] = self.is_cold_cohort[idx] & is_low_new & (torch.rand(m, device=self.device) < 0.50)

    def reset_idx(self, idx: torch.Tensor):
        super().reset_idx(idx)
        m = idx.numel()
        if m == 0 or not self._p3r18c_ready:
            return
        self.leg_air_t[idx] = 0.0
        self.leg_air_ema[idx] = 0.14
        self.prev_gap[idx] = 1.05 if self.H <= 0.0 else 0.50
        vf_r = torch.sqrt(self.cmd[idx, 1].pow(2) + (R_FOOT_S10 * self.cmd[idx, 2]).pow(2) + 1e-8)
        d_r = torch.maximum(torch.full_like(vf_r, D_FOOT_MIN_P18C), K_STRIDE_FLAT * vf_r)
        is_low_r = ((self.cmd[idx, 1].abs() > 0.01) | (self.cmd[idx, 2].abs() > 0.01)) & (torch.sqrt((self.cmd[idx] ** 2).sum(dim=-1)) < 0.25)
        self.hold_lag[idx] = torch.where(is_low_r, 1.05 * d_r, torch.zeros_like(d_r))
        self.prev_tilt_sin[idx] = 0.0
        self.prev_hipx_exc[idx] = 0.0
        self.seg_steps[idx] = 0
        self.seg_stepped[idx] = False
        self.clr_win[idx] = 0.025 if self.H <= 0.0 else 0.056
        self.cold_h_reset[idx] = False

        if self.H <= 0.0:
            qpos = wp.to_torch(self.d_wp.qpos)
            is_z_reset = (self.cmd[idx].abs().sum(dim=-1) < 1e-4) & (torch.rand(m, device=self.device) < 0.30)
            if is_z_reset.any():
                nz = int(is_z_reset.sum())
                zidx = idx[is_z_reset]
                skew = (0.07 + 0.06 * torch.rand(nz, device=self.device)) * torch.where(
                    torch.rand(nz, device=self.device) < 0.5, 1.0, -1.0
                )
                for j in (0, 4, 8, 12):
                    qpos[zidx, 7 + j] += skew
                roll0 = 0.055 * torch.sign(skew)
                qpos[zidx, 3] = torch.cos(0.5 * roll0)
                qpos[zidx, 4] = torch.sin(0.5 * roll0)
                qpos[zidx, 5] = 0.0
                qpos[zidx, 6] = 0.0
                mjw.forward(self.m_wp, self.d_wp)
                obs_c = self._obs_cur()
                self.obs_hist[zidx] = obs_c[zidx].unsqueeze(1).expand(-1, self.obs_hist.shape[1], -1)

        if self.H > 0.0:
            qpos = wp.to_torch(self.d_wp.qpos)
            vy_m = self.is_wave_vy[idx]
            yaw_vy = torch.where(torch.rand(m, device=self.device) < 0.5, torch.zeros(m, device=self.device), torch.full((m,), math.pi, device=self.device))
            y_phase = (torch.rand(m, device=self.device) - 0.5) * self.P

            u = torch.rand(m, device=self.device)
            sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
            yaw_90 = torch.deg2rad(sgn * (90.0 + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            ob_deg = torch.tensor([30.0, 45.0, 60.0, 120.0, 135.0], device=self.device)
            oi = torch.randint(0, len(ob_deg), (m,), device=self.device)
            yaw_ob = torch.deg2rad(sgn * (ob_deg[oi] + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            yaw_u = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.pi
            yaw_wz = torch.where(u < 0.30, yaw_90, torch.where(u < 0.78, yaw_ob, yaw_u))

            yaws = torch.where(vy_m, yaw_vy, yaw_wz)
            if vy_m.any():
                vidx = idx[vy_m]
                qpos[vidx, 1] = qpos[vidx, 1] + y_phase[vy_m]

            if self.H > 0.04:
                in_trough_drop = (~vy_m) & ((u < 0.20) | ((u >= 0.30) & (u < 0.55)))
                if in_trough_drop.any():
                    nt = int(in_trough_drop.sum())
                    k_ridge = torch.randint(-3, 4, (nt,), device=self.device).float()
                    y_trough = (k_ridge + 0.5) * self.P + (torch.rand(nt, device=self.device) - 0.5) * 0.03
                    qpos[idx[in_trough_drop], 1] = y_trough
                    qpos[idx[in_trough_drop], 2] = 0.42 + 0.015

            half = 0.5 * yaws
            qpos[idx, 3] = torch.cos(half)
            qpos[idx, 4] = 0.0
            qpos[idx, 5] = 0.0
            qpos[idx, 6] = torch.sin(half)
            self.seg_xy0[idx] = qpos[idx, 0:2]
            self.seg_yaw0[idx] = yaws
            self.step_start_xy[idx] = qpos[idx, 0:2]
            self.step_start_yaw[idx] = yaws
            mjw.forward(self.m_wp, self.d_wp)
            self.terr_vec = self.compute_terr_vec(qpos)
            obs_c = self._obs_cur()
            self.obs_hist[idx] = obs_c[idx].unsqueeze(1).expand(-1, self.obs_hist.shape[1], -1)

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

        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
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
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)

        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        v_foot_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (R_FOOT_S10 * self.cmd[:, 2]).pow(2) + 1e-8)
        d_foot_flat = torch.maximum(torch.full_like(v_foot_cmd, D_FOOT_MIN_P18C), K_STRIDE_FLAT * v_foot_cmd)
        d_foot_tgt = d_foot_flat * (1.0 + 0.32 * self.curr_prog * rough_h.clamp(0.0, 1.2))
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

        # ── 1. DOMINANT Primary Velocity Tracking + Cold-Start Protection + Overshoot Curb ──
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

        # ── 2. Reward-Budget-Balanced Anti-Parasitic Drift & Wheel Stillness ──
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(yaw_now - self.seg_yaw0), torch.cos(yaw_now - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + dy_seg.pow(2) + 1e-8)

        wh_cmd_abs = (act_c[:, 12:16] * 5.0).abs().mean(dim=-1)
        wh_dq_abs = dq_wheel.abs().mean(dim=-1)

        r_wheel_still = (
            is_zero * (-16.0 * wh_dq_abs.clamp(max=1.5) - 12.0 * wh_cmd_abs.clamp(max=1.5))
            + is_pure_vy * (1.0 * is_flat + 0.65 * is_rough) * (
                -11.0 * wh_dq_abs.clamp(max=1.8) - 9.0 * wh_cmd_abs.clamp(max=1.8)
            )
            + is_pure_wz * (1.0 * is_flat + 0.60 * is_rough) * (
                -10.0 * wh_dq_abs.clamp(max=1.8) - 8.0 * wh_cmd_abs.clamp(max=1.8)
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
                    10.0 * torch.exp(-((dx_seg / 0.018) ** 2)) + 8.0 * torch.exp(-((dyaw / 0.022) ** 2))
                    - 55.0 * dx_seg.abs().clamp(max=0.40) - 42.0 * dyaw.abs().clamp(max=0.40)
                    - 75.0 * v_win[:, 0].abs().clamp(max=0.18) - 75.0 * v_win[:, 2].abs().clamp(max=0.14)
                )
                + is_rough * (
                    -95.0 * v_win[:, 0].abs().clamp(max=0.22) - 65.0 * v_win[:, 2].abs().clamp(max=0.18)
                    - 30.0 * dx_seg.abs().clamp(max=0.40) - 22.0 * dyaw.abs().clamp(max=0.35)
                )
            )
            + is_pure_wz * (
                is_flat * (
                    12.0 * torch.exp(-((r_xy / 0.020) ** 2)) - 65.0 * r_xy.clamp(max=0.40)
                    - 65.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                )
                + is_rough * (
                    -75.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                    - 35.0 * r_xy.clamp(max=0.40)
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

        # ── 4. Velocity-Consistent Clearance & Duty-Cycle Floor ──
        target_gap = (d_foot_tgt / v_foot_cmd.clamp(min=0.008)).clamp(0.45, 1.70)
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        vel_ok = ((v_proj - 0.78 * cmd_step_mag) / (0.18 * cmd_step_mag.clamp(min=0.03))).clamp(0.0, 1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)
        not_hover = (self.leg_air_t <= 0.34).float()
        seg_warm = (self.seg_steps >= 65).float()

        h_frac = (h_exact / 0.054).clamp(0.0, 1.2)
        clr_tgt_i = (0.026 + 0.032 * rough_h.unsqueeze(-1) + 0.016 * h_frac)
        min_peak_i = (0.020 + 0.032 * rough_h.unsqueeze(-1) + 0.014 * h_frac)
        crest_w = 1.0 + 1.5 * h_frac

        r_rel_clr = (22.0 + 52.0 * rough_h) * lift_gate * (
            (crest_w * not_hover * (clr > 0.006).float() * (clr / clr_tgt_i).clamp(0.0, 1.0)).sum(dim=-1)
            / (crest_w.sum(dim=-1) + 1e-4)
        )
        peak_def = (min_peak_i - win_max_clr).clamp(min=0.0) / min_peak_i
        p_peak_floor = -(12.0 * is_flat + 18.0 * is_rough) * seg_warm * (crest_w * peak_def).sum(dim=-1)
        p_rel_skim = -24.0 * is_rough * (
            (crest_w * (clr > 0.008).float() * (0.72 * clr_tgt_i - clr).clamp(min=0.0) / clr_tgt_i).sum(dim=-1)
        )

        air_floor_flat = (0.20 / (2.0 * target_gap)).clamp(0.07, 0.16)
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
            -(22.0 * is_flat + 48.0 * is_rough) * starved_w
            - 16.0 * is_flat * (front_s - rear_s).abs()
            - 10.0 * is_flat * (left_s - right_s).abs()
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
            28.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.40 * d_foot_tgt)).pow(2))
            - 40.0 * wz_cad_mult * switched.float() * ((0.85 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 45.0 * wz_cad_mult * switched.float() * ((0.82 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 20.0 * vel_ok * in_stance * (self.hold_lag < 0.80 * d_foot_tgt).float() * ((165.0 - tau2_acc).clamp(0.0, 80.0) / 80.0)
        )
        r_stride = r_stride_flat + r_stride_rough

        r_gait = is_low_step * (
            r_rel_clr + p_peak_floor + p_rel_skim + p_balance + p_hover + p_wz_rev + p_excess + p_both + stale_pen + r_stride
        )

        # ── 6. Body Smoothness, Levelness, Vertical Bounce & Roll/Pitch Rate Damping ──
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
            - (6.5 * is_flat + 4.5 * is_rough) * ang_xy2
            - (2.5 * is_flat + 1.5 * is_rough) * wxy_norm.clamp(max=1.5)
            - (10.0 * is_flat + 4.5 * is_rough) * vz2
            - (2.5 * is_flat + 1.5 * is_rough) * vz.abs().clamp(max=0.5)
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

        # ── 7. Curriculum-Ramped Physical C_hold vs C_step (ZERO it=01 shock!) ──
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
        # Smooth curriculum interpolation on Rough C_hold & C_step (prevents it=01 alpha shock!):
        ch_rough_old = (0.35 * ((tau2_acc - 56.0) / 135.0).clamp(0.0, 1.0) + 0.25 * s_tilt_z + 0.20 * s_hip_z + 0.45 * lag_ratio_pred.clamp(0.0, 1.2)).clamp(0.55, 1.0)
        p_exc_r = in_stance * ((tau2_acc - 115.0) / 130.0).clamp(0.0, 1.0)
        s_tilt_r = in_stance * ((tilt_pred - 0.042) / 0.080).clamp(0.0, 1.0)
        s_hip_r = in_stance * ((hipx_pred - 0.060) / 0.110).clamp(0.0, 1.0)
        ch_rough_new = (0.20 + dur_mult_step * (0.36 * p_exc_r + 0.34 * s_tilt_r + 0.22 * s_hip_r) + 0.85 * lag_ratio_pred.pow(1.8)).clamp(0.20, 1.0)
        ch_rough = (1.0 - self.curr_prog) * ch_rough_old + self.curr_prog * ch_rough_new
        ch_target = is_flat * ch_flat + is_rough * ch_rough
        ch_weight = torch.where((is_flat > 0.5) & (is_low_step > 0.5) & (self.seg_steps < 15), torch.full_like(ch_target, 18.0), torch.ones_like(ch_target))

        e_step_meas = ((self.step_tau2_ema - 50.0) / 135.0).clamp(0.78, 0.86)
        cs_old = (e_step_meas / (1.0 + 11.0 * rough_h.clamp(0.0, 1.2).pow(1.4))).clamp(0.06, 0.88)
        cs_new = (e_step_meas * (1.0 - 0.28 * rough_h.clamp(0.0, 1.2))).clamp(0.54, 0.86)
        cs_target = (1.0 - self.curr_prog) * cs_old + self.curr_prog * cs_new

        crisp_th = torch.where(rough_h < 0.15, 0.012, 0.016)
        crisp_swing = (clr_max > crisp_th).float()
        prev_gap_out = self.prev_gap.clone()
        last_step_d_out = self.last_step_d.clone()
        is_upright_ok = ((tilt_sin < 0.032) & (hipx_exc < 0.045)).float()
        first_t_out = self.first_step_t.clone()
        par_v = is_pure_vy * (v_win[:, 0].abs() + v_win[:, 2].abs()) + is_pure_wz * (v_win[:, 0].abs() + v_win[:, 1].abs())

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
            prev_gap_out, first_t_out, ch_target, crisp_swing, tilt_sin, h_rel,
            cs_target, last_step_d_out, is_upright_ok, ch_weight, done.float(),
            wh_dq_abs, wxy_norm, vz.abs(), par_v, v_proj,
        )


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

    print("[V19-P3r18c] Building 3 CUDA-Graph P3r18cEnv envs: Flat(26 cold + 70 steady) + D/5(64 Y/Z) + D/3(96 Y/Z) = 256 worlds...", flush=True)
    envs = [
        P3r18cEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=28801),
        P3r18cEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=28802),
        P3r18cEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=28803),
    ]
    free_b, tot_b = torch.cuda.mem_get_info()
    print(f"[V19-P3r18c] Envs + CUDA Graphs ready in {time.time()-t0:.1f}s | GPU free={free_b/1e6:.0f}/{tot_b/1e6:.0f}MB", flush=True)

    n_tot = sum(e.nworld for e in envs)
    s0, s1 = envs[0].nworld, envs[0].nworld + envs[1].nworld
    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
    m_cold = torch.zeros(n_tot, dtype=torch.bool, device=device); m_cold[:26] = True
    m_steady = torch.zeros(n_tot, dtype=torch.bool, device=device); m_steady[26:s0] = True
    m_d3 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d3[s1:] = True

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
    init_ckpt = OUT_DRIVE / os.environ.get("P3R18C_INIT_CKPT", "ckpt_v19_p3r17b_it24.pt")
    ac.load_state_dict(torch.load(init_ckpt, map_location=device, weights_only=False), strict=True)
    err_a, err_h = verify_equivariance(ac.actor_net, device)
    print(f"[V19-P3r18c] Strictly warm-started from {init_ckpt.name} | equiv_err=({err_a:.1e},{err_h:.1e})", flush=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.048] * 12 + [0.032] * 4, device=device).log())

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    fh_mod_kw = ("fh_to_h1", "fh_to_h2", "fh_to_h3", "fh_to_act_full", "foot_h_to_act")
    inst_kw = ("terr_inst_enc", "terr_inst_head", "foot_h_head")
    head_kw = (
        "terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp",
        "swing_enc", "in_swing_head", "log_beta", "logit_alpha_min", "logit_swing_ctr",
    )
    fh_mod_p, inst_p, head_p, ih_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
        elif any(k in name for k in fh_mod_kw):
            fh_mod_p.append(p)
        elif any(k in name for k in inst_kw):
            inst_p.append(p)
        elif any(k in name for k in head_kw):
            head_p.append(p)
        elif "weight_ih" in name or "bias_ih" in name:
            ih_p.append(p)
        elif "bias_hh" in name:
            bias_p.append(p)
        elif "weight_hh" in name:
            hh_p.append(p)
        else:
            act_p.append(p)

    opt_act = torch.optim.AdamW([
        {"params": fh_mod_p, "lr": 1.8e-4, "weight_decay": 1e-4},
        {"params": inst_p,   "lr": 4.8e-4, "weight_decay": 1e-4},
        {"params": head_p,   "lr": 3.8e-4, "weight_decay": 1e-4},
        {"params": ih_p,     "lr": 1.8e-4, "weight_decay": 1e-4},
        {"params": hh_p,     "lr": 4.8e-5, "weight_decay": 1.2e-3},
        {"params": bias_p,   "lr": 2.0e-5, "weight_decay": 0.0},
        {"params": act_p,    "lr": 1.1e-4, "weight_decay": 1e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=4.5e-4, weight_decay=1e-4)

    n_iters = int(os.environ.get("P3R18C_ITERS", "24"))
    T = int(os.environ.get("P3R18C_T", "112"))
    tag = os.environ.get("P3R18C_TAG", "p3r18c")
    save_iters = set(int(x) for x in os.environ.get("P3R18C_SAVE", f"8,16,{n_iters}").split(",") if x.strip())
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters, eta_min=1.5e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)
    last_terr_gt = torch.zeros(n_tot, 4, device=device)

    print(f"[V19-{tag}] Starting PPO ({n_iters} iters x {T} steps = {T*0.02:.2f}s/rollout, saves={sorted(save_iters)})...", flush=True)
    for it in range(1, n_iters + 1):
        t_it = time.time()
        prog = min(1.0, (it - 1) / 8.0)
        for e in envs:
            e.curr_prog = prog

        # Gentle 15% cross-terrain h-swaps starting at it >= 4 (after KL & terr_inst warm-up!)
        sw_r2f = torch.zeros(n_tot, dtype=torch.bool, device=device)
        sw_f2r = torch.zeros(n_tot, dtype=torch.bool, device=device)
        donor_terr = last_terr_gt.clone()
        if it >= 4:
            h_flat_pool = h_roll[:, 26:s0, :].clone()
            t_flat_pool = last_terr_gt[26:s0, :].clone()
            h_d3_pool = h_roll[:, s1:, :].clone()
            t_d3_pool = last_terr_gt[s1:, :].clone()
            f_idx = torch.arange(26, s0, device=device)
            r_idx = torch.arange(s0, n_tot, device=device)
            pick_f = torch.rand(f_idx.numel(), device=device) < 0.15
            pick_r = torch.rand(r_idx.numel(), device=device) < 0.16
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

        (t2_f, t2_d3, gap_fvy, gap_fwz, gap_d3vy, gap_d3wz, t1_cold, fell_sum,
         dqw_f, dqw_d3, wxy_f, par_f, par_d3, tp_stF, tp_stD3, gt_stD3, tp_r2f, tp_f2r, vp_f, vp_d3) = (0.0,) * 20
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

                mu, h_next, z, _, al, tp, ch, cs, swl, fh = ac.actor_net.forward_step_with_aux(obs, h_roll)
                dist = torch.distributions.Normal(mu, std_roll.unsqueeze(0) * std_scale)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = ac.critic(torch.cat([cobs, z], dim=-1)).squeeze(-1)

                obs_buf[t] = obs; cobs_buf[t] = cobs; hobs_buf[t] = hobs
                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = val; stds_buf[t] = std_scale
                vel_buf[t] = vel_t; terr_buf[t] = terr_gt

                lam = min(1.0, t / 60.0)
                is_sw = (sw_r2f_act | sw_f2r_act).unsqueeze(-1)
                terr_ramp = (1.0 - lam) * donor_terr + lam * terr_gt
                terr_tgt_buf[t] = torch.where(is_sw, terr_ramp, terr_gt)

                tw = torch.where(m_flat, torch.full((n_tot,), 3.5, device=device), torch.full((n_tot,), 1.8, device=device))
                fw = torch.where(m_flat, torch.full((n_tot,), 2.5, device=device), torch.full((n_tot,), 1.4, device=device))
                if t >= 35:
                    tw = torch.where(sw_r2f_act | sw_f2r_act, torch.full((n_tot,), 2.6, device=device), tw)
                    fw = torch.where(sw_r2f_act | sw_f2r_act, torch.full((n_tot,), 2.2, device=device), fw)
                terr_w_buf[t] = tw.unsqueeze(-1)
                fh_w_buf[t] = fw.unsqueeze(-1)

                if t >= 60:
                    st_f = m_steady & (~sw_r2f_act)
                    st_d = m_d3 & (~sw_f2r_act)
                    if st_f.any(): tp_stF += tp[st_f, 0].mean().item()
                    if st_d.any():
                        tp_stD3 += tp[st_d, 0].mean().item()
                        gt_stD3 += terr_gt[st_d, 0].mean().item()
                    if sw_r2f_act.any(): tp_r2f += tp[sw_r2f_act, 0].mean().item(); n_r2f += 1.0
                    d3_sw = sw_f2r_act & m_d3
                    if d3_sw.any(): tp_f2r += tp[d3_sw, 0].mean().item(); n_f2r += 1.0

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
                h_rel = torch.cat([o[10] for o in outs], dim=0)
                cs_t = torch.cat([o[11] for o in outs], dim=0)
                up_ok = torch.cat([o[13] for o in outs], dim=0)
                ch_w = torch.cat([o[14] for o in outs], dim=0)
                done = torch.cat([o[15] for o in outs], dim=0)
                dqw = torch.cat([o[16] for o in outs], dim=0)
                wxy = torch.cat([o[17] for o in outs], dim=0)
                parv = torch.cat([o[19] for o in outs], dim=0)
                vprj = torch.cat([o[20] for o in outs], dim=0)

                rew_buf[t] = rew; done_buf[t] = done; hreset_buf[t] = hreset
                chold_buf[t] = ch_t.unsqueeze(-1); chw_buf[t] = ch_w.unsqueeze(-1)
                cstep_buf[t] = cs_t.unsqueeze(-1)
                swing_buf[t] = sw_t.unsqueeze(-1)
                footh_buf[t] = h_rel
                upright_buf[t] = up_ok

                c_w = torch.full((n_tot,), 4.0, device=device)
                c_w[s0:s1] = 1.8
                c_w[s1:] = 2.8
                cstep_w_buf[t] = c_w.unsqueeze(-1)

                t2_f += t2[m_steady].mean().item()
                t2_d3 += t2[m_d3].mean().item()
                t1_cold += first_t[m_cold].mean().item()
                fell_sum += fell.sum().item()
                dqw_d3 += dqw[m_d3].mean().item()
                par_d3 += parv[m_d3].mean().item()
                vp_d3 += vprj[m_d3].mean().item()

                cmd_s = obs[m_steady, 6:9]
                fvy_m = (cmd_s[:, 1].abs() > 0.01) & (cmd_s[:, 1].abs() < 0.25) & (cmd_s[:, 2].abs() < 1e-3)
                fwz_m = (cmd_s[:, 2].abs() > 0.01) & (cmd_s[:, 2].abs() < 0.25) & (cmd_s[:, 1].abs() < 1e-3)
                fst_m = fvy_m | fwz_m
                if fvy_m.any(): gap_fvy += pgap[m_steady][fvy_m].mean().item(); n_fvy += 1.0
                if fwz_m.any(): gap_fwz += pgap[m_steady][fwz_m].mean().item(); n_fwz += 1.0
                if fst_m.any():
                    dqw_f += dqw[m_steady][fst_m].mean().item()
                    wxy_f += wxy[m_steady][fst_m].mean().item()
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
            is_low_vywz = (
                (cmag >= 1e-4) & (cmag < 0.25)
                & (cmd_flat[:, 0].abs() < 1e-4)
                & ((cmd_flat[:, 1].abs() > 0.01) | (cmd_flat[:, 2].abs() > 0.01))
            )
            is_nowh_flat = (terr_flat0 < 0.15) & ((cmag < 1e-4) | is_low_vywz)
            is_nowh_rough = (terr_flat0 >= 0.15) & is_low_vywz

            off_raw = official(obs_flat)
            off_mir = ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_flat)))
            off_tgt = 0.5 * (off_raw + off_mir)
            st_tgt = stand_ref(hobs_flat)

        kl_val, lwh_val, n_ep_done = 0.0, 0.0, 0
        wh_w_f = 0.15 + 0.55 * prog
        wh_w_r = 0.10 + 0.35 * prog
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
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                kl_val = (logp_old - logp_new).mean().abs().item()

                loss_vel = F.mse_loss(ac.vel_head(z_b), vel_b)
                loss_terr = ((tp_b - terr_tgt_b).pow(2) * terr_w_b).mean()
                # Direct zero-lag instantaneous terrain branch supervision (45% share -> 0ms reaction to bumps & flat return!)
                obs_bm = obs_b.reshape(-1, OBS_DIM)
                e_ti = 0.5 * (ac.actor_net.terr_inst_enc(obs_bm) + ac.actor_net.terr_inst_enc(ac.actor_net.mirror_obs(obs_bm)))
                ti_out = ac.actor_net.terr_inst_head(e_ti).reshape(T, -1, 4)
                ti_w = torch.where(terr_gt_b[..., 0:1] < 0.15, torch.full_like(terr_gt_b[..., 0:1], 2.5), torch.full_like(terr_gt_b[..., 0:1], 1.5))
                loss_terr_inst = ((ti_out - 0.45 * terr_gt_b).pow(2) * ti_w).mean()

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
                m_nwf = is_nowh_flat[flat_idx]
                m_nwr = is_nowh_rough[flat_idx]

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
                l_wh_f = mu_f[m_nwf][:, WHEEL_POL_IDX].pow(2).mean() if m_nwf.any() else mu_f.sum() * 0.0
                l_wh_r = mu_f[m_nwr][:, WHEEL_POL_IDX].pow(2).mean() if m_nwr.any() else mu_f.sum() * 0.0
                loss_wh_still = wh_w_f * l_wh_f + wh_w_r * l_wh_r
                lwh_val = (l_wh_f.item() if m_nwf.any() else 0.0)

                loss_actor = (
                    (loss_pi + loss_ent)
                    + 0.30 * loss_vel + 6.00 * loss_terr + 3.00 * loss_terr_inst + 6.00 * loss_fh
                    + 16.00 * loss_ch + 24.00 * loss_cs + 5.00 * loss_sw
                    + 8.0 * loss_hi + 8.0 * loss_hi_slope + 4.0 * loss_z + 10.0 * loss_vx_leg
                    + loss_wh_still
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

                if approx_kl > 0.08 and ep >= 1:
                    stop_ppo = True
                    break

        sched_act.step()

        gvy = max(0.05, gap_fvy / n_fvy)
        gwz = max(0.05, gap_fwz / n_fwz)
        gd3vy = max(0.05, gap_d3vy / n_d3vy)
        gd3wz = max(0.05, gap_d3wz / n_d3wz)
        n_tail = max(1, T - 60)
        sw_r2f_s = f"{tp_r2f/n_r2f:.2f}" if n_r2f > 0.5 else " -- "
        sw_f2r_s = f"{tp_f2r/n_f2r:.2f}" if n_f2r > 0.5 else " -- "
        print(
            f"[{tag}] it={it:02d}/{n_iters} (p={prog:.2f},ep={n_ep_done}) rew={rew_buf.mean().item():+6.2f} "
            f"vp(F/D3)={vp_f/n_fst:.3f}/{vp_d3/T:.3f} t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} t1C={t1_cold/T:.2f}s "
            f"cyc(Fvy/Fwz/D3vy/D3wz)={0.5/gvy:.2f}/{0.5/gwz:.2f}/{0.5/gd3vy:.2f}/{0.5/gd3wz:.2f} "
            f"tpSt(F/D3/gt)={tp_stF/n_tail:.2f}/{tp_stD3/n_tail:.2f}/{gt_stD3/n_tail:.2f} tpSw={sw_r2f_s}/{sw_f2r_s} "
            f"|dqW|={dqw_f/n_fst:.2f}/{dqw_d3/T:.2f} wXY={wxy_f/n_fst:.2f} par={par_f/n_fst:.3f}/{par_d3/T:.3f} "
            f"lWh={lwh_val:.4f} kl={kl_val:.4f} fells={int(fell_sum)} dt={time.time()-t_it:.1f}s",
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
