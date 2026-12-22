#!/usr/bin/env python3
"""
V19 Phase 3a — Fast Analytic Multi-Terrain Adaptive GRU-128 with 4D Continuous Terrain Vector
  - Warm-started from pure-flat teacher-level checkpoint ckpt_v19_p2i_it12.pt (strict=True!)
  - 3 fast analytic primitive-geom Warp envs (NO hfield EPA overhead, <2.5 GB VRAM, ~22 s/iter on T4!):
      * Flat (128 worlds, 50%): pure S10.xml plane
      * D/5  ( 64 worlds, 25%): sunk 45-deg bi-arc capsules (H=18.94mm, R=32.33mm, P=91.45mm)
      * D/3  ( 64 worlds, 25%): sunk 45-deg bi-arc capsules (H=54.00mm, R=92.18mm, P=260.74mm)
        (with flat apron outside |y| > 1.8m so robots also experience Flat <-> D/3 transitions!)
  - Exact 4D Continuous Terrain Vector via 16-point body-frame least-squares plane fit:
      terr_vec = [roughness_h, slope_x, slope_y, non_coplanarity]
      * Fed to Critic (cobs[:, 71:75]) AND supervised on GRU auxiliary head ac.terr_head(z_seq)
      * Cropped at ONNX export -> ONNX I/O unchanged: (obs [1,57], h_in [1,1,128]) -> (actions [1,16], h_out [1,1,128])
  - Terrain-Adaptive Lift Height:
      * Flat (roughness_h ~ 0): target_clr ~ 19mm, cap ~ 25mm, full thermal penalty -> keeps flat t2 ~ 100!
      * D/5  (roughness_h ~ 0.35): target_clr ~ 33mm
      * D/3  (roughness_h ~ 0.98): target_clr ~ 56mm (~3x flat lift!), relaxed thermal penalty to clear 54mm ridges!
  - 22 iters (2 Critic/terr_head warm-up + 20 PPO) -> ~490s on T4.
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
import warp as wp

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM, HIST_LEN,
    ROBOT2POLICY, POLICY2ROBOT,
    DOF_DEFAULT_POLICY_NP, DOF_DEFAULT_ROBOT_NP,
    ACTION_SCALE_ROBOT_NP, KP_BASE_NP, KD_BASE_NP, IS_WHEEL_NP, TAU_LIM_NP,
    _quat_rot_inv_t, MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
)
from train_s10_v19_p2_flat_ppo import WHEEL_RADIUS
from train_s10_v19_p2f_equiv_gru import FULL_H, EquivariantV19AC, export_equiv_onnx

WHEEL_BODIES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]

H_D5, R_D5, P_D5 = 0.01894, 0.03233, 0.09145
H_D3, R_D3, P_D3 = 0.05400, 0.09218, 0.26074


def build_sunk_capsule_45_xml(out_xml: Path, H: float, R: float, P: float, n_half_ridges: int, tag: str):
    """Exact 45-deg crest arc using sunk capsules (center z_c = H - R < 0) — fast analytic Warp collision."""
    txt = S10_XML.read_text(encoding="utf-8")
    mesh_abs = str((S10_XML.parent / "../meshes").resolve()) + "/"
    txt = txt.replace('meshdir="../meshes/"', f'meshdir="{mesh_abs}"')
    zc = H - R
    ridges = []
    for k in range(-n_half_ridges, n_half_ridges + 1):
        yk = k * P
        ridges.append(
            f'    <geom name="ridge_{tag}_{k+n_half_ridges:02d}" type="capsule" '
            f'fromto="-2.0 {yk:.6f} {zc:.6f} 2.0 {yk:.6f} {zc:.6f}" '
            f'size="{R:.6f}" condim="3" friction="1.5 0.01 0.01" rgba="0.45 0.40 0.35 1" group="0"/>'
        )
    ridge_block = "\n".join(ridges) + "\n"
    old_crlf = (
        '<geom name=\'floor\' pos=\'0 0 0\' size=\'100 100 .125\' type=\'plane\' material="MatPlane" condim=\'3\'\r\n'
        '          friction="1 0.01 0.01" group="0"/>'
    )
    old_lf = old_crlf.replace("\r\n", "\n")
    target = old_crlf if old_crlf in txt else old_lf
    assert target in txt, "floor geom not found"
    txt = txt.replace(target, target + "\n" + ridge_block, 1)
    out_xml.write_text(txt, encoding="utf-8")


class SingleTerrainWarpEnv:
    """Fast analytic Warp env for one terrain (Flat, D/5, or D/3) with exact 4D terrain vector."""
    def __init__(self, xml_path: Path, nworld: int, H: float, R: float, P: float, n_half_ridges: int,
                 name: str, device: str = "cuda", seed: int = 1930):
        self.name = name
        self.device = torch.device(device)
        self.nworld = nworld
        self.H = H
        self.R = R
        self.P = P
        self.y_ridge_max = (n_half_ridges + 0.5) * P if H > 0 else 0.0
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_model.opt.timestep = 0.002
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[7:23] = DOF_DEFAULT_ROBOT_NP
        self.mj_data.qpos[2] = 0.42 + H
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.m_wp = mjw.put_model(self.mj_model)
        self.d_wp = mjw.put_data(self.mj_model, self.mj_data, nworld=nworld, nconmax=40 * nworld, njmax=160 * nworld)

        self.wheel_bids = [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]
        assert all(b >= 0 for b in self.wheel_bids), f"Wheel body not found: {self.wheel_bids}"
        self.wheel_bids_t = torch.tensor(self.wheel_bids, dtype=torch.long, device=self.device)

        self.r2p = torch.tensor(ROBOT2POLICY, dtype=torch.long, device=self.device)
        self.p2r = torch.tensor(POLICY2ROBOT, dtype=torch.long, device=self.device)
        self.dof_def_pol = torch.tensor(DOF_DEFAULT_POLICY_NP, dtype=torch.float32, device=self.device)
        self.dof_def_rob = torch.tensor(DOF_DEFAULT_ROBOT_NP, dtype=torch.float32, device=self.device)
        self.act_scale_rob = torch.tensor(ACTION_SCALE_ROBOT_NP, dtype=torch.float32, device=self.device)
        self.kp_base = torch.tensor(KP_BASE_NP, dtype=torch.float32, device=self.device)
        self.kd_base = torch.tensor(KD_BASE_NP, dtype=torch.float32, device=self.device)
        self.is_wheel = torch.tensor(IS_WHEEL_NP, dtype=torch.bool, device=self.device)
        self.tau_lim = torch.tensor(TAU_LIM_NP, dtype=torch.float32, device=self.device)
        self.grav_vec = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device).expand(nworld, 3)

        # 16-point body-frame least-squares plane fit for exact 4D terrain vector
        w_xy = np.array([[+0.24, +0.20], [+0.24, -0.20], [-0.24, +0.20], [-0.24, -0.20]], dtype=np.float32)
        perim = np.array([[+0.08, 0.0], [-0.08, 0.0], [0.0, +0.08]], dtype=np.float32)
        pts_16 = np.concatenate([w_xy] + [w_xy + off[None, :] for off in perim], axis=0)
        self.pts_b = torch.tensor(pts_16, dtype=torch.float32, device=self.device)
        A = np.concatenate([pts_16, np.ones((16, 1), dtype=np.float32)], axis=1)
        self.ls_A = torch.tensor(A, dtype=torch.float32, device=self.device)
        self.ls_pinv = torch.tensor(np.linalg.pinv(A).astype(np.float32), dtype=torch.float32, device=self.device)

        self.init_qpos = torch.tensor(self.mj_data.qpos, dtype=torch.float32, device=self.device)
        self.kp_world = self.kp_base.unsqueeze(0).expand(nworld, 16).clone()
        self.kd_world = self.kd_base.unsqueeze(0).expand(nworld, 16).clone()
        self.cmd = torch.zeros(nworld, 3, device=self.device)
        self.last_act = torch.zeros(nworld, 16, device=self.device)
        self.obs_hist = torch.zeros(nworld, HIST_LEN, OBS_DIM, device=self.device)
        self.ep_step = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.next_switch = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.prev_dq_leg = torch.zeros(nworld, 12, device=self.device)

        self.win_len = 25
        self.vel_win = torch.zeros(nworld, self.win_len, 3, device=self.device)
        self.win_ptr = 0
        self.air_ema = torch.zeros(nworld, 4, device=self.device)
        self.clr_ema = torch.zeros(nworld, 4, device=self.device)
        self.last_pair = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.since_step = torch.zeros(nworld, device=self.device)
        self.prev_gap = torch.full((nworld,), 0.32, device=self.device)
        self.seg_xy0 = torch.zeros(nworld, 2, device=self.device)
        self.seg_yaw0 = torch.zeros(nworld, device=self.device)
        self.terr_vec = torch.zeros(nworld, 4, device=self.device)

        self.reset_idx(torch.arange(nworld, device=self.device))

    def _yaw(self, q: torch.Tensor) -> torch.Tensor:
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def sample_height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.H <= 0.0:
            return torch.zeros_like(y)
        in_box = (x.abs() <= 2.0) & (y.abs() <= self.y_ridge_max)
        # Nearest capsule center y_k = round(y / P) * P
        dy = y - torch.round(y / self.P) * self.P
        zc = self.H - self.R
        z_cap = zc + torch.sqrt((self.R * self.R - dy * dy).clamp(min=0.0))
        return torch.where(in_box, z_cap.clamp(min=0.0), torch.zeros_like(y))

    def compute_terr_vec(self, qpos: torch.Tensor) -> torch.Tensor:
        if self.H <= 0.0:
            return torch.zeros(self.nworld, 4, device=self.device)
        bx, by = qpos[:, 0:1], qpos[:, 1:2]
        yaw = self._yaw(qpos[:, 3:7])
        cy, sy = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
        px, py = self.pts_b[:, 0].unsqueeze(0), self.pts_b[:, 1].unsqueeze(0)
        wx = bx + cy * px - sy * py
        wy = by + sy * px + cy * py
        h = self.sample_height(wx, wy)
        coef = h @ self.ls_pinv.T
        slope_x, slope_y = coef[:, 0], coef[:, 1]
        res = h - coef @ self.ls_A.T
        roughness_h = (res.max(dim=-1).values - res.min(dim=-1).values) / 0.055
        non_cop = ((res[:, 0] + res[:, 3]) - (res[:, 1] + res[:, 2])).abs() / 0.055
        return torch.stack([roughness_h, slope_x, slope_y, non_cop], dim=-1)

    def _sample_commands(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        r = torch.rand(m, device=self.device)
        cmd = torch.zeros(m, 3, device=self.device)
        mag = 0.040 + 0.040 * torch.rand(m, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
        if self.H <= 0.0:
            m_vx = (r >= 0.14) & (r < 0.24)
            m_vy = (r >= 0.24) & (r < 0.54)
            m_wz = (r >= 0.54) & (r < 0.80)
            m_mix = (r >= 0.80) & (r < 0.88)
            m_hi = r >= 0.88
        else:
            # On rough terrain focus heavily on vy± (50%) and wz± (36%) + vx (6%) + zero (8%)
            m_vx = (r >= 0.08) & (r < 0.14)
            m_vy = (r >= 0.14) & (r < 0.64)
            m_wz = (r >= 0.64) & (r < 1.00)
            m_mix = torch.zeros(m, dtype=torch.bool, device=self.device)
            m_hi = torch.zeros(m, dtype=torch.bool, device=self.device)

        cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
        cmd[m_vy, 1] = mag[m_vy] * sgn[m_vy]
        cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
        if m_mix.any():
            nm = int(m_mix.sum())
            cmd[m_mix, 0] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_mix, 1] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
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

    def reset_idx(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        qpos[idx] = self.init_qpos.unsqueeze(0)
        qvel[idx] = 0.0
        if self.H > 0.0:
            # Random phase offset along Y + 15% near flat/wave boundary for transition experience
            sy = (torch.rand(m, device=self.device) - 0.5) * (0.8 * self.y_ridge_max)
            b_mask = torch.rand(m, device=self.device) < 0.15
            if b_mask.any():
                sy[b_mask] = (self.y_ridge_max - 0.15) * torch.where(torch.rand(int(b_mask.sum()), device=self.device) < 0.5, 1.0, -1.0)
            sx = (torch.rand(m, device=self.device) - 0.5) * 0.8
            qpos[idx, 0] = sx
            qpos[idx, 1] = sy
            qpos[idx, 2] = 0.42 + self.H
        qpos[idx, 7:23] += (torch.rand(m, 16, device=self.device) - 0.5) * 0.015

        self.kp_world[idx] = self.kp_base.unsqueeze(0) * (0.94 + 0.12 * torch.rand(m, 16, device=self.device))
        self.kd_world[idx] = self.kd_base.unsqueeze(0) * (0.94 + 0.12 * torch.rand(m, 16, device=self.device))
        self.last_act[idx] = 0.0
        self.ep_step[idx] = 0
        self.prev_dq_leg[idx] = 0.0
        self.vel_win[idx] = 0.0
        self.air_ema[idx] = 0.0
        self.clr_ema[idx] = 0.0
        self.last_pair[idx] = 0
        self.since_step[idx] = 0.0
        self.prev_gap[idx] = 0.32
        self._sample_commands(idx)
        mjw.forward(self.m_wp, self.d_wp)
        self.terr_vec = self.compute_terr_vec(qpos)
        obs_c = self._obs_cur()
        self.obs_hist[idx] = obs_c[idx].unsqueeze(1).expand(-1, HIST_LEN, -1)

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
        obs_c = self._obs_cur()
        obs_h = self.obs_hist.reshape(self.nworld, HIST_OBS_DIM)
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        xpos = wp.to_torch(self.d_wp.xpos)
        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        v_win = self.vel_win.mean(dim=1)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS - self.sample_height(wx, wy)).clamp(min=0.0)
        pad2 = torch.zeros(self.nworld, 2, device=self.device)
        cobs = torch.cat([obs_c, v_b, v_win - self.cmd, clr * 10.0, self.air_ema, self.terr_vec, pad2], dim=-1)
        vel_t = torch.stack([v_b[:, 0], v_b[:, 1], qvel[:, 5]], dim=-1)
        return obs_h, obs_c, cobs, vel_t, self.terr_vec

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
        xpos = wp.to_torch(self.d_wp.xpos)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS - self.sample_height(wx, wy)).clamp(min=0.0)
        air = (clr > 0.005).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.96 * self.air_ema + 0.04 * air
        self.clr_ema = 0.96 * self.clr_ema + 0.04 * clr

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

        # 1. Velocity tracking (extra boost on rough terrain so robot actively climbs over 54mm ridges!)
        rough_boost = 1.0 + 0.6 * rough_h.clamp(max=1.0)
        err_win = v_win - self.cmd
        r_vel_low = (
            12.0 * torch.exp(-((err_win[:, 0] / 0.012) ** 2))
            + 18.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.014) ** 2))
            + 18.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.014) ** 2))
            - 120.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 110.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 100.0 * err_win[:, 0].pow(2).clamp(max=0.05)
        )
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Zero-drift lock (strong on flat, softer on rough)
        flat_w = 1.0 - 0.55 * rough_h.clamp(max=1.0)
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(self._yaw(qpos[:, 3:7]) - self.seg_yaw0),
                           torch.cos(self._yaw(qpos[:, 3:7]) - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + dy_seg.pow(2) + 1e-8)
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

        # 3. Terrain-aware thermal penalty (full on flat -> t2~100, relaxed on rough -> climbs 54mm ridges!)
        heat_scale = (1.0 - 0.45 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = -0.014 * tau2_acc * heat_scale - 0.018 * ddq * heat_scale - 0.12 * act_rate

        # 4. Terrain-adaptive lift height target (Flat: 19mm -> D/5: 33mm -> D/3: 56mm!)
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        progress_gate = (v_proj / 0.036).clamp(min=0.0, max=1.0)

        target_clr = 0.019 + 0.038 * rough_h       # Flat: 19mm, D/5: 32mm, D/3: 56mm
        excess_cap = 0.025 + 0.050 * rough_h       # Flat: 25mm, D/5: 42mm, D/3: 74mm

        d1_only = (d1_air & (~d2_air)).float()
        d2_only = (d2_air & (~d1_air)).float()
        # On rough terrain give partial credit even before full progress so it discovers high lift over 54mm ridges!
        lift_gate = torch.maximum(progress_gate, 0.35 * (rough_h > 0.25).float())
        r_pair_min = (6.0 + 5.0 * rough_h) * lift_gate * (
            d1_only * (torch.minimum(clr[:, 0], clr[:, 3]) / target_clr).clamp(max=1.0)
            + d2_only * (torch.minimum(clr[:, 1], clr[:, 2]) / target_clr).clamp(max=1.0)
        )
        p_pair_diff = -8.0 * (
            d1_only * ((clr[:, 0] - clr[:, 3]).abs() / (0.015 + 0.012 * rough_h)).clamp(max=2.0)
            + d2_only * ((clr[:, 1] - clr[:, 2]).abs() / (0.015 + 0.012 * rough_h)).clamp(max=2.0)
        )
        p_excess_lift = -4.0 * ((clr - excess_cap.unsqueeze(-1)).clamp(min=0.0) / 0.010).sum(dim=-1)
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_pen = -5.0 * (self.since_step - 1.15).clamp(min=0.0)

        r_gait = is_low_step * (
            r_pair_min + p_pair_diff + p_excess_lift - 22.0 * both_air - 16.0 * air_imbal + stale_pen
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
        return rew, done.float(), fell.float(), tau2_acc, both_air, clr.max(dim=-1).values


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

    print("[V19-P3a] Building 3 analytic Warp envs: Flat(128) + D/5(64) + D/3(64) = 256 worlds...", flush=True)
    envs = [
        SingleTerrainWarpEnv(S10_XML, 128, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=1930),
        SingleTerrainWarpEnv(d5_xml,   64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=1931),
        SingleTerrainWarpEnv(d3_xml,   64, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=1932),
    ]
    n_tot = sum(e.nworld for e in envs)
    s0, s1 = envs[0].nworld, envs[0].nworld + envs[1].nworld
    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device)
    m_flat[:s0] = True
    m_d5 = torch.zeros(n_tot, dtype=torch.bool, device=device)
    m_d5[s0:s1] = True
    m_d3 = torch.zeros(n_tot, dtype=torch.bool, device=device)
    m_d3[s1:] = True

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
    init_ckpt = OUT_DRIVE / "ckpt_v19_p2i_it12.pt"
    ac.load_state_dict(torch.load(init_ckpt, map_location=device), strict=True)
    print(f"[V19-P3a] Warm-started from {init_ckpt.name} (strict=True!)", flush=True)
    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.080] * 12 + [0.022] * 4, device=device).log())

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
        {"params": hh_p, "lr": 1.0e-4, "weight_decay": 3.0e-3},
        {"params": act_p, "lr": 1.0e-4, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=5.0e-4, weight_decay=1.0e-4)

    warmup_iters = 2
    n_iters = 22
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3a] Starting Multi-Terrain 4D-Vector Adaptive BPTT PPO ({n_iters} iters x {T} steps)...", flush=True)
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
        t2_f, t2_d3, clr_f, clr_d5, clr_d3, both_sum, fell_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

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
                clr_max = torch.cat([o[5] for o in outs], dim=0)

                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = v; rew_buf[t] = rew; done_buf[t] = done
                t2_f += float(t2[m_flat].mean().item()); t2_d3 += float(t2[m_d3].mean().item())
                clr_f += float(clr_max[m_flat].mean().item())
                clr_d5 += float(clr_max[m_d5].mean().item())
                clr_d3 += float(clr_max[m_d3].mean().item())
                both_sum += float(b_air.mean().item()); fell_sum += float(fell.sum().item())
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
                    loss_terr = ((ac.terr_head(z_seq.detach()) - terr_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)
                    opt_crit.zero_grad(set_to_none=True)
                    opt_act.zero_grad(set_to_none=True)
                    (loss_v + 0.5 * loss_terr).backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                    opt_crit.step()
                    opt_act.step()
                    continue

                mean_seq, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
                std = ac.get_std()
                dist = torch.distributions.Normal(mean_seq, std)
                logp_new = dist.log_prob(act_buf[:, idx]).sum(dim=-1)
                log_ratio = (logp_new - logp_buf[:, idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float((((ratio - 1.0) - log_ratio) * vm).sum().item() / (vm.sum().item() + 1.0))
                if (_ep >= 1 or mb_i >= 1) and approx_kl > 0.025:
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

                loss_act = loss_pi - 0.0008 * ent + 12.0 * loss_zero + 3.0 * loss_hi + 0.10 * loss_vel + 0.40 * loss_terr
                opt_act.zero_grad(set_to_none=True)
                opt_crit.zero_grad(set_to_none=True)
                (loss_act + 0.5 * loss_v).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.6)
                opt_act.step()
                opt_crit.step()
        if it > warmup_iters:
            sched_act.step()

        if it % 4 == 0 or it == 1 or it == n_iters:
            mode = "WARM" if it <= warmup_iters else "PPO "
            print(
                f"[{mode}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} "
                f"clr(F/D5/D3)={clr_f/T*1000:4.1f}/{clr_d5/T*1000:4.1f}/{clr_d3/T*1000:4.1f}mm "
                f"both={both_sum/T*100:4.1f}% kl={approx_kl:.4f} l_t={loss_terr.item():.4f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (12, n_iters):
            tag = f"v19_p3a_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_equiv_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P3a] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3a] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
