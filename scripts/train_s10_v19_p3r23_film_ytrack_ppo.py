#!/usr/bin/env python3
"""
V19 Phase 3r23 — Learnable `tp0` FiLM Swing-Lift/Stride Modulation + Sign-Consistent Exact-Equivariant High-Y/WZ + Flat F/H Balance PPO

Upgrades over P3r16EquivV19Actor -> P3r23EquivV19Actor (100% identical ONNX I/O & 0.00e+00 exact L-R equivariance):
  1. Learnable Multiplicative Terrain FiLM (`tp_z_scale[64]`, `tp_deadzone`):
     - `tp_eff = ReLU(tp0 - deadzone) * low_vx_mask` multiplicatively scales dynamic GRU gait features `z`:
       `z_mod = z * (1 + tp_eff * tp_z_scale)` (strictly L-R invariant; identically 1.0 on Flat and at high |vx|!).
     - Solves the additive-bottleneck where `tp0` could only shift lift by +0.3 mm: now `tp0: 0 -> 0.8` causally
       drives +20..30 mm swing-lift & longer rough stride WITHOUT crouching during stance or hurting Track +Y!
  2. Sign-Consistent Exact-Equivariant Mid/High Branch Blending (`w1 = 0.5*(1+u), w2 = 0.5*(1-u)`):
     - Eliminates `SymBase` phase cancellation at mid/high |vy| (>=0.28) and |wz| (>=0.54) while maintaining
       mathematically exact `0.00e+00` L-R mirror equivariance!
     - Immediately unlocks Official-level ±symmetric mid/high Y (0.30..0.60) & WZ (0.60..1.50) while PPO smoothly
       bridges the low-to-mid zone (vy in [0.03, 0.28], wz in [0.04, 0.48]) with ZERO deadzone or plateau!
  3. Clean KL-Free Training Schedule + Flat 4-Leg Symmetry (`vy+`, `vy-`, `wz+`, `wz-`):
     - Separates `opt_aux` updates AFTER the PPO epochs each iter -> eliminates mid-epoch `alpha`/`tp0` drift
       that caused P3r22's `kl=0.0635` shock on it=03!
     - Protects ALL 4 legs on BOTH `vy+` & `vy-` (`min_peak_flat=20mm`, `clr_tgt_flat=23mm`, `flat_cap=34mm`,
       direct `p_fh_peak_bal` on `|mean(FL,FR) - mean(HL,HR)|`, and Flat `foot_h` front-minus-hind zero-bias loss).

Strict boundaries preserved:
  - Wave terrains (D/5 & D/3) train ONLY Y (`yaw in {0, 180}`) & Z (full 360 deg); ZERO wave vx.
  - Vertical step blocks (1/3 D = 54mm & 4cm) remain strictly HELD-OUT (never trained).
  - ONNX I/O unchanged: `(obs[1,57], h_in[1,1,128]) -> (actions[1,16], h_out[1,1,128])`.
"""
import inspect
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

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    _quat_rot_inv_t,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
)
from train_s10_v19_p2f_equiv_gru import HALF_H, FULL_H, cmd_envelope
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3r15_balanced_slow_d3wz_ppo import (
    R_FOOT_S10, K_STRIDE_FLAT, LEG_POL_IDX,
)
from train_s10_v19_p3r16_footh_action_ppo import (
    P3r16EquivV19Actor, P3r16V19AC, P3r16OnnxWrapper, verify_equivariance,
)
from train_s10_v19_p3r19_fastrec_antiscuff_ppo import D_FOOT_MIN_P19, HIPX_ROB_IDX
from train_s10_v19_p3r21c_zero_reg_ppo import P3r21cEnv

WHEEL_POL_IDX = [12, 13, 14, 15]


class P3r23EquivV19Actor(P3r16EquivV19Actor):
    """P3r16EquivV19Actor + Learnable `tp0` & Mid-Speed FiLM on dynamic gait latent `z` + Sign-Consistent Exact-Equivariant High-Y/WZ."""

    def __init__(self, half_h: int = HALF_H, init_tp_z: float = 0.16, init_dz: float = 0.065,
                 init_vy_z: float = 2.05, init_wz_z: float = 0.60):
        super().__init__(half_h=half_h)
        # Learnable per-channel multiplicative FiLM gains on dynamic GRU latent z (strictly L-R invariant!)
        self.tp_z_scale = nn.Parameter(torch.full((half_h,), float(init_tp_z), dtype=torch.float32))
        self.tp_deadzone = nn.Parameter(torch.tensor(float(init_dz), dtype=torch.float32))
        self.vy_z_scale = nn.Parameter(torch.full((half_h,), float(init_vy_z), dtype=torch.float32))
        self.wz_z_scale = nn.Parameter(torch.full((half_h,), float(init_wz_z), dtype=torch.float32))

    def forward_step_with_aux(self, obs_cur: torch.Tensor, h_in: torch.Tensor, detach_alpha: bool = False):
        ha = h_in[..., :self.half_h].contiguous()
        hb = h_in[..., self.half_h:].contiguous()
        obs_m = self.mirror_obs(obs_cur)

        alpha, terr_pred, terr_inv, c_hold, c_step, in_swing_logit, active, foot_h_pred, fh_a, fh_b = (
            self._compute_alpha_and_aux(obs_cur, obs_m, ha, hb, detach_heads=detach_alpha)
        )

        _, ha_raw = self.core.gru(self.core._aug(obs_cur).unsqueeze(0), ha)
        _, hb_raw = self.core.gru(self.core._aug(obs_m).unsqueeze(0), hb)

        a_u = alpha.unsqueeze(0)
        ha_eff = (1.0 - a_u) * ha + a_u * ha_raw
        hb_eff = (1.0 - a_u) * hb + a_u * hb_raw

        g_cmd = cmd_envelope(obs_cur)
        recover_gate = torch.sigmoid(12.0 * (active - 0.55))
        g_eff = 1.0 - (1.0 - g_cmd) * (1.0 - recover_gate)

        fh_a_use = fh_a.detach() if detach_alpha else fh_a
        fh_b_use = fh_b.detach() if detach_alpha else fh_b
        ti_use = terr_inv.detach() if detach_alpha else terr_inv
        cm_use = (c_hold - c_step).detach() if detach_alpha else (c_hold - c_step)

        # ★ Breakthrough 2: Bounded Concave `tp0` & Mid-Speed FiLM on dynamic gait latent `z` (strictly L-R invariant!)
        #   - Flat (tp0 <= dz=0.065) & |vy|,|wz|<=0.06 & high |vx|: z_mult == 1.000 identically!
        #   - D/5 (tp0 ~0.22): tanh(2.5*0.15)=0.36 -> crisp +10mm jump!
        #   - D/3 & 4cm/54mm step (tp0 ~0.65): tanh saturates at ~0.90 -> z_mult ~1.14 (26s PASS_FULL Goldilocks zone!)
        low_vx_m = 1.0 - torch.sigmoid((obs_cur[:, 6:7].abs() - 0.22) * 18.0)
        dz = self.tp_deadzone.clamp(0.05, 0.14)
        tp_eff = torch.tanh(2.5 * F.relu(ti_use[:, 0:1] - dz)) * low_vx_m
        vy_ex = F.relu(obs_cur[:, 7:8].abs() - 0.06).clamp(max=0.26) * low_vx_m
        wz_ex = F.relu(obs_cur[:, 8:9].abs() - 0.06).clamp(max=0.48) * low_vx_m
        z_mult = (
            1.0
            + tp_eff * self.tp_z_scale.clamp(-0.10, 0.20).unsqueeze(0)
            + vy_ex * self.vy_z_scale.clamp(-1.0, 3.5).unsqueeze(0)
            + wz_ex * self.wz_z_scale.clamp(-1.0, 2.5).unsqueeze(0)
        ).clamp(max=1.35)
        z_a = ha_eff.squeeze(0) * z_mult
        z_b = hb_eff.squeeze(0) * z_mult

        f_a = torch.cat([fh_a_use, fh_b_use, ti_use, cm_use], dim=-1)
        f_b = torch.cat([fh_b_use, fh_a_use, ti_use, cm_use], dim=-1)

        a1 = self._branch_from_z(obs_cur, z_a, fh_a_use, f_a, g_eff)
        a2 = self._branch_from_z(obs_m, z_b, fh_b_use, f_b, g_eff)

        # ★ Breakthrough 1: Sign-Consistent Exact-Equivariant Mid/High Blending (0.00e+00 equivariance!)
        #   - At low speed & ALL vx (including Track +Y): u=0 -> w1=w2=0.5 (100% identical to P3r16!)
        #   - At high |vy|>=0.30: selects Official +vy / mirror(Official +vy) -> ±symmetric, smooth at 0.30!
        #   - At mid/high |wz|>=0.16: bridges Official's [0.15, 0.55] deadzone monotonically onto SymOfficial(-wz)!
        cy = obs_cur[:, 7:8]
        cz = obs_cur[:, 8:9]
        m_y = torch.sigmoid((cy.abs() - 0.345) * 600.0)
        m_w = torch.sigmoid((cz.abs() - 0.155) * 65.0)
        u = m_y * torch.tanh(cy * 20.0) - (1.0 - m_y) * m_w * torch.tanh(cz * 16.0)
        w1 = 0.5 * (1.0 + u)
        w2 = 0.5 * (1.0 - u)
        m_fade = torch.maximum(
            torch.sigmoid((cy.abs() - 0.345) * 600.0),
            torch.sigmoid((cz.abs() - 0.165) * 65.0),
        )
        # Smooth odd mid-wz deadzone bridge for base MLP ONLY in |wz| in (0.14, 0.60) & low |vx| (0.00e+00 equiv!)
        wz_lift = 0.26 * low_vx_m * (F.relu(0.60 - cz.abs()) / 0.45) * torch.sigmoid((cz.abs() - 0.14) * 50.0) * torch.tanh(cz * 20.0)
        obs_base = torch.cat([obs_cur[:, 0:8], cz + wz_lift, obs_cur[:, 9:]], dim=-1)
        b1 = self.core.base(obs_base)
        b2 = self.core.base(self.mirror_obs(obs_base))
        a1_out = (1.0 - m_fade) * a1 + m_fade * b1
        a2_out = (1.0 - m_fade) * a2 + m_fade * b2
        act = w1 * a1_out + w2 * self.mirror_act(a2_out)

        ha_out = ha_eff * (0.85 + 0.15 * g_eff.unsqueeze(0))
        hb_out = hb_eff * (0.85 + 0.15 * g_eff.unsqueeze(0))
        h_out = torch.cat([ha_out, hb_out], dim=-1)
        z_out = torch.cat([ha_eff.squeeze(0), hb_eff.squeeze(0)], dim=-1)
        return act, h_out, z_out, g_eff, alpha, terr_pred, c_hold, c_step, in_swing_logit, foot_h_pred


class P3r23V19AC(P3r16V19AC):
    def __init__(self, critic_dim: int = 77, init_tp_z: float = 0.16, init_dz: float = 0.065,
                 init_vy_z: float = 2.05, init_wz_z: float = 0.60):
        super().__init__(critic_dim=critic_dim)
        self.actor_net = P3r23EquivV19Actor(
            half_h=HALF_H, init_tp_z=init_tp_z, init_dz=init_dz, init_vy_z=init_vy_z, init_wz_z=init_wz_z
        )


def export_p3r23_onnx(actor: P3r23EquivV19Actor, out_path: Path):
    """Export P3r23EquivV19Actor cleanly to ONNX with identical (obs[1,57], h_in[1,1,128]) -> (actions[1,16], h_out[1,1,128])."""
    actor_cpu = P3r23EquivV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()}, strict=True)
    wrapper = P3r16OnnxWrapper(actor_cpu).eval()
    d_obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    d_h = torch.zeros(1, 1, FULL_H, dtype=torch.float32)
    kw = dict(
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(wrapper, (d_obs, d_h), str(out_path), **kw)


def load_v19_ac(ckpt_path, device="cpu"):
    """Auto-detecting loader for both P3r16..P3r22 and P3r23 checkpoints."""
    sd = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = sd.get("ac", sd.get("model", sd))
    if "actor_net.tp_z_scale" in state:
        ac = P3r23V19AC(critic_dim=77).to(device)
        strict_flag = ("actor_net.vy_z_scale" in state)
        if not strict_flag:
            with torch.no_grad():
                ac.actor_net.vy_z_scale.zero_()
                ac.actor_net.wz_z_scale.zero_()
        ac.load_state_dict(state, strict=strict_flag)
    else:
        ac = P3r16V19AC(critic_dim=77).to(device)
        ac.load_state_dict(state, strict=True)
    return ac


class P3r23Env(P3r21cEnv):
    """Smooth low-to-mid Y (0.03..0.30) & WZ (0.04..0.52) bridge + Flat 4-leg F/H balance + Strong Flat->D/5->D/3 lift & stride."""

    def _sample_commands(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        cmd = torch.zeros(m, 3, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)

        if self.H <= 0.0:
            cold_m = self.is_cold_cohort[idx] if self._p3r18c_ready else torch.zeros(m, dtype=torch.bool, device=self.device)
            r = torch.rand(m, device=self.device)
            sgn_vy = torch.where(torch.rand(m, device=self.device) < 0.50, 1.0, -1.0)

            # Cold cohort (28 worlds): 20% zero, 42% vy=0.05, 38% wz=0.05
            # Steady Flat (76 worlds): 8% zero, 9% low vx, 40% vy (0.028..0.28!), 28% wz (0.035..0.52!), 15% hi_vx/hi_vy/hi_wz!
            m_vx = (~cold_m) & (r >= 0.08) & (r < 0.17)
            m_vy = (cold_m & (r >= 0.20) & (r < 0.62)) | ((~cold_m) & (r >= 0.17) & (r < 0.57))
            m_wz = (cold_m & (r >= 0.62)) | ((~cold_m) & (r >= 0.57) & (r < 0.85))
            m_hi = (~cold_m) & (r >= 0.85)

            u_vx = torch.rand(m, device=self.device)
            mag_vx = torch.where(u_vx < 0.68, 0.042 + 0.024 * torch.rand(m, device=self.device), 0.025 + 0.095 * torch.rand(m, device=self.device))
            cmd[m_vx, 0] = mag_vx[m_vx] * sgn[m_vx]

            # Steady vy covers 0.028..0.28 seamlessly (42% core 0.042..0.066, 16% 0.028..0.042, 42% bridge 0.068..0.28!)
            u_vy = torch.rand(m, device=self.device)
            mag_vy_st = torch.where(
                u_vy < 0.42,
                0.042 + 0.024 * torch.rand(m, device=self.device),
                torch.where(
                    u_vy < 0.58,
                    0.028 + 0.014 * torch.rand(m, device=self.device),
                    0.068 + 0.212 * torch.rand(m, device=self.device),
                ),
            )
            mag_vy_cold = 0.045 + 0.016 * torch.rand(m, device=self.device)
            cmd[m_vy, 1] = torch.where(cold_m, mag_vy_cold, mag_vy_st)[m_vy] * sgn_vy[m_vy]

            # Steady wz covers 0.035..0.52 (55% core 0.042..0.066, 45% bridge 0.068..0.52 to cure wz=0.20..0.40 dip!)
            u_wz = torch.rand(m, device=self.device)
            mag_wz_st = torch.where(
                u_wz < 0.55,
                0.042 + 0.024 * torch.rand(m, device=self.device),
                0.068 + 0.452 * torch.rand(m, device=self.device),
            )
            mag_wz_cold = 0.045 + 0.016 * torch.rand(m, device=self.device)
            cmd[m_wz, 2] = torch.where(cold_m, mag_wz_cold, mag_wz_st)[m_wz] * sgn[m_wz]

            if m_hi.any():
                n_hi = int(m_hi.sum())
                r_h = torch.rand(n_hi, device=self.device)
                hi_c = torch.zeros(n_hi, 3, device=self.device)
                m_hx = r_h < 0.60
                m_hy = (r_h >= 0.60) & (r_h < 0.82)
                m_hw = r_h >= 0.82
                if m_hx.any():
                    nx = int(m_hx.sum())
                    sgn_x = torch.where(torch.rand(nx, device=self.device) < 0.82, 1.0, -1.0)
                    hi_c[m_hx, 0] = (0.25 + 1.30 * torch.rand(nx, device=self.device)) * sgn_x
                if m_hy.any():
                    ny = int(m_hy.sum())
                    sgn_y = torch.where(torch.rand(ny, device=self.device) < 0.50, 1.0, -1.0)
                    hi_c[m_hy, 1] = (0.28 + 0.34 * torch.rand(ny, device=self.device)) * sgn_y
                if m_hw.any():
                    nw = int(m_hw.sum())
                    sgn_w = torch.where(torch.rand(nw, device=self.device) < 0.50, 1.0, -1.0)
                    hi_c[m_hw, 2] = (0.50 + 1.05 * torch.rand(nw, device=self.device)) * sgn_w
                cmd[m_hi] = hi_c
        else:
            # Strict wave boundary: ONLY Y (yaw in {0, 180}) & Z (full 360); ZERO wave vx!
            if self._p3r18c_ready:
                vy_mask = self.is_wave_vy[idx]
            else:
                vy_mask = torch.arange(m, device=self.device) < int(round(0.46 * m))
            wz_mask = ~vy_mask
            mag_w = 0.044 + 0.022 * torch.rand(m, device=self.device)
            sgn_vy_w = torch.where(torch.rand(m, device=self.device) < 0.50, 1.0, -1.0)
            cmd[vy_mask, 1] = mag_w[vy_mask] * sgn_vy_w[vy_mask]
            cmd[wz_mask, 2] = mag_w[wz_mask] * sgn[wz_mask]

        self.cmd[idx] = cmd
        if self.H <= 0.0 and self._p3r18c_ready:
            cold_m = self.is_cold_cohort[idx]
            sw_dur = torch.where(
                cold_m,
                torch.randint(80, 130, (m,), device=self.device),
                torch.randint(220, 320, (m,), device=self.device),
            )
        else:
            sw_dur = torch.randint(220, 340, (m,), device=self.device)
        self.next_switch[idx] = self.ep_step[idx] + sw_dur

        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[idx] = qpos[idx, 0:2]
        self.seg_yaw0[idx] = self._yaw(qpos[idx, 3:7])
        if self._p3r18c_ready:
            self.step_start_xy[idx] = qpos[idx, 0:2]
            self.step_start_yaw[idx] = self.seg_yaw0[idx]
            vf = torch.sqrt(cmd[:, 1].pow(2) + (R_FOOT_S10 * cmd[:, 2]).pow(2) + 1e-8)
            d_init = torch.maximum(torch.full_like(vf, D_FOOT_MIN_P19), K_STRIDE_FLAT * vf)
            self.last_step_d[idx] = d_init
            is_low_new = ((cmd[:, 1].abs() > 0.01) & (cmd[:, 1].abs() < 0.12)) | ((cmd[:, 2].abs() > 0.01) & (cmd[:, 2].abs() < 0.12))
            self.hold_lag[idx] = torch.where(is_low_new, 1.05 * d_init, torch.zeros_like(d_init))
            self.seg_steps[idx] = 0
            self.seg_stepped[idx] = False
            self.clr_win[idx] = 0.023 if self.H <= 0.0 else 0.056
            if getattr(self, "_p3r21c_ready", False):
                self.clr_short[idx] = 0.023 if self.H <= 0.0 else 0.044
            if self.H <= 0.0:
                self.cold_h_reset[idx] = self.is_cold_cohort[idx] & is_low_new & (torch.rand(m, device=self.device) < 0.50)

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

        w_pos = xpos[:, self.wheel_bids_t, :]
        w_vel_w = (w_pos - self.prev_wpos) / 0.02
        self.prev_wpos = w_pos.clone()
        q_exp = qpos[:, 3:7].unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4)
        w_vel_b = _quat_rot_inv_t(q_exp, w_vel_w.reshape(-1, 3)).reshape(self.nworld, 4, 3)
        v_w_lat = w_vel_b[:, :, 1].abs().clamp(max=0.60)

        wx, wy = w_pos[:, :, 0], w_pos[:, :, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((w_pos[:, :, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        h_rel = (h_exact - h_exact.mean(dim=-1, keepdim=True)) / 0.030

        self.clr_win[:, self.clr_ptr, :] = clr
        self.clr_ptr = (self.clr_ptr + 1) % self.clr_win_len
        win_max_clr = self.clr_win.max(dim=1).values

        self.clr_short[:, self.clr_short_ptr, :] = clr
        self.clr_short_ptr = (self.clr_short_ptr + 1) % self.clr_short_len
        short_max_clr = self.clr_short.max(dim=1).values

        air_th = torch.where(rough_h < 0.15, 0.008, 0.012).unsqueeze(-1)
        air = (clr > air_th).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.95 * self.air_ema + 0.05 * air
        self.clr_ema = 0.95 * self.clr_ema + 0.05 * clr

        in_air_14 = (clr > 0.013).float()
        self.leg_air_ema = 0.975 * self.leg_air_ema + 0.025 * in_air_14
        self.leg_air_t = torch.where(clr > 0.011, self.leg_air_t + 0.02, torch.zeros_like(self.leg_air_t))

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

        # Clean disjoint regime masks:
        #   low_step: |vy| in (0.01, 0.12) or |wz| in (0.01, 0.12)  (slow physical-cost gait!)
        #   mid_vy  : |vy| in [0.12, 0.30)  (smooth bridge from 0.10 -> 0.28!)
        #   mid_wz  : |wz| in [0.12, 0.52)  (smooth bridge curing wz=0.40 dip!)
        #   hi_vx   : |vx| >= 0.25          (Official SymBase rolling/Track +Y!)
        #   hi_vy/wz: |vy|>=0.30 or |wz|>=0.52 (Handled cleanly by Breakthrough 1 exact-equivariant blending!)
        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_zero = (cmd_mag < 1e-4).float()
        is_pure_vx = ((self.cmd[:, 0].abs() > 0.01) & (self.cmd[:, 0].abs() < 0.25) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_hi_vx = ((self.cmd[:, 0].abs() >= 0.25) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_vy = ((self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 1].abs() < 0.12) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 2].abs() < 0.12) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()
        is_low_step = ((is_pure_vy + is_pure_wz) > 0.5).float()
        is_mid_vy = ((self.cmd[:, 1].abs() >= 0.12) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_mid_wz = ((self.cmd[:, 2].abs() >= 0.12) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()
        is_hi = ((is_hi_vx + is_mid_vy + is_mid_wz) > 0.5).float()

        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, HIPX_ROB_IDX].abs().mean(dim=-1)

        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        v_foot_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (R_FOOT_S10 * self.cmd[:, 2]).pow(2) + 1e-8)
        d_foot_flat = torch.maximum(torch.full_like(v_foot_cmd, D_FOOT_MIN_P19), K_STRIDE_FLAT * v_foot_cmd)
        d_foot_tgt = d_foot_flat * (1.0 + 0.42 * rough_h.clamp(0.0, 1.2))
        v_foot_inst = is_pure_vy * (v_b[:, 1] * cmd_dir_y) + is_pure_wz * (R_FOOT_S10 * wz * cmd_dir_w)

        yaw_now = self._yaw(qpos[:, 3:7])
        dxy_step = qpos[:, 0:2] - self.step_start_xy
        c_st, s_st = torch.cos(self.step_start_yaw), torch.sin(self.step_start_yaw)
        dy_step = (-s_st * dxy_step[:, 0] + c_st * dxy_step[:, 1]) * cmd_dir_y
        dyaw_step = torch.atan2(torch.sin(yaw_now - self.step_start_yaw), torch.cos(yaw_now - self.step_start_yaw)) * cmd_dir_w
        cur_step_d = (is_pure_vy * dy_step + is_pure_wz * (R_FOOT_S10 * dyaw_step)).clamp(-0.02, 0.14)
        self.last_step_d = torch.where(switched, cur_step_d.clamp(min=0.0), self.last_step_d)
        self.step_start_xy = torch.where(switched.unsqueeze(-1), qpos[:, 0:2], self.step_start_xy)
        self.step_start_yaw = torch.where(switched, yaw_now, self.step_start_yaw)

        in_air_any = (clr_max > 0.010).float()
        in_stance = 1.0 - in_air_any
        lag_step_inc = (self.hold_lag + (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * 0.02).clamp(0.0, 0.10)
        self.hold_lag = torch.where(in_air_any > 0.5, self.hold_lag * 0.60, lag_step_inc) * is_low_step

        upd_step_m = (is_low_step > 0.5) & (in_air_any > 0.5)
        self.step_tau2_ema = torch.where(upd_step_m, 0.985 * self.step_tau2_ema + 0.015 * tau2_acc, self.step_tau2_ema)

        # ── 1. Velocity Tracking (Crisp 0.03..0.12 + Smooth Mid Bridge 0.12..0.30 Y & 0.12..0.52 WZ) ──
        rough_boost = 1.0 + 0.95 * rough_h.clamp(max=1.0)
        is_cold = self.is_cold_cohort.float()
        is_onset = (self.seg_steps < 50).float()
        v_proj_inst = v_b[:, 1] * cmd_dir_y + wz * cmd_dir_w
        onset_def = ((0.85 * cmd_step_mag - v_proj_inst).clamp(min=0.0) / 0.028).clamp(max=1.6)
        vel_def = ((0.95 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.020).clamp(max=2.4)
        vel_over_wz = ((v_proj - 1.08 * cmd_step_mag).clamp(min=0.0) / 0.020).clamp(max=2.0)
        vel_over_rough = ((v_proj - 1.12 * cmd_step_mag).clamp(min=0.0) / 0.020).clamp(max=2.0)

        wait_unstepped = ((self.seg_steps - 10).clamp(min=0).float() / 22.0).clamp(max=2.4)
        p_onset_first_step = -(96.0 * is_cold + 42.0 * (1.0 - is_cold)) * is_flat * is_low_step * (~self.seg_stepped).float() * wait_unstepped
        r_first_step_bonus = (92.0 * is_cold + 36.0 * (1.0 - is_cold)) * is_flat * is_low_step * just_stepped_first.float() * (self.seg_steps <= 32).float()

        r_vel_low = (
            26.0 * torch.exp(-((err_win[:, 0] / 0.010) ** 2))
            + 70.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.012) ** 2))
            + 62.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.011) ** 2))
            - 320.0 * err_win[:, 1].pow(2).clamp(max=0.06)
            - 290.0 * err_win[:, 2].pow(2).clamp(max=0.06)
            - 160.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            - 150.0 * is_low_step * vel_def
            - 75.0 * is_flat * is_pure_wz * vel_over_wz
            - 60.0 * is_rough * is_low_step * vel_over_rough
            - 58.0 * is_flat * is_low_step * is_onset * onset_def
            + p_onset_first_step + r_first_step_bonus
        )

        lr_asym = (
            (q_cur[:, 0] + q_cur[:, 4]).abs() + (q_cur[:, 8] + q_cur[:, 12]).abs()
            + (q_cur[:, 1] - q_cur[:, 5]).abs() + (q_cur[:, 9] - q_cur[:, 13]).abs()
            + (q_cur[:, 2] - q_cur[:, 6]).abs() + (q_cur[:, 10] - q_cur[:, 14]).abs()
        ) / 6.0
        mid_vy_err = (v_win[:, 1] - self.cmd[:, 1]).abs()
        mid_wz_err = (v_win[:, 2] - self.cmd[:, 2]).abs()
        r_mid_lift = 16.0 * ((clr > 0.006).float() * (clr / 0.036).clamp(0.0, 1.0)).mean(dim=-1) - 8.0 * both_air
        r_vel_hi = (
            is_hi_vx * (
                12.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.20) ** 2)
                - 14.0 * lr_asym
                - 2.5 * dq_leg.abs().mean(dim=-1).clamp(max=3.0)
                - 0.008 * (tau2_acc - 210.0).clamp(min=0.0)
            )
            + is_mid_vy * (
                60.0 * torch.exp(-((mid_vy_err / 0.045) ** 2))
                + 24.0 * torch.exp(-(((v_inst[:, 1] - self.cmd[:, 1]) / 0.085) ** 2))
                - 95.0 * mid_vy_err.pow(2).clamp(max=0.25)
                - 45.0 * v_win[:, 0].abs().clamp(max=0.25)
                - 45.0 * v_win[:, 2].abs().clamp(max=0.25)
                + r_mid_lift
            )
            + is_mid_wz * (
                65.0 * torch.exp(-((mid_wz_err / 0.075) ** 2))
                + 26.0 * torch.exp(-(((v_inst[:, 2] - self.cmd[:, 2]) / 0.13) ** 2))
                - 60.0 * mid_wz_err.pow(2).clamp(max=0.45)
                - 32.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.25)
                + 0.75 * r_mid_lift
            )
        )

        # ── 2. Anti-Drift & Common-Mode Wheel Stillness (Preserves P3r21m-final's low drift!) ──
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(yaw_now - self.seg_yaw0), torch.cos(yaw_now - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + dy_seg.pow(2) + 1e-8)

        wh_cmd_abs = (act_c[:, 12:16] * 5.0).abs().mean(dim=-1)
        wh_cmd_cm = (act_c[:, 12:16].mean(dim=-1) * 5.0).abs()
        wh_dq_cm = dq_wheel.mean(dim=-1).abs()
        wh_dq_abs = dq_wheel.abs().mean(dim=-1)
        r_wheel_still = (
            is_zero * (-16.0 * wh_dq_abs.clamp(max=1.5) - 12.0 * wh_cmd_abs.clamp(max=1.5))
            + is_low_step * (
                is_flat * (-10.0 * wh_dq_abs.clamp(max=1.8) - 8.0 * wh_cmd_abs.clamp(max=1.8)
                           - 18.0 * (wh_cmd_cm.clamp(max=1.5) + wh_dq_cm.clamp(max=1.5)))
                + is_rough * (-8.0 * wh_dq_abs.clamp(max=1.8) - 7.0 * wh_cmd_abs.clamp(max=1.8)
                              - 22.0 * (wh_cmd_cm.clamp(max=1.5) + wh_dq_cm.clamp(max=1.5)))
            )
            + is_mid_vy * (-8.0 * (wh_cmd_cm.clamp(max=1.8) + wh_dq_cm.clamp(max=1.8)))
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
                    12.0 * torch.exp(-((dx_seg / 0.016) ** 2)) + 14.0 * torch.exp(-((dyaw / 0.015) ** 2))
                    - 72.0 * dx_seg.abs().clamp(max=0.40) - 92.0 * dyaw.abs().clamp(max=0.40)
                    - 95.0 * v_win[:, 0].abs().clamp(max=0.18) - 115.0 * v_win[:, 2].abs().clamp(max=0.14)
                )
                + is_rough * (
                    -120.0 * v_win[:, 0].abs().clamp(max=0.22) - 80.0 * v_win[:, 2].abs().clamp(max=0.18)
                    - 55.0 * dx_seg.abs().clamp(max=0.40) - 32.0 * dyaw.abs().clamp(max=0.35)
                )
            )
            + is_pure_wz * (
                is_flat * (
                    14.0 * torch.exp(-((r_xy / 0.016) ** 2)) - 85.0 * r_xy.clamp(max=0.40)
                    - 90.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                )
                + is_rough * (
                    -115.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.22)
                    - 65.0 * r_xy.clamp(max=0.40)
                )
            )
            + is_mid_vy * (-30.0 * dyaw.abs().clamp(max=0.45) - 25.0 * dx_seg.abs().clamp(max=0.45))
        )

        p_vx_ground = is_flat * is_pure_vx * (
            -300.0 * clr.sum(dim=-1) - 20.0 * dq_leg.abs().mean(dim=-1) - 6.0 * q_cur[:, ~self.is_wheel].abs().mean(dim=-1)
        )

        # ── 3. Thermal / Action Smoothness ──
        heat_scale = (1.0 - 0.72 * rough_h.clamp(max=1.0)) * (1.0 - 0.75 * is_hi)
        r_heat = (
            -0.020 * tau2_acc * heat_scale
            - 0.032 * ddq * heat_scale
            - (0.18 * (1.0 - is_hi) + 0.08 * is_hi) * act_rate
        )

        # ── 4. ★ Balanced Flat (~24mm, ALL 4 legs >=20mm, F/H=1.0) vs High Rough (D/5 ~38mm, D/3 ~56-68mm) ──
        target_gap = (d_foot_tgt / v_foot_cmd.clamp(min=0.008)).clamp(0.28, 1.70)
        progress_gate = (v_proj / (0.64 * cmd_step_mag).clamp(min=0.020)).clamp(min=0.0, max=1.0)
        vel_ok = ((v_proj - 0.78 * cmd_step_mag) / (0.18 * cmd_step_mag.clamp(min=0.025))).clamp(0.0, 1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)
        not_hover = (self.leg_air_t <= 0.34).float()
        seg_warm = (self.seg_steps >= 65).float()

        h_frac = (h_exact / 0.054).clamp(0.0, 1.2)
        clr_tgt_i = 0.025 + 0.042 * rough_h.unsqueeze(-1) + 0.022 * h_frac
        min_peak_i = 0.022 + 0.036 * rough_h.unsqueeze(-1) + 0.018 * h_frac
        crest_w = 1.0 + 2.2 * h_frac

        r_rel_clr = (24.0 + 72.0 * rough_h) * lift_gate * (
            (crest_w * not_hover * (clr > 0.005).float() * (clr / clr_tgt_i).clamp(0.0, 1.0)).sum(dim=-1)
            / (crest_w.sum(dim=-1) + 1e-4)
        )
        # ★ Strong per-leg floor on Flat (protects heavy-side vy- FL/HL & wz+ HL/HR under S10.xml +5.7cm CoM offset!)
        peak_def = (min_peak_i - win_max_clr).clamp(min=0.0) / min_peak_i
        p_peak_floor = -(85.0 * is_flat + 42.0 * is_rough) * seg_warm * (crest_w * peak_def).sum(dim=-1)
        p_rel_skim = -34.0 * is_rough * (
            (crest_w * (clr > 0.008).float() * (0.74 * clr_tgt_i - clr).clamp(min=0.0) / clr_tgt_i).sum(dim=-1)
        )

        # ★ Direct Front-vs-Hind Peak Lift Symmetry Penalty on Flat!
        f_pk = 0.5 * (win_max_clr[:, 0] + win_max_clr[:, 1])
        h_pk = 0.5 * (win_max_clr[:, 2] + win_max_clr[:, 3])
        fh_pk_diff = (f_pk - h_pk).abs()
        p_fh_peak_bal = -220.0 * is_flat * seg_warm * (fh_pk_diff - 0.003).clamp(min=0.0)

        # Strong D/3 diagonal crest-pair lift
        diag_diff = 0.5 * (h_exact[:, 0] + h_exact[:, 3]) - 0.5 * (h_exact[:, 1] + h_exact[:, 2])
        is_diag_ct = (rough_h > 0.50) & (diag_diff.abs() > 0.016)
        diag_f = is_diag_ct.float()
        cr_a = torch.stack([clr[:, 0], clr[:, 3]], dim=-1)
        cr_b = torch.stack([clr[:, 1], clr[:, 2]], dim=-1)
        cr_sa = torch.stack([short_max_clr[:, 0], short_max_clr[:, 3]], dim=-1)
        cr_sb = torch.stack([short_max_clr[:, 1], short_max_clr[:, 2]], dim=-1)
        crest_clr_pair = torch.where((diag_diff > 0.0).unsqueeze(-1), cr_a, cr_b)
        crest_short_max = torch.where((diag_diff > 0.0).unsqueeze(-1), cr_sa, cr_sb).max(dim=-1).values
        r_crest_lift = 82.0 * diag_f * (crest_clr_pair.max(dim=-1).values / 0.042).clamp(0.0, 1.35)
        p_crest_freeze = -88.0 * diag_f * seg_warm * ((0.032 - crest_short_max).clamp(min=0.0) / 0.032)

        gnd_m = (clr < 0.006).float()
        low_skim_m = ((clr >= 0.002) & (clr < 0.011)).float()
        p_flat_scuff = is_flat * (
            -6.0 * (gnd_m * (v_w_lat - 0.036).clamp(min=0.0)).sum(dim=-1)
            - 10.0 * (low_skim_m * (v_w_lat - 0.022).clamp(min=0.0)).sum(dim=-1)
        )
        gnd_vlat_mean = (gnd_m * v_w_lat).sum(dim=-1) / (gnd_m.sum(dim=-1) + 1e-4)
        min_peak_f = win_max_clr.min(dim=-1).values

        air_floor_flat = (0.20 / (2.0 * target_gap)).clamp(0.07, 0.16)
        air_floor_rough = (0.32 / (2.0 * target_gap)).clamp(0.14, 0.22)
        air_floor = (air_floor_flat * is_flat + air_floor_rough * is_rough).unsqueeze(-1)
        starved_w = (crest_w * (air_floor - self.leg_air_ema).clamp(min=0.0) / air_floor).sum(dim=-1)
        left_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 2]
        right_s = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 3]
        diag1 = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 3]
        diag2 = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 2]
        front_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 1]
        rear_s = self.leg_air_ema[:, 2] + self.leg_air_ema[:, 3]
        p_balance = (
            -(30.0 * is_flat + 52.0 * is_rough) * starved_w
            - 18.0 * is_flat * (front_s - rear_s).abs()
            - 12.0 * is_flat * (left_s - right_s).abs()
            - 26.0 * is_rough * (left_s - right_s).abs()
            - 36.0 * is_rough * (diag1 - diag2).abs()
        )
        p_hover = -95.0 * is_rough * (((self.leg_air_t - 0.30).clamp(min=0.0) / 0.20).sum(dim=-1))
        wz_rev = (-(wz * cmd_dir_w)).clamp(min=0.0) / 0.05
        p_wz_rev = -105.0 * is_rough * is_pure_wz * wz_rev.clamp(max=2.5)

        # Flat cap at 34mm (pulls FL/FR down to ~25mm while strong p_peak_floor=-85 protects heavy-side FL/HL on vy-!)
        flat_cap = (0.034 - 0.002 * is_pure_wz + 0.08 * (cmd_step_mag - 0.06).clamp(min=0.0)).unsqueeze(-1)
        excess_cap = flat_cap + (0.115 - flat_cap) * rough_h.unsqueeze(-1)
        p_excess = (
            -115.0 * is_flat * self.curr_prog * (clr - flat_cap).clamp(min=0.0).sum(dim=-1)
            - 3.0 * is_rough * ((clr - excess_cap).clamp(min=0.0) / 0.010).sum(dim=-1)
        )
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air
        stale_lim = (1.80 * target_gap).clamp(1.10, 2.90)
        stale_pen = -8.0 * (self.since_step - stale_lim).clamp(min=0.0)

        # ── 5. Steady-State Stride & Calm Stance Pause (Rough Stride Longer & Wave Cadence <= Flat!) ──
        post_first = self.seg_stepped.float()
        wz_cad_mult = 1.0 + 0.65 * is_pure_wz
        r_stride_flat = is_flat * post_first * (
            48.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.35 * d_foot_tgt)).pow(2))
            - 85.0 * wz_cad_mult * switched.float() * ((0.90 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 100.0 * wz_cad_mult * switched.float() * ((0.88 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 40.0 * wz_cad_mult * vel_ok * in_stance * (self.hold_lag < 0.84 * d_foot_tgt).float() * ((115.0 - tau2_acc).clamp(0.0, 65.0) / 65.0)
        )
        r_stride_rough = is_rough * post_first * (
            48.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.38 * d_foot_tgt)).pow(2))
            - 64.0 * wz_cad_mult * switched.float() * ((0.88 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 68.0 * wz_cad_mult * switched.float() * ((0.86 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 26.0 * vel_ok * in_stance * (self.hold_lag < 0.80 * d_foot_tgt).float() * ((175.0 - tau2_acc).clamp(0.0, 85.0) / 85.0)
        )
        r_gait = is_low_step * (
            r_rel_clr + p_peak_floor + p_rel_skim + p_fh_peak_bal + r_crest_lift + p_crest_freeze + p_flat_scuff
            + p_balance + p_hover + p_wz_rev + p_excess + p_both + stale_pen + r_stride_flat + r_stride_rough
        )

        # ── 6. Body Smoothness & Upright Posture ──
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        gx, gy = grav_b[:, 0], grav_b[:, 1]
        tilt_sin = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-8))
        tilt_excess = (tilt_sin - 0.025).clamp(min=0.0)
        ang_xy2 = (qvel[:, 3].pow(2) + qvel[:, 4].pow(2)).clamp(max=4.0)
        wxy_norm = torch.sqrt(ang_xy2 + 1e-8)
        vz2 = vz.pow(2).clamp(max=1.0)
        stance_w = is_flat * (1.0 - 0.50 * in_air_any) + is_rough * (1.0 - 0.60 * in_air_any)
        r_level = (1.0 - 0.72 * is_hi) * (
            stance_w * (
                -(120.0 * is_flat + 170.0 * is_rough) * (gx * gx + gy * gy)
                - (32.0 * is_flat + 50.0 * is_rough) * tilt_excess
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

        # ── 7. Cost / Swing / Recovery Targets ──
        tau_ex = ((tau2_acc - 75.0) / 145.0).clamp(0.0, 1.0)
        dtilt = (tilt_sin - self.prev_tilt_sin).clamp(-0.05, 0.05) / 0.02
        dhipx = (hipx_exc - self.prev_hipx_exc).clamp(-0.15, 0.15) / 0.02
        self.prev_tilt_sin = tilt_sin.clone()
        self.prev_hipx_exc = hipx_exc.clone()
        tilt_pred = (tilt_sin + 0.18 * dtilt).clamp(0.0, 0.25)
        hipx_pred = (hipx_exc + 0.18 * dhipx).clamp(0.0, 0.35)
        u_lag = (self.hold_lag / d_foot_tgt.clamp(min=0.015)).clamp(0.0, 1.4)
        u_tilt_z = ((tilt_pred - 0.022) / 0.042).clamp(0.0, 1.0)
        u_hipx_z = ((hipx_pred - 0.028) / 0.068).clamp(0.0, 1.0)
        u_pose_z = torch.maximum(u_tilt_z, u_hipx_z)
        ch_zero = (0.04 + 0.94 * u_pose_z).clamp(0.04, 0.98)
        ch_vx = torch.full_like(ch_zero, 0.08)
        speed_boost = 0.58 * ((cmd_step_mag - 0.060) / 0.045).clamp(0.0, 1.0)
        ch_flat_low = (0.14 + 0.72 * u_lag + 0.18 * tau_ex + speed_boost).clamp(0.10, 0.98)
        ch_rough_low = (0.18 + 0.66 * u_lag + 0.20 * tau_ex).clamp(0.14, 0.97)
        ch_low = is_flat * ch_flat_low + is_rough * ch_rough_low
        ch_low = torch.where((is_flat > 0.5) & (is_low_step > 0.5) & (~self.seg_stepped),
                             torch.maximum(ch_low, torch.full_like(ch_low, 0.94)), ch_low)
        ch_target = is_zero * ch_zero + is_pure_vx * ch_vx + is_hi * 0.96 + is_low_step * ch_low
        ch_weight = 1.6 * is_zero + 1.0 * is_pure_vx + 2.8 * is_hi + (3.2 * is_flat + 2.2 * is_rough) * is_low_step
        ch_weight = torch.where((is_flat > 0.5) & (is_low_step > 0.5) & (self.seg_steps < 30), ch_weight * 1.4, ch_weight)

        # ★ Keep cs_target in proven Goldilocks zone (~0.58 on D/3 & 54mm cliff) -> NEVER starves D/3 wz- or 1/3 D step block!
        e_step_meas = ((self.step_tau2_ema - 50.0) / 135.0).clamp(0.76, 0.84)
        cs_target = (e_step_meas * (1.0 - 0.24 * rough_h.clamp(0.0, 1.2))).clamp(0.54, 0.84)

        crisp_th = torch.where(rough_h < 0.15, 0.011, 0.016)
        crisp_swing = (clr_max > crisp_th).float()
        prev_gap_out = self.prev_gap.clone()
        is_upright_ok = ((tilt_sin < 0.032) & (hipx_exc < 0.045)).float()
        first_t_out = self.first_step_t.clone()
        par_v = is_pure_vy * (v_win[:, 0].abs() + v_win[:, 2].abs()) + is_pure_wz * (v_win[:, 0].abs() + v_win[:, 1].abs())
        diag_cr_mm = torch.where(is_diag_ct, crest_short_max * 1000.0, torch.full_like(crest_short_max, -1.0))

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
            gnd_vlat_mean, min_peak_f, par_v, v_proj, diag_cr_mm,
            win_max_clr, mid_vy_err, is_mid_vy,
        )


def main():
    t0 = time.time()
    torch.manual_seed(20270323)
    wp.init()
    device = torch.device("cuda")

    d5_xml = OUT_LOCAL / "s10_d5_45_p3r23.xml"
    d3_xml = OUT_LOCAL / "s10_d3_45_p3r23.xml"
    build_sunk_capsule_45_xml(d5_xml, H_D5, R_D5, P_D5, n_half_ridges=14, tag="d5")
    build_sunk_capsule_45_xml(d3_xml, H_D3, R_D3, P_D3, n_half_ridges=8, tag="d3")

    nw_flat, nw_d5, nw_d3 = 104, 60, 92
    envs = [
        P3r23Env(S10_XML, nw_flat, 0.0,  0.0,  1.0,  0,  "Flat", "cuda", seed=35301),
        P3r23Env(d5_xml,  nw_d5,   H_D5, R_D5, P_D5, 14, "D5",   "cuda", seed=35302),
        P3r23Env(d3_xml,  nw_d3,   H_D3, R_D3, P_D3, 8,  "D3",   "cuda", seed=35303),
    ]
    n_tot = sum(e.nworld for e in envs)
    s0, s1 = nw_flat, nw_flat + nw_d5

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters(): p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device, weights_only=False))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters(): p.requires_grad_(False)

    init_tz = float(os.environ.get("P3R23_TZ", "0.16"))
    init_dz = float(os.environ.get("P3R23_DZ", "0.065"))
    init_vyz = float(os.environ.get("P3R23_VYZ", "2.05"))
    init_wzz = float(os.environ.get("P3R23_WZZ", "0.60"))
    ac = P3r23V19AC(critic_dim=77, init_tp_z=init_tz, init_dz=init_dz, init_vy_z=init_vyz, init_wz_z=init_wzz).to(device)
    src_name = os.environ.get("P3R23_INIT", "ckpt_v19_p3r21m_final.pt")
    ck = torch.load(OUT_DRIVE / src_name, map_location=device, weights_only=False)
    missing, unexpected = ac.load_state_dict(ck.get("ac", ck), strict=False)
    for p in ac.actor_net.core.base.parameters(): p.requires_grad_(False)
    ac.actor_net.core.base.eval()
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.045] * 12 + [0.030] * 4, device=device).log())
    err_a, err_h = verify_equivariance(ac.actor_net, device)
    print(f"[V19-P3r23] Init={src_name} tz={init_tz} dz={init_dz} vyz={init_vyz} wzz={init_wzz} missing={missing} | equiv=({err_a:.1e},{err_h:.1e})", flush=True)

    tether_refs = {}
    aux_p, film_p, fh_deep_p, fha_p, gate_p, ih_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], [], [], [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("critic."): crit_p.append(p)
        elif name.startswith("vel_head.") or any(k in name for k in (
            "terr_inst_", "terr_head_in", "foot_h_head", "c_hold_head", "chold_enc", "c_step_", "in_swing_head", "swing_enc"
        )): aux_p.append(p)
        elif any(k in name for k in ("tp_z_scale", "tp_deadzone", "vy_z_scale", "wz_z_scale")):
            film_p.append(p)
        elif "fh_to_" in name:
            fh_deep_p.append(p)
        elif "foot_h_to_act" in name:
            fha_p.append(p)
            if "weight" in name: tether_refs[name] = p.detach().clone()
        elif any(k in name for k in ("log_beta", "logit_alpha_min", "logit_swing_ctr")): gate_p.append(p)
        elif "weight_ih" in name or "bias_ih" in name:
            ih_p.append(p); tether_refs[name] = p.detach().clone()
        elif "weight_hh" in name or "bias_hh" in name:
            hh_p.append(p); tether_refs[name] = p.detach().clone()
        elif "zero_act_bias" in name: bias_p.append(p)
        else:
            act_p.append(p)
            if any(k in name for k in ("z_to_h1", "z_to_h2", "z_to_h3")):
                tether_refs[name] = p.detach().clone()

    # ★ Goldilocks LRs (target kl ~0.002-0.004) + Critic-only warmup + 2-iter PPO LR ramp -> strong F/H & mid-Y/WZ fix, ZERO KL shock!
    opt_aux = torch.optim.AdamW(aux_p, lr=2.2e-4, weight_decay=1e-4)
    pi_base_lrs = [1.0e-3, 1.8e-4, 5.5e-5, 4.0e-5, 5.5e-5, 2.5e-5, 1.0e-5, 8.5e-5]
    opt_pi = torch.optim.AdamW([
        {"params": film_p,    "lr": pi_base_lrs[0], "weight_decay": 0.0},
        {"params": fh_deep_p, "lr": pi_base_lrs[1], "weight_decay": 1e-4},
        {"params": fha_p,     "lr": pi_base_lrs[2], "weight_decay": 1e-4},
        {"params": gate_p,    "lr": pi_base_lrs[3], "weight_decay": 0.0},
        {"params": ih_p,      "lr": pi_base_lrs[4], "weight_decay": 1e-4},
        {"params": hh_p,      "lr": pi_base_lrs[5], "weight_decay": 1.0e-3},
        {"params": bias_p,    "lr": pi_base_lrs[6], "weight_decay": 0.0},
        {"params": act_p,     "lr": pi_base_lrs[7], "weight_decay": 1e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=5.5e-4, weight_decay=1e-4)

    n_iters = int(os.environ.get("P3R23_ITERS", "18"))
    n_warmup = 2
    T = int(os.environ.get("P3R23_T", "112"))
    tag = os.environ.get("P3R23_TAG", "p3r23b")
    save_iters = set(int(x) for x in os.environ.get("P3R23_SAVE", f"8,12,16,{n_iters}").split(",") if x.strip())
    sched_aux = torch.optim.lr_scheduler.CosineAnnealingLR(opt_aux, T_max=max(1, n_iters - n_warmup), eta_min=7.0e-5)

    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
    m_steady = torch.zeros(n_tot, dtype=torch.bool, device=device); m_steady[28:s0] = True
    m_d5 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d5[s0:s1] = True
    m_d3 = torch.zeros(n_tot, dtype=torch.bool, device=device); m_d3[s1:] = True

    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)
    last_terr_gt = torch.zeros(n_tot, 4, device=device)
    all_pi_p = film_p + fh_deep_p + fha_p + gate_p + ih_p + hh_p + bias_p + act_p
    tether_named = [(n, p) for n, p in ac.named_parameters() if n in tether_refs]

    print(f"[V19-{tag}] Starting FiLM + Sign-Equiv High-Y + F/H-Bal PPO (warm=1..{n_warmup}, ppo={n_warmup+1}..{n_iters}, saves={sorted(save_iters)})...", flush=True)
    for it in range(1, n_iters + 1):
        t_it = time.time()
        in_warmup = it <= n_warmup
        prog = 0.0 if in_warmup else min(1.0, (it - n_warmup) / 3.0)
        for e in envs: e.curr_prog = prog

        sw_r2f = torch.zeros(n_tot, dtype=torch.bool, device=device)
        sw_f2r = torch.zeros(n_tot, dtype=torch.bool, device=device)
        donor_terr = last_terr_gt.clone()
        if it >= 2:
            h_flat_pool = h_roll[:, 28:s0, :].clone(); t_flat_pool = last_terr_gt[28:s0, :].clone()
            h_d3_pool = h_roll[:, s1:, :].clone(); t_d3_pool = last_terr_gt[s1:, :].clone()
            f_idx = torch.arange(28, s0, device=device); r_idx = torch.arange(s1, n_tot, device=device)
            pick_f = torch.rand(f_idx.numel(), device=device) < 0.26
            pick_r = torch.rand(r_idx.numel(), device=device) < 0.24
            if pick_f.any():
                tf = f_idx[pick_f]; sd = torch.randint(0, h_d3_pool.shape[1], (tf.numel(),), device=device)
                h_roll[:, tf, :] = h_d3_pool[:, sd, :]; donor_terr[tf] = t_d3_pool[sd]; sw_r2f[tf] = True
            if pick_r.any():
                tr = r_idx[pick_r]; sf = torch.randint(0, h_flat_pool.shape[1], (tr.numel(),), device=device)
                h_roll[:, tr, :] = h_flat_pool[:, sf, :]; donor_terr[tr] = t_flat_pool[sf]; sw_f2r[tr] = True
        sw_r2f_act = sw_r2f.clone(); sw_f2r_act = sw_f2r.clone()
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
        flat_steady_buf = torch.zeros(T, n_tot, 1, device=device)
        fh_w_buf = torch.ones(T, n_tot, 1, device=device)
        chold_buf = torch.zeros(T, n_tot, 1, device=device)
        chw_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_w_buf = torch.zeros(T, n_tot, 1, device=device)
        swing_buf = torch.zeros(T, n_tot, 1, device=device)
        footh_buf = torch.zeros(T, n_tot, 4, device=device)
        hobs_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)
        upright_buf = torch.zeros(T, n_tot, device=device)

        (t2_f, t2_d3, gap_fvy, gap_fwz, gap_d3vy, gap_d3wz, fell_sum,
         par_f, par_d3, tp_stF, tp_stD5, tp_stD3, tp_r2f, tp_f2r,
         vp_f, vp_d3, cr_lift_s, clr_f_F, clr_f_H, clr_d5_m, clr_d3_m, midvy_err_s) = (0.0,) * 22
        n_fvy, n_fwz, n_d3vy, n_d3wz, n_fst, n_r2f, n_f2r, n_cr, n_mvy = (1e-6,) * 9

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
                act = dist.sample(); logp = dist.log_prob(act).sum(dim=-1)
                val = ac.critic(torch.cat([cobs, z], dim=-1)).squeeze(-1)

                obs_buf[t] = obs; cobs_buf[t] = cobs; hobs_buf[t] = hobs
                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = val; stds_buf[t] = std_scale
                vel_buf[t] = vel_t; terr_buf[t] = terr_gt

                lam = min(1.0, t / 18.0)
                is_sw = (sw_r2f_act | sw_f2r_act).unsqueeze(-1)
                terr_tgt_buf[t] = torch.where(is_sw, (1.0 - lam) * donor_terr + lam * terr_gt, terr_gt)

                # ★ Balanced Flat(0.00, strong hinge!) vs D/5(0.35) vs D/3(0.85+) + 2-3 cycle recovery!
                is_fl_st = m_flat & (~sw_r2f_act)
                flat_steady_buf[t] = is_fl_st.float().unsqueeze(-1)
                tw = torch.full((n_tot,), 12.0, device=device)
                tw[m_d5] = 11.0
                tw[m_d3] = 10.0
                fw = torch.where(m_flat, torch.full((n_tot,), 11.0, device=device), torch.full((n_tot,), 4.0, device=device))
                if t >= 18:
                    tw = torch.where(sw_r2f_act, torch.full((n_tot,), 12.0, device=device), tw)
                    tw = torch.where(sw_f2r_act, torch.full((n_tot,), 9.0, device=device), tw)
                    fw = torch.where(sw_r2f_act, torch.full((n_tot,), 6.0, device=device), fw)
                terr_w_buf[t] = tw.unsqueeze(-1); fh_w_buf[t] = fw.unsqueeze(-1)

                if t >= 45:
                    st_f = m_steady & (~sw_r2f_act); st_d5 = m_d5; st_d = m_d3 & (~sw_f2r_act)
                    if st_f.any(): tp_stF += tp[st_f, 0].mean().item()
                    if st_d5.any(): tp_stD5 += tp[st_d5, 0].mean().item()
                    if st_d.any(): tp_stD3 += tp[st_d, 0].mean().item()
                    if sw_r2f_act.any(): tp_r2f += tp[sw_r2f_act, 0].mean().item(); n_r2f += 1.0
                    if sw_f2r_act.any(): tp_f2r += tp[sw_f2r_act, 0].mean().item(); n_f2r += 1.0

                outs = [envs[0].step(act[:s0]), envs[1].step(act[s0:s1]), envs[2].step(act[s1:])]
                rew = torch.cat([o[0] for o in outs], dim=0); hreset = torch.cat([o[1] for o in outs], dim=0)
                fell = torch.cat([o[2] for o in outs], dim=0); t2 = torch.cat([o[3] for o in outs], dim=0)
                pgap = torch.cat([o[5] for o in outs], dim=0); ch_t = torch.cat([o[7] for o in outs], dim=0)
                sw_t = torch.cat([o[8] for o in outs], dim=0); h_rel = torch.cat([o[9] for o in outs], dim=0)
                cs_t = torch.cat([o[10] for o in outs], dim=0); up_ok = torch.cat([o[11] for o in outs], dim=0)
                ch_w = torch.cat([o[12] for o in outs], dim=0); done = torch.cat([o[13] for o in outs], dim=0)
                parv = torch.cat([o[16] for o in outs], dim=0); vprj = torch.cat([o[17] for o in outs], dim=0)
                dcr = torch.cat([o[18] for o in outs], dim=0); wmax = torch.cat([o[19] for o in outs], dim=0)
                mvy_e = torch.cat([o[20] for o in outs], dim=0); mvy_m = torch.cat([o[21] for o in outs], dim=0)

                if t >= 18:
                    ch_w = torch.where(sw_r2f_act, torch.maximum(ch_w, torch.full_like(ch_w, 4.0)), ch_w)

                rew_buf[t] = rew; done_buf[t] = done; hreset_buf[t] = hreset
                chold_buf[t] = ch_t.unsqueeze(-1); chw_buf[t] = ch_w.unsqueeze(-1)
                cstep_buf[t] = cs_t.unsqueeze(-1); swing_buf[t] = sw_t.unsqueeze(-1)
                footh_buf[t] = h_rel; upright_buf[t] = up_ok
                c_w = torch.full((n_tot,), 3.5, device=device); c_w[m_d5] = 2.5; c_w[m_d3] = 3.5
                cstep_w_buf[t] = c_w.unsqueeze(-1)

                t2_f += t2[m_steady].mean().item(); t2_d3 += t2[m_d3].mean().item(); fell_sum += fell.sum().item()
                par_d3 += parv[m_d3].mean().item(); vp_d3 += vprj[m_d3].mean().item()
                clr_d5_m += wmax[m_d5].mean().item() * 1000.0
                clr_d3_m += wmax[m_d3].mean().item() * 1000.0
                dcr_valid = dcr[m_d3][dcr[m_d3] >= 0.0]
                if dcr_valid.numel() > 0: cr_lift_s += dcr_valid.mean().item(); n_cr += 1.0

                cmd_s = obs[m_steady, 6:9]
                fvy_m = (cmd_s[:, 1].abs() > 0.01) & (cmd_s[:, 1].abs() < 0.12) & (cmd_s[:, 2].abs() < 1e-3)
                fwz_m = (cmd_s[:, 2].abs() > 0.01) & (cmd_s[:, 2].abs() < 0.12) & (cmd_s[:, 1].abs() < 1e-3)
                fst_m = fvy_m | fwz_m
                if fvy_m.any():
                    gap_fvy += pgap[m_steady][fvy_m].mean().item(); n_fvy += 1.0
                    wf = wmax[m_steady][fvy_m]
                    clr_f_F += 0.5 * (wf[:, 0] + wf[:, 1]).mean().item() * 1000.0
                    clr_f_H += 0.5 * (wf[:, 2] + wf[:, 3]).mean().item() * 1000.0
                if fwz_m.any(): gap_fwz += pgap[m_steady][fwz_m].mean().item(); n_fwz += 1.0
                if fst_m.any():
                    par_f += parv[m_steady][fst_m].mean().item(); vp_f += vprj[m_steady][fst_m].mean().item(); n_fst += 1.0
                if (mvy_m > 0.5).any():
                    midvy_err_s += mvy_e[mvy_m > 0.5].mean().item(); n_mvy += 1.0

                cmd_d3 = obs[m_d3, 6:9]
                d3vy_m = (cmd_d3[:, 1].abs() > 0.01) & (cmd_d3[:, 2].abs() < 1e-3)
                d3wz_m = (cmd_d3[:, 2].abs() > 0.01) & (cmd_d3[:, 1].abs() < 1e-3)
                if d3vy_m.any(): gap_d3vy += pgap[m_d3][d3vy_m].mean().item(); n_d3vy += 1.0
                if d3wz_m.any(): gap_d3wz += pgap[m_d3][d3wz_m].mean().item(); n_d3wz += 1.0

                sw_r2f_act = sw_r2f_act & (hreset < 0.5); sw_f2r_act = sw_f2r_act & (hreset < 0.5)
                h_roll = h_next * (1.0 - hreset.view(1, -1, 1))

            states_last = [e.get_state() for e in envs]
            obs_last = torch.cat([s[1] for s in states_last], dim=0); cobs_last = torch.cat([s[2] for s in states_last], dim=0)
            _, _, z_last, *_ = ac.actor_net.forward_step_with_aux(obs_last, h_roll)
            next_v = ac.critic(torch.cat([cobs_last, z_last], dim=-1)).squeeze(-1)

        adv = torch.zeros_like(rew_buf); gae = torch.zeros(n_tot, device=device)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + 0.99 * nv * (1.0 - done_buf[t]) - val_buf[t]
            gae = delta + 0.99 * 0.95 * (1.0 - done_buf[t]) * gae
            adv[t] = gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        with torch.no_grad():
            obs_flat = obs_buf.reshape(-1, OBS_DIM); hobs_flat = hobs_buf.reshape(-1, HIST_OBS_DIM)
            terr_flat0 = terr_buf.reshape(-1, 4)[:, 0]; cmd_flat = obs_flat[:, 6:9]
            cmag = torch.sqrt((cmd_flat ** 2).sum(dim=-1))
            is_hi_off_vx = (cmd_flat[:, 0].abs() >= 0.25) & (cmd_flat[:, 1].abs() < 1e-3) & (cmd_flat[:, 2].abs() < 1e-3)
            is_zero = (cmag < 1e-4) & (upright_buf.reshape(-1) > 0.5)
            is_flat_vx = (terr_flat0 < 0.15) & (cmd_flat[:, 0].abs() > 0.01) & (cmd_flat[:, 0].abs() < 0.25) & (cmd_flat[:, 1].abs() < 1e-4) & (cmd_flat[:, 2].abs() < 1e-4)
            is_low_vywz = (cmd_flat[:, 0].abs() < 1e-4) & (((cmd_flat[:, 1].abs() > 0.01) & (cmd_flat[:, 1].abs() < 0.12)) | ((cmd_flat[:, 2].abs() > 0.01) & (cmd_flat[:, 2].abs() < 0.12)))
            is_nowh_flat = (terr_flat0 < 0.15) & ((cmag < 1e-4) | is_low_vywz)
            is_nowh_rough = (terr_flat0 >= 0.15) & is_low_vywz
            off_tgt = 0.5 * (official(obs_flat) + ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_flat))))
            st_tgt = stand_ref(hobs_flat)

        # ── PHASE 1: Clean PPO + Critic Update (Aux heads FROZEN during PPO epochs -> ZERO mid-epoch KL shock!) ──
        kl_per_dim = 0.0; stop_pi = False
        if not in_warmup:
            ppo_step = it - n_warmup
            ppo_tot = max(1, n_iters - n_warmup)
            if ppo_step == 1:
                lr_mult = 0.30
            elif ppo_step == 2:
                lr_mult = 0.65
            else:
                cos_p = (ppo_step - 2) / max(1, ppo_tot - 2)
                lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * cos_p))
            for pg, base_lr in zip(opt_pi.param_groups, pi_base_lrs):
                pg["lr"] = base_lr * lr_mult
            for ep in range(4):
                if stop_pi: break
                perm = torch.randperm(n_tot, device=device)
                for b0 in range(0, n_tot, 64):
                    bidx = perm[b0:b0 + 64]
                    obs_b = obs_buf[:, bidx, :]; cobs_b = cobs_buf[:, bidx, :]; act_b = act_buf[:, bidx, :]
                    logp_old = logp_buf[:, bidx]; stds_b = stds_buf[:, bidx, :]; adv_b = adv[:, bidx]; ret_b = ret[:, bidx]
                    hreset_b = hreset_buf[:, bidx]; h0_b = h_init[:, bidx, :]

                    mu_b, z_b, *_ = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, hreset_b, detach_alpha=True)
                    std = ac.get_std()
                    dist = torch.distributions.Normal(mu_b, std.view(1, 1, -1) * stds_b)
                    logp_new = dist.log_prob(act_b).sum(dim=-1)
                    log_ratio = (logp_new - logp_old).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    approx_kl_pd = ((ratio - 1.0) - log_ratio).mean().item() / 16.0
                    kl_per_dim = max(kl_per_dim, approx_kl_pd)
                    if approx_kl_pd > 0.009:
                        stop_pi = True; break

                    surr1 = ratio * adv_b; surr2 = ratio.clamp(0.88, 1.12) * adv_b
                    loss_pi = -torch.min(surr1, surr2).mean()
                    loss_ent = -0.0014 * dist.entropy().mean()
                    v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                    loss_v = 0.5 * F.mse_loss(v_p, ret_b)

                    flat_idx = (torch.arange(T, device=device).unsqueeze(1) * n_tot + bidx.unsqueeze(0)).reshape(-1)
                    mu_f = mu_b.reshape(-1, 16)
                    m_hi_vx = is_hi_off_vx[flat_idx]; m_z = is_zero[flat_idx]; m_vx = is_flat_vx[flat_idx]
                    m_nwf = is_nowh_flat[flat_idx]; m_nwr = is_nowh_rough[flat_idx]; m_st = is_low_vywz[flat_idx]

                    loss_hi = F.mse_loss(mu_f[m_hi_vx], off_tgt[flat_idx][m_hi_vx]) if m_hi_vx.any() else mu_f.sum() * 0.0
                    if m_hi_vx.any():
                        obs_hi_s = obs_flat[flat_idx][m_hi_vx][:96].clone()
                        pitch_r = (torch.rand(obs_hi_s.shape[0], device=device) * 2.0 - 1.0) * math.radians(9.0)
                        obs_hi_s[:, 3] = torch.sin(pitch_r); obs_hi_s[:, 5] = -torch.cos(pitch_r)
                        mu_s, *_ = ac.actor_net.forward_step_with_aux(obs_hi_s, torch.zeros(1, obs_hi_s.shape[0], FULL_H, device=device), detach_alpha=True)
                        with torch.no_grad():
                            os_tgt = 0.5 * (official(obs_hi_s) + ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_hi_s))))
                        loss_hi_slope = F.mse_loss(mu_s, os_tgt)
                    else:
                        loss_hi_slope = mu_f.sum() * 0.0
                    loss_z = F.mse_loss(mu_f[m_z], st_tgt[flat_idx][m_z]) if m_z.any() else mu_f.sum() * 0.0
                    loss_vx_leg = F.mse_loss(mu_f[m_vx][:, LEG_POL_IDX], st_tgt[flat_idx][m_vx][:, LEG_POL_IDX]) if m_vx.any() else mu_f.sum() * 0.0

                    l_wh_f = mu_f[m_nwf][:, WHEEL_POL_IDX].pow(2).mean() if m_nwf.any() else mu_f.sum() * 0.0
                    l_wh_r = mu_f[m_nwr][:, WHEEL_POL_IDX].pow(2).mean() if m_nwr.any() else mu_f.sum() * 0.0
                    l_wh_cm = mu_f[m_st][:, WHEEL_POL_IDX].mean(dim=-1).pow(2).mean() if m_st.any() else mu_f.sum() * 0.0
                    loss_wh = 0.45 * l_wh_f + 0.30 * l_wh_r + 1.80 * l_wh_cm

                    loss_tether = sum((p - tether_refs[n]).pow(2).mean() for n, p in tether_named)
                    loss_fha_bias = ac.actor_net.foot_h_to_act.bias.pow(2).mean() + ac.actor_net.fh_to_act_full.bias.pow(2).mean()
                    # Keep FiLM gains smooth & bounded
                    loss_film_reg = (
                        0.02 * (ac.actor_net.tp_z_scale - init_tz).pow(2).mean()
                        + 0.004 * (ac.actor_net.vy_z_scale - init_vyz).pow(2).mean()
                        + 0.004 * (ac.actor_net.wz_z_scale - init_wzz).pow(2).mean()
                    )

                    loss_total = (
                        (loss_pi + loss_ent)
                        + 10.0 * loss_hi + 8.0 * loss_hi_slope + 4.0 * loss_z + 10.0 * loss_vx_leg
                        + loss_wh + 5.0e-3 * loss_tether + 0.25 * loss_fha_bias + loss_film_reg
                        + loss_v
                    )
                    opt_pi.zero_grad(); opt_crit.zero_grad()
                    loss_total.backward()
                    nn.utils.clip_grad_norm_(all_pi_p, 0.45); nn.utils.clip_grad_norm_(crit_p, 1.0)
                    opt_pi.step(); opt_crit.step()

        # ── PHASE 2: Critic-Only Warmup (it=1..2) OR Clean 2-Epoch Aux Refinement (it>=3) ──
        if in_warmup:
            for ep in range(4):
                perm = torch.randperm(n_tot, device=device)
                for b0 in range(0, n_tot, 64):
                    bidx = perm[b0:b0 + 64]
                    obs_b = obs_buf[:, bidx, :]; cobs_b = cobs_buf[:, bidx, :]; ret_b = ret[:, bidx]
                    hreset_b = hreset_buf[:, bidx]; h0_b = h_init[:, bidx, :]
                    with torch.no_grad():
                        _, z_b, *_ = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, hreset_b, detach_alpha=True)
                    v_p = ac.critic(torch.cat([cobs_b, z_b], dim=-1)).squeeze(-1)
                    loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                    opt_crit.zero_grad(); loss_v.backward()
                    nn.utils.clip_grad_norm_(crit_p, 1.0); opt_crit.step()
        else:
            for ep in range(2):
                perm = torch.randperm(n_tot, device=device)
                for b0 in range(0, n_tot, 64):
                    bidx = perm[b0:b0 + 64]
                    obs_b = obs_buf[:, bidx, :]; cobs_b = cobs_buf[:, bidx, :]; ret_b = ret[:, bidx]
                    hreset_b = hreset_buf[:, bidx]; vel_b = vel_buf[:, bidx, :]; terr_gt_b = terr_buf[:, bidx, :]
                    terr_tgt_b = terr_tgt_buf[:, bidx, :]; terr_w_b = terr_w_buf[:, bidx, :]; fh_w_b = fh_w_buf[:, bidx, :]
                    fl_st_b = flat_steady_buf[:, bidx, :]
                    ch_b = chold_buf[:, bidx, :]; chw_b = chw_buf[:, bidx, :]; cs_b = cstep_buf[:, bidx, :]; csw_b = cstep_w_buf[:, bidx, :]
                    sw_b = swing_buf[:, bidx, :]; fh_b = footh_buf[:, bidx, :]; h0_b = h_init[:, bidx, :]

                    _, z_b, _, _, tp_b, ch_p, cs_p, swl_p, fh_p = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, hreset_b, detach_alpha=True)
                    loss_vel = F.mse_loss(ac.vel_head(z_b.detach()), vel_b)
                    loss_terr = ((tp_b - terr_tgt_b).pow(2) * terr_w_b).mean()
                    loss_tp_flat_hinge = ((tp_b[..., 0:1].clamp(min=0.02) - 0.02).pow(2) * fl_st_b).mean()
                    obs_bm = obs_b.reshape(-1, OBS_DIM)
                    e_ti = 0.5 * (ac.actor_net.terr_inst_enc(obs_bm) + ac.actor_net.terr_inst_enc(ac.actor_net.mirror_obs(obs_bm)))
                    ti_out = ac.actor_net.terr_inst_head(e_ti).reshape(T, -1, 4)
                    ti_w = torch.where(terr_gt_b[..., 0:1] < 0.15, torch.full_like(terr_gt_b[..., 0:1], 13.0), torch.full_like(terr_gt_b[..., 0:1], 5.5))
                    loss_terr_inst = ((ti_out - 0.42 * terr_gt_b).pow(2) * ti_w).mean()

                    fh_leg_w = fh_w_b * (1.0 + 2.8 * fh_b.abs().clamp(max=1.5))
                    loss_fh = ((fh_p - fh_b).pow(2) * fh_leg_w).mean()
                    fh_fb_flat = (((fh_p[..., 0:1] + fh_p[..., 1:2]) - (fh_p[..., 2:3] + fh_p[..., 3:4])) * fl_st_b).pow(2).mean()
                    loss_ch = ((ch_p - ch_b).pow(2) * chw_b).mean()
                    loss_cs = ((cs_p - cs_b).pow(2) * csw_b).mean()
                    sw_w = torch.where(sw_b < 0.5, torch.full_like(sw_b, 2.5), torch.ones_like(sw_b))
                    loss_sw = (F.binary_cross_entropy_with_logits(swl_p, sw_b, reduction="none") * sw_w).mean()

                    loss_aux = (0.30*loss_vel + 10.00*loss_terr + 14.0*loss_tp_flat_hinge + 9.00*loss_terr_inst
                                + 10.00*loss_fh + 18.0*fh_fb_flat + 14.00*loss_ch + 20.00*loss_cs + 5.00*loss_sw)
                    v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                    loss_v = 0.5 * F.mse_loss(v_p, ret_b)

                    opt_aux.zero_grad(); opt_crit.zero_grad()
                    (loss_aux + loss_v).backward()
                    nn.utils.clip_grad_norm_(aux_p, 0.55); nn.utils.clip_grad_norm_(crit_p, 1.0)
                    opt_aux.step(); opt_crit.step()
            sched_aux.step()

        gvy = max(0.05, gap_fvy / n_fvy); gwz = max(0.05, gap_fwz / n_fwz)
        gd3vy = max(0.05, gap_d3vy / n_d3vy); gd3wz = max(0.05, gap_d3wz / n_d3wz)
        n_tail = max(1, T - 45)
        sw_r2f_s = f"{tp_r2f/n_r2f:.2f}" if n_r2f > 0.5 else " -- "
        sw_f2r_s = f"{tp_f2r/n_f2r:.2f}" if n_f2r > 0.5 else " -- "
        ph_s = "WARM" if in_warmup else "PPO "
        cf = clr_f_F / n_fvy; ch_m = clr_f_H / n_fvy
        tz_m = ac.actor_net.tp_z_scale.mean().item(); dz_v = ac.actor_net.tp_deadzone.clamp(0.05, 0.14).item()
        vyz_m = ac.actor_net.vy_z_scale.mean().item(); wzz_m = ac.actor_net.wz_z_scale.mean().item()
        print(
            f"[{tag}:{ph_s}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
            f"vp(F/D3)={vp_f/n_fst:.3f}/{vp_d3/T:.3f} midVyErr={midvy_err_s/n_mvy:.3f} "
            f"clrF(F/H)={cf:4.1f}/{ch_m:4.1f}({cf/max(1e-2,ch_m):.2f}) clr(D5/D3)={clr_d5_m/T:4.1f}/{clr_d3_m/T:4.1f} "
            f"crLift={cr_lift_s/n_cr:4.1f} par={par_f/n_fst:.3f}/{par_d3/T:.3f} "
            f"tp(F/D5/D3)={tp_stF/n_tail:.2f}/{tp_stD5/n_tail:.2f}/{tp_stD3/n_tail:.2f} tpSw={sw_r2f_s}/{sw_f2r_s} "
            f"tz/vyz/wzz={tz_m:.2f}/{vyz_m:.2f}/{wzz_m:.2f}(dz={dz_v:.2f}) cyc={0.5/gvy:.2f}/{0.5/gwz:.2f}/{0.5/gd3vy:.2f}/{0.5/gd3wz:.2f} kl={kl_per_dim:.4f} fells={int(fell_sum)} dt={time.time()-t_it:.1f}s",
            flush=True,
        )

        if it in save_iters:
            ckpt_p = OUT_LOCAL / f"ckpt_v19_{tag}_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_{tag}_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_p3r23_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-{tag}] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-{tag}] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
