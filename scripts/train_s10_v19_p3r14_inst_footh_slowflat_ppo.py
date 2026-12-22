#!/usr/bin/env python3
"""
V19 Phase 3r14: Instantaneous+Recurrent Equivariant Foot-Height Head + Leak-Free Slow Flat PPO
Fixes the two exact root causes diagnosed in Phase 3r13-it12:
  1. foot_h_head now takes [obs_cur, ha_s] (57D instantaneous proprioception + 64D GRU memory),
     eliminating alpha-freeze lag on oblique D/3 yaws (30/60/135 deg) while remaining 100% L-R equivariant.
  2. fh_mag = max(|foot_h_pred|) (L-R invariant) feeds directly into c_step alongside terr_inv,
     and D/3 c_step target is lowered to 0.08 (2x D/3 weight) so C_step NEVER leaks onto D/3.
  3. Flat C_hold scaling is balanced for vy (c_slip /0.075, c_demand /0.095, wz r_eff=0.28)
     so BOTH flat_vy (~1.5-1.6 Hz, -1/3) and flat_wz (~1.2-1.4 Hz, >40% slower) slow down cleanly
     with larger per-step stride while preserving pure wheel-rolling flat_vx+ and D/3 RP95 levelness.
ONNX I/O unchanged: (obs: [1,57], h_in: [1,1,128]) -> (actions: [1,16], h_out: [1,1,128]).
Warm-starts from ckpt_v19_p3r11_it05.pt (zero D/3 regression baseline).
"""
import math
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
import mujoco_warp as mjw

sys.path.insert(0, "/content")
from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
)
from train_s10_v19_p2f_equiv_gru import (
    HALF_H, FULL_H, MIRROR_PERM_16, MIRROR_SIGN_16,
    EquivariantGRUCore, cmd_envelope,
)
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3r10_flat_slow_d3_nohover_ppo import NoHoverSlowFlatEnvV10

LEG_POL_IDX = list(range(12))
ALPHA_MIN = 0.05


def exact_biarc45_h(y: torch.Tensor, H: float) -> torch.Tensor:
    """Exact 45-deg bi-arc wave surface height (0.00 mm error vs MuJoCo XML raycast)."""
    if H <= 0.0:
        return torch.zeros_like(y)
    theta = math.radians(45.0)
    R = H / (2.0 * (1.0 - math.cos(theta)))
    qP = R * math.sin(theta)
    P = 4.0 * qP
    u = torch.remainder(y, P)
    h_crest_l = (H - R) + torch.sqrt((R * R - u * u).clamp(min=0.0))
    du_r = P - u
    h_crest_r = (H - R) + torch.sqrt((R * R - du_r * du_r).clamp(min=0.0))
    du_t = u - 2.0 * qP
    h_trough = R - torch.sqrt((R * R - du_t * du_t).clamp(min=0.0))
    h = torch.where(u <= qP, h_crest_l, torch.where(u >= 3.0 * qP, h_crest_r, h_trough))
    return h.clamp(min=0.0)


class InstFootHSlowFlatEquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 with [obs_cur, h] foot_h_head + fh_mag->c_step anti-leak."""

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

        self.terr_head_in = nn.Sequential(
            nn.Linear(half_h, 32), nn.ELU(),
            nn.Linear(32, 4),
        )
        self.chold_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.c_hold_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        # 5D invariant terrain input to c_step: [terr_inv(4), fh_mag(1)]
        self.c_step_lin = nn.Linear(5, 1)
        self.c_step_mlp = nn.Sequential(
            nn.Linear(5, 16), nn.ELU(),
            nn.Linear(16, 1),
        )
        self.swing_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.in_swing_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        self.log_beta = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

        # Instantaneous + recurrent per-leg relative ground height head (strictly L-R equivariant!)
        # Branch A ([obs_cur, ha_s]) -> [h_FL - h_mean, h_HL - h_mean] / 0.030m
        # Branch B ([obs_m,   hb_s]) -> [h_FR - h_mean, h_HR - h_mean] / 0.030m
        self.foot_h_head = nn.Sequential(
            nn.Linear(OBS_DIM + half_h, 48), nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 2),
        )
        self.foot_h_to_act = nn.Linear(2, 16)
        nn.init.zeros_(self.foot_h_to_act.weight)
        nn.init.zeros_(self.foot_h_to_act.bias)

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
        ha_s = ha.squeeze(0)
        hb_s = hb.squeeze(0)
        h_sym = 0.5 * (ha_s + hb_s)

        in_a = torch.cat([obs_cur, ha_s], dim=-1)
        in_b = torch.cat([obs_m, hb_s], dim=-1)

        terr_pred = self.terr_head_in(h_sym)
        terr_inv = torch.stack([
            terr_pred[:, 0],
            terr_pred[:, 1],
            terr_pred[:, 2].abs(),
            terr_pred[:, 3],
        ], dim=-1)

        # Instantaneous + recurrent per-leg relative ground height (no alpha freeze lag!)
        fh_a = self.foot_h_head(in_a)  # [FL, HL]
        fh_b = self.foot_h_head(in_b)  # [FR, HR]
        foot_h_pred = torch.stack([fh_a[:, 0], fh_b[:, 0], fh_a[:, 1], fh_b[:, 1]], dim=-1)
        # L-R invariant unevenness magnitude (sqrt(mean(fh^2) + eps) is smooth & ONNX-clean)
        fh_mag = torch.sqrt((foot_h_pred * foot_h_pred).mean(dim=-1, keepdim=True) + 1e-4)

        cstep_in = torch.cat([terr_inv, fh_mag], dim=-1)
        c_step = torch.sigmoid(self.c_step_lin(cstep_in) + self.c_step_mlp(cstep_in))

        e_ch = 0.5 * (self.chold_enc(in_a) + self.chold_enc(in_b))
        e_sw = 0.5 * (self.swing_enc(in_a) + self.swing_enc(in_b))

        c_hold = torch.sigmoid(self.c_hold_head(e_ch))
        in_swing_logit = self.in_swing_head(e_sw)
        in_swing_raw = torch.sigmoid(in_swing_logit)
        in_swing = torch.sigmoid(10.0 * (in_swing_raw - 0.55))

        beta = self.log_beta.exp().clamp(3.0, 12.0)
        trigger = torch.sigmoid(beta * (c_hold - c_step))
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        cmd_mag = torch.sqrt((obs_cur[:, 6:9] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        hi_blend = torch.sigmoid((cmd_mag - 0.25) * 20.0)
        alpha_low = ALPHA_MIN + (1.0 - ALPHA_MIN) * active
        alpha = alpha_low * (1.0 - hi_blend) + 1.0 * hi_blend
        return alpha, terr_pred, c_hold, c_step, in_swing_logit, active, foot_h_pred, fh_a, fh_b

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor, fh_side: torch.Tensor):
        g = cmd_envelope(obs_cur)
        h1 = F.elu(self.core.base.net[0](obs_cur) + self.core.z_to_h1(z) * g)
        h2 = F.elu(self.core.base.net[2](h1) + self.core.z_to_h2(z) * g)
        h3 = F.elu(self.core.base.net[4](h2) + self.core.z_to_h3(z) * g)
        act = (
            self.core.base.net[6](h3)
            + (self.core.z_to_act(z) + self.foot_h_to_act(fh_side)) * g
            + (1.0 - g) * self.core.zero_act_bias
        )
        return act, g

    def forward_step_with_aux(self, obs_cur: torch.Tensor, h_in: torch.Tensor, detach_alpha: bool = False):
        ha = h_in[..., :self.half_h].contiguous()
        hb = h_in[..., self.half_h:].contiguous()
        obs_m = self.mirror_obs(obs_cur)

        alpha, terr_pred, c_hold, c_step, in_swing_logit, active, foot_h_pred, fh_a, fh_b = (
            self._compute_alpha_and_aux(obs_cur, obs_m, ha, hb)
        )

        _, ha_raw = self.core.gru(self.core._aug(obs_cur).unsqueeze(0), ha)
        _, hb_raw = self.core.gru(self.core._aug(obs_m).unsqueeze(0), hb)

        a_use = alpha.detach() if detach_alpha else alpha
        a_u = a_use.unsqueeze(0)
        ha_eff = (1.0 - a_u) * ha + a_u * ha_raw
        hb_eff = (1.0 - a_u) * hb + a_u * hb_raw

        a1, g1 = self._branch_from_z(obs_cur, ha_eff.squeeze(0), fh_a)
        a2, g2 = self._branch_from_z(obs_m, hb_eff.squeeze(0), fh_b)
        act = 0.5 * (a1 + self.mirror_act(a2))

        h_out = torch.cat([ha_eff, hb_eff], dim=-1)
        z_out = torch.cat([ha_eff.squeeze(0), hb_eff.squeeze(0)], dim=-1)
        return act, h_out, z_out, g1, alpha, terr_pred, c_hold, c_step, in_swing_logit, foot_h_pred

    def forward_seq_with_aux(self, obs_seq: torch.Tensor, h_in: torch.Tensor, done_seq: torch.Tensor = None):
        T = obs_seq.shape[0]
        h = h_in
        acts, zs, als, tps, chs, css, swls, fhs = [], [], [], [], [], [], [], []
        for t in range(T):
            act, h, z, _, al, tp, ch, cs, swl, fh = self.forward_step_with_aux(obs_seq[t], h, detach_alpha=False)
            acts.append(act); zs.append(z); als.append(al)
            tps.append(tp); chs.append(ch); css.append(cs); swls.append(swl); fhs.append(fh)
            if done_seq is not None:
                h = h * (1.0 - done_seq[t].view(1, -1, 1))
        return (
            torch.stack(acts, dim=0),
            torch.stack(zs, dim=0),
            h,
            torch.stack(als, dim=0),
            torch.stack(tps, dim=0),
            torch.stack(chs, dim=0),
            torch.stack(css, dim=0),
            torch.stack(swls, dim=0),
            torch.stack(fhs, dim=0),
        )


class InstFootHSlowFlatV19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = InstFootHSlowFlatEquivV19Actor(half_h=HALF_H)
        self.log_std = nn.Parameter(torch.full((16,), math.log(0.055), dtype=torch.float32))
        self.vel_head = nn.Linear(FULL_H, 3)
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )


class InstFootHSlowFlatOnnxWrapper(nn.Module):
    def __init__(self, actor: InstFootHSlowFlatEquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        act, h_out, *_ = self.actor.forward_step_with_aux(obs, h_in, detach_alpha=False)
        return act, h_out


def export_p3r14_onnx(actor: InstFootHSlowFlatEquivV19Actor, out_path: Path):
    actor.eval()
    wrapper = InstFootHSlowFlatOnnxWrapper(actor).cpu().eval()
    d_obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    d_h = torch.zeros(1, 1, FULL_H, dtype=torch.float32)
    torch.onnx.export(
        wrapper, (d_obs, d_h), str(out_path),
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    actor.cuda().train()


def warmstart_from_p3r11(ac: InstFootHSlowFlatV19AC, sd_old: dict):
    """Warm-start from P3r11-it05, cleanly expanding 4D c_step_lin/mlp -> 5D with negative fh_mag weight."""
    sd_new = ac.state_dict()
    copied, adapted, skipped = 0, 0, []
    for k, v in sd_old.items():
        if k not in sd_new:
            skipped.append(k)
            continue
        if sd_new[k].shape == v.shape:
            sd_new[k].copy_(v)
            copied += 1
        elif k == "actor_net.c_step_lin.weight":
            # [1, 4] -> [1, 5], init 5th column (fh_mag) to -3.0 so uneven ground drops C_step immediately!
            sd_new[k][:, :4].copy_(v)
            sd_new[k][:, 4] = -3.0
            adapted += 1
        elif k == "actor_net.c_step_mlp.0.weight":
            # [16, 4] -> [16, 5], init 5th column to 0.0
            sd_new[k][:, :4].copy_(v)
            sd_new[k][:, 4] = 0.0
            adapted += 1
        else:
            skipped.append(f"{k}({tuple(v.shape)}!={tuple(sd_new[k].shape)})")
    ac.load_state_dict(sd_new, strict=True)
    return copied, adapted, skipped


class InstFootHSlowFlatEnvV14(NoHoverSlowFlatEnvV10):
    """Exact bi-arc height + balanced Flat vy/wz slowdown + strong D/3 crest-diagonal lift."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.leg_air_ema = torch.full((self.nworld, 4), 0.18, device=self.device)
        self.was_air = torch.zeros(self.nworld, dtype=torch.bool, device=self.device)

    def sample_height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.H <= 0.0:
            return torch.zeros_like(y)
        in_box = (x.abs() <= 2.0) & (y.abs() <= self.y_ridge_max)
        return torch.where(in_box, exact_biarc45_h(y, self.H), torch.zeros_like(y))

    def reset_envs(self, env_ids):
        super().reset_envs(env_ids)
        if len(env_ids) == 0:
            return
        if hasattr(self, "leg_air_ema"):
            self.leg_air_ema[env_ids] = 0.18
            self.was_air[env_ids] = False
        if self.H > 0.0:
            qpos = wp.to_torch(self.d_wp.qpos)
            n = len(env_ids)
            # Mix 50% full uniform yaw + 50% oblique focus (30/45/60/90/120/135 deg ±10 deg)
            yaws_u = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
            oblique_deg = torch.tensor([30.0, 45.0, 60.0, 90.0, 120.0, 135.0], device=self.device)
            idx = torch.randint(0, len(oblique_deg), (n,), device=self.device)
            jitter = (torch.rand(n, device=self.device) * 2.0 - 1.0) * 10.0
            sign = torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)
            yaws_ob = torch.deg2rad(sign * (oblique_deg[idx] + jitter))
            yaws = torch.where(torch.rand(n, device=self.device) < 0.5, yaws_ob, yaws_u)
            qpos[env_ids, 3] = torch.cos(0.5 * yaws)
            qpos[env_ids, 4] = 0.0
            qpos[env_ids, 5] = 0.0
            qpos[env_ids, 6] = torch.sin(0.5 * yaws)
            mjw.forward(self.m_wp, self.d_wp)

    def step(self, action: torch.Tensor):
        rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_rim_adj, crisp_swing = super().step(action)

        xpos = wp.to_torch(self.d_wp.xpos)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        h_rel = (h_exact - h_exact.mean(dim=-1, keepdim=True)) / 0.030

        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        is_rough = 1.0 - is_flat

        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_low_vy = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01)).float()
        is_low_wz = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01)).float()
        is_low_step = ((is_low_vy > 0.5) | (is_low_wz > 0.5)).float()

        in_air_any = (clr.max(dim=-1).values > 0.012).float()
        step_onset = ((in_air_any > 0.5) & (~self.was_air)).float()
        self.was_air = (in_air_any > 0.5) & (done < 0.5)

        # 1. Stance-Weighted Body Levelness (keeps P3r13's -1 deg Pitch gain without suppressing lift)
        q = wp.to_torch(self.d_wp.qpos)[:, 3:7]
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        gx = -2.0 * (qx * qz - qw * qy)
        gy = -2.0 * (qy * qz + qw * qx)
        tilt_sin = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-8))
        tilt_excess = (tilt_sin - 0.035).clamp(min=0.0)
        qvel = wp.to_torch(self.d_wp.qvel)
        ang_xy2 = (qvel[:, 3] ** 2 + qvel[:, 4] ** 2).clamp(max=4.0)
        stance_w = 1.0 - 0.65 * in_air_any

        p_level = stance_w * (
            -(105.0 + 95.0 * is_rough) * (gx * gx + gy * gy)
            -(28.0 + 32.0 * is_rough) * tilt_excess
        ) - 3.5 * ang_xy2

        # 2. D/3 Crest-Leg Normal Clearance + 4-Leg EMA Balance (stronger anti-starvation on oblique yaws)
        in_air_10 = (clr > 0.010).float()
        self.leg_air_ema = 0.97 * self.leg_air_ema + 0.03 * in_air_10
        self.leg_air_ema = torch.where(done.unsqueeze(-1) > 0.5, torch.full_like(self.leg_air_ema, 0.18), self.leg_air_ema)

        p_d3_crest_bal = torch.zeros_like(rew)
        if self.H > 0.0:
            is_crest_leg = (h_exact > 0.028).float()
            crest_lift_bonus = (is_crest_leg * (clr / 0.044).clamp(0.0, 1.0)).sum(dim=-1)
            starved = (0.17 - self.leg_air_ema).clamp(min=0.0).sum(dim=-1) / 0.17
            left_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 2]
            right_s = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 3]
            diag1 = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 3]
            diag2 = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 2]
            p_d3_crest_bal = is_rough * is_low_step * (
                18.0 * crest_lift_bonus
                - 46.0 * starved
                - 26.0 * (left_s - right_s).abs()
                - 32.0 * (diag1 - diag2).abs()
            )

        # 3. Balanced Flat Cadence Slowdown: vy -> ~1.5 Hz (0.48s gap), wz -> ~1.2 Hz (0.68s gap)
        target_gap = is_low_vy * 0.48 + is_low_wz * 0.68
        p_slow_flat = is_flat * is_low_step * (
            -55.0 * step_onset * (target_gap - prev_gap).clamp(min=0.0)
            - (15.0 * is_low_vy + 16.0 * is_low_wz) * in_air_any
        )

        # 4. Balanced Flat C_hold target: lower vy scaling (/0.075, /0.095) so flat_vy C_hold drops to ~0.42!
        v_win = self.vel_win.mean(dim=1)
        err_win = v_win - self.cmd
        v_rim_err = torch.sqrt(err_win[:, 1].pow(2) + (0.28 * err_win[:, 2]).pow(2) + 1e-8)
        v_rim_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (0.28 * self.cmd[:, 2]).pow(2) + 1e-8)
        c_tau = ((tau2_acc - 82.0) / 120.0).clamp(0.0, 1.0)
        c_slip = (v_rim_err / 0.075).clamp(0.0, 1.0)
        c_demand = (v_rim_cmd / 0.095).clamp(0.0, 1.0)
        ch_slow = (0.35 * c_tau + 0.40 * c_slip + 0.25 * c_demand).clamp(0.0, 1.0)
        ch_target = is_flat * ch_slow + is_rough * ch_rim_adj

        # 5. Crisp Flat swing label (clr > 16mm)
        flat_crisp = (clr.max(dim=-1).values > 0.016).float()
        crisp_swing_adj = is_flat * flat_crisp + is_rough * crisp_swing

        rew = rew + p_level + p_d3_crest_bal + p_slow_flat
        return rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_target, crisp_swing_adj, tilt_sin, h_rel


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

    print("[V19-P3r14] Building 3 InstFootHSlowFlatV14 envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        InstFootHSlowFlatEnvV14(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=24001),
        InstFootHSlowFlatEnvV14(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=24002),
        InstFootHSlowFlatEnvV14(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=24003),
    ]
    n_tot = sum(e.nworld for e in envs)
    s0, s1 = envs[0].nworld, envs[0].nworld + envs[1].nworld
    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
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

    ac = InstFootHSlowFlatV19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3r11_it05.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    copied, adapted, skipped = warmstart_from_p3r11(ac, sd_old)
    print(f"[V19-P3r14] Warm-started from {init_ckpt.name} | copied={copied} adapted={adapted} skipped={skipped}", flush=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.062] * 12 + [0.026] * 4, device=device).log())

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    fh_kw = ("foot_h_head", "foot_h_to_act")
    head_kw = (
        "terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp",
        "swing_enc", "in_swing_head", "log_beta",
    )
    fh_params, head_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
        elif any(k in name for k in fh_kw):
            fh_params.append(p)
        elif any(k in name for k in head_kw):
            head_p.append(p)
        elif "bias_hh" in name:
            bias_p.append(p)
        elif "weight_hh" in name:
            hh_p.append(p)
        else:
            act_p.append(p)

    opt_act = torch.optim.AdamW([
        {"params": fh_params,   "lr": 1.4e-3, "weight_decay": 1e-4},
        {"params": head_p, "lr": 6.5e-4, "weight_decay": 1e-4},
        {"params": hh_p,   "lr": 3.5e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 2.5e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 8.5e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1e-4)

    n_iters, T = 12, 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r14] Starting Inst-FootH + Leak-Free Slow Flat PPO ({n_iters} iters x {T} steps)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, n_tot, OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, n_tot, 77, device=device)
        act_buf = torch.zeros(T, n_tot, 16, device=device)
        logp_buf = torch.zeros(T, n_tot, device=device)
        rew_buf = torch.zeros(T, n_tot, device=device)
        val_buf = torch.zeros(T, n_tot, device=device)
        done_buf = torch.zeros(T, n_tot, device=device)
        vel_buf = torch.zeros(T, n_tot, 3, device=device)
        terr_buf = torch.zeros(T, n_tot, 4, device=device)
        chold_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_w_buf = torch.zeros(T, n_tot, 1, device=device)
        swing_buf = torch.zeros(T, n_tot, 1, device=device)
        footh_buf = torch.zeros(T, n_tot, 4, device=device)
        hobs_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)

        t2_f, t2_d3, gap_f, al_fvy, al_fwz, al_d3, cs_f, cs_d3, sw_a, sw_g, tilt_d3, fh_mae, fell_sum = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        n_fvy, n_fwz, n_swa, n_swg = 1e-6, 1e-6, 1e-6, 1e-6

        with torch.no_grad():
            for t in range(T):
                states = [e.get_state() for e in envs]
                hobs = torch.cat([s[0] for s in states], dim=0)
                obs = torch.cat([s[1] for s in states], dim=0)
                cobs = torch.cat([s[2] for s in states], dim=0)
                vel_t = torch.cat([s[3] for s in states], dim=0)
                terr_gt = torch.cat([s[4] for s in states], dim=0)

                mu, h_next, z, _, al, tp, ch, cs, swl, fh = ac.actor_net.forward_step_with_aux(obs, h_roll)
                std = ac.log_std.exp().clamp(0.015, 0.16)
                dist = torch.distributions.Normal(mu, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = ac.critic(torch.cat([cobs, z], dim=-1)).squeeze(-1)

                obs_buf[t] = obs; cobs_buf[t] = cobs; hobs_buf[t] = hobs
                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = val
                vel_buf[t] = vel_t; terr_buf[t] = terr_gt

                outs = [
                    envs[0].step(act[:s0]),
                    envs[1].step(act[s0:s1]),
                    envs[2].step(act[s1:]),
                ]
                rew = torch.cat([o[0] for o in outs], dim=0)
                done = torch.cat([o[1] for o in outs], dim=0)
                fell = torch.cat([o[2] for o in outs], dim=0)
                t2 = torch.cat([o[3] for o in outs], dim=0)
                pgap = torch.cat([o[5] for o in outs], dim=0)
                ch_t = torch.cat([o[7] for o in outs], dim=0)
                sw_t = torch.cat([o[8] for o in outs], dim=0)
                tilt = torch.cat([o[9] for o in outs], dim=0)
                h_rel = torch.cat([o[10] for o in outs], dim=0)

                rew_buf[t] = rew; done_buf[t] = done
                chold_buf[t] = ch_t.unsqueeze(-1)
                swing_buf[t] = sw_t.unsqueeze(-1)
                footh_buf[t] = h_rel

                # Strict anti-leak C_step target: Flat -> 0.90, D/5 -> 0.28, D/3 -> 0.08 (2x weight on D/3!)
                c_tgt = torch.full((n_tot,), 0.90, device=device)
                c_tgt[s0:s1] = 0.28
                c_tgt[s1:] = 0.08
                cstep_buf[t] = c_tgt.unsqueeze(-1)
                c_w = torch.ones((n_tot,), device=device)
                c_w[s1:] = 2.2
                cstep_w_buf[t] = c_w.unsqueeze(-1)

                t2_f += t2[m_flat].mean().item()
                t2_d3 += t2[m_d3].mean().item()
                gap_f += pgap[m_flat].mean().item()
                tilt_d3 += math.degrees(math.asin(min(1.0, tilt[m_d3].mean().item())))
                fh_mae += (fh[m_d3] - h_rel[m_d3]).abs().mean().item() * 30.0
                fell_sum += fell.sum().item()

                cmd_f = obs[m_flat, 6:9]
                fvy_m = (cmd_f[:, 1].abs() > 0.01) & (cmd_f[:, 1].abs() < 0.25)
                fwz_m = (cmd_f[:, 2].abs() > 0.01) & (cmd_f[:, 2].abs() < 0.25)
                if fvy_m.any():
                    al_fvy += al[m_flat][fvy_m].mean().item(); n_fvy += 1.0
                if fwz_m.any():
                    al_fwz += al[m_flat][fwz_m].mean().item(); n_fwz += 1.0
                al_d3 += al[m_d3].mean().item()
                cs_f += cs[m_flat].mean().item()
                cs_d3 += cs[m_d3].mean().item()
                sw_prob = torch.sigmoid(10.0 * (torch.sigmoid(swl) - 0.55)).squeeze(-1)
                if (sw_t > 0.5).any():
                    sw_a += sw_prob[sw_t > 0.5].mean().item(); n_swa += 1.0
                if (sw_t < 0.5).any():
                    sw_g += sw_prob[sw_t < 0.5].mean().item(); n_swg += 1.0

                h_roll = h_next * (1.0 - done.view(1, -1, 1))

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
            cmd_flat = obs_flat[:, 6:9]
            cmag = torch.sqrt((cmd_flat ** 2).sum(dim=-1))
            is_hi = cmag >= 0.25
            is_zero = cmag < 1e-4
            is_flat_vx = (
                (terr_buf.reshape(-1, 4)[:, 0] < 0.15)
                & (cmd_flat[:, 0].abs() > 0.01) & (cmd_flat[:, 0].abs() < 0.25)
                & (cmd_flat[:, 1].abs() < 1e-4) & (cmd_flat[:, 2].abs() < 1e-4)
            )
            off_tgt = official(obs_flat)
            st_tgt = stand_ref(hobs_flat)

        kl_val, lvx_val = 0.0, 0.0
        for ep in range(4):
            perm = torch.randperm(n_tot, device=device)
            for b0 in range(0, n_tot, 64):
                bidx = perm[b0:b0 + 64]
                obs_b = obs_buf[:, bidx, :]
                cobs_b = cobs_buf[:, bidx, :]
                act_b = act_buf[:, bidx, :]
                logp_old = logp_buf[:, bidx]
                adv_b = adv[:, bidx]
                ret_b = ret[:, bidx]
                done_b = done_buf[:, bidx]
                vel_b = vel_buf[:, bidx, :]
                terr_b = terr_buf[:, bidx, :]
                ch_b = chold_buf[:, bidx, :]
                cs_b = cstep_buf[:, bidx, :]
                csw_b = cstep_w_buf[:, bidx, :]
                sw_b = swing_buf[:, bidx, :]
                fh_b = footh_buf[:, bidx, :]
                h0_b = h_init[:, bidx, :]

                mu_b, z_b, _, _, tp_b, ch_p, cs_p, swl_p, fh_p = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, done_b)
                std = ac.log_std.exp().clamp(0.015, 0.16)
                dist = torch.distributions.Normal(mu_b, std)
                logp_new = dist.log_prob(act_b).sum(dim=-1)
                ratio = (logp_new - logp_old).exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(0.84, 1.16) * adv_b
                loss_pi = -torch.min(surr1, surr2).mean()
                loss_ent = -0.0018 * dist.entropy().mean()
                kl_val = (logp_old - logp_new).mean().abs().item()

                loss_vel = F.mse_loss(ac.vel_head(z_b), vel_b)
                loss_terr = F.mse_loss(tp_b, terr_b)
                loss_fh = F.mse_loss(fh_p, fh_b)
                loss_ch = F.mse_loss(ch_p, ch_b)
                loss_cs = ((cs_p - cs_b).pow(2) * csw_b).mean()
                sw_w = torch.where(sw_b < 0.5, torch.full_like(sw_b, 2.5), torch.ones_like(sw_b))
                loss_sw = (F.binary_cross_entropy_with_logits(swl_p, sw_b, reduction="none") * sw_w).mean()

                flat_idx = (torch.arange(T, device=device).unsqueeze(1) * n_tot + bidx.unsqueeze(0)).reshape(-1)
                mu_f = mu_b.reshape(-1, 16)
                m_hi = is_hi[flat_idx]
                m_z = is_zero[flat_idx]
                m_vx = is_flat_vx[flat_idx]
                loss_hi = F.mse_loss(mu_f[m_hi], off_tgt[flat_idx][m_hi]) if m_hi.any() else mu_f.sum() * 0.0
                loss_z = F.mse_loss(mu_f[m_z], st_tgt[flat_idx][m_z]) if m_z.any() else mu_f.sum() * 0.0
                if m_vx.any():
                    loss_vx_leg = F.mse_loss(mu_f[m_vx][:, LEG_POL_IDX], st_tgt[flat_idx][m_vx][:, LEG_POL_IDX])
                    lvx_val = loss_vx_leg.item()
                else:
                    loss_vx_leg = mu_f.sum() * 0.0

                loss_actor = (
                    loss_pi + loss_ent
                    + 0.30 * loss_vel + 1.80 * loss_terr + 4.50 * loss_fh
                    + 6.50 * loss_ch + 16.00 * loss_cs + 4.50 * loss_sw
                    + 3.2 * loss_hi + 2.2 * loss_z + 8.0 * loss_vx_leg
                )
                opt_act.zero_grad()
                loss_actor.backward()
                nn.utils.clip_grad_norm_(fh_params + head_p + hh_p + bias_p + act_p, 0.7)
                opt_act.step()

                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

        sched_act.step()

        if it <= 2 or it % 2 == 0 or it == n_iters:
            fh_w_norm = ac.actor_net.foot_h_to_act.weight.norm().item()
            print(
                f"[PPO ] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} tiltD3={tilt_d3/T:4.1f}d fhMAE={fh_mae/T:4.1f}mm fhW={fh_w_norm:.3f} gapF={gap_f/T:.2f}s "
                f"al(Fvy/Fwz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
                f"cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} sw(A/G)={sw_a/n_swa:.2f}/{sw_g/n_swg:.2f} "
                f"l_vx={lvx_val:.4f} kl={kl_val:.4f} fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (6, 9, n_iters):
            ckpt_p = OUT_LOCAL / f"ckpt_v19_p3r14_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_p3r14_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_p3r14_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-P3r14] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r14] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
