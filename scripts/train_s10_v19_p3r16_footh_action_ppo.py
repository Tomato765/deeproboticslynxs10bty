#!/usr/bin/env python3
"""
V19 Phase 3r16 — Deep `foot_h_pred` + `terr_inv` Action Modulation & Minimal Hard-Coding PPO

Key upgrades over P3r15d (zero-shock warm-start, exact L-R mirror equivariance, identical ONNX I/O):
  1. Deep Relative-Height Action Modulation (solves crest legs lifting too low / skipping lifts on D/3 oblique yaws):
     - Feeds 8D strictly L-R equivariant local terrain + 4-leg relative ground height vector:
         Branch A: f_a = [fh_FL, fh_HL, fh_FR, fh_HR, terr_inv(4)]
         Branch B: f_b = [fh_FR, fh_HR, fh_FL, fh_HL, terr_inv(4)]
       directly into ALL hidden layers (h1, h2, h3) + action residual (zero-init for zero-shock warm-start!).
     - Enables nonlinear interaction between swing phase `z` and per-leg local ground height `foot_h_pred`:
       crest legs retract extra deeply relative to the +54mm peak while trough legs extend cleanly to support level stance.
  2. Minimal Hard-Coding (unified continuous physics instead of fragmented heuristic branches):
     - Learnable `alpha_min` and `swing_center` inside the ONNX graph alongside `log_beta`, `C_hold`, `C_step`.
     - Single continuous per-leg target normal clearance `clr_tgt_i = 0.022 + 0.032*rough_h + 0.016*(h_i/0.054)`
       with continuous crest-priority weight `w_i = 1.0 + 1.4*(h_i/0.054)` for both clearance and 4-leg air balance.
     - Physical duration-weighted + predictive-lookahead (0.14s) static cost `C_hold` vs measured step power `C_step`,
       paired with velocity-mapped minimum foot-arc stride floor (`0.5-1.0 Hz` full cycle on vy=0.05, lower on wz=0.05).

ONNX I/O unchanged: (obs: [1,57], h_in: [1,1,128]) -> (actions: [1,16], h_out: [1,1,128]).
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
import mujoco_warp as mjw

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    _quat_rot_inv_t,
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
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS, NormalClrTerrainEnv
from train_s10_v19_p3r14_inst_footh_slowflat_ppo import exact_biarc45_h
from train_s10_v19_p3r15_balanced_slow_d3wz_ppo import (
    pd_substep_kernel,
    R_FOOT_S10, D_FOOT_MIN_FLAT, K_STRIDE_FLAT, LEG_POL_IDX,
)


class P3r16EquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 with deep [foot_h_pred(4), terr_inv(4)] -> h1/h2/h3/act modulation."""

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
        self.terr_inst_enc = nn.Linear(OBS_DIM, 32)
        self.terr_inst_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(32, 16), nn.ELU(),
            nn.Linear(16, 4),
        )
        nn.init.zeros_(self.terr_inst_head[-1].weight)
        nn.init.zeros_(self.terr_inst_head[-1].bias)

        self.chold_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.c_hold_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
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
        self.log_beta = nn.Parameter(torch.tensor(math.log(9.5), dtype=torch.float32))
        # Learnable minimal gate parameters (replacing hard-coded constants!)
        self.logit_alpha_min = nn.Parameter(torch.tensor(math.log(0.03 / 0.97), dtype=torch.float32))
        self.logit_swing_ctr = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # sigmoid(0) = 0.50

        self.foot_h_head = nn.Sequential(
            nn.Linear(OBS_DIM + half_h, 48), nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 2),
        )
        self.foot_h_to_act = nn.Linear(2, 16)
        nn.init.zeros_(self.foot_h_to_act.weight)
        nn.init.zeros_(self.foot_h_to_act.bias)

        # Deep 9D [fh_same(2), fh_other(2), terr_inv(4), (c_hold-c_step)(1)] -> h1/h2/h3/act (zero-init -> zero-shock!)
        # Lets the policy itself see local ground heights (for crest-relative lift) AND cost margin (for calm stance pause)!
        self.fh_to_h1 = nn.Linear(9, 512)
        self.fh_to_h2 = nn.Linear(9, 256)
        self.fh_to_h3 = nn.Linear(9, 128)
        self.fh_to_act_full = nn.Linear(9, 16)
        for lin in (self.fh_to_h1, self.fh_to_h2, self.fh_to_h3, self.fh_to_act_full):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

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

    def _compute_alpha_and_aux(self, obs_cur: torch.Tensor, obs_m: torch.Tensor, ha: torch.Tensor, hb: torch.Tensor, detach_heads: bool = False):
        ha_s = ha.squeeze(0)
        hb_s = hb.squeeze(0)
        h_sym = 0.5 * (ha_s + hb_s)

        in_a = torch.cat([obs_cur, ha_s], dim=-1)
        in_b = torch.cat([obs_m, hb_s], dim=-1)

        e_terr_inst = 0.5 * (self.terr_inst_enc(obs_cur) + self.terr_inst_enc(obs_m))
        terr_pred = self.terr_head_in(h_sym) + self.terr_inst_head(e_terr_inst)
        terr_inv = torch.stack([
            terr_pred[:, 0],
            terr_pred[:, 1],
            terr_pred[:, 2].abs(),
            terr_pred[:, 3],
        ], dim=-1)

        fh_a = self.foot_h_head(in_a)  # [FL, HL]
        fh_b = self.foot_h_head(in_b)  # [FR, HR]
        foot_h_pred = torch.stack([fh_a[:, 0], fh_b[:, 0], fh_a[:, 1], fh_b[:, 1]], dim=-1)
        fh_mag = torch.sqrt((foot_h_pred * foot_h_pred).mean(dim=-1, keepdim=True) + 1e-4)

        cstep_in = torch.cat([terr_inv, fh_mag], dim=-1)
        c_step = torch.sigmoid(self.c_step_lin(cstep_in) + self.c_step_mlp(cstep_in))

        e_ch = 0.5 * (self.chold_enc(in_a) + self.chold_enc(in_b))
        e_sw = 0.5 * (self.swing_enc(in_a) + self.swing_enc(in_b))

        c_hold = torch.sigmoid(self.c_hold_head(e_ch))
        in_swing_logit = self.in_swing_head(e_sw)
        in_swing_raw = torch.sigmoid(in_swing_logit)

        # Detach supervised heads from PPO gradient while letting learnable gate scalars (beta, alpha_min, sw_ctr) adapt!
        ch_g = c_hold.detach() if detach_heads else c_hold
        cs_g = c_step.detach() if detach_heads else c_step
        sw_g = in_swing_raw.detach() if detach_heads else in_swing_raw

        sw_ctr = torch.sigmoid(self.logit_swing_ctr).clamp(0.32, 0.68)
        in_swing = torch.sigmoid(10.0 * (sw_g - sw_ctr))

        beta = self.log_beta.exp().clamp(4.0, 14.0)
        trigger = torch.sigmoid(beta * (ch_g - cs_g))
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        # No hard-coded hi_blend speed switch! High-speed naturally drives C_hold > C_step & learns clean symmetric rolling
        alpha_min = torch.sigmoid(self.logit_alpha_min).clamp(0.015, 0.12)
        alpha = alpha_min + (1.0 - alpha_min) * active
        return alpha, terr_pred, terr_inv, c_hold, c_step, in_swing_logit, active, foot_h_pred, fh_a, fh_b

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor, fh_side: torch.Tensor, f_full: torch.Tensor, g_eff: torch.Tensor):
        h1 = F.elu(self.core.base.net[0](obs_cur) + (self.core.z_to_h1(z) + self.fh_to_h1(f_full)) * g_eff)
        h2 = F.elu(self.core.base.net[2](h1) + (self.core.z_to_h2(z) + self.fh_to_h2(f_full)) * g_eff)
        h3 = F.elu(self.core.base.net[4](h2) + (self.core.z_to_h3(z) + self.fh_to_h3(f_full)) * g_eff)
        act = (
            self.core.base.net[6](h3)
            + (self.core.z_to_act(z) + self.foot_h_to_act(fh_side) + self.fh_to_act_full(f_full)) * g_eff
            + (1.0 - g_eff) * self.core.zero_act_bias
        )
        return act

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

        # Strictly L-R equivariant 9D [fh_same(2), fh_other(2), terr_inv(4), cost_margin(1)] into all trunk layers!
        fh_a_use = fh_a.detach() if detach_alpha else fh_a
        fh_b_use = fh_b.detach() if detach_alpha else fh_b
        ti_use = terr_inv.detach() if detach_alpha else terr_inv
        cm_use = (c_hold - c_step).detach() if detach_alpha else (c_hold - c_step)
        f_a = torch.cat([fh_a_use, fh_b_use, ti_use, cm_use], dim=-1)
        f_b = torch.cat([fh_b_use, fh_a_use, ti_use, cm_use], dim=-1)

        a1 = self._branch_from_z(obs_cur, ha_eff.squeeze(0), fh_a_use, f_a, g_eff)
        a2 = self._branch_from_z(obs_m, hb_eff.squeeze(0), fh_b_use, f_b, g_eff)
        act = 0.5 * (a1 + self.mirror_act(a2))

        ha_out = ha_eff * (0.85 + 0.15 * g_eff.unsqueeze(0))
        hb_out = hb_eff * (0.85 + 0.15 * g_eff.unsqueeze(0))
        h_out = torch.cat([ha_out, hb_out], dim=-1)
        z_out = torch.cat([ha_eff.squeeze(0), hb_eff.squeeze(0)], dim=-1)
        return act, h_out, z_out, g_eff, alpha, terr_pred, c_hold, c_step, in_swing_logit, foot_h_pred

    def forward_seq_with_aux(self, obs_seq: torch.Tensor, h_in: torch.Tensor, done_seq: torch.Tensor = None, detach_alpha: bool = True):
        T = obs_seq.shape[0]
        h = h_in
        acts, zs, als, tps, chs, css, swls, fhs = [], [], [], [], [], [], [], []
        for t in range(T):
            act, h, z, _, al, tp, ch, cs, swl, fh = self.forward_step_with_aux(obs_seq[t], h, detach_alpha=detach_alpha)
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


class P3r16V19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = P3r16EquivV19Actor(half_h=HALF_H)
        self.log_std = nn.Parameter(torch.full((16,), math.log(0.055), dtype=torch.float32))
        self.vel_head = nn.Linear(FULL_H, 3)
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def get_std(self) -> torch.Tensor:
        max_std = torch.tensor([0.095] * 12 + [0.036] * 4, device=self.log_std.device)
        min_std = torch.tensor([0.020] * 12 + [0.014] * 4, device=self.log_std.device)
        return self.log_std.exp().clamp(min=min_std, max=max_std)


class P3r16OnnxWrapper(nn.Module):
    def __init__(self, actor: P3r16EquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        act, h_out, *_ = self.actor.forward_step_with_aux(obs, h_in, detach_alpha=False)
        return act, h_out


def export_p3r16_onnx(actor: P3r16EquivV19Actor, out_path: Path):
    actor_cpu = P3r16EquivV19Actor(half_h=HALF_H).cpu().eval()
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


def warmstart_p3r16(ac: P3r16V19AC, sd_old: dict):
    sd_new = ac.state_dict()
    copied, new_keys = 0, []
    for k in sd_new:
        if k in sd_old and sd_old[k].shape == sd_new[k].shape:
            sd_new[k].copy_(sd_old[k])
            copied += 1
        else:
            new_keys.append(k)
    ac.load_state_dict(sd_new, strict=True)
    return copied, new_keys


@torch.no_grad()
def verify_equivariance(actor: P3r16EquivV19Actor, device: torch.device):
    actor.eval()
    obs = torch.randn(8, OBS_DIM, device=device) * 0.25
    h = torch.randn(1, 8, FULL_H, device=device) * 0.25
    a1, h1, *_ = actor.forward_step_with_aux(obs, h)
    obs_m = actor.mirror_obs(obs)
    h_m = torch.cat([h[..., HALF_H:], h[..., :HALF_H]], dim=-1)
    a2, h2, *_ = actor.forward_step_with_aux(obs_m, h_m)
    err_a = (a1 - actor.mirror_act(a2)).abs().max().item()
    h2_unm = torch.cat([h2[..., HALF_H:], h2[..., :HALF_H]], dim=-1)
    err_h = (h1 - h2_unm).abs().max().item()
    actor.train()
    assert err_a < 1e-5 and err_h < 1e-5, f"Mirror equivariance violated: err_a={err_a}, err_h={err_h}"
    return err_a, err_h


class P3r16Env(NormalClrTerrainEnv):
    """Unified, minimal-hardcoding CUDA-Graph multi-terrain env with continuous crest-relative normal clearance."""

    def __init__(self, *args, **kwargs):
        self._p3r16_ready = False
        super().__init__(*args, **kwargs)
        if self.H <= 0.0:
            self.win_len = 80
            self.vel_win = torch.zeros(self.nworld, self.win_len, 3, device=self.device)
            self.win_ptr = 0
        self.leg_air_t = torch.zeros(self.nworld, 4, device=self.device)
        self.leg_air_ema = torch.full((self.nworld, 4), 0.20, device=self.device)
        self.step_start_xy = torch.zeros(self.nworld, 2, device=self.device)
        self.step_start_yaw = torch.zeros(self.nworld, device=self.device)
        self.last_step_d = torch.full((self.nworld,), 0.032, device=self.device)
        self.hold_lag = torch.zeros(self.nworld, device=self.device)
        self.prev_tilt_sin = torch.zeros(self.nworld, device=self.device)
        self.prev_hipx_exc = torch.zeros(self.nworld, device=self.device)
        init_step_t2 = 158.0 if self.H <= 0.0 else (195.0 if self.H < 0.03 else 225.0)
        self.step_tau2_ema = torch.full((self.nworld,), init_step_t2, device=self.device)
        self._p3r16_ready = True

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
        self.ep_step.copy_(torch.randint(0, 620, (self.nworld,), device=self.device))
        self.next_switch.copy_(self.ep_step + torch.randint(150, 280, (self.nworld,), device=self.device))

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
        r = torch.rand(m, device=self.device)
        cmd = torch.zeros(m, 3, device=self.device)
        mag = 0.042 + 0.030 * torch.rand(m, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
        sgn_vy = torch.where(torch.rand(m, device=self.device) < (0.54 if self.H <= 0.0 else 0.50), -1.0, 1.0)

        if self.H <= 0.0:
            m_vx = (r >= 0.12) & (r < 0.22)
            m_vy = (r >= 0.22) & (r < 0.56)
            m_wz = (r >= 0.56) & (r < 0.86)
            m_mix = (r >= 0.86) & (r < 0.90)
            m_hi = r >= 0.90
        else:
            # Include 12% high-speed (m_hi) ON sloped/rough terrains (D/5 & D/3) to kill ramp leg-tucking & asymmetry!
            m_vx = (r >= 0.03) & (r < 0.06)
            m_vy = (r >= 0.06) & (r < 0.46)
            m_wz = (r >= 0.46) & (r < 0.88)
            m_mix = torch.zeros(m, dtype=torch.bool, device=self.device)
            m_hi = r >= 0.88

        cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
        cmd[m_vy, 1] = mag[m_vy] * sgn_vy[m_vy]
        cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
        if m_mix.any():
            nm = int(m_mix.sum())
            cmd[m_mix, 0] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_mix, 1] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, -1.0, 1.0)
        if m_hi.any():
            n_hi = int(m_hi.sum())
            r_h = torch.rand(n_hi, device=self.device)
            hi_c = torch.zeros(n_hi, 3, device=self.device)
            vx_cut = 0.45 if self.H <= 0.0 else 0.60
            vy_cut = 0.72 if self.H <= 0.0 else 0.80
            hi_c[r_h < vx_cut, 0] = 0.45 + 0.60 * torch.rand(int((r_h < vx_cut).sum()), device=self.device)
            m_hy = (r_h >= vx_cut) & (r_h < vy_cut)
            hi_c[m_hy, 1] = (0.30 + 0.25 * torch.rand(int(m_hy.sum()), device=self.device)) * torch.where(torch.rand(int(m_hy.sum()), device=self.device) < 0.5, 1.0, -1.0)
            m_hw = r_h >= vy_cut
            hi_c[m_hw, 2] = (0.50 + 0.55 * torch.rand(int(m_hw.sum()), device=self.device)) * torch.where(torch.rand(int(m_hw.sum()), device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_hi] = hi_c

        self.cmd[idx] = cmd
        self.next_switch[idx] = self.ep_step[idx] + torch.randint(200, 320, (m,), device=self.device)
        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[idx] = qpos[idx, 0:2]
        self.seg_yaw0[idx] = self._yaw(qpos[idx, 3:7])
        if self._p3r16_ready:
            self.step_start_xy[idx] = qpos[idx, 0:2]
            self.step_start_yaw[idx] = self.seg_yaw0[idx]
            self.hold_lag[idx] = 0.0
            vf = torch.sqrt(cmd[:, 1].pow(2) + (R_FOOT_S10 * cmd[:, 2]).pow(2) + 1e-8)
            self.last_step_d[idx] = torch.maximum(torch.full_like(vf, D_FOOT_MIN_FLAT), K_STRIDE_FLAT * vf)

    def reset_idx(self, idx: torch.Tensor):
        super().reset_idx(idx)
        m = idx.numel()
        if m == 0 or not self._p3r16_ready:
            return
        self.leg_air_t[idx] = 0.0
        self.leg_air_ema[idx] = 0.20
        self.prev_gap[idx] = 0.72 if self.H <= 0.0 else 0.32
        self.hold_lag[idx] = 0.0
        self.prev_tilt_sin[idx] = 0.0
        self.prev_hipx_exc[idx] = 0.0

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
            u = torch.rand(m, device=self.device)
            # Broad multi-yaw coverage with strong diagonal crest/trough & 90-deg trough representation
            sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
            yaw_90 = torch.deg2rad(sgn * (90.0 + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            ob_deg = torch.tensor([30.0, 45.0, 60.0, 120.0, 135.0], device=self.device)
            oi = torch.randint(0, len(ob_deg), (m,), device=self.device)
            yaw_ob = torch.deg2rad(sgn * (ob_deg[oi] + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            yaw_u = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.pi
            yaws = torch.where(u < 0.28, yaw_90, torch.where(u < 0.78, yaw_ob, yaw_u))

            if self.H > 0.04:
                in_trough_drop = (u < 0.18) | ((u >= 0.28) & (u < 0.53))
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

        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        _, sec_w = self.sample_height_and_sec(wx, wy)
        h_exact = self.sample_height(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_exact) / sec_w - WHEEL_RADIUS).clamp(min=0.0)
        h_rel = (h_exact - h_exact.mean(dim=-1, keepdim=True)) / 0.030

        air_th = torch.where(rough_h < 0.15, 0.006, 0.012).unsqueeze(-1)
        air = (clr > air_th).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.95 * self.air_ema + 0.05 * air
        self.clr_ema = 0.95 * self.clr_ema + 0.05 * clr

        in_air_14 = (clr > 0.014).float()
        self.leg_air_ema = 0.97 * self.leg_air_ema + 0.03 * in_air_14
        self.leg_air_t = torch.where(clr > 0.012, self.leg_air_t + 0.02, torch.zeros_like(self.leg_air_t))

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
        hipy_exc = q_cur[:, [1, 5, 9, 13]].abs().mean(dim=-1)

        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        # Unified foot-arc speed, velocity-determined stride target with minimum floor, & real per-step stride
        v_foot_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (R_FOOT_S10 * self.cmd[:, 2]).pow(2) + 1e-8)
        d_foot_tgt = torch.maximum(torch.full_like(v_foot_cmd, D_FOOT_MIN_FLAT), K_STRIDE_FLAT * v_foot_cmd)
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

        in_air_any = (clr.max(dim=-1).values > 0.010).float()
        in_stance = 1.0 - in_air_any
        lag_step_inc = (self.hold_lag + (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * 0.02).clamp(0.0, 0.09)
        self.hold_lag = torch.where(in_air_any > 0.5, self.hold_lag * 0.75, lag_step_inc) * is_low_step

        upd_step_m = (is_low_step > 0.5) & (in_air_any > 0.5)
        self.step_tau2_ema = torch.where(upd_step_m, 0.985 * self.step_tau2_ema + 0.015 * tau2_acc, self.step_tau2_ema)

        # ── 1. Velocity Tracking + Anti-Drift + Pure-Rolling Flat vx Lock ──
        rough_boost = 1.0 + 0.95 * rough_h.clamp(max=1.0)
        vel_def = ((0.88 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.028).clamp(max=1.8)
        r_vel_low = (
            14.0 * torch.exp(-((err_win[:, 0] / 0.012) ** 2))
            + 38.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.012) ** 2))
            + 38.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.012) ** 2))
            - 190.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 190.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 100.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            - 66.0 * is_low_step * vel_def
            - 80.0 * is_rough * is_pure_vy * v_win[:, 0].abs().clamp(max=0.20)
            - 70.0 * is_flat * is_pure_vy * v_win[:, 2].abs().clamp(max=0.10)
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

        flat_w = 1.0 - 0.72 * rough_h.clamp(max=1.0)
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(torch.sin(yaw_now - self.seg_yaw0), torch.cos(yaw_now - self.seg_yaw0))
        r_xy = torch.sqrt(dx_seg.pow(2) + dy_seg.pow(2) + 1e-8)
        w_roll_mean = dq_wheel.mean(dim=-1).abs()
        r_drift = flat_w * (
            is_zero * (-30.0 * v_win[:, 0].abs().clamp(max=0.15) - 8.0 * dq_wheel.abs().mean(dim=-1).clamp(max=1.0))
            + is_pure_vy * (
                7.0 * torch.exp(-((dx_seg / 0.020) ** 2)) + 5.0 * torch.exp(-((dyaw / 0.025) ** 2))
                - 45.0 * dx_seg.abs().clamp(max=0.40) - 25.0 * dyaw.abs().clamp(max=0.40)
                - 55.0 * v_win[:, 0].abs().clamp(max=0.15) - 8.0 * w_roll_mean.clamp(max=1.0)
            )
            + is_pure_wz * (
                10.0 * torch.exp(-((r_xy / 0.020) ** 2)) - 55.0 * r_xy.clamp(max=0.40)
                - 45.0 * (v_win[:, 0].abs() + v_win[:, 1].abs()).clamp(max=0.20) - 8.0 * w_roll_mean.clamp(max=1.0)
            )
        )
        p_vx_ground = is_flat * is_pure_vx * (
            -300.0 * clr.sum(dim=-1) - 20.0 * dq_leg.abs().mean(dim=-1) - 6.0 * q_cur[:, ~self.is_wheel].abs().mean(dim=-1)
        )

        # ── 2. Thermal / Energy Smoothness ──
        heat_scale = (1.0 - 0.72 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = -0.020 * tau2_acc * heat_scale - 0.020 * ddq * heat_scale - 0.12 * act_rate

        # ── 3. Unified Continuous Local-Height-Relative Normal Clearance (Directly Rewards Crest-Leg Lifting!) ──
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        vel_ok = ((v_proj - 0.74 * cmd_step_mag) / (0.18 * cmd_step_mag.clamp(min=0.03))).clamp(0.0, 1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)
        not_hover = (self.leg_air_t <= 0.34).float()

        # Continuous per-foot target normal clearance above each foot's OWN local ground height h_exact!
        # Flat: 26mm (crisp anti-drag floor ~19mm, still << rough) | D/5: ~40mm | D/3 trough: 58mm | D/3 crest: 74mm
        h_frac = (h_exact / 0.054).clamp(0.0, 1.2)
        clr_tgt_i = (0.026 + 0.032 * rough_h.unsqueeze(-1) + 0.016 * h_frac)  # [B, 4]
        crest_w = 1.0 + 1.5 * h_frac  # crest legs get up to 2.5x priority to lift cleanly & never skip!

        # Reward per-leg relative clearance (gated by not_hover) + penalize low skimming/dragging on BOTH Flat & Rough
        r_rel_clr = (24.0 + 48.0 * rough_h) * lift_gate * (
            (crest_w * not_hover * (clr > 0.006).float() * (clr / clr_tgt_i).clamp(0.0, 1.0)).sum(dim=-1)
            / (crest_w.sum(dim=-1) + 1e-4)
        )
        skim_w = 24.0 * is_flat + 28.0 * is_rough
        p_rel_skim = -skim_w * (
            (crest_w * (clr > 0.004).float() * (0.74 * clr_tgt_i - clr).clamp(min=0.0) / clr_tgt_i).sum(dim=-1)
        )
        # Crest-weighted 4-leg air balance: prevents ANY crest leg from skipping lifts AND prevents Flat front-leg drag!
        air_floor = (0.16 * is_flat + 0.22 * is_rough).unsqueeze(-1)
        starved_w = (crest_w * (air_floor - self.leg_air_ema).clamp(min=0.0) / air_floor).sum(dim=-1)
        left_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 2]
        right_s = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 3]
        diag1 = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 3]
        diag2 = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 2]
        front_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 1]
        rear_s = self.leg_air_ema[:, 2] + self.leg_air_ema[:, 3]
        p_balance = (
            -(28.0 * is_flat + 48.0 * is_rough) * starved_w
            - 18.0 * is_flat * (front_s - rear_s).abs()
            - 26.0 * is_rough * (left_s - right_s).abs()
            - 30.0 * is_rough * (diag1 - diag2).abs()
        )
        p_hover = -95.0 * is_rough * (((self.leg_air_t - 0.30).clamp(min=0.0) / 0.20).sum(dim=-1))
        wz_rev = (-(wz * cmd_dir_w)).clamp(min=0.0) / 0.05
        p_wz_rev = -58.0 * is_rough * is_pure_wz * wz_rev.clamp(max=2.5)

        flat_cap = (0.038 - 0.004 * is_pure_wz).unsqueeze(-1)
        excess_cap = flat_cap + (0.105 - flat_cap) * rough_h.unsqueeze(-1)
        p_excess = (
            -160.0 * is_flat * (clr - flat_cap).clamp(min=0.0).sum(dim=-1)
            - 3.5 * is_rough * ((clr - excess_cap).clamp(min=0.0) / 0.010).sum(dim=-1)
        )
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air
        stale_lim = is_flat * 1.85 + is_rough * 1.10
        stale_pen = -6.0 * (self.since_step - stale_lim).clamp(min=0.0)

        # ── 4. Explicit Minimum Foot-Arc Stride + Calm Low-Power Stance (Flat) ──
        target_gap = (d_foot_tgt / v_foot_cmd.clamp(min=0.010)).clamp(0.45, 1.35)
        r_stride = is_flat * (
            44.0 * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.35 * d_foot_tgt)).pow(2))
            - 58.0 * switched.float() * ((0.88 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
            - 44.0 * switched.float() * ((0.90 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
            + 30.0 * vel_ok * in_stance * (self.hold_lag < 0.78 * d_foot_tgt).float() * ((95.0 - tau2_acc).clamp(0.0, 50.0) / 50.0)
        )

        r_gait = is_low_step * (
            r_rel_clr + p_rel_skim + p_balance + p_hover + p_wz_rev + p_excess + p_both + stale_pen + r_stride
        )

        # ── 5. Levelness & Zero-Cmd Upright Preference ──
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        gx, gy = grav_b[:, 0], grav_b[:, 1]
        tilt_sin = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-8))
        tilt_excess = (tilt_sin - 0.025).clamp(min=0.0)
        ang_xy2 = (qvel[:, 3].pow(2) + qvel[:, 4].pow(2)).clamp(max=4.0)
        stance_w = 1.0 - 0.65 * in_air_any
        r_level = (1.0 - 0.85 * is_hi) * (
            stance_w * (
                -(95.0 + 85.0 * is_rough) * (gx * gx + gy * gy) - (26.0 + 28.0 * is_rough) * tilt_excess
            ) - 3.5 * ang_xy2
        )
        p_zero_upright = is_flat * is_zero * (
            -45.0 * (hipx_exc - 0.025).clamp(min=0.0)
            - 55.0 * (tilt_sin - 0.020).clamp(min=0.0)
            - 0.015 * (tau2_acc - 62.0).clamp(min=0.0)
        )

        rew = (
            (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + p_vx_ground
            + r_heat + r_gait + r_level + p_zero_upright
        )

        # ── 6. Physical Duration-Weighted + Predictive-Lookahead C_hold vs Measured Step Power C_step ──
        dt_pred = 0.14
        tilt_rate_out = ((tilt_sin - self.prev_tilt_sin) / 0.02).clamp(0.0, 1.5)
        hipx_rate_out = ((hipx_exc - self.prev_hipx_exc) / 0.02).clamp(0.0, 2.0)
        self.prev_tilt_sin = tilt_sin.clone()
        self.prev_hipx_exc = hipx_exc.clone()

        tilt_pred = (tilt_sin + tilt_rate_out * dt_pred).clamp(0.0, 0.35)
        hipx_pred = (hipx_exc + hipx_rate_out * dt_pred).clamp(0.0, 0.35)
        lag_pred = (self.hold_lag + in_stance * (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * dt_pred).clamp(0.0, 0.09)

        t_hold_exp = (d_foot_tgt / v_foot_cmd.clamp(min=0.008)).clamp(0.35, 1.60)
        dur_mult_step = (t_hold_exp / 0.72).clamp(0.75, 1.75)

        p_excess_step = in_stance * ((tau2_acc - 92.0) / 145.0).clamp(0.0, 1.0)
        s_tilt_step = in_stance * ((tilt_pred - 0.038) / 0.090).clamp(0.0, 1.0)
        s_hip_step = in_stance * ((hipx_pred - 0.058) / 0.120).clamp(0.0, 1.0)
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
        ch_rough = (0.35 * ((tau2_acc - 56.0) / 135.0).clamp(0.0, 1.0) + 0.25 * s_tilt_z + 0.20 * s_hip_z + 0.45 * lag_ratio_pred.clamp(0.0, 1.2)).clamp(0.55, 1.0)
        ch_target = is_flat * ch_flat + is_rough * ch_rough

        e_step_meas = ((self.step_tau2_ema - 50.0) / 130.0).clamp(0.78, 0.88)
        # Continuous smooth terrain-risk discount (no discrete flat/rough if-branch!)
        cs_target = (e_step_meas / (1.0 + 11.0 * rough_h.clamp(0.0, 1.2).pow(1.4))).clamp(0.06, 0.88)

        crisp_th = torch.where(rough_h < 0.15, 0.012, 0.016)
        clr_max = clr.max(dim=-1).values
        crisp_swing = (clr_max > crisp_th).float()
        prev_gap_out = self.prev_gap.clone()
        last_step_d_out = self.last_step_d.clone()
        is_upright_ok = ((tilt_sin < 0.032) & (hipx_exc < 0.045)).float()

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

        return (
            rew, done.float(), fell.float(), tau2_acc, both_air,
            prev_gap_out, clr_max, ch_target, crisp_swing, tilt_sin, h_rel,
            cs_target, last_step_d_out, is_upright_ok,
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

    print("[V19-P3r16] Building 3 CUDA-Graph P3r16Env envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        P3r16Env(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=26101),
        P3r16Env(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=26102),
        P3r16Env(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=26103),
    ]
    free_b, tot_b = torch.cuda.mem_get_info()
    print(f"[V19-P3r16] Envs + CUDA Graphs ready in {time.time()-t0:.1f}s | GPU free={free_b/1e6:.0f}/{tot_b/1e6:.0f}MB", flush=True)

    n_tot = sum(e.nworld for e in envs)
    s0, s1 = envs[0].nworld, envs[0].nworld + envs[1].nworld
    m_flat = torch.zeros(n_tot, dtype=torch.bool, device=device); m_flat[:s0] = True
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
    init_ckpt = OUT_DRIVE / os.environ.get("P3R16_INIT_CKPT", "ckpt_v19_p3r15d_it24.pt")
    sd_old = torch.load(init_ckpt, map_location=device, weights_only=False)
    copied, new_keys = warmstart_p3r16(ac, sd_old)
    err_a, err_h = verify_equivariance(ac.actor_net, device)
    print(f"[V19-P3r16] Warm-started from {init_ckpt.name} | copied={copied} new={len(new_keys)} ({new_keys}) | equiv_err=({err_a:.1e},{err_h:.1e})", flush=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.064] * 12 + [0.024] * 4, device=device).log())

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    fh_mod_kw = ("fh_to_h1", "fh_to_h2", "fh_to_h3", "fh_to_act_full", "foot_h_to_act")
    inst_kw = ("terr_inst_enc", "terr_inst_head", "foot_h_head")
    head_kw = (
        "terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp",
        "swing_enc", "in_swing_head", "log_beta", "logit_alpha_min", "logit_swing_ctr",
    )
    fh_mod_p, inst_p, head_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], [], []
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
        elif "bias_hh" in name:
            bias_p.append(p)
        elif "weight_hh" in name:
            hh_p.append(p)
        else:
            act_p.append(p)

    # Strong LR on new deep foot_h -> h1/h2/h3/act modulation; gentle LR on GRU clock & base residual
    opt_act = torch.optim.AdamW([
        {"params": fh_mod_p, "lr": 3.5e-4, "weight_decay": 1e-4},
        {"params": inst_p,   "lr": 6.0e-4, "weight_decay": 1e-4},
        {"params": head_p,   "lr": 5.0e-4, "weight_decay": 1e-4},
        {"params": hh_p,     "lr": 3.5e-5, "weight_decay": 3.0e-3},
        {"params": bias_p,   "lr": 2.0e-5, "weight_decay": 0.0},
        {"params": act_p,    "lr": 9.0e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1e-4)

    n_iters = int(os.environ.get("P3R16_ITERS", "24"))
    T = int(os.environ.get("P3R16_T", "112"))
    tag = os.environ.get("P3R16_TAG", "p3r16")
    save_iters = set(int(x) for x in os.environ.get("P3R16_SAVE", f"8,16,{n_iters}").split(",") if x.strip())
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-{tag}] Starting PPO ({n_iters} iters x {T} steps = {T*0.02:.2f}s/rollout, saves={sorted(save_iters)})...", flush=True)
    for it in range(1, n_iters + 1):
        t_it = time.time()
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
        upright_buf = torch.zeros(T, n_tot, device=device)

        t2_f, t2_d3, gap_fvy, gap_fwz, d_fvy, d_fwz, al_fvy, al_fwz, al_d3, ch_f, cs_f, cs_d3, tilt_d3, fh_mae, terr_mae, fell_sum = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        n_fvy, n_fwz = 1e-6, 1e-6

        std_roll = ac.get_std().detach()
        with torch.no_grad():
            for t in range(T):
                states = [e.get_state() for e in envs]
                hobs = torch.cat([s[0] for s in states], dim=0)
                obs = torch.cat([s[1] for s in states], dim=0)
                cobs = torch.cat([s[2] for s in states], dim=0)
                vel_t = torch.cat([s[3] for s in states], dim=0)
                terr_gt = torch.cat([s[4] for s in states], dim=0)

                mu, h_next, z, _, al, tp, ch, cs, swl, fh = ac.actor_net.forward_step_with_aux(obs, h_roll)
                dist = torch.distributions.Normal(mu, std_roll)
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
                cs_t = torch.cat([o[11] for o in outs], dim=0)
                step_d = torch.cat([o[12] for o in outs], dim=0)
                up_ok = torch.cat([o[13] for o in outs], dim=0)

                rew_buf[t] = rew; done_buf[t] = done
                chold_buf[t] = ch_t.unsqueeze(-1)
                cstep_buf[t] = cs_t.unsqueeze(-1)
                swing_buf[t] = sw_t.unsqueeze(-1)
                footh_buf[t] = h_rel
                upright_buf[t] = up_ok

                c_w = torch.full((n_tot,), 2.2, device=device)
                c_w[s0:s1] = 1.2
                c_w[s1:] = 3.2
                cstep_w_buf[t] = c_w.unsqueeze(-1)

                t2_f += t2[m_flat].mean().item()
                t2_d3 += t2[m_d3].mean().item()
                tilt_d3 += math.degrees(math.asin(min(1.0, tilt[m_d3].mean().item())))
                fh_mae += (fh[m_d3] - h_rel[m_d3]).abs().mean().item() * 30.0
                terr_mae += (tp[m_d3, 0] - terr_gt[m_d3, 0]).abs().mean().item()
                fell_sum += fell.sum().item()

                cmd_f = obs[m_flat, 6:9]
                fvy_m = (cmd_f[:, 1].abs() > 0.01) & (cmd_f[:, 1].abs() < 0.25) & (cmd_f[:, 2].abs() < 1e-3)
                fwz_m = (cmd_f[:, 2].abs() > 0.01) & (cmd_f[:, 2].abs() < 0.25) & (cmd_f[:, 1].abs() < 1e-3)
                if fvy_m.any():
                    al_fvy += al[m_flat][fvy_m].mean().item()
                    gap_fvy += pgap[m_flat][fvy_m].mean().item()
                    d_fvy += step_d[m_flat][fvy_m].mean().item() * 100.0
                    n_fvy += 1.0
                if fwz_m.any():
                    al_fwz += al[m_flat][fwz_m].mean().item()
                    gap_fwz += pgap[m_flat][fwz_m].mean().item()
                    d_fwz += math.degrees(step_d[m_flat][fwz_m].mean().item() / R_FOOT_S10)
                    n_fwz += 1.0
                al_d3 += al[m_d3].mean().item()
                ch_f += ch[m_flat].mean().item()
                cs_f += cs[m_flat].mean().item()
                cs_d3 += cs[m_d3].mean().item()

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
            is_zero = (cmag < 1e-4) & (upright_buf.reshape(-1) > 0.5)
            is_flat_vx = (
                (terr_buf.reshape(-1, 4)[:, 0] < 0.15)
                & (cmd_flat[:, 0].abs() > 0.01) & (cmd_flat[:, 0].abs() < 0.25)
                & (cmd_flat[:, 1].abs() < 1e-4) & (cmd_flat[:, 2].abs() < 1e-4)
            )
            off_raw = official(obs_flat)
            off_mir = ac.actor_net.mirror_act(official(ac.actor_net.mirror_obs(obs_flat)))
            off_tgt = 0.5 * (off_raw + off_mir)  # Exact L-R symmetrized Official target kills ramp scissor asymmetry!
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

                mu_b, z_b, _, _, tp_b, ch_p, cs_p, swl_p, fh_p = ac.actor_net.forward_seq_with_aux(obs_b, h0_b, done_b, detach_alpha=True)
                std = ac.get_std()
                dist = torch.distributions.Normal(mu_b, std)
                logp_new = dist.log_prob(act_b).sum(dim=-1)
                ratio = (logp_new - logp_old).exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(0.84, 1.16) * adv_b
                loss_pi = -torch.min(surr1, surr2).mean()
                loss_ent = -0.0018 * dist.entropy().mean()
                kl_val = (logp_old - logp_new).mean().abs().item()

                loss_vel = F.mse_loss(ac.vel_head(z_b), vel_b)
                terr_w = torch.where(terr_b[..., 0:1] < 0.15, torch.full_like(terr_b[..., 0:1], 1.8), torch.ones_like(terr_b[..., 0:1]))
                loss_terr = ((tp_b - terr_b).pow(2) * terr_w).mean()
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
                    (loss_pi + loss_ent)
                    + 0.30 * loss_vel + 4.50 * loss_terr + 5.50 * loss_fh
                    + 12.00 * loss_ch + 24.00 * loss_cs + 5.00 * loss_sw
                    + 8.0 * loss_hi + 4.0 * loss_z + 10.0 * loss_vx_leg
                )
                opt_act.zero_grad()
                loss_actor.backward()
                nn.utils.clip_grad_norm_(fh_mod_p + inst_p + head_p + hh_p + bias_p + act_p, 0.7)
                opt_act.step()

                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

        sched_act.step()

        gvy = max(0.05, gap_fvy / n_fvy)
        gwz = max(0.05, gap_fwz / n_fwz)
        fh_h1_n = ac.actor_net.fh_to_h1.weight.norm().item()
        fh_act_n = ac.actor_net.fh_to_act_full.weight.norm().item()
        amin_v = torch.sigmoid(ac.actor_net.logit_alpha_min).clamp(0.015, 0.12).item()
        sw_v = torch.sigmoid(ac.actor_net.logit_swing_ctr).clamp(0.32, 0.68).item()
        beta_v = ac.actor_net.log_beta.exp().clamp(4.0, 14.0).item()
        print(
            f"[{tag}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
            f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} tiltD3={tilt_d3/T:4.1f}d "
            f"trMAE={terr_mae/T:.3f} fhMAE={fh_mae/T:4.1f}mm fhW=({fh_h1_n:.2f}/{fh_act_n:.2f}) "
            f"cyc(vy/wz)={0.5/gvy:.2f}/{0.5/gwz:.2f}Hz d(vy/wz)={d_fvy/n_fvy:.2f}cm/{d_fwz/n_fwz:.2f}d "
            f"al(vy/wz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
            f"g=({amin_v:.3f}/{sw_v:.2f}/{beta_v:.1f}) chF={ch_f/T:.2f} cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} "
            f"l_vx={lvx_val:.4f} kl={kl_val:.4f} fells={int(fell_sum)} dt={time.time()-t_it:.1f}s",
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
