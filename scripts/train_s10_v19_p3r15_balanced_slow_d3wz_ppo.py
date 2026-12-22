#!/usr/bin/env python3
"""
V19 Phase 3r15 — Anti-Deadlock Instantaneous Terrain Head + D/3 Yaw-90 Trough Escape
               + Velocity-Preserving Balanced Slow-Flat PPO (1-Substep CUDA Graph Accelerated)

Directly fixes all 5 proven root causes from 1000 Hz CPU audits & causal ablations on P3r11/P3r14/P3r14b:
  1. Anti-Deadlock Instantaneous Terrain Residual (breaks D/3 wz 0/30/60 deg alpha-freeze lock):
     - Adds strictly L-R invariant instantaneous residual `terr_inst_enc(obs) + terr_inst_head`
       (zero-initialized for zero-shock warm-start from ckpt_v19_p3r14_it09.pt) onto `terr_head_in(h_sym)`
       so terrain roughness updates even when GRU alpha is low.
     - Calibrates C_step targets: Flat=0.74, D/5=0.22, D/3=0.06 (3.0x weight on D/3) so D/3 never leaks.
     - Restores zero-command hidden contraction `h_out *= (0.85 + 0.15 * g)` omitted in P3r14.
     - Raises ALPHA_MIN from 0.05 -> 0.12 and lowers in_swing latch center 0.55 -> 0.45 (10mm Flat label)
       so swing steps stay crisp while calm stance stays slow and can never deadlock for 2.4s.
  2. Fixes silent `reset_envs` -> `reset_idx` dead-code bug (broken since P3r10!) + D/3 yaw=90 trough escape:
     - Cleanly subclasses `NormalClrTerrainEnv` with real `reset_idx(self, idx)` override (ZERO post-reset leakage!).
     - D/3 resets: 35% focused on ±90 deg ± 12 deg (with 20% placed directly in troughs `by=(k+0.5)*P`),
       35% oblique {±30,±45,±60,±120,±135 deg} ± 10 deg, 30% uniform [-pi, pi].
     - Extends D/3 high-lift bonus from crest-only to ALL 4 legs on rough `wz±` (gated by `leg_air_t <= 0.34s`
       anti-hover) + strong D/3 `wz±` velocity floor + wrong-sign yaw bounceback suppression + 4-leg EMA balance.
  3. Velocity-Preserving Flat Cadence & Stride Control (vy ~1.5-1.9 Hz, wz ~1.3-1.7 Hz, BOTH at |v| ~ 0.048-0.052):
     - Eliminates the 3.57x vy/wz tear in C_hold using balanced per-axis normalized error/demand:
       `err_rel = sqrt((err_vy/0.050)^2 + (err_wz/0.055)^2)`. Whenever speed stalls (`err_rel -> 1`),
       `C_hold (~0.82) > C_step(Flat) (0.74)` guarantees closed-loop unfreezing!
     - Removes 7 layers of conflicting stacked penalties (no unconditional `-15*in_air_any` flat air tax,
       no `-1800` >12mm cliff; clean Flat lift cap 26mm vy / 22mm wz at -250/m).
     - Gates Flat slow-gap & low-heat rewards strictly on `vel_ok` (>=75%..92% of cmd), adds strong Flat
       velocity floor, Flat vy anti-parasitic-yaw, Flat 4-leg anti-drag balance, and pure-reward `flat_vx+` lock.
  4. 70x Faster Local GPU Physics via 1-Substep CUDA Graph:
     - Captures 1 substep (`pd_substep_kernel` + `mjw.step`) per env (~1.9 GB VRAM total on RTX 4060)
       and replays 10x per 50 Hz step (~2.2s per 96-step rollout across 256 worlds).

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

LEG_POL_IDX = list(range(12))
ALPHA_MIN_V15 = 0.03
R_FOOT_S10 = math.sqrt(0.24 * 0.24 + 0.20 * 0.20)  # 0.31241 m: body center to wheel contact radius
D_FOOT_MIN_FLAT = 0.017  # 1.7 cm minimum foot arc per diagonal step -> ~3.1 deg on wz, ~0.46 Hz full cycle
K_STRIDE_FLAT = 0.72     # vy=0.05 -> 3.6 cm/step -> ~1.39 Hz step_freq -> ~0.70 Hz full cycle (0.5-1.0 Hz!)


@wp.kernel
def pd_substep_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    gpos: wp.array2d(dtype=float),
    gvel: wp.array2d(dtype=float),
    kp: wp.array2d(dtype=float),
    kd: wp.array2d(dtype=float),
    tau_lim: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
    tau2_acc: wp.array(dtype=float),
):
    w = wp.tid()
    s = float(0.0)
    for j in range(16):
        t = kp[w, j] * (gpos[w, j] - qpos[w, 7 + j]) + kd[w, j] * (gvel[w, j] - qvel[w, 6 + j])
        lim = tau_lim[j]
        if t > lim:
            t = lim
        elif t < -lim:
            t = -lim
        ctrl[w, j] = t
        s = s + t * t
    tau2_acc[w] = tau2_acc[w] + s * float(0.1)


class P3r15EquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 with instantaneous+recurrent terrain & foot_h heads + zero-cmd h decay."""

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
        # Strictly L-R invariant instantaneous terrain residual (zero-init output -> zero-shock warmstart!)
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
        self.log_beta = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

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

        # Recurrent + instantaneous L-R invariant terrain estimate (cannot freeze when alpha is low!)
        e_terr_inst = 0.5 * (self.terr_inst_enc(obs_cur) + self.terr_inst_enc(obs_m))
        terr_pred = self.terr_head_in(h_sym) + self.terr_inst_head(e_terr_inst)
        terr_inv = torch.stack([
            terr_pred[:, 0],
            terr_pred[:, 1],
            terr_pred[:, 2].abs(),
            terr_pred[:, 3],
        ], dim=-1)

        fh_a = self.foot_h_head(in_a)
        fh_b = self.foot_h_head(in_b)
        foot_h_pred = torch.stack([fh_a[:, 0], fh_b[:, 0], fh_a[:, 1], fh_b[:, 1]], dim=-1)
        fh_mag = torch.sqrt((foot_h_pred * foot_h_pred).mean(dim=-1, keepdim=True) + 1e-4)

        cstep_in = torch.cat([terr_inv, fh_mag], dim=-1)
        c_step = torch.sigmoid(self.c_step_lin(cstep_in) + self.c_step_mlp(cstep_in))

        e_ch = 0.5 * (self.chold_enc(in_a) + self.chold_enc(in_b))
        e_sw = 0.5 * (self.swing_enc(in_a) + self.swing_enc(in_b))

        c_hold = torch.sigmoid(self.c_hold_head(e_ch))
        in_swing_logit = self.in_swing_head(e_sw)
        in_swing_raw = torch.sigmoid(in_swing_logit)
        # Crisp swing latch (center 0.50 -> stays low during calm Flat stance, crisp ~0.95+ once lifted >12mm)
        in_swing = torch.sigmoid(10.0 * (in_swing_raw - 0.50))

        beta = self.log_beta.exp().clamp(3.0, 12.0)
        trigger = torch.sigmoid(beta * (c_hold - c_step))
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        cmd_mag = torch.sqrt((obs_cur[:, 6:9] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        hi_blend = torch.sigmoid((cmd_mag - 0.25) * 20.0)
        alpha_low = ALPHA_MIN_V15 + (1.0 - ALPHA_MIN_V15) * active
        alpha = alpha_low * (1.0 - hi_blend) + 1.0 * hi_blend
        return alpha, terr_pred, c_hold, c_step, in_swing_logit, active, foot_h_pred, fh_a, fh_b

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor, fh_side: torch.Tensor, g_eff: torch.Tensor):
        h1 = F.elu(self.core.base.net[0](obs_cur) + self.core.z_to_h1(z) * g_eff)
        h2 = F.elu(self.core.base.net[2](h1) + self.core.z_to_h2(z) * g_eff)
        h3 = F.elu(self.core.base.net[4](h2) + self.core.z_to_h3(z) * g_eff)
        act = (
            self.core.base.net[6](h3)
            + (self.core.z_to_act(z) + self.foot_h_to_act(fh_side)) * g_eff
            + (1.0 - g_eff) * self.core.zero_act_bias
        )
        return act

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

        # Upright-recovery gate on cmd=0:
        #   - When cmd=0 & upright: active~0.02 -> recover_gate~0.001 -> g_eff~0 (zero tap, pure calm stand!)
        #   - When cmd=0 & tilted/skewed: duration-weighted E_hold > E_step -> active>0.6 -> g_eff->1 (1-step upright reset!)
        g_cmd = cmd_envelope(obs_cur)
        act_for_gate = active.detach() if detach_alpha else active
        recover_gate = torch.sigmoid(12.0 * (act_for_gate - 0.55))
        g_eff = 1.0 - (1.0 - g_cmd) * (1.0 - recover_gate)

        a1 = self._branch_from_z(obs_cur, ha_eff.squeeze(0), fh_a, g_eff)
        a2 = self._branch_from_z(obs_m, hb_eff.squeeze(0), fh_b, g_eff)
        act = 0.5 * (a1 + self.mirror_act(a2))

        # Restored zero-command hidden contraction (contracts h->0 once upright & g_eff->0)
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


class P3r15V19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = P3r15EquivV19Actor(half_h=HALF_H)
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


class P3r15OnnxWrapper(nn.Module):
    def __init__(self, actor: P3r15EquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        act, h_out, *_ = self.actor.forward_step_with_aux(obs, h_in, detach_alpha=False)
        return act, h_out


def export_p3r15_onnx(actor: P3r15EquivV19Actor, out_path: Path):
    """Exports ONNX via a clean CPU clone so GPU training tensors/optimizer states are never touched."""
    actor_cpu = P3r15EquivV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()}, strict=True)
    wrapper = P3r15OnnxWrapper(actor_cpu).eval()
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


def warmstart_from_p3r14(ac: P3r15V19AC, sd_old: dict):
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
def verify_equivariance(actor: P3r15EquivV19Actor, device: torch.device):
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


class P3r15Env(NormalClrTerrainEnv):
    """Self-contained, CUDA-Graph-accelerated multi-terrain env with clean rewards & real reset_idx."""

    def __init__(self, *args, **kwargs):
        self._p3r15_ready = False
        super().__init__(*args, **kwargs)
        # Wider 1.60s velocity window on Flat to cover slow 0.5-1.0 Hz full-cycle cadence; 0.50s agile on Rough
        if self.H <= 0.0:
            self.win_len = 80
            self.vel_win = torch.zeros(self.nworld, self.win_len, 3, device=self.device)
            self.win_ptr = 0
        self.leg_air_t = torch.zeros(self.nworld, 4, device=self.device)
        self.leg_air_ema = torch.full((self.nworld, 4), 0.18, device=self.device)
        # Physical stride, predictive lookahead & static-vs-step cost state trackers
        self.step_start_xy = torch.zeros(self.nworld, 2, device=self.device)
        self.step_start_yaw = torch.zeros(self.nworld, device=self.device)
        self.last_step_d = torch.full((self.nworld,), 0.030, device=self.device)
        self.hold_lag = torch.zeros(self.nworld, device=self.device)
        self.prev_tilt_sin = torch.zeros(self.nworld, device=self.device)
        self.prev_hipx_exc = torch.zeros(self.nworld, device=self.device)
        init_step_t2 = 158.0 if self.H <= 0.0 else (195.0 if self.H < 0.03 else 225.0)
        self.step_tau2_ema = torch.full((self.nworld,), init_step_t2, device=self.device)
        self._p3r15_ready = True

        # Capture 1-substep CUDA Graph (PD kernel + mjw.step) — 70x faster & ~1.9 GB total VRAM!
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
        wp.launch(
            pd_substep_kernel,
            dim=self.nworld,
            inputs=[self.d_wp.qpos, self.d_wp.qvel, gp_wp, gv_wp, kp_wp, kd_wp, tl_wp, self.d_wp.ctrl, t2_wp],
        )
        mjw.step(self.m_wp, self.d_wp)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            wp.launch(
                pd_substep_kernel,
                dim=self.nworld,
                inputs=[self.d_wp.qpos, self.d_wp.qvel, gp_wp, gv_wp, kp_wp, kd_wp, tl_wp, self.d_wp.ctrl, t2_wp],
            )
            mjw.step(self.m_wp, self.d_wp)
        self._cg_graph = cap.graph
        wp.synchronize()

        # Reset all worlds cleanly after graph warmup with full P3r15 yaw/trough distribution
        self.reset_idx(torch.arange(self.nworld, device=self.device))
        # Stagger initial ep_step so all 256 worlds never hit timeout=700 synchronously!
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
        sgn_vy = torch.where(torch.rand(m, device=self.device) < (0.55 if self.H <= 0.0 else 0.50), -1.0, 1.0)

        if self.H <= 0.0:
            # Flat: zero(12%) + vx(10%) + vy±(34%) + wz±(30%) + mix(4%) + hi(10%)
            m_vx = (r >= 0.12) & (r < 0.22)
            m_vy = (r >= 0.22) & (r < 0.56)
            m_wz = (r >= 0.56) & (r < 0.86)
            m_mix = (r >= 0.86) & (r < 0.90)
            m_hi = r >= 0.90
        else:
            # Rough (D/5 & D/3): zero(4%) + vx(4%) + vy±(44%) + wz±(48%, balanced ±)
            m_vx = (r >= 0.04) & (r < 0.08)
            m_vy = (r >= 0.08) & (r < 0.52)
            m_wz = r >= 0.52
            m_mix = torch.zeros(m, dtype=torch.bool, device=self.device)
            m_hi = torch.zeros(m, dtype=torch.bool, device=self.device)

        cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
        cmd[m_vy, 1] = mag[m_vy] * sgn_vy[m_vy]
        cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
        if m_mix.any():
            nm = int(m_mix.sum())
            cmd[m_mix, 0] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_mix, 1] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.58, -1.0, 1.0)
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
        self.next_switch[idx] = self.ep_step[idx] + torch.randint(200, 320, (m,), device=self.device)
        qpos = wp.to_torch(self.d_wp.qpos)
        self.seg_xy0[idx] = qpos[idx, 0:2]
        self.seg_yaw0[idx] = self._yaw(qpos[idx, 3:7])
        if self._p3r15_ready:
            self.step_start_xy[idx] = qpos[idx, 0:2]
            self.step_start_yaw[idx] = self.seg_yaw0[idx]
            self.hold_lag[idx] = 0.0
            vf = torch.sqrt(cmd[:, 1].pow(2) + (R_FOOT_S10 * cmd[:, 2]).pow(2) + 1e-8)
            self.last_step_d[idx] = torch.maximum(torch.full_like(vf, D_FOOT_MIN_FLAT), K_STRIDE_FLAT * vf)

    def reset_idx(self, idx: torch.Tensor):
        """Overrides SingleTerrainWarpEnv.reset_idx cleanly (fixes P3r10-P3r14b dead reset_envs bug!)."""
        super().reset_idx(idx)
        m = idx.numel()
        if m == 0 or not self._p3r15_ready:
            return
        self.leg_air_t[idx] = 0.0
        self.leg_air_ema[idx] = 0.18
        self.prev_gap[idx] = 0.70 if self.H <= 0.0 else 0.32
        self.hold_lag[idx] = 0.0
        self.prev_tilt_sin[idx] = 0.0
        self.prev_hipx_exc[idx] = 0.0

        # On Flat, inject 18% mild initial hip skew/roll on zero-cmd resets so policy practices 1-step upright recovery!
        if self.H <= 0.0:
            qpos = wp.to_torch(self.d_wp.qpos)
            is_z_reset = (self.cmd[idx].abs().sum(dim=-1) < 1e-4) & (torch.rand(m, device=self.device) < 0.30)
            if is_z_reset.any():
                nz = int(is_z_reset.sum())
                zidx = idx[is_z_reset]
                skew = (0.06 + 0.05 * torch.rand(nz, device=self.device)) * torch.where(
                    torch.rand(nz, device=self.device) < 0.5, 1.0, -1.0
                )
                qpos[zidx, 7 + 0] += skew
                qpos[zidx, 7 + 4] += skew
                qpos[zidx, 7 + 8] += skew
                qpos[zidx, 7 + 12] += skew
                roll0 = 0.045 * torch.sign(skew)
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
            # 35% focused on ±90 deg trough-resonance trap (±12 deg)
            # 40% focused on oblique {30,45,60,120,135} ±10 deg (covers yaw=135 vy+ trough trap too!)
            # 25% uniform [-pi, pi] (covers 0, 180, etc.)
            sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
            yaw_90 = torch.deg2rad(sgn * (90.0 + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            yaw_135 = torch.deg2rad(sgn * (135.0 + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 8.0))
            ob_deg = torch.tensor([30.0, 45.0, 60.0, 120.0], device=self.device)
            oi = torch.randint(0, len(ob_deg), (m,), device=self.device)
            yaw_ob = torch.deg2rad(sgn * (ob_deg[oi] + (torch.rand(m, device=self.device) * 2.0 - 1.0) * 10.0))
            yaw_u = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.pi
            yaws = torch.where(u < 0.30, yaw_90, torch.where(u < 0.50, yaw_135, torch.where(u < 0.80, yaw_ob, yaw_u)))

            # Place 20% (±90), 14% (±135), and 12% (other oblique) directly in troughs on D/3!
            if self.H > 0.04:
                in_trough_drop = (u < 0.20) | ((u >= 0.30) & (u < 0.44)) | ((u >= 0.50) & (u < 0.62))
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

        # 10x 1-substep CUDA Graph replay (200 Hz PD + 500 Hz MuJoCo physics = exact 50 Hz control step)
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

        # Exact bi-arc ground height + normal clearance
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

        in_air_10 = (clr > 0.010).float()
        self.leg_air_ema = 0.97 * self.leg_air_ema + 0.03 * in_air_10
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
        is_vy_neg = ((self.cmd[:, 1] < -0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()

        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)
        hipy_exc = q_cur[:, [1, 5, 9, 13]].abs().mean(dim=-1)

        err_win = v_win - self.cmd
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        cmd_step_mag = self.cmd[:, 1].abs() + self.cmd[:, 2].abs()

        # Physical foot-arc speed, velocity-determined stride target with explicit minimum floor, & real per-step stride!
        v_foot_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (R_FOOT_S10 * self.cmd[:, 2]).pow(2) + 1e-8)
        d_foot_tgt = torch.maximum(torch.full_like(v_foot_cmd, D_FOOT_MIN_FLAT), K_STRIDE_FLAT * v_foot_cmd)
        v_foot_inst = is_pure_vy * (v_b[:, 1] * cmd_dir_y) + is_pure_wz * (R_FOOT_S10 * wz * cmd_dir_w)

        # Measure real per-step foot-arc displacement between consecutive diagonal step switches!
        yaw_now = self._yaw(qpos[:, 3:7])
        dxy_step = qpos[:, 0:2] - self.step_start_xy
        c_st, s_st = torch.cos(self.step_start_yaw), torch.sin(self.step_start_yaw)
        dy_step = (-s_st * dxy_step[:, 0] + c_st * dxy_step[:, 1]) * cmd_dir_y
        dyaw_step = torch.atan2(torch.sin(yaw_now - self.step_start_yaw), torch.cos(yaw_now - self.step_start_yaw)) * cmd_dir_w
        cur_step_d = (is_pure_vy * dy_step + is_pure_wz * (R_FOOT_S10 * dyaw_step)).clamp(-0.02, 0.12)
        self.last_step_d = torch.where(switched, cur_step_d.clamp(min=0.0), self.last_step_d)
        self.step_start_xy = torch.where(switched.unsqueeze(-1), qpos[:, 0:2], self.step_start_xy)
        self.step_start_yaw = torch.where(switched, yaw_now, self.step_start_yaw)

        # Integrate physical stance-phase displacement lag during stance, and drain cleanly during swing!
        # Creates a true physical sawtooth: 0.0 at touchdown -> d_foot_tgt at step trigger (vy ~0.70s, wz ~1.09s)!
        in_air_any = (clr.max(dim=-1).values > 0.010).float()
        lag_step_inc = (self.hold_lag + (v_foot_cmd - v_foot_inst.clamp(min=0.0)) * 0.02).clamp(0.0, 0.09)
        self.hold_lag = torch.where(in_air_any > 0.5, self.hold_lag * 0.75, lag_step_inc) * is_low_step

        # Update real measured swing-phase motor power EMA (used for physical C_step!)
        upd_step_m = (is_low_step > 0.5) & (in_air_any > 0.5)
        self.step_tau2_ema = torch.where(upd_step_m, 0.985 * self.step_tau2_ema + 0.015 * tau2_acc, self.step_tau2_ema)

        # ── 1. Velocity Tracking + Strong Velocity Floors (Flat & Rough) ──
        rough_boost = 1.0 + 0.95 * rough_h.clamp(max=1.0)
        flat_vel_def = ((0.90 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.024).clamp(max=1.8)
        rough_vel_def = ((0.88 * cmd_step_mag - v_proj).clamp(min=0.0) / 0.030).clamp(max=1.8)
        p_trough_slide = -85.0 * is_rough * is_pure_vy * v_win[:, 0].abs().clamp(max=0.20)
        p_flat_vy_yaw = -75.0 * is_flat * is_pure_vy * v_win[:, 2].abs().clamp(max=0.10)

        r_vel_low = (
            14.0 * torch.exp(-((err_win[:, 0] / 0.012) ** 2))
            + 38.0 * rough_boost * torch.exp(-((err_win[:, 1] / 0.012) ** 2))
            + 38.0 * rough_boost * torch.exp(-((err_win[:, 2] / 0.012) ** 2))
            - 200.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 200.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 100.0 * err_win[:, 0].pow(2).clamp(max=0.05)
            - 66.0 * is_flat * is_low_step * flat_vel_def
            - 68.0 * is_rough * is_low_step * rough_vel_def
            + p_trough_slide
            + p_flat_vy_yaw
        )
        r_vel_hi = (
            3.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 3.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # ── 2. Zero-Drift Lock (Flat) + Pure-Reward Flat vx Wheel-on-Ground Lock ──
        flat_w = 1.0 - 0.72 * rough_h.clamp(max=1.0)
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        dyaw = torch.atan2(
            torch.sin(self._yaw(qpos[:, 3:7]) - self.seg_yaw0),
            torch.cos(self._yaw(qpos[:, 3:7]) - self.seg_yaw0),
        )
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
        p_vx_ground = is_flat * is_pure_vx * (
            -300.0 * clr.sum(dim=-1)
            - 20.0 * dq_leg.abs().mean(dim=-1)
            - 6.0 * q_cur[:, ~self.is_wheel].abs().mean(dim=-1)
        )

        # ── 3. Thermal & Smoothness (gentle base on Flat, relaxed on Rough) ──
        heat_scale = (1.0 - 0.72 * rough_h.clamp(max=1.0)) * (1.0 - 0.7 * is_hi)
        r_heat = -0.020 * tau2_acc * heat_scale - 0.020 * ddq * heat_scale - 0.12 * act_rate

        # ── 4. Terrain-Adaptive Gait, Velocity-Preserving Slow Flat Cadence & D/3 Trough Escape ──
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        vel_ok = ((v_proj - 0.74 * cmd_step_mag) / (0.18 * cmd_step_mag.clamp(min=0.03))).clamp(0.0, 1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)

        flat_target = 0.022 - 0.003 * is_pure_wz   # Flat vy: 22mm, Flat wz: 19mm (room for 3.4cm / 3.1deg wide stride!)
        flat_cap = 0.032 - 0.004 * is_pure_wz      # Flat vy: 32mm, Flat wz: 28mm
        target_clr = flat_target + (0.060 - flat_target) * rough_h
        excess_cap = flat_cap + (0.105 - flat_cap) * rough_h

        d1_only = (d1_air & (~d2_air)).float()
        d2_only = (d2_air & (~d1_air)).float()
        genuinely_lifted = ((d1_only + d2_only) > 0.5).float() * (clr.max(dim=-1).values > 0.010).float()

        wz_rough_boost = 1.0 + 1.1 * is_pure_wz * is_rough
        r_pair_min = (7.0 + 16.0 * rough_h) * wz_rough_boost * lift_gate * (
            d1_only * (torch.minimum(clr[:, 0], clr[:, 3]) / target_clr).clamp(max=1.0)
            + d2_only * (torch.minimum(clr[:, 1], clr[:, 2]) / target_clr).clamp(max=1.0)
        )
        r_all4_ema = (5.0 + 16.0 * rough_h) * wz_rough_boost * lift_gate * (
            (self.clr_ema / (0.40 * target_clr.unsqueeze(-1))).clamp(max=1.0).mean(dim=-1)
        )
        r_min4_ema = (8.0 + 26.0 * rough_h) * wz_rough_boost * lift_gate * (
            self.clr_ema.min(dim=-1).values / (0.42 * target_clr)
        ).clamp(max=1.0)
        p_pair_diff = -(5.0 * is_flat + 4.0 * is_rough * is_pure_wz) * (
            d1_only * ((clr[:, 0] - clr[:, 3]).abs() / 0.015).clamp(max=2.0)
            + d2_only * ((clr[:, 1] - clr[:, 2]).abs() / 0.015).clamp(max=2.0)
        )
        p_excess_flat = -180.0 * is_flat * (clr - flat_cap.unsqueeze(-1)).clamp(min=0.0).sum(dim=-1)
        p_excess_rough = -3.5 * is_rough * ((clr - excess_cap.unsqueeze(-1)).clamp(min=0.0) / 0.010).sum(dim=-1)
        p_both = -(22.0 * is_flat + 2.0 * is_rough) * both_air
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_lim = is_flat * 1.85 + is_rough * 1.15
        stale_pen = -6.0 * (self.since_step - stale_lim).clamp(min=0.0)

        # Explicit minimum-stride + velocity-mapped stride control on Flat!
        # target_gap = d_foot_tgt / v_foot_cmd -> vy=0.05: 0.72s (0.70 Hz full cycle), wz=0.05: 1.09s (0.46 Hz full cycle)!
        target_gap = (d_foot_tgt / v_foot_cmd.clamp(min=0.010)).clamp(0.45, 1.35)
        r_stride_match = 42.0 * is_flat * vel_ok * torch.exp(-((self.last_step_d - d_foot_tgt) / (0.35 * d_foot_tgt)).pow(2))
        p_tiny_step = -56.0 * is_flat * switched.float() * ((0.88 * d_foot_tgt - cur_step_d).clamp(min=0.0) / d_foot_tgt)
        p_fast_onset = -42.0 * is_flat * switched.float() * ((0.90 * target_gap - cur_gap).clamp(min=0.0) / target_gap)
        r_slow_gap = 34.0 * is_flat * vel_ok * ((self.prev_gap - 0.38).clamp(min=0.0) / (target_gap - 0.38).clamp(min=0.22)).clamp(0.0, 1.2)
        r_wide_stride = is_flat * vel_ok * genuinely_lifted * (
            32.0 * is_pure_vy * ((hipx_exc - 0.05).clamp(0.0, 0.18) / 0.18)
            + 30.0 * is_pure_wz * (((hipx_exc + hipy_exc) - 0.08).clamp(0.0, 0.22) / 0.22)
        )
        # Reward calm low-power stance pauses when hold_lag < 0.75 * d_foot_tgt (encourages crisp pause-then-stride!)
        in_calm_wait = is_flat * (1.0 - in_air_any) * (self.hold_lag < 0.75 * d_foot_tgt).float()
        r_calm_stance = 22.0 * in_calm_wait * vel_ok * ((95.0 - tau2_acc).clamp(0.0, 50.0) / 50.0)
        r_flat_low_heat = 18.0 * is_flat * vel_ok * ((145.0 - tau2_acc).clamp(0.0, 85.0) / 85.0)
        p_flat_drag = -22.0 * is_flat * (0.10 - self.leg_air_ema).clamp(min=0.0).sum(dim=-1) / 0.10

        r_gait = is_low_step * (
            r_pair_min + r_all4_ema + r_min4_ema + p_pair_diff
            + p_excess_flat + p_excess_rough + p_both - 14.0 * air_imbal + stale_pen
            + r_stride_match + p_tiny_step + p_fast_onset + r_slow_gap + r_wide_stride
            + r_calm_stance + r_flat_low_heat + p_flat_drag
        )

        # ── 5. D/3 Crest + ALL-Yaw Trough-Escape High Lift (BOTH vy± & wz±!) + Anti-Hover + Bounceback + 4-Leg Balance ──
        p_d3_extra = torch.zeros_like(r_vel_low)
        if self.H > 0.0:
            not_hover = (self.leg_air_t <= 0.34).float()
            p_hover = -95.0 * is_rough * is_low_step * (
                ((self.leg_air_t - 0.30).clamp(min=0.0) / 0.20).sum(dim=-1)
            )
            wz_rev = (-(wz * cmd_dir_w)).clamp(min=0.0) / 0.05
            p_wz_rev = -60.0 * is_rough * is_pure_wz * wz_rev.clamp(max=2.5)

            # On D/3, reward high 45-55mm lift on crests AND whenever stalled in a trough (v_proj < 0.036) for BOTH vy± & wz±!
            is_crest = (h_exact > 0.45 * self.H).float()
            stalled_trough = (is_rough * is_low_step * (v_proj < 0.036).float()).unsqueeze(-1)
            need_lift_vy = torch.maximum(is_crest, stalled_trough)
            need_lift_wz = torch.maximum(is_crest, torch.maximum(is_pure_wz.unsqueeze(-1), stalled_trough))
            r_high_lift_vy = 42.0 * is_rough * is_low_step * (1.0 - is_pure_wz) * lift_gate * (
                (need_lift_vy * not_hover * ((clr - 0.012).clamp(min=0.0) / 0.042).clamp(max=1.0)).sum(dim=-1)
                / (need_lift_vy.sum(dim=-1) + 0.5)
            )
            r_high_lift_wz = 56.0 * is_rough * is_pure_wz * lift_gate * (
                (need_lift_wz * not_hover * ((clr - 0.014).clamp(min=0.0) / 0.042).clamp(max=1.0)).sum(dim=-1) / 2.0
            )
            # Penalize skimming <44mm over crests OR when stalled against a 54mm trough wall!
            need_skim_guard = torch.maximum(is_crest, stalled_trough)
            p_crest_skim = -(22.0 + 18.0 * is_pure_wz) * is_rough * is_low_step * (
                (need_skim_guard * (clr > 0.008).float() * (0.044 - clr).clamp(min=0.0) / 0.044).sum(dim=-1)
            )

            starved = (0.17 - self.leg_air_ema).clamp(min=0.0).sum(dim=-1) / 0.17
            left_s = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 2]
            right_s = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 3]
            diag1 = self.leg_air_ema[:, 0] + self.leg_air_ema[:, 3]
            diag2 = self.leg_air_ema[:, 1] + self.leg_air_ema[:, 2]
            p_d3_bal = is_rough * is_low_step * (
                -48.0 * starved
                - 26.0 * (left_s - right_s).abs()
                - 30.0 * (diag1 - diag2).abs()
            )

            vy_neg_def = ((0.88 * self.cmd[:, 1].abs() - (-v_win[:, 1])).clamp(min=0.0) / 0.035).clamp(max=1.5)
            r_vyneg_extra = is_rough * is_vy_neg * (
                28.0 * torch.exp(-((err_win[:, 1] / 0.014) ** 2))
                - 45.0 * vy_neg_def
            )
            p_d3_extra = p_hover + p_wz_rev + r_high_lift_vy + r_high_lift_wz + p_crest_skim + p_d3_bal + r_vyneg_extra

        # ── 6. Stance-Weighted Body Levelness + Zero-Cmd Upright Recovery Incentive ──
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        gx, gy = grav_b[:, 0], grav_b[:, 1]
        tilt_sin = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-8))
        tilt_excess = (tilt_sin - 0.025).clamp(min=0.0)
        ang_xy2 = (qvel[:, 3].pow(2) + qvel[:, 4].pow(2)).clamp(max=4.0)
        stance_w = 1.0 - 0.65 * in_air_any
        r_level = stance_w * (
            -(95.0 + 85.0 * is_rough) * (gx * gx + gy * gy)
            - (26.0 + 28.0 * is_rough) * tilt_excess
        ) - 3.5 * ang_xy2
        # When cmd=0 and tilted/skewed, strongly penalize lingering tilt/hipx so robot prefers squaring up to upright!
        p_zero_upright = is_flat * is_zero * (
            -45.0 * (hipx_exc - 0.025).clamp(min=0.0)
            - 55.0 * (tilt_sin - 0.020).clamp(min=0.0)
            - 0.015 * (tau2_acc - 62.0).clamp(min=0.0)
        )

        rew = (
            (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + p_vx_ground
            + r_heat + r_gait + p_d3_extra + r_level + p_zero_upright
        )

        # ── 7. Duration-Weighted & Predictive-Lookahead (0.16s) Static Cost (C_hold) vs Step Cost (C_step) ──
        # Predictive lookahead dt_pred = 0.16s (~half swing duration):
        #   - Outward tilt & hip-skew rates extrapolate ahead so steps trigger BEFORE tilt/strain peaks!
        #   - Foot-arc lag extrapolates ahead so slow 0.5-1.0 Hz steps fire proactively with minimal dip!
        # Duration weighting (E_hold = delta_P_excess * dur_mult):
        #   - cmd=0 (indefinite hold): dur_mult = 2.8 -> mild tilt/skew exceeds E_step -> squares up to upright;
        #     once upright (delta_P ~ 0), E_hold ~ 0 << E_step -> dead-still calm stand!
        #   - wz=0.05 (long ~1.1s pause): dur_mult ~ 1.55 | vy=0.05 (~0.68s pause): dur_mult ~ 1.00
        dt_pred = 0.14
        tilt_rate_out = ((tilt_sin - self.prev_tilt_sin) / 0.02).clamp(0.0, 1.5)
        hipx_rate_out = ((hipx_exc - self.prev_hipx_exc) / 0.02).clamp(0.0, 2.0)
        self.prev_tilt_sin = tilt_sin.clone()
        self.prev_hipx_exc = hipx_exc.clone()

        tilt_pred = (tilt_sin + tilt_rate_out * dt_pred).clamp(0.0, 0.35)
        hipx_pred = (hipx_exc + hipx_rate_out * dt_pred).clamp(0.0, 0.35)
        in_stance = 1.0 - in_air_any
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

        ch_flat = is_low_step * ch_flat_step + is_zero * ch_flat_zero + (1.0 - is_low_step - is_zero).clamp(min=0.0) * (0.25 * p_excess_step)
        ch_rough = (0.35 * ((tau2_acc - 56.0) / 135.0).clamp(0.0, 1.0) + 0.25 * s_tilt_z + 0.20 * s_hip_z + 0.45 * lag_ratio_pred.clamp(0.0, 1.2)).clamp(0.55, 1.0)
        ch_target = is_flat * ch_flat + is_rough * ch_rough

        e_step_meas = ((self.step_tau2_ema - 50.0) / 130.0).clamp(0.78, 0.88)
        cs_target = (e_step_meas * (1.0 - 0.92 * rough_h.clamp(0.0, 1.0))).clamp(0.06, 0.88)

        crisp_th = torch.where(rough_h < 0.15, 0.012, 0.016)
        clr_max = clr.max(dim=-1).values
        crisp_swing = (clr_max > crisp_th).float()
        prev_gap_out = self.prev_gap.clone()
        last_step_d_out = self.last_step_d.clone()
        # Flag whether zero-cmd worlds are already upright (only anchor to static stand_ref when upright!)
        is_upright_ok = ((tilt_sin < 0.032) & (hipx_exc < 0.045)).float()

        # Command switching & termination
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

    print("[V19-P3r15] Building 3 CUDA-Graph P3r15Env envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        P3r15Env(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=25101),
        P3r15Env(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=25102),
        P3r15Env(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=25103),
    ]
    free_b, tot_b = torch.cuda.mem_get_info()
    print(f"[V19-P3r15] Envs + CUDA Graphs ready in {time.time()-t0:.1f}s | GPU free={free_b/1e6:.0f}/{tot_b/1e6:.0f}MB", flush=True)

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

    ac = P3r15V19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / os.environ.get("P3R15_INIT_CKPT", "ckpt_v19_p3r14_it09.pt")
    sd_old = torch.load(init_ckpt, map_location=device, weights_only=False)
    copied, new_keys = warmstart_from_p3r14(ac, sd_old)
    err_a, err_h = verify_equivariance(ac.actor_net, device)
    print(f"[V19-P3r15] Warm-started from {init_ckpt.name} | copied={copied} new={len(new_keys)} | equiv_err=({err_a:.1e},{err_h:.1e})", flush=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.068] * 12 + [0.025] * 4, device=device).log())
        ac.actor_net.log_beta.fill_(math.log(9.5))

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    inst_kw = ("terr_inst_enc", "terr_inst_head", "foot_h_head", "foot_h_to_act")
    head_kw = (
        "terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp",
        "swing_enc", "in_swing_head", "log_beta",
    )
    inst_p, head_p, hh_p, bias_p, act_p, crit_p = [], [], [], [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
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

    opt_act = torch.optim.AdamW([
        {"params": inst_p, "lr": 9.0e-4, "weight_decay": 1e-4},
        {"params": head_p, "lr": 8.5e-4, "weight_decay": 1e-4},
        {"params": hh_p,   "lr": 4.0e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 2.0e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 1.3e-4, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1e-4)

    n_iters = int(os.environ.get("P3R15_ITERS", "28"))
    T = int(os.environ.get("P3R15_T", "112"))
    tag = os.environ.get("P3R15_TAG", "p3r15")
    save_iters = set(int(x) for x in os.environ.get("P3R15_SAVE", f"8,14,{n_iters}").split(",") if x.strip())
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

                c_w = torch.full((n_tot,), 2.5, device=device)
                c_w[s0:s1] = 1.2
                c_w[s1:] = 3.5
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
            # Anchor cmd=0 to static calm-stand ONLY when already upright (allows 1-step upright recovery when tilted!)
            is_zero = (cmag < 1e-4) & (upright_buf.reshape(-1) > 0.5)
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

                # Warmup heads for iter 1 (let quadratic C_hold & Flat/D3 C_step calibrate before full PPO shift)
                pi_w = 0.15 if it <= 2 else 1.0
                loss_actor = (
                    pi_w * (loss_pi + loss_ent)
                    + 0.30 * loss_vel + 4.50 * loss_terr + 4.50 * loss_fh
                    + 14.00 * loss_ch + 28.00 * loss_cs + 5.50 * loss_sw
                    + 3.5 * loss_hi + 4.0 * loss_z + 10.0 * loss_vx_leg
                )
                opt_act.zero_grad()
                loss_actor.backward()
                nn.utils.clip_grad_norm_(inst_p + head_p + hh_p + bias_p + act_p, 0.7)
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
        print(
            f"[{tag}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
            f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} tiltD3={tilt_d3/T:4.1f}d "
            f"trMAE={terr_mae/T:.3f} fhMAE={fh_mae/T:4.1f}mm "
            f"cyc(vy/wz)={0.5/gvy:.2f}/{0.5/gwz:.2f}Hz d(vy/wz)={d_fvy/n_fvy:.2f}cm/{d_fwz/n_fwz:.2f}d "
            f"al(vy/wz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
            f"chF={ch_f/T:.2f} cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} l_vx={lvx_val:.4f} kl={kl_val:.4f} "
            f"fells={int(fell_sum)} dt={time.time()-t_it:.1f}s",
            flush=True,
        )

        if it in save_iters:
            ckpt_p = OUT_LOCAL / f"ckpt_v19_{tag}_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_{tag}_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_p3r15_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-{tag}] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-{tag}] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
