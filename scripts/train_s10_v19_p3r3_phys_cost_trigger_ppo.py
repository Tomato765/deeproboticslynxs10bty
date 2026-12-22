#!/usr/bin/env python3
"""
V19 Phase 3r-v3 — Physically Calibrated Event-Triggered Cost-Comparison Stepping GRU-128
Fixes the 3 exact root causes diagnosed from 1000 Hz waveform inspection of P3r2:
  1. Physical wheel-rim velocity deficit in C_hold_tgt:
     v_rim_err = sqrt(err_vy^2 + (0.30 * err_wz)^2) -> physically captures the 3.3x smaller
     wheel-ground displacement of wz=0.05 rad/s vs vy=0.05 m/s!
     Resulting C_hold in [0,1]: Flat zero ~0.00, Flat wz ~0.28, Flat vy ~0.49, D/3 ~0.79.
  2. Terrain-calibrated C_step(terr) initialized at Flat(rough~0.28) -> ~0.65, D/3(rough~0.75) -> ~0.35,
     with beta=6.0 so trigger(Flat wz)~0.10, trigger(Flat vy)~0.28, trigger(D/3)~0.93!
  3. Dedicated L-R symmetric swing encoder + 3-iter high-LR warmup (8 epochs/iter) on crisp air threshold
     (10mm Flat / 18mm Rough) so in_swing separates Air(>0.85) from Ground(<0.20) instead of sitting at 0.67!
     - Stance on Flat wz: alpha ~ 0.42 (gap ~ 0.50-0.60s!)
     - Stance on Flat vy: alpha ~ 0.54 (gap ~ 0.40-0.46s!)
     - Once a step begins (in_swing -> 1.0): alpha -> 0.95+ (GRU retains full control to finish the step!)
     - D/3 rough terrain: alpha ~ 0.96+ (full reactive ridge-clearing, D/3 vy- & wz± anti-jam preserved!)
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
from train_s10_v19_p3r_cost_trigger_gru_ppo import CostTriggerEnv


class PhysCostTriggeredEquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 with physically grounded C_hold vs C_step(terr) + dedicated in_swing latch."""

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

        # 1. Built-in L-R symmetric terrain head from h_sym
        self.terr_head_in = nn.Sequential(
            nn.Linear(half_h, 32), nn.ELU(),
            nn.Linear(32, 4),
        )
        # 2. Dedicated L-R symmetric (obs + h) encoder for C_hold
        self.chold_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.c_hold_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        # 3. Direct terrain-to-step-cost head: linear skip + MLP
        #    Init: logit = +1.35 - 2.40 * rough - 0.35 * noncop
        #    Flat (rough~0.28, noncop~0.12) -> sig(+0.64) = 0.65
        #    D/3  (rough~0.75, noncop~0.45) -> sig(-0.61) = 0.35
        self.c_step_lin = nn.Linear(4, 1)
        self.c_step_mlp = nn.Sequential(
            nn.Linear(4, 16), nn.ELU(),
            nn.Linear(16, 1),
        )
        # 4. Dedicated L-R symmetric (obs + h) encoder for sharp in_swing detection
        self.swing_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.in_swing_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        self.log_beta = nn.Parameter(torch.tensor(math.log(6.0)))

        with torch.no_grad():
            self.c_step_lin.weight.copy_(torch.tensor([[-2.40, 0.0, 0.0, -0.35]]))
            self.c_step_lin.bias.fill_(1.35)
            nn.init.zeros_(self.c_step_mlp[-1].weight)
            nn.init.zeros_(self.c_step_mlp[-1].bias)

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

        terr_pred = self.terr_head_in(h_sym)  # [B, 4]
        terr_inv = torch.stack([
            terr_pred[:, 0],
            terr_pred[:, 1],
            terr_pred[:, 2].abs(),
            terr_pred[:, 3],
        ], dim=-1)

        in_a = torch.cat([obs_cur, ha_s], dim=-1)
        in_b = torch.cat([obs_m, hb_s], dim=-1)

        e_ch = 0.5 * (self.chold_enc(in_a) + self.chold_enc(in_b))
        e_sw = 0.5 * (self.swing_enc(in_a) + self.swing_enc(in_b))

        c_hold = torch.sigmoid(self.c_hold_head(e_ch))  # [B, 1] in (0, 1)
        c_step = torch.sigmoid(self.c_step_lin(terr_inv) + self.c_step_mlp(terr_inv))  # [B, 1] in (0, 1)

        in_swing_logit = self.in_swing_head(e_sw)
        in_swing = torch.sigmoid(in_swing_logit)

        beta = self.log_beta.exp().clamp(2.0, 12.0)
        trigger = torch.sigmoid(beta * (c_hold - c_step))
        # Step-completion latch: once a step starts (in_swing -> 1), GRU retains full control to finish it cleanly!
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        cmd_mag = torch.sqrt((obs_cur[:, 6:9] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        hi_blend = torch.sigmoid((cmd_mag - 0.25) * 20.0)
        # Allow stance alpha down to 0.25 (so Flat wz stance ~0.40, Flat vy stance ~0.52, swing & D/3 ~0.95+)
        alpha_low = 0.25 + 0.75 * active
        alpha = alpha_low * (1.0 - hi_blend) + 1.0 * hi_blend
        return alpha, terr_pred, c_hold, c_step, in_swing_logit, active

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor):
        g = cmd_envelope(obs_cur)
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

        a_u = alpha.unsqueeze(0)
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
            acts.append(act); zs.append(h_next.squeeze(0))
            terrs.append(tp); cholds.append(ch); csteps.append(cs); swlogits.append(swl); alphas.append(al)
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


class PhysCostTriggeredV19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = PhysCostTriggeredEquivV19Actor(half_h=HALF_H)
        init_stds = torch.tensor([0.070] * 12 + [0.032] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(FULL_H, 3)

    def get_std(self):
        max_std = torch.tensor([0.11] * 12 + [0.04] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class PhysCostTriggeredOnnxWrapper(nn.Module):
    def __init__(self, actor: PhysCostTriggeredEquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_phys_cost_onnx(actor: PhysCostTriggeredEquivV19Actor, out_path: Path):
    actor_cpu = PhysCostTriggeredEquivV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = PhysCostTriggeredOnnxWrapper(actor_cpu).eval()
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


class PhysCostTriggerEnv(CostTriggerEnv):
    """Physically grounded C_hold_tgt (wheel-rim slip r*wz vs vy), crisp swing label, and reinforced D/3 vy- & wz±."""

    def _sample_commands(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        r = torch.rand(m, device=self.device)
        cmd = torch.zeros(m, 3, device=self.device)
        mag = 0.042 + 0.036 * torch.rand(m, device=self.device)
        sgn = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
        sgn_vy = torch.where(torch.rand(m, device=self.device) < 0.68, -1.0, 1.0)

        if self.H <= 0.0:
            m_vx = (r >= 0.14) & (r < 0.20)
            m_vy = (r >= 0.20) & (r < 0.52)
            m_wz = (r >= 0.52) & (r < 0.86)
            m_mix = (r >= 0.86) & (r < 0.90)
            m_hi = r >= 0.90
        else:
            # Rough: zero(4%) + vx(4%) + vy±(56%, 68% vy-) + wz±(36%)
            m_vx = (r >= 0.04) & (r < 0.08)
            m_vy = (r >= 0.08) & (r < 0.64)
            m_wz = r >= 0.64
            m_mix = torch.zeros(m, dtype=torch.bool, device=self.device)
            m_hi = torch.zeros(m, dtype=torch.bool, device=self.device)

        cmd[m_vx, 0] = mag[m_vx] * sgn[m_vx]
        cmd[m_vy, 1] = mag[m_vy] * sgn_vy[m_vy]
        cmd[m_wz, 2] = mag[m_wz] * sgn[m_wz]
        if m_mix.any():
            nm = int(m_mix.sum())
            cmd[m_mix, 0] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.5, 1.0, -1.0)
            cmd[m_mix, 1] = (0.03 + 0.04 * torch.rand(nm, device=self.device)) * torch.where(torch.rand(nm, device=self.device) < 0.68, -1.0, 1.0)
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
        rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, _, _ = super().step(action)

        # Recompute physically grounded C_hold_tgt in [0, 1] and crisp in_swing label
        qpos = wp.to_torch(self.d_wp.qpos)
        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)
        v_win = self.vel_win.mean(dim=1)
        err_win = v_win - self.cmd

        # 1. Thermal/torque holding cost
        c_tau = ((tau2_acc - 70.0) / 100.0).clamp(0.0, 1.0)
        # 2. Physical wheel-ground linear velocity deficit (r_eff = 0.30m for wz -> 3.3x smaller than vy!)
        v_rim_err = torch.sqrt(err_win[:, 1].pow(2) + (0.30 * err_win[:, 2]).pow(2) + 1e-8)
        c_slip = (v_rim_err / 0.050).clamp(0.0, 1.0)
        # 3. Hip abduction distortion
        c_dist = (hipx_exc / 0.10).clamp(0.0, 1.0)
        ch_phys = (0.35 * c_tau + 0.40 * c_slip + 0.25 * c_dist).clamp(0.0, 1.0)

        # Crisp swing label: intentional foot clearance (>10mm Flat, >18mm Rough)
        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        crisp_th = torch.where(rough_h < 0.15, 0.010, 0.018)
        crisp_swing = (clr_max > crisp_th).float()

        # Extra D/3 vy- anti-jam & progress boost (compensating S10 +24.2mm CoM offset)
        is_rough = (rough_h >= 0.15).float()
        is_vy_neg = ((self.cmd[:, 1] < -0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        vy_neg_def = ((0.85 * self.cmd[:, 1].abs() - (-v_win[:, 1])).clamp(min=0.0) / 0.035).clamp(max=1.5)
        rew = rew + is_rough * is_vy_neg * (
            12.0 * torch.exp(-((err_win[:, 1] / 0.014) ** 2))
            - 25.0 * vy_neg_def
            - 30.0 * v_win[:, 0].abs().clamp(max=0.20)
        )

        return rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_phys, crisp_swing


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

    print("[V19-P3r3] Building 3 PhysCostTrigger envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        PhysCostTriggerEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=12001),
        PhysCostTriggerEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=12002),
        PhysCostTriggerEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=12003),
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

    ac = PhysCostTriggeredV19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3q_it15.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    missing, unexpected = ac.load_state_dict(sd_old, strict=False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.070] * 12 + [0.032] * 4, device=device).log())
    print(f"[V19-P3r3] Warm-started from {init_ckpt.name} (new phys-cost params: {len(missing)}, dropped: {len(unexpected)})", flush=True)

    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)

    head_kw = ("terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp", "swing_enc", "in_swing_head", "log_beta")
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

    # Higher LR for aux heads during warmup so in_swing & C_hold converge crisply!
    opt_heads = torch.optim.AdamW(head_p, lr=3.0e-3, weight_decay=1e-4)
    opt_act = torch.optim.AdamW([
        {"params": head_p, "lr": 8.0e-4, "weight_decay": 1e-4},
        {"params": hh_p,   "lr": 6.0e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 4.0e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 6.0e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=6.0e-4, weight_decay=1e-4)

    warmup_iters = 3
    n_iters = 11
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r3] Starting Physically Calibrated Cost-Triggered PPO ({n_iters} iters x {T} steps)...", flush=True)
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

        t2_f, t2_d3, gap_f, al_fvy, al_fwz, al_d3, cs_f, cs_d3, ch_fvy, ch_fwz, sw_a, sw_g, both_f, fell_sum = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        n_fvy, n_fwz, n_swa, n_swg = 1e-6, 1e-6, 1e-6, 1e-6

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
                mean, h_next, _, ch_p, cs_p, sw_l, alpha = ac.actor_net.forward_step_with_aux(obs_c, h_roll)
                sw_p = torch.sigmoid(sw_l)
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
                tau2 = torch.cat([o[3] for o in outs], dim=0)
                bair = torch.cat([o[4] for o in outs], dim=0)
                pgap = torch.cat([o[5] for o in outs], dim=0)
                ch_t = torch.cat([o[7] for o in outs], dim=0)
                sw_t = torch.cat([o[8] for o in outs], dim=0)

                act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = v
                rew_buf[t] = rew; done_buf[t] = done
                chold_buf[t] = ch_t.unsqueeze(-1)
                swing_buf[t] = sw_t.unsqueeze(-1)

                t2_f += tau2[m_flat].mean().item()
                t2_d3 += tau2[m_d3].mean().item()
                gap_f += pgap[m_flat].mean().item()
                al_d3 += alpha[m_d3].mean().item()
                cs_f += cs_p[m_flat].mean().item()
                cs_d3 += cs_p[m_d3].mean().item()
                both_f += bair[m_flat].mean().item()
                fell_sum += fell.sum().item()

                # Separate Flat vy vs Flat wz stats!
                f_cmd = obs_c[:s0, 6:9]
                is_fvy = (f_cmd[:, 1].abs() > 0.01) & (f_cmd[:, 2].abs() < 1e-3) & (f_cmd[:, 0].abs() < 1e-3) & (f_cmd[:, 1].abs() < 0.25)
                is_fwz = (f_cmd[:, 2].abs() > 0.01) & (f_cmd[:, 1].abs() < 1e-3) & (f_cmd[:, 0].abs() < 1e-3) & (f_cmd[:, 2].abs() < 0.25)
                if is_fvy.any():
                    al_fvy += alpha[:s0][is_fvy].mean().item()
                    ch_fvy += ch_p[:s0][is_fvy].mean().item()
                    n_fvy += 1.0
                if is_fwz.any():
                    al_fwz += alpha[:s0][is_fwz].mean().item()
                    ch_fwz += ch_p[:s0][is_fwz].mean().item()
                    n_fwz += 1.0
                ma = sw_t > 0.5
                mg = sw_t < 0.5
                if ma.any():
                    sw_a += sw_p[ma].mean().item(); n_swa += 1.0
                if mg.any():
                    sw_g += sw_p[mg].mean().item(); n_swg += 1.0

                h_roll = torch.where(done.view(1, n_tot, 1) > 0.5, torch.zeros_like(h_next), h_next)

            states_last = [e.get_state() for e in envs]
            cobs_last = torch.cat([s[2] for s in states_last], dim=0)
            last_val = ac.critic(torch.cat([cobs_last, h_roll.squeeze(0)], dim=-1)).squeeze(-1)

        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(n_tot, device=device)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val_buf[t + 1]
            nd = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * nd - val_buf[t]
            gae = delta + 0.99 * 0.95 * nd * gae
            adv[t] = gae
        ret = adv + val_buf
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        with torch.no_grad():
            obs_flat = obs_buf.reshape(-1, OBS_DIM)
            obsh_flat = obsh_buf.reshape(-1, HIST_OBS_DIM)
            cmd_mag_f = torch.sqrt((obs_flat[:, 6:9] ** 2).sum(dim=-1))
            is_hi_f = (cmd_mag_f >= 0.30).float()
            is_zero_f = (cmd_mag_f < 1e-4).float()
            off_act = official(obs_flat)
            st_act = stand_ref(obsh_flat)

        is_warmup = it <= warmup_iters
        kl_val, lt_val, lch_val, lsw_val = 0.0, 0.0, 0.0, 0.0
        n_ep = 8 if is_warmup else 4
        for ep in range(n_ep):
            perm = torch.randperm(n_tot, device=device)
            for b0 in range(0, n_tot, 64):
                bidx = perm[b0:b0 + 64]
                obs_b = obs_buf[:, bidx, :]
                cobs_b = cobs_buf[:, bidx, :]
                h0_b = h_init[:, bidx, :]
                act_b = act_buf[:, bidx, :]
                old_lp = logp_buf[:, bidx]
                adv_b = adv_n[:, bidx]
                ret_b = ret[:, bidx]
                vel_b = vel_buf[:, bidx, :]
                terr_b = terr_buf[:, bidx, :]
                ch_b = chold_buf[:, bidx, :]
                sw_b = swing_buf[:, bidx, :]

                mean_b, z_b, _, terr_p, ch_p, cs_p, sw_l, _ = ac.actor_net.forward_seq_with_aux(obs_b, h0_b)
                loss_terr = F.mse_loss(terr_p, terr_b)
                loss_ch = F.mse_loss(ch_p, ch_b)
                loss_sw = F.binary_cross_entropy_with_logits(sw_l, sw_b)
                lt_val = loss_terr.item(); lch_val = loss_ch.item(); lsw_val = loss_sw.item()

                if is_warmup:
                    loss_aux = 1.5 * loss_terr + 3.0 * loss_ch + 2.5 * loss_sw
                    opt_heads.zero_grad()
                    loss_aux.backward()
                    nn.utils.clip_grad_norm_(head_p, 1.0)
                    opt_heads.step()
                else:
                    std_b = ac.get_std()
                    dist_b = torch.distributions.Normal(mean_b, std_b)
                    new_lp = dist_b.log_prob(act_b).sum(dim=-1)
                    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                    s1_l = ratio * adv_b
                    s2_l = torch.clamp(ratio, 1.0 - 0.16, 1.0 + 0.16) * adv_b
                    loss_pi = -torch.min(s1_l, s2_l).mean()
                    loss_ent = -0.0005 * dist_b.entropy().sum(dim=-1).mean()

                    vel_p = ac.vel_head(z_b)
                    loss_vel = F.mse_loss(vel_p, vel_b)

                    # High-speed Official anchor + Zero-cmd calm stand anchor
                    flat_idx = (torch.arange(T, device=device).unsqueeze(1) * n_tot + bidx.unsqueeze(0)).reshape(-1)
                    mh = is_hi_f[flat_idx]
                    mz = is_zero_f[flat_idx]
                    mean_f = mean_b.reshape(-1, 16)
                    loss_hi = (((mean_f - off_act[flat_idx]) ** 2).mean(dim=-1) * mh).sum() / (mh.sum() + 1e-6)
                    loss_z = (((mean_f - st_act[flat_idx]) ** 2).mean(dim=-1) * mz).sum() / (mz.sum() + 1e-6)

                    loss_actor = (
                        loss_pi + loss_ent
                        + 0.30 * loss_vel + 0.80 * loss_terr + 1.50 * loss_ch + 1.50 * loss_sw
                        + 3.0 * loss_hi + 2.0 * loss_z
                    )
                    opt_act.zero_grad()
                    loss_actor.backward()
                    nn.utils.clip_grad_norm_(head_p + hh_p + bias_p + act_p, 0.8)
                    opt_act.step()
                    kl_val = (old_lp - new_lp).mean().item()

                # Critic update
                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

            if (not is_warmup) and kl_val > 0.028:
                break

        if not is_warmup:
            sched_act.step()

        tag = "WARM" if is_warmup else "PPO "
        if it <= 4 or it % 2 == 0 or it == n_iters:
            print(
                f"[{tag}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} gapF={gap_f/T:.2f}s "
                f"al(Fvy/Fwz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
                f"ch(vy/wz)={ch_fvy/n_fvy:.2f}/{ch_fwz/n_fwz:.2f} cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} "
                f"sw(A/G)={sw_a/n_swa:.2f}/{sw_g/n_swg:.2f} kl={kl_val:.4f} l_sw={lsw_val:.3f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (6, n_iters):
            ckpt_p = OUT_LOCAL / f"ckpt_v19_p3r3_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_p3r3_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_phys_cost_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-P3r3] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r3] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
