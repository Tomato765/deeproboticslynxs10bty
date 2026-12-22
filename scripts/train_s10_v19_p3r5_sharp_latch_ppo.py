#!/usr/bin/env python3
"""
V19 Phase 3r-v5 — Sharp Swing-Latch + Steep Terrain C_step + Wheel-Rim C_hold Continuation from P3r4-it06
Directly builds on ckpt_v19_p3r4_it06.pt (already 19/19 1000Hz pass, zero_win t2=49.1, D/3 4-leg balanced):
  1. Steep terrain-dependent C_step_tgt:
     Flat (rough=0) -> 0.72 | D/5 (rough=0.35) -> 0.48 | D/3 (rough=1.0) -> 0.14
     -> Keeps D/3 at alpha ~ 0.96+ (zero sluggishness on D/3 vy- & wz±!) while strongly gating Flat!
  2. Wheel-rim distortion demand in C_hold_tgt:
     v_rim_demand = sqrt(cmd_y^2 + (0.30 * cmd_z)^2) -> physically separates Flat wz (~0.28) vs Flat vy (~0.50)!
  3. Sharp ONNX-native in_swing latch:
     in_swing = sigmoid(10.0 * (sigmoid(in_swing_logit) - 0.55))
     - Stance on Flat wz: trigger ~0.06, in_swing ~0.08 -> alpha ~0.28-0.38 (gap ~0.50-0.65s!)
     - Stance on Flat vy: trigger ~0.22, in_swing ~0.08 -> alpha ~0.42-0.52 (gap ~0.40-0.46s!)
     - Mid-swing (step started): in_swing -> 0.90+ -> alpha -> 0.94+ (GRU retains full control to finish step!)
     - D/3 rough: C_hold (~0.70) >> C_step (~0.14) -> trigger ~0.97 -> alpha ~0.97+!
  4. Restrained Flat lift height cap (Flat vy <= 22mm, Flat wz <= 18mm) to further cut Flat heat t2.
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
    cmd_envelope,
)
from train_s10_v19_p2f_equiv_gru import HALF_H, FULL_H, EquivariantGRUCore
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3r3_phys_cost_trigger_ppo import PhysCostTriggerEnv


class SharpLatchCostEquivV19Actor(nn.Module):
    """Exact L-R Mirror-Equivariant GRU-128 with sharp in_swing latch & steep terrain C_step."""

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
        self.c_step_lin = nn.Linear(4, 1)
        self.c_step_mlp = nn.Sequential(
            nn.Linear(4, 16), nn.ELU(),
            nn.Linear(16, 1),
        )
        self.swing_enc = nn.Linear(OBS_DIM + half_h, 48)
        self.in_swing_head = nn.Sequential(
            nn.ELU(),
            nn.Linear(48, 24), nn.ELU(),
            nn.Linear(24, 1),
        )
        self.log_beta = nn.Parameter(torch.tensor(math.log(6.5)))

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

        terr_pred = self.terr_head_in(h_sym)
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

        c_hold = torch.sigmoid(self.c_hold_head(e_ch))
        c_step = torch.sigmoid(self.c_step_lin(terr_inv) + self.c_step_mlp(terr_inv))

        in_swing_logit = self.in_swing_head(e_sw)
        in_swing_raw = torch.sigmoid(in_swing_logit)
        # Sharp swing latch: quiet (<0.08) during 4-foot stance, crisp (>0.90) once leg lifts!
        in_swing = torch.sigmoid(10.0 * (in_swing_raw - 0.55))

        beta = self.log_beta.exp().clamp(3.0, 12.0)
        trigger = torch.sigmoid(beta * (c_hold - c_step))
        active = 1.0 - (1.0 - trigger) * (1.0 - in_swing)

        cmd_mag = torch.sqrt((obs_cur[:, 6:9] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        hi_blend = torch.sigmoid((cmd_mag - 0.25) * 20.0)
        alpha_low = 0.18 + 0.82 * active
        alpha = alpha_low * (1.0 - hi_blend) + 1.0 * hi_blend
        return alpha, terr_pred, c_hold, c_step, in_swing_logit, active

    def _branch_from_z(self, obs_cur: torch.Tensor, z: torch.Tensor):
        g = cmd_envelope(obs_cur)
        h1 = F.elu(self.core.base.net[0](obs_cur) + self.core.z_to_h1(z) * g)
        h2 = F.elu(self.core.base.net[2](h1) + self.core.z_to_h2(z) * g)
        h3 = F.elu(self.core.base.net[4](h2) + self.core.z_to_h3(z) * g)
        act = self.core.base.net[6](h3) + self.core.z_to_act(z) * g + (1.0 - g) * self.core.zero_act_bias
        return act, g

    def forward_step_with_aux(self, obs_cur: torch.Tensor, h_in: torch.Tensor, detach_alpha: bool = False):
        ha = h_in[..., :self.half_h].contiguous()
        hb = h_in[..., self.half_h:].contiguous()
        obs_m = self.mirror_obs(obs_cur)

        alpha, terr_pred, c_hold, c_step, in_swing_logit, active = self._compute_alpha_and_aux(obs_cur, obs_m, ha, hb)

        _, ha_raw = self.core.gru(self.core._aug(obs_cur).unsqueeze(0), ha)
        _, hb_raw = self.core.gru(self.core._aug(obs_m).unsqueeze(0), hb)

        a_use = alpha.detach() if detach_alpha else alpha
        a_u = a_use.unsqueeze(0)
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
        act, h_out, *_ = self.forward_step_with_aux(obs_cur, h_in, detach_alpha=False)
        return act, h_out

    def forward_seq_with_aux(self, obs_seq: torch.Tensor, h_init: torch.Tensor, detach_alpha: bool = False):
        T, B, _ = obs_seq.shape
        acts, zs, terrs, cholds, csteps, swlogits, alphas = [], [], [], [], [], [], []
        h = h_init
        for t in range(T):
            act, h_next, tp, ch, cs, swl, al = self.forward_step_with_aux(obs_seq[t], h, detach_alpha=detach_alpha)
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


class SharpLatchV19AC(nn.Module):
    def __init__(self, critic_dim: int = 77):
        super().__init__()
        self.actor_net = SharpLatchCostEquivV19Actor(half_h=HALF_H)
        init_stds = torch.tensor([0.062] * 12 + [0.028] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + FULL_H, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(FULL_H, 3)

    def get_std(self):
        max_std = torch.tensor([0.095] * 12 + [0.038] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class SharpLatchOnnxWrapper(nn.Module):
    def __init__(self, actor: SharpLatchCostEquivV19Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_sharp_latch_onnx(actor: SharpLatchCostEquivV19Actor, out_path: Path):
    actor_cpu = SharpLatchCostEquivV19Actor(half_h=HALF_H).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = SharpLatchOnnxWrapper(actor_cpu).eval()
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


class SharpLatchEnv(PhysCostTriggerEnv):
    """Adds wheel-rim demand to C_hold_tgt (separating wz vs vy) and restrained Flat lift cap."""

    def step(self, action: torch.Tensor):
        rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, _, crisp_swing = super().step(action)

        qpos = wp.to_torch(self.d_wp.qpos)
        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        hipx_exc = q_cur[:, [0, 4, 8, 12]].abs().mean(dim=-1)
        v_win = self.vel_win.mean(dim=1)
        err_win = v_win - self.cmd

        # Physical holding cost with wheel-rim distortion demand (r_eff = 0.30m for wz -> 3.3x lower than vy!)
        c_tau = ((tau2_acc - 75.0) / 110.0).clamp(0.0, 1.0)
        v_rim_err = torch.sqrt(err_win[:, 1].pow(2) + (0.30 * err_win[:, 2]).pow(2) + 1e-8)
        v_rim_cmd = torch.sqrt(self.cmd[:, 1].pow(2) + (0.30 * self.cmd[:, 2]).pow(2) + 1e-8)
        c_slip = (v_rim_err / 0.050).clamp(0.0, 1.0)
        c_demand = (v_rim_cmd / 0.060).clamp(0.0, 1.0)
        c_dist = (hipx_exc / 0.10).clamp(0.0, 1.0)
        ch_rim = (0.25 * c_tau + 0.25 * c_slip + 0.35 * c_demand + 0.15 * c_dist).clamp(0.0, 1.0)

        # Restrained Flat lift cap: keep Flat vy <= 22mm, Flat wz <= 18mm to cut Flat motor heat
        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()
        cap_flat = 0.022 - 0.004 * is_pure_wz
        excess_flat = (clr_max - cap_flat).clamp(min=0.0)
        rew = rew - 180.0 * is_flat * is_low_step * excess_flat

        return rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_rim, crisp_swing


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

    print("[V19-P3r5] Building 3 SharpLatch envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        SharpLatchEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=14001),
        SharpLatchEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=14002),
        SharpLatchEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=14003),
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

    ac = SharpLatchV19AC(critic_dim=77).to(device)
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3r4_it06.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    ac.load_state_dict(sd_old, strict=True)
    with torch.no_grad():
        # Steep terrain slope: Flat(rough=0) -> sig(+0.95)=0.72, D/3(rough=1) -> sig(-1.82)=0.14
        ac.actor_net.c_step_lin.weight.copy_(torch.tensor([[-2.77, 0.0, 0.0, -0.25]], device=device))
        ac.actor_net.c_step_lin.bias.fill_(0.95)
        nn.init.zeros_(ac.actor_net.c_step_mlp[-1].weight)
        nn.init.zeros_(ac.actor_net.c_step_mlp[-1].bias)
        ac.log_std.copy_(torch.tensor([0.062] * 12 + [0.028] * 4, device=device).log())
    print(f"[V19-P3r5] Warm-started from {init_ckpt.name} with steep C_step(Flat=0.72, D/3=0.14)", flush=True)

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

    opt_heads = torch.optim.AdamW(head_p, lr=2.5e-3, weight_decay=1e-4)
    opt_act = torch.optim.AdamW([
        {"params": head_p, "lr": 1.2e-4, "weight_decay": 1e-4},
        {"params": hh_p,   "lr": 4.2e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 3.0e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 4.2e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=5.0e-4, weight_decay=1e-4)

    warmup_iters = 2
    n_iters = 11
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=1.5e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r5] Starting Sharp-Latch Cost-Triggered PPO ({n_iters} iters x {T} steps)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, n_tot, OBS_DIM, device=device)
        obsh_buf = torch.zeros(T, n_tot, HIST_OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, n_tot, 77, device=device)
        vel_buf = torch.zeros(T, n_tot, 3, device=device)
        terr_buf = torch.zeros(T, n_tot, 4, device=device)
        chold_buf = torch.zeros(T, n_tot, 1, device=device)
        cstep_buf = torch.zeros(T, n_tot, 1, device=device)
        swing_buf = torch.zeros(T, n_tot, 1, device=device)
        act_buf = torch.zeros(T, n_tot, 16, device=device)
        logp_buf = torch.zeros(T, n_tot, device=device)
        val_buf = torch.zeros(T, n_tot, device=device)
        rew_buf = torch.zeros(T, n_tot, device=device)
        done_buf = torch.zeros(T, n_tot, device=device)

        t2_f, t2_d3, gap_f, al_fvy, al_fwz, al_d3, cs_f, cs_d3, ch_fvy, ch_fwz, sw_a, sw_g, fell_sum = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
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
                # Steep terrain target: Flat=0.72, D/5=0.52, D/3=0.14
                cstep_buf[t] = (0.72 - 0.58 * tv[:, 0].clamp(0.0, 1.0)).unsqueeze(-1)

                mean, h_next, _, ch_p, cs_p, sw_l, alpha = ac.actor_net.forward_step_with_aux(obs_c, h_roll)
                sw_p = torch.sigmoid(10.0 * (torch.sigmoid(sw_l) - 0.55))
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
                fell_sum += fell.sum().item()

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
        kl_val, lsw_val = 0.0, 0.0
        n_ep = 6 if is_warmup else 4
        stop_ep = False
        for ep in range(n_ep):
            if stop_ep:
                break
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
                cs_b = cstep_buf[:, bidx, :]
                sw_b = swing_buf[:, bidx, :]

                mean_b, z_b, _, terr_p, ch_p, cs_p, sw_l, _ = ac.actor_net.forward_seq_with_aux(
                    obs_b, h0_b, detach_alpha=is_warmup
                )
                loss_terr = F.mse_loss(terr_p, terr_b)
                loss_ch = F.mse_loss(ch_p, ch_b)
                loss_cs = F.mse_loss(cs_p, cs_b)
                loss_sw = F.binary_cross_entropy_with_logits(sw_l, sw_b)
                lsw_val = loss_sw.item()

                if is_warmup:
                    loss_aux = 1.5 * loss_terr + 3.5 * loss_ch + 3.5 * loss_cs + 3.0 * loss_sw
                    opt_heads.zero_grad()
                    loss_aux.backward()
                    nn.utils.clip_grad_norm_(head_p, 1.0)
                    opt_heads.step()
                else:
                    std_b = ac.get_std()
                    dist_b = torch.distributions.Normal(mean_b, std_b)
                    new_lp = dist_b.log_prob(act_b).sum(dim=-1)
                    kl_mb = (old_lp - new_lp).mean().item()
                    kl_val = kl_mb
                    if abs(kl_mb) > 0.028:
                        stop_ep = True
                        break
                    ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
                    s1_l = ratio * adv_b
                    s2_l = torch.clamp(ratio, 1.0 - 0.14, 1.0 + 0.14) * adv_b
                    loss_pi = -torch.min(s1_l, s2_l).mean()
                    loss_ent = -0.0004 * dist_b.entropy().sum(dim=-1).mean()

                    vel_p = ac.vel_head(z_b)
                    loss_vel = F.mse_loss(vel_p, vel_b)

                    flat_idx = (torch.arange(T, device=device).unsqueeze(1) * n_tot + bidx.unsqueeze(0)).reshape(-1)
                    mh = is_hi_f[flat_idx]
                    mz = is_zero_f[flat_idx]
                    mean_f = mean_b.reshape(-1, 16)
                    loss_hi = (((mean_f - off_act[flat_idx]) ** 2).mean(dim=-1) * mh).sum() / (mh.sum() + 1e-6)
                    loss_z = (((mean_f - st_act[flat_idx]) ** 2).mean(dim=-1) * mz).sum() / (mz.sum() + 1e-6)

                    loss_actor = (
                        loss_pi + loss_ent
                        + 0.30 * loss_vel + 0.80 * loss_terr + 2.50 * loss_ch + 3.00 * loss_cs + 2.00 * loss_sw
                        + 3.0 * loss_hi + 2.0 * loss_z
                    )
                    opt_act.zero_grad()
                    loss_actor.backward()
                    nn.utils.clip_grad_norm_(head_p + hh_p + bias_p + act_p, 0.7)
                    opt_act.step()

                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

        if not is_warmup:
            sched_act.step()

        tag = "WARM" if is_warmup else "PPO "
        if it <= 3 or it % 2 == 0 or it == n_iters:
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
            ckpt_p = OUT_LOCAL / f"ckpt_v19_p3r5_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_p3r5_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_sharp_latch_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-P3r5] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r5] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
