#!/usr/bin/env python3
"""
V19 Phase 3r-v10 — Freeze GRU Clock for True Flat Cadence Slowdown + Fix D/3 wz- 0.8s Hover-Stall
Warm-started from ckpt_v19_p3r9_it09.pt (ZERO architecture or gate changes!):
  1. Fix D/3 wz- t=4.2s hover-stall & yaw bounceback (diagnosed at 1000Hz):
     - Track per-leg continuous air time leg_air_t[nworld, 4].
     - Strong anti-hover penalty (-95.0) whenever any leg hangs in air > 0.30s on rough terrain,
       AND gate crest-lift rewards by (leg_air_t <= 0.34s) so legs cannot farm clearance by hovering!
     - Direct wrong-sign yaw bounceback penalty (-60.0) on D/3 wz±.
  2. True Flat cadence slowdown (0.36s -> 0.46-0.55s, wz slower than vy) + lower Flat front-leg lift:
     - Freeze GRU weight_hh & bias_hh so PPO cannot speed up the internal clock to cancel lower Flat alpha!
     - Push C_step(Flat) -> 0.95 (D/3 -> 0.05), lower Flat C_hold targets (0.52x wz / 0.72x vy),
       and sharpen Flat stance in_swing -> 0.0 so Flat stance alpha drops decisively while D/3 stays ~0.93+.
     - Strong Flat lift cap (-1800 above 14mm vy / 12mm wz) + heat penalty (tau2 > 90).
  3. Preserves pure-training Flat vx+ 12-leg calm-stand anchor (weight 8.0, ZERO extra gate),
     Official high-speed anchor (3.2), and zero-command calm-stand anchor (2.2).
"""
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    OBS_DIM, HIST_OBS_DIM,
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
)
from train_s10_v19_p2f_equiv_gru import FULL_H
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3r5_sharp_latch_ppo import (
    SharpLatchV19AC,
    export_sharp_latch_onnx,
)
from train_s10_v19_p3r6_crest_vx_polish_ppo import CrestVxPolishEnv

LEG_POL_IDX = list(range(12))


class NoHoverSlowFlatEnvV10(CrestVxPolishEnv):
    """Adds per-leg anti-hover timer + yaw-bounceback penalty on D/3 + strong Flat lift cap & C_hold separation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.leg_air_t = torch.zeros(self.nworld, 4, device=self.device)

    def reset_envs(self, env_ids):
        super().reset_envs(env_ids)
        if hasattr(self, "leg_air_t") and len(env_ids) > 0:
            self.leg_air_t[env_ids] = 0.0

    def step(self, action: torch.Tensor):
        rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_rim, crisp_swing = super().step(action)

        xpos = wp.to_torch(self.d_wp.xpos)
        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        h_w, sec_w = self.sample_height_and_sec(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_w) / sec_w - WHEEL_RADIUS).clamp(min=0.0)

        # Update per-leg continuous air duration (50 Hz -> 0.02s/step)
        in_air_leg = clr > 0.012
        self.leg_air_t = torch.where(in_air_leg, self.leg_air_t + 0.02, torch.zeros_like(self.leg_air_t))
        self.leg_air_t = torch.where(done.unsqueeze(-1) > 0.5, torch.zeros_like(self.leg_air_t), self.leg_air_t)

        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        is_rough = 1.0 - is_flat

        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()
        is_vy_neg = ((self.cmd[:, 1] < -0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()

        v_win = self.vel_win.mean(dim=1)
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        progress_gate = (v_proj / 0.030).clamp(min=0.0, max=1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)

        # Target 1: Kill D/3 single-leg hover-stall (>0.30s) & wrong-sign yaw bounceback
        if self.H > 0.0:
            is_crest = (h_w > 0.45 * self.H).float()
            not_hover = (self.leg_air_t <= 0.34).float()
            # Anti-hover penalty: any leg hanging > 0.30s must put its foot down!
            p_hover = -95.0 * is_rough * is_low_step * (
                ((self.leg_air_t - 0.30).clamp(min=0.0) / 0.20).sum(dim=-1)
            )
            # Instantaneous wrong-sign yaw bounceback penalty on D/3 wz±
            qvel = wp.to_torch(self.d_wp.qvel)
            wz_inst = qvel[:, 5]
            wz_rev = (-(wz_inst * cmd_dir_w)).clamp(min=0.0) / 0.05
            p_wz_rev = -60.0 * is_rough * is_pure_wz * wz_rev.clamp(max=2.5)

            # Crest normal-clearance reward gated by not_hover (cannot farm reward by hovering!)
            r_crest_vy = 38.0 * is_rough * is_low_step * (1.0 - is_pure_wz) * lift_gate * (
                (is_crest * not_hover * (clr > 0.008).float() * (clr / 0.050).clamp(max=1.0)).sum(dim=-1)
                / (is_crest.sum(dim=-1) + 0.5)
            )
            r_crest_wz = 85.0 * is_rough * is_pure_wz * lift_gate * (
                (is_crest * not_hover * ((clr - 0.015).clamp(min=0.0) / 0.035).clamp(max=1.0)).sum(dim=-1)
            )
            p_crest_skim = -(22.0 + 30.0 * is_pure_wz) * is_rough * is_low_step * (
                (is_crest * (clr > 0.005).float() * (0.045 - clr).clamp(min=0.0) / 0.045).sum(dim=-1)
            )
            vy_neg_def = ((0.90 * self.cmd[:, 1].abs() - (-v_win[:, 1])).clamp(min=0.0) / 0.035).clamp(max=1.5)
            r_vyneg_extra = is_rough * is_vy_neg * (
                38.0 * torch.exp(-(((v_win[:, 1] - self.cmd[:, 1]) / 0.014) ** 2))
                - 55.0 * vy_neg_def
                - 40.0 * v_win[:, 0].abs().clamp(max=0.20)
            )
            rew = rew + p_hover + p_wz_rev + r_crest_vy + r_crest_wz + p_crest_skim + r_vyneg_extra

        # Target 2: Strong Flat lift cap (14mm vy / 12mm wz) + heat penalty + slow-cadence bonus
        cap_flat = 0.014 - 0.002 * is_pure_wz
        excess_flat = (clr - cap_flat.unsqueeze(-1)).clamp(min=0.0).sum(dim=-1)
        p_flat_cap = -1800.0 * is_flat * is_low_step * excess_flat
        p_flat_heat = -38.0 * is_flat * is_low_step * ((tau2_acc - 90.0).clamp(min=0.0) / 50.0)
        r_flat_slow = (32.0 + 24.0 * is_pure_wz) * is_flat * is_low_step * progress_gate * (
            ((prev_gap - 0.36).clamp(min=0.0, max=0.45)) / 0.45
        )

        # Lower Flat C_hold supervision target (0.52x on Flat wz, 0.72x on Flat vy) so Flat stance alpha drops cleanly!
        ch_scale = 1.0 - 0.48 * is_flat * is_pure_wz - 0.28 * is_flat * is_pure_vy
        ch_rim_adj = ch_rim * ch_scale

        rew = rew + p_flat_cap + p_flat_heat + r_flat_slow
        return rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_rim_adj, crisp_swing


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

    print("[V19-P3r10] Building 3 NoHoverSlowFlatV10 envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        NoHoverSlowFlatEnvV10(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=19001),
        NoHoverSlowFlatEnvV10(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=19002),
        NoHoverSlowFlatEnvV10(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=19003),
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
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3r9_it09.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    ac.load_state_dict(sd_old, strict=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.056] * 12 + [0.025] * 4, device=device).log())
    print(f"[V19-P3r10] Warm-started from {init_ckpt.name} (ZERO arch/gate changes, FROZEN GRU weight_hh/bias_hh)", flush=True)

    # Freeze base MLP AND freeze GRU recurrent clock (weight_hh / bias_hh) so Flat alpha truly slows cadence!
    for p in ac.actor_net.core.base.parameters():
        p.requires_grad_(False)
    for name, p in ac.named_parameters():
        if "weight_hh" in name or "bias_hh" in name:
            p.requires_grad_(False)

    head_kw = ("terr_head_in", "chold_enc", "c_hold_head", "c_step_lin", "c_step_mlp", "swing_enc", "in_swing_head", "log_beta")
    head_p, act_p, crit_p = [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_p.append(p)
        elif any(k in name for k in head_kw):
            head_p.append(p)
        else:
            act_p.append(p)

    opt_act = torch.optim.AdamW([
        {"params": head_p, "lr": 4.0e-4, "weight_decay": 1e-4},
        {"params": act_p,  "lr": 5.5e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=5.5e-4, weight_decay=1e-4)

    n_iters = 9
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters, eta_min=2.0e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r10] Starting Frozen-Clock Slow-Flat + D/3 No-Hover PPO ({n_iters} iters x {T} steps)...", flush=True)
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

        t2_f, t2_d3, gap_f, al_fvy, al_fwz, al_d3, cs_f, cs_d3, sw_a, sw_g, hov_d3, fell_sum = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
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
                # Very steep C_step separation: Flat=0.95 -> D/3=0.05
                cstep_buf[t] = (0.95 - 0.90 * tv[:, 0].clamp(0.0, 1.0)).unsqueeze(-1)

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
                hov_d3 += (envs[2].leg_air_t > 0.34).float().mean().item()
                fell_sum += fell.sum().item()

                f_cmd = obs_c[:s0, 6:9]
                is_fvy = (f_cmd[:, 1].abs() > 0.01) & (f_cmd[:, 2].abs() < 1e-3) & (f_cmd[:, 0].abs() < 1e-3) & (f_cmd[:, 1].abs() < 0.25)
                is_fwz = (f_cmd[:, 2].abs() > 0.01) & (f_cmd[:, 1].abs() < 1e-3) & (f_cmd[:, 0].abs() < 1e-3) & (f_cmd[:, 2].abs() < 0.25)
                if is_fvy.any():
                    al_fvy += alpha[:s0][is_fvy].mean().item()
                    n_fvy += 1.0
                if is_fwz.any():
                    al_fwz += alpha[:s0][is_fwz].mean().item()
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
            terr_flat = terr_buf.reshape(-1, 4)
            cmd_mag_f = torch.sqrt((obs_flat[:, 6:9] ** 2).sum(dim=-1))
            is_hi_f = (cmd_mag_f >= 0.30).float()
            is_zero_f = (cmd_mag_f < 1e-4).float()
            is_flat_vx_f = (
                (terr_flat[:, 0] < 0.15)
                & (cmd_mag_f >= 1e-4) & (cmd_mag_f < 0.25)
                & (obs_flat[:, 6].abs() > 0.01) & (obs_flat[:, 7].abs() < 1e-3) & (obs_flat[:, 8].abs() < 1e-3)
            ).float()
            off_act = official(obs_flat)
            st_act = stand_ref(obsh_flat)

        kl_val, lvx_val = 0.0, 0.0
        stop_ep = False
        for ep in range(4):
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

                mean_b, z_b, _, terr_p, ch_p, cs_p, sw_l, _ = ac.actor_net.forward_seq_with_aux(obs_b, h0_b)
                loss_terr = F.mse_loss(terr_p, terr_b)
                loss_ch = F.mse_loss(ch_p, ch_b)
                loss_cs = F.mse_loss(cs_p, cs_b)
                loss_sw = F.binary_cross_entropy_with_logits(sw_l, sw_b)

                std_b = ac.get_std()
                dist_b = torch.distributions.Normal(mean_b, std_b)
                new_lp = dist_b.log_prob(act_b).sum(dim=-1)
                kl_mb = (old_lp - new_lp).mean().item()
                kl_val = kl_mb
                if abs(kl_mb) > 0.032:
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
                mvx = is_flat_vx_f[flat_idx]
                mean_f = mean_b.reshape(-1, 16)
                loss_hi = (((mean_f - off_act[flat_idx]) ** 2).mean(dim=-1) * mh).sum() / (mh.sum() + 1e-6)
                loss_z = (((mean_f - st_act[flat_idx]) ** 2).mean(dim=-1) * mz).sum() / (mz.sum() + 1e-6)
                loss_vx_leg = (((mean_f[:, LEG_POL_IDX] - st_act[flat_idx][:, LEG_POL_IDX]) ** 2).mean(dim=-1) * mvx).sum() / (mvx.sum() + 1e-6)
                lvx_val = loss_vx_leg.item()

                loss_actor = (
                    loss_pi + loss_ent
                    + 0.30 * loss_vel + 0.80 * loss_terr + 5.00 * loss_ch + 10.00 * loss_cs + 3.00 * loss_sw
                    + 3.2 * loss_hi + 2.2 * loss_z + 8.0 * loss_vx_leg
                )
                opt_act.zero_grad()
                loss_actor.backward()
                nn.utils.clip_grad_norm_(head_p + act_p, 0.7)
                opt_act.step()

                v_p = ac.critic(torch.cat([cobs_b, z_b.detach()], dim=-1)).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v_p, ret_b)
                opt_crit.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(crit_p, 1.0)
                opt_crit.step()

        sched_act.step()

        if it <= 2 or it % 2 == 0 or it == n_iters:
            print(
                f"[PPO ] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} gapF={gap_f/T:.2f}s hovD3={100*hov_d3/T:4.1f}% "
                f"al(Fvy/Fwz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
                f"cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} sw(A/G)={sw_a/n_swa:.2f}/{sw_g/n_swg:.2f} "
                f"l_vx={lvx_val:.4f} kl={kl_val:.4f} fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (5, n_iters):
            ckpt_p = OUT_LOCAL / f"ckpt_v19_p3r10_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_p3r10_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_sharp_latch_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-P3r10] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r10] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
