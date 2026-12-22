#!/usr/bin/env python3
"""
V19 Phase 3r-v6 — Crest-Adaptive D/3 Clearance + Pure-Reward Flat vx Lock + D/3 vy- & Flat Lift Polish
Warm-started directly from ckpt_v19_p3r5_it06.pt with ZERO architecture or gate changes:
  1. Low-speed pure vx pure-reward wheel-on-ground penalty (NO extra manual gate):
     - Increases Flat low-speed vx sampling (6% -> 10%)
     - Penalizes wheel clearance, leg joint velocity, and ddq on Flat pure vx -> restores ddq=0.0 pure rolling.
  2. Terrain-adaptive D/3 crest-foot clearance (NO architecture change):
     - Removes absolute-knee free-riding (r_rough_knee gave free reward to legs already compressed on a 54mm crest).
     - Adds 2x crest-foot (h_terrain > 0.5*H) normal-clearance reward & crest swing shortfall penalty so legs
       already standing on a ridge crest retract EXTRA relative to their compressed stance angle!
  3. Restores D/3 vy- (-0.027 -> -0.04+) by lowering C_step(D/3) anchor to 0.10 (Flat=0.72 -> D/3=0.10),
     pushing al_d3 back up to ~0.95+ while keeping Flat wz (~0.58) < Flat vy (~0.65).
  4. Tighter Flat lift cap (vy <= 20mm, wz <= 16mm) to reduce Flat motor heat t2.
  5. Flat drift stays untouched (deferred per user directive).
"""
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
    MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    _quat_rot_inv_t,
)
from train_s10_v19_p2f_equiv_gru import HALF_H, FULL_H
from train_s10_v19_p3a_multiterrain import (
    H_D5, R_D5, P_D5, H_D3, R_D3, P_D3,
    build_sunk_capsule_45_xml,
)
from train_s10_v19_p3d_normal_clr_ppo import WHEEL_RADIUS
from train_s10_v19_p3r5_sharp_latch_ppo import (
    SharpLatchV19AC,
    SharpLatchEnv,
    export_sharp_latch_onnx,
)


class CrestVxPolishEnv(SharpLatchEnv):
    """Adds pure-reward Flat vx rolling lock, D/3 crest-foot terrain-adaptive clearance, and tighter Flat lift cap."""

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
            # Flat: zero(14%) + vx(10%) + vy±(30%) + wz±(32%) + mix(4%) + hi(10%)
            m_vx = (r >= 0.14) & (r < 0.24)
            m_vy = (r >= 0.24) & (r < 0.54)
            m_wz = (r >= 0.54) & (r < 0.86)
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
        rew, done, fell, tau2_acc, both_air, prev_gap, clr_max, ch_rim, crisp_swing = super().step(action)

        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        xpos = wp.to_torch(self.d_wp.xpos)

        wx, wy = xpos[:, self.wheel_bids_t, 0], xpos[:, self.wheel_bids_t, 1]
        h_w, sec_w = self.sample_height_and_sec(wx, wy)
        clr = ((xpos[:, self.wheel_bids_t, 2] - h_w) / sec_w - WHEEL_RADIUS).clamp(min=0.0)

        rough_h = self.terr_vec[:, 0].clamp(0.0, 1.2)
        is_flat = (rough_h < 0.15).float()
        is_rough = 1.0 - is_flat

        cmd_mag = torch.sqrt((self.cmd ** 2).sum(dim=-1))
        is_pure_vx = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & (self.cmd[:, 0].abs() > 0.01) & (self.cmd[:, 1].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_low_step = ((cmd_mag >= 1e-4) & (cmd_mag < 0.25) & ((self.cmd[:, 1].abs() > 0.01) | (self.cmd[:, 2].abs() > 0.01))).float()
        is_pure_vy = ((cmd_mag < 0.25) & (self.cmd[:, 1].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 2].abs() < 1e-3)).float()
        is_pure_wz = ((cmd_mag < 0.25) & (self.cmd[:, 2].abs() > 0.01) & (self.cmd[:, 0].abs() < 1e-3) & (self.cmd[:, 1].abs() < 1e-3)).float()

        dq_leg = qvel[:, 6:22][:, ~self.is_wheel]
        q_cur = qpos[:, 7:23] - self.dof_def_rob.unsqueeze(0)
        v_win = self.vel_win.mean(dim=1)
        cmd_dir_y = torch.sign(self.cmd[:, 1]) * (self.cmd[:, 1].abs() > 0.01).float()
        cmd_dir_w = torch.sign(self.cmd[:, 2]) * (self.cmd[:, 2].abs() > 0.01).float()
        v_proj = v_win[:, 1] * cmd_dir_y + v_win[:, 2] * cmd_dir_w
        progress_gate = (v_proj / 0.032).clamp(min=0.0, max=1.0)
        lift_gate = torch.maximum(progress_gate, 0.55 * is_rough)

        # 1. Pure-reward Flat low-speed vx wheel-on-ground lock (NO extra manual gate!)
        p_vx_ground = is_flat * is_pure_vx * (
            -300.0 * clr.sum(dim=-1)
            - 20.0 * dq_leg.abs().mean(dim=-1)
            - 6.0 * q_cur[:, ~self.is_wheel].abs().mean(dim=-1)
        )

        # 2. Cancel inherited absolute-knee free-riding (r_rough_knee) on compressed crest feet,
        #    and replace with 2x crest-foot (h_w > 0.5*H) TRUE terrain-normal clearance!
        knee_flex = q_cur[:, [2, 6, 10, 14]].abs()
        knee_norm = (knee_flex / 0.25).clamp(max=1.0)
        cancel_abs_knee = -(16.0 * is_pure_wz + 10.0 * is_pure_vy) * is_rough * lift_gate * is_low_step * (
            0.5 * knee_norm.mean(dim=-1) + 0.5 * knee_norm.min(dim=-1).values
        )

        if self.H > 0.0:
            is_crest = (h_w > 0.50 * self.H).float()  # [B, 4] feet currently over a ridge crest!
            air_c = (clr > 0.012).float()
            # Strong bonus when a crest foot genuinely lifts 45-60mm NORMAL to the crest surface
            r_crest_lift = 36.0 * is_rough * is_low_step * lift_gate * (
                (is_crest * air_c * (clr / 0.055).clamp(max=1.0)).sum(dim=-1)
                / (is_crest.sum(dim=-1) + 0.5)
            )
            # Shortfall penalty if a swinging foot over a crest skims low (< 40mm normal clearance)
            p_crest_skim = -24.0 * is_rough * is_low_step * (
                (is_crest * air_c * (0.042 - clr).clamp(min=0.0) / 0.042).sum(dim=-1)
            )
            r_crest_total = r_crest_lift + p_crest_skim
        else:
            r_crest_total = torch.zeros_like(rew)

        # 3. Tighter Flat lift cap (vy <= 20mm, wz <= 16mm) to lower Flat heat t2
        cap_flat = 0.020 - 0.004 * is_pure_wz
        excess_flat = (clr - cap_flat.unsqueeze(-1)).clamp(min=0.0).sum(dim=-1)
        p_flat_cap = -120.0 * is_flat * is_low_step * excess_flat

        rew = rew + p_vx_ground + cancel_abs_knee + r_crest_total + p_flat_cap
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

    print("[V19-P3r6] Building 3 CrestVxPolish envs: Flat(96) + D/5(64) + D/3(96) = 256 worlds...", flush=True)
    envs = [
        CrestVxPolishEnv(S10_XML, 96, 0.0, 0.0, 1.0, 0, "Flat", "cuda", seed=15001),
        CrestVxPolishEnv(d5_xml,  64, H_D5, R_D5, P_D5, 14, "D5", "cuda", seed=15002),
        CrestVxPolishEnv(d3_xml,  96, H_D3, R_D3, P_D3,  8, "D3", "cuda", seed=15003),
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
    init_ckpt = OUT_DRIVE / "ckpt_v19_p3r5_it06.pt"
    sd_old = torch.load(init_ckpt, map_location=device)
    ac.load_state_dict(sd_old, strict=True)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.058] * 12 + [0.026] * 4, device=device).log())
    print(f"[V19-P3r6] Warm-started from {init_ckpt.name} (ZERO arch/gate changes)", flush=True)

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

    opt_heads = torch.optim.AdamW(head_p, lr=1.5e-3, weight_decay=1e-4)
    opt_act = torch.optim.AdamW([
        {"params": head_p, "lr": 1.2e-4, "weight_decay": 1e-4},
        {"params": hh_p,   "lr": 4.2e-5, "weight_decay": 3.0e-3},
        {"params": bias_p, "lr": 3.0e-5, "weight_decay": 0.0},
        {"params": act_p,  "lr": 4.2e-5, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_p, lr=5.0e-4, weight_decay=1e-4)

    warmup_iters = 1
    n_iters = 10
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=1.5e-5)
    h_roll = torch.zeros(1, n_tot, FULL_H, device=device)

    print(f"[V19-P3r6] Starting Crest+Vx Polish PPO ({n_iters} iters x {T} steps)...", flush=True)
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
                # Lower D/3 C_step floor to 0.10 (Flat=0.72 -> D/3=0.10) so al_d3 stays ~0.95+ for d3_vy-!
                cstep_buf[t] = (0.72 - 0.62 * tv[:, 0].clamp(0.0, 1.0)).unsqueeze(-1)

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
        n_ep = 4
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
                    loss_aux = 1.5 * loss_terr + 3.0 * loss_ch + 4.0 * loss_cs + 3.0 * loss_sw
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
                    if abs(kl_mb) > 0.025:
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
                        + 0.30 * loss_vel + 0.80 * loss_terr + 2.50 * loss_ch + 3.50 * loss_cs + 2.00 * loss_sw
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
        if it <= 2 or it % 2 == 0 or it == n_iters:
            print(
                f"[{tag}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+6.2f} "
                f"t2(F/D3)={t2_f/T:5.1f}/{t2_d3/T:5.1f} gapF={gap_f/T:.2f}s "
                f"al(Fvy/Fwz/D3)={al_fvy/n_fvy:.2f}/{al_fwz/n_fwz:.2f}/{al_d3/T:.2f} "
                f"ch(vy/wz)={ch_fvy/n_fvy:.2f}/{ch_fwz/n_fwz:.2f} cs(F/D3)={cs_f/T:.2f}/{cs_d3/T:.2f} "
                f"sw(A/G)={sw_a/n_swa:.2f}/{sw_g/n_swg:.2f} kl={kl_val:.4f} l_sw={lsw_val:.3f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (5, n_iters):
            ckpt_p = OUT_LOCAL / f"ckpt_v19_p3r6_it{it:02d}.pt"
            onnx_p = OUT_LOCAL / f"policy_v19_p3r6_it{it:02d}.onnx"
            torch.save(ac.state_dict(), ckpt_p)
            export_sharp_latch_onnx(ac.actor_net, onnx_p)
            shutil.copy2(ckpt_p, OUT_DRIVE / ckpt_p.name)
            shutil.copy2(onnx_p, OUT_DRIVE / onnx_p.name)
            print(f"[V19-P3r6] Saved & synced {onnx_p.name} ({onnx_p.stat().st_size} bytes)", flush=True)

    print(f"[V19-P3r6] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
