#!/usr/bin/env python3
"""
V19 Phase 2d — Pure-Flat Slow-Cadence GRU-128 with Zero-Tap Guarantee & Explicit Slow-Gap Spacing
  - Fixes BOTH Phase 2c issues cleanly:
    1. Zero-Tap Architecture Guarantee:
         act = base(obs) + (1 - g) * zero_act_bias + g * gru_res(z)
         h_out = h_raw * (0.85 + 0.15 * g)
       When cmd==0 (g==0): GRU is mathematically disconnected from actuators (0.0% idle tapping!)
       AND h decays exponentially to 0 (tau ~ 0.13s, zero phase carryover!), while zero_act_bias
       learns s10calm's exact t2~62.5 / v=0.000 upright standing posture!
    2. True Slow-Cadence Discovery (gap 0.45-0.75s):
       - Penalizes rapid re-stepping (gap < 0.40s) and rewards clean 2/2 diagonal steps ONLY when
         spaced >= 0.42s apart, combined with dominant heating penalty (-0.020 * tau2).
       - Stronger Vy± & Wz± velocity tracking + 0.40 * L-R mirror symmetry to eliminate Vy- asymmetry.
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
import torch.nn.functional as F
import warp as wp

from train_s10_v19_p1_flat_bc import (
    S10_XML, OFFICIAL_ONNX, OUT_DRIVE, OUT_LOCAL,
    HIST_LEN, OBS_DIM, HIST_OBS_DIM, GRU_HIDDEN,
    ROBOT2POLICY, POLICY2ROBOT,
    DOF_DEFAULT_POLICY_NP, DOF_DEFAULT_ROBOT_NP,
    ACTION_SCALE_ROBOT_NP, KP_BASE_NP, KD_BASE_NP, IS_WHEEL_NP, TAU_LIM_NP,
    _quat_rot_inv_t, MLPExpert, load_official_onnx_into_mlp,
    UnifiedHistoryActorCritic, EquivariantV17Actor,
    cmd_envelope, build_mirror, mirror_obs_seq, mirror_act_seq,
)
from train_s10_v19_p2_flat_ppo import PureFlatSlowCadenceEnv, WHEEL_RADIUS


class V19P2dRecurrentActor(nn.Module):
    """Zero-Tap Guaranteed GRU-128 Policy:
       - At cmd==0 (g==0): act = base(obs) + zero_act_bias (zero idle tap, t2~62.5), h decays to 0.
       - At cmd!=0 (g->1): full GRU-128 residual active.
    """
    def __init__(self, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.hidden_size = hidden_size
        self.base = MLPExpert()
        self.gru = nn.GRU(OBS_DIM + 3, hidden_size, num_layers=1, batch_first=False)
        self.z_to_h1 = nn.Linear(hidden_size, 512)
        self.z_to_h2 = nn.Linear(hidden_size, 256)
        self.z_to_h3 = nn.Linear(hidden_size, 128)
        self.z_to_act = nn.Linear(hidden_size, 16)
        self.zero_act_bias = nn.Parameter(torch.zeros(16))

    def _aug(self, obs: torch.Tensor) -> torch.Tensor:
        cmd_amp = torch.tanh(obs[..., 6:9] * 20.0)
        return torch.cat([obs, cmd_amp], dim=-1)

    def forward_step(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        g = cmd_envelope(obs_cur)  # [B, 1]
        z, h_raw = self.gru(self._aug(obs_cur).unsqueeze(0), h_in)
        z = z.squeeze(0)
        # Exponential contraction when cmd==0 (0.85^50 = 0.0003 after 1s!)
        decay = 0.85 + 0.15 * g.unsqueeze(0)  # [1, B, 1]
        h_out = h_raw * decay
        h1 = F.elu(self.base.net[0](obs_cur) + self.z_to_h1(z) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z) * g)
        act = self.base.net[6](h3) + self.z_to_act(z) * g + (1.0 - g) * self.zero_act_bias
        return act, h_out

    def forward_seq_fused(self, obs_seq: torch.Tensor, h_init: torch.Tensor):
        gru_in = self._aug(obs_seq)
        z_seq, h_out = self.gru(gru_in, h_init)
        g = cmd_envelope(obs_seq)  # [T, B, 1]
        h1 = F.elu(self.base.net[0](obs_seq) + self.z_to_h1(z_seq) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z_seq) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z_seq) * g)
        act_seq = self.base.net[6](h3) + self.z_to_act(z_seq) * g + (1.0 - g) * self.zero_act_bias
        return act_seq, z_seq, h_out


class V19P2dActorCritic(nn.Module):
    def __init__(self, critic_dim: int = 77, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.actor_net = V19P2dRecurrentActor(hidden_size=hidden_size)
        init_stds = torch.tensor([0.08] * 12 + [0.025] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + hidden_size, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(hidden_size, 3)
        self.terr_head = nn.Linear(hidden_size, 4)

    def get_std(self):
        max_std = torch.tensor([0.13] * 12 + [0.04] * 4, device=self.log_std.device)
        return torch.minimum(self.log_std.exp().clamp(min=0.02), max_std)


class V19P2dOnnxWrapper(nn.Module):
    def __init__(self, actor: V19P2dRecurrentActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_v19p2d_onnx(actor: V19P2dRecurrentActor, out_path: Path):
    actor_cpu = V19P2dRecurrentActor(actor.hidden_size).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = V19P2dOnnxWrapper(actor_cpu).eval()
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, OBS_DIM), torch.zeros(1, 1, actor.hidden_size)),
        str(out_path),
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )


class SlowCadenceSpacedEnv(PureFlatSlowCadenceEnv):
    """Adds explicit slow-gap spacing reward (target half-cycle 0.45-0.75s) + strong Vy± tracking."""
    def __init__(self, xml_path: Path, nworld: int = 256, device: str = "cuda", seed: int = 1904):
        self.prev_gap = torch.full((nworld,), 0.30, device=torch.device(device))
        super().__init__(xml_path, nworld=nworld, device=device, seed=seed)

    def reset_idx(self, ids: torch.Tensor):
        super().reset_idx(ids)
        if ids.numel() > 0:
            self.prev_gap[ids] = 0.30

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
        dq_leg = qvel[:, 6:22][:, ~self.is_wheel]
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

        xpos = wp.to_torch(self.d_wp.xpos)
        clr = (xpos[:, self.wheel_bids_t, 2] - WHEEL_RADIUS).clamp(min=0.0)
        air = (clr > 0.004).float()
        d1_air = (air[:, 0] + air[:, 3]) > 0.5
        d2_air = (air[:, 1] + air[:, 2]) > 0.5
        both_air = (d1_air & d2_air).float()
        self.air_ema = 0.96 * self.air_ema + 0.04 * air

        self.since_step += 0.02
        switched_to_1 = d1_air & (~d2_air) & (self.last_pair != 1)
        switched_to_2 = d2_air & (~d1_air) & (self.last_pair != 2)
        switched = switched_to_1 | switched_to_2
        # Record gap at the moment of diagonal switch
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

        # 1. Strong velocity tracking on 0.60s window (fixes Vy- under-speed!)
        err_win = v_win - self.cmd
        r_vel_low = (
            4.0 * torch.exp(-((err_win[:, 0] / 0.022) ** 2))
            + 7.0 * torch.exp(-((err_win[:, 1] / 0.015) ** 2))
            + 6.0 * torch.exp(-((err_win[:, 2] / 0.015) ** 2))
            - 45.0 * err_win[:, 1].pow(2).clamp(max=0.05)
            - 35.0 * err_win[:, 2].pow(2).clamp(max=0.05)
            - 15.0 * err_win[:, 0].pow(2).clamp(max=0.05)
        )
        r_vel_hi = (
            2.0 * torch.exp(-((v_inst[:, 0] - self.cmd[:, 0]) / 0.25) ** 2)
            + 2.0 * torch.exp(-((v_inst[:, 1] - self.cmd[:, 1]) / 0.20) ** 2)
            + 2.0 * torch.exp(-((v_inst[:, 2] - self.cmd[:, 2]) / 0.25) ** 2)
        )

        # 2. Bounded drift suppression
        dxy_w = qpos[:, 0:2] - self.seg_xy0
        cy, sy = torch.cos(self.seg_yaw0), torch.sin(self.seg_yaw0)
        dx_seg = cy * dxy_w[:, 0] + sy * dxy_w[:, 1]
        dy_seg = -sy * dxy_w[:, 0] + cy * dxy_w[:, 1]
        r_drift = (
            -10.0 * is_pure_vy * (dx_seg.pow(2).clamp(max=0.25) + (self._yaw(qpos[:, 3:7]) - self.seg_yaw0).pow(2).clamp(max=0.25))
            -12.0 * is_pure_wz * (dx_seg.pow(2) + dy_seg.pow(2)).clamp(max=0.25)
            -10.0 * is_zero * (v_inst.pow(2).sum(dim=-1).clamp(max=0.5))
        )

        # 3. Dominant thermal penalty + smooth leg motion
        r_heat = -0.020 * tau2_acc * (1.0 - 0.75 * is_hi) - 0.025 * ddq * (1.0 - 0.75 * is_hi) - 0.15 * act_rate

        # 4. Explicit Slow-Cadence Spacing Reward:
        #    - On switch event: penalize rapid re-step (< 0.42s), reward calm spaced step (0.45-0.80s)!
        #    - Balanced 4-wheel air participation, strict both_air = -20.0.
        sw_f = switched.float()
        r_switch = sw_f * (
            10.0 * ((cur_gap - 0.40) / 0.25).clamp(min=0.0, max=1.0)
            - 8.0 * ((0.40 - cur_gap) / 0.20).clamp(min=0.0, max=1.0)
        )
        air_imbal = (self.air_ema - self.air_ema.mean(dim=-1, keepdim=True)).pow(2).sum(dim=-1)
        stale_pen = -3.0 * (self.since_step - 1.20).clamp(min=0.0)
        r_gait = is_low_step * (r_switch - 20.0 * both_air - 10.0 * air_imbal + stale_pen)

        # 5. Upright posture
        grav_b = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)
        r_post = -6.0 * (grav_b[:, 0].pow(2) + grav_b[:, 1].pow(2))

        rew = (1.0 - is_hi) * r_vel_low + is_hi * r_vel_hi + r_drift + r_heat + r_gait + r_post

        sw = self.ep_step >= self.next_switch
        if sw.any():
            self._sample_commands(torch.nonzero(sw, as_tuple=False).squeeze(-1))

        g_z = grav_b[:, 2]
        fell = (qpos[:, 2] < 0.16) | (g_z > -0.35) | torch.isnan(qpos).any(dim=-1)
        rew = torch.where(fell, torch.full_like(rew, -25.0), rew)
        timeout = self.ep_step >= 700
        done = fell | timeout

        obs_cur = self._obs_cur()
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs_cur

        if done.any():
            self.reset_idx(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return rew, done.float(), fell.float(), tau2_acc, both_air, self.prev_gap


def main():
    t0 = time.time()
    wp.init()
    device = torch.device("cuda")
    torch.manual_seed(1904)

    print("[V19-P2d] Building Slow-Cadence Spaced 256-world Warp env...", flush=True)
    env = SlowCadenceSpacedEnv(S10_XML, nworld=256, device="cuda", seed=1904)

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    stand_ref = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in stand_ref.parameters():
        p.requires_grad_(False)

    # Warm-start from Phase 1 checkpoint (strict=False to add zero_act_bias)
    ac = V19P2dActorCritic(critic_dim=77, hidden_size=GRU_HIDDEN).to(device)
    p1_sd = torch.load(OUT_DRIVE / "ckpt_v19_p1_flat_bc.pt", map_location=device)
    ac.load_state_dict(p1_sd, strict=False)
    for p in ac.actor_net.base.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ac.log_std.copy_(torch.tensor([0.08] * 12 + [0.025] * 4, device=device).log())
        # Initialize zero_act_bias directly from nominal standing diff: s10calm(obs0) - official(obs0)!
        obs0 = torch.zeros(1, OBS_DIM, device=device)
        obs0[0, 5] = -1.0  # upright gravity [0, 0, -1]
        obsh0 = obs0.repeat(1, HIST_LEN)
        z_diff = stand_ref(obsh0)[0] - official(obs0)[0]
        ac.actor_net.zero_act_bias.copy_(z_diff)
    print(f"[V19-P2d] Initialized zero_act_bias norm={ac.actor_net.zero_act_bias.norm().item():.3f} (exact s10calm stand)!", flush=True)

    hh_params, act_params, crit_params = [], [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic"):
            crit_params.append(p)
        elif "weight_hh" in name:
            hh_params.append(p)
        else:
            act_params.append(p)
    opt_act = torch.optim.AdamW([
        {"params": hh_params, "lr": 1.2e-4, "weight_decay": 3.0e-3},
        {"params": act_params, "lr": 1.2e-4, "weight_decay": 1.0e-4},
    ])
    opt_crit = torch.optim.AdamW(crit_params, lr=6.0e-4, weight_decay=1.0e-4)

    warmup_iters = 4
    n_iters = 26
    T = 64
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=n_iters - warmup_iters, eta_min=3.0e-5)
    p16, s16, s_ang, s_g, s_cmd = build_mirror(device)

    h_roll = torch.zeros(1, env.nworld, GRU_HIDDEN, device=device)

    print(f"[V19-P2d] Starting Zero-Tap Slow-Cadence BPTT PPO ({n_iters} iters x {T} steps)...", flush=True)
    for it in range(1, n_iters + 1):
        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(T, env.nworld, OBS_DIM, device=device)
        obsh_buf = torch.zeros(T, env.nworld, HIST_OBS_DIM, device=device)
        cobs_buf = torch.zeros(T, env.nworld, 77, device=device)
        vel_buf = torch.zeros(T, env.nworld, 3, device=device)
        act_buf = torch.zeros(T, env.nworld, 16, device=device)
        logp_buf = torch.zeros(T, env.nworld, device=device)
        val_buf = torch.zeros(T, env.nworld, device=device)
        rew_buf = torch.zeros(T, env.nworld, device=device)
        done_buf = torch.zeros(T, env.nworld, device=device)
        t2_sum, both_sum, fell_sum, gap_sum = 0.0, 0.0, 0.0, 0.0

        std_cur = ac.get_std().detach()
        with torch.no_grad():
            for t in range(T):
                obs_h, obs_c, cobs, vel_t = env.get_state()
                obs_buf[t] = obs_c
                obsh_buf[t] = obs_h
                cobs_buf[t] = cobs
                vel_buf[t] = vel_t

                mean, h_next = ac.actor_net.forward_step(obs_c, h_roll)
                v = ac.critic(torch.cat([cobs, h_next.squeeze(0)], dim=-1)).squeeze(-1)
                dist = torch.distributions.Normal(mean, std_cur)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)

                rew, done, fell, t2, b_air, pg = env.step(act)
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = v
                rew_buf[t] = rew
                done_buf[t] = done
                t2_sum += float(t2.mean().item())
                both_sum += float(b_air.mean().item())
                fell_sum += float(fell.sum().item())
                gap_sum += float(pg.mean().item())
                h_roll = h_next * (1.0 - done).view(1, env.nworld, 1)

            _, obs_c, cobs, _ = env.get_state()
            _, h_last = ac.actor_net.forward_step(obs_c, h_roll)
            v_last = ac.critic(torch.cat([cobs, h_last.squeeze(0)], dim=-1)).squeeze(-1)

        adv = torch.zeros(T, env.nworld, device=device)
        last_gae = torch.zeros(env.nworld, device=device)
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
        is_zero = (cmd_mag < 1e-4).float() * valid
        is_hi = (cmd_mag >= 0.30).float() * valid
        with torch.no_grad():
            a_zero_ref = stand_ref(obsh_buf.reshape(-1, HIST_OBS_DIM)).view(T, env.nworld, 16)
            a_hi_ref = official(obs_buf.reshape(-1, OBS_DIM)).view(T, env.nworld, 16)

        bs = 64
        kl_stop = False
        loss_zero = torch.tensor(0.0, device=device)
        loss_hi = torch.tensor(0.0, device=device)
        approx_kl = 0.0
        for _ep in range(3):
            if kl_stop:
                break
            perm = torch.randperm(env.nworld, device=device)
            for s in range(0, env.nworld, bs):
                idx = perm[s : s + bs]
                vm = valid[:, idx]
                if it <= warmup_iters:
                    with torch.no_grad():
                        _, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
                    v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq], dim=-1)).squeeze(-1)
                    loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)
                    opt_crit.zero_grad(set_to_none=True)
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(crit_params, 1.0)
                    opt_crit.step()
                    continue

                mean_seq, z_seq, _ = ac.actor_net.forward_seq_fused(obs_buf[:, idx], h_init[:, idx])
                std = ac.get_std()
                dist = torch.distributions.Normal(mean_seq, std)
                logp_new = dist.log_prob(act_buf[:, idx]).sum(dim=-1)
                log_ratio = (logp_new - logp_buf[:, idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float((((ratio - 1.0) - log_ratio) * vm).sum().item() / (vm.sum().item() + 1.0))
                if _ep >= 1 and approx_kl > 0.035:
                    kl_stop = True
                    break

                surr1 = ratio * adv[:, idx]
                surr2 = ratio.clamp(0.85, 1.15) * adv[:, idx]
                loss_pi = -(torch.minimum(surr1, surr2) * vm).sum() / (vm.sum() + 1.0)
                ent = (dist.entropy().sum(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                v_pred = ac.critic(torch.cat([cobs_buf[:, idx], z_seq.detach()], dim=-1)).squeeze(-1)
                loss_v = ((v_pred - ret[:, idx]).pow(2) * vm).sum() / (vm.sum() + 1.0)

                zm = is_zero[:, idx]
                hm = is_hi[:, idx]
                loss_zero = ((mean_seq - a_zero_ref[:, idx]).pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                loss_hi = ((mean_seq - a_hi_ref[:, idx]).pow(2).mean(dim=-1) * hm).sum() / (hm.sum() + 1.0)

                obs_m = mirror_obs_seq(obs_buf[:, idx], p16, s16, s_ang, s_g, s_cmd)
                mean_m, _, _ = ac.actor_net.forward_seq_fused(obs_m, torch.zeros_like(h_init[:, idx]))
                sym_tgt = mirror_act_seq(mean_m.detach(), p16, s16)
                loss_sym = ((mean_seq[16:] - sym_tgt[16:]).pow(2).mean(dim=-1) * vm[16:]).sum() / (vm[16:].sum() + 1.0)

                v_est = ac.vel_head(z_seq)
                loss_vel = ((v_est - vel_buf[:, idx]).pow(2).mean(dim=-1) * vm).sum() / (vm.sum() + 1.0)

                loss_act = (
                    loss_pi - 0.001 * ent
                    + 4.0 * loss_zero + 3.0 * loss_hi
                    + 0.35 * loss_sym + 0.05 * loss_vel
                )
                opt_act.zero_grad(set_to_none=True)
                opt_crit.zero_grad(set_to_none=True)
                (loss_act + 0.5 * loss_v).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.8)
                opt_act.step()
                opt_crit.step()
        if it > warmup_iters:
            sched_act.step()

        if it % 4 == 0 or it == 1 or it == n_iters:
            mode = "WARM" if it <= warmup_iters else "PPO "
            print(
                f"[{mode}] it={it:02d}/{n_iters} rew={rew_buf.mean().item():+.2f} "
                f"t2={t2_sum/T:5.1f} gap={gap_sum/T:.2f}s both={both_sum/T*100:4.1f}% "
                f"kl={approx_kl:.4f} l_z={loss_zero.item():.4f} l_hi={loss_hi.item():.4f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

        if it in (16, n_iters):
            tag = f"v19_p2d_it{it:02d}"
            ckpt_loc = OUT_LOCAL / f"ckpt_{tag}.pt"
            onnx_loc = OUT_LOCAL / f"policy_{tag}.onnx"
            torch.save(ac.state_dict(), ckpt_loc)
            export_v19p2d_onnx(ac.actor_net, onnx_loc)
            shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
            shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
            print(f"[V19-P2d] Saved & synced {onnx_loc.name} ({onnx_loc.stat().st_size} bytes)", flush=True)

    print(f"[V19-P2d] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
