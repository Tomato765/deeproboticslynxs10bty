#!/usr/bin/env python3
"""
V19 Phase 1 — Pure-Flat GRU-128 + Residual MLP Closed-Loop DAgger Distillation (Fast Fused cuDNN)
  - Teachers:
      * Low-speed & Zero: s10calm (EquivariantV17Actor loaded from ckpt_v17sym_s10calm_latest.pt)
      * Med/High-speed (||cmd|| >= 0.30): Frozen Official MLPExpert (policy.onnx)
  - Student:
      * V19RecurrentActor: Frozen Official MLP Base + GRU-128 residual + smooth cmd_envelope g(cmd)
      * ONNX I/O: (obs: [1, 57], h_in: [1, 1, 128]) -> (actions: [1, 16], h_out: [1, 1, 128])
  - Anti-Limit-Cycle Mechanisms:
      1. Zero-Command Hidden Contraction: 0.08*||h||^2 + 0.15*||h_t - h_{t-1}||^2 on cmd==0
      2. Dynamic mid-episode command switching (Low <-> Zero <-> Reverse <-> High)
      3. Higher weight_decay (3e-3) on GRU weight_hh_l0 + small h0/input noise during BPTT
      4. Continuous low-speed sampling [0.03, 0.08] + exact L-R mirror trajectory augmentation
"""
import math
import shutil
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

import os
_SCRIPTS_DIR = Path(__file__).resolve().parent
SDK_S10 = Path(os.environ.get("V19_SDK_S10", str(_SCRIPTS_DIR / "sdk_deploy/src/S10_sdk_deploy")))
S10_XML = SDK_S10 / "S10_description/s10_mjcf/mjcf/S10.xml"
OFFICIAL_ONNX = SDK_S10 / "policy/policy.onnx"
OUT_DRIVE = Path(os.environ.get("V19_OUT_DRIVE", str(_SCRIPTS_DIR.parent / "checkpoints")))
OUT_LOCAL = Path(os.environ.get("V19_OUT_LOCAL", "/tmp/s10_v19_local_out"))
OUT_LOCAL.mkdir(parents=True, exist_ok=True)

HIST_LEN = 10
OBS_DIM = 57
HIST_OBS_DIM = HIST_LEN * OBS_DIM
GRU_HIDDEN = 128

ROBOT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]
POLICY_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
]
ROBOT2POLICY = np.array([ROBOT_ORDER.index(j) for j in POLICY_ORDER], dtype=np.int64)
POLICY2ROBOT = np.array([POLICY_ORDER.index(j) for j in ROBOT_ORDER], dtype=np.int64)

DOF_DEFAULT_POLICY_NP = np.array([
    0.05, -0.35, 0.65,
    -0.05, -0.35, 0.65,
    0.05, 0.35, -0.65,
    -0.05, 0.35, -0.65,
    0.0, 0.0, 0.0, 0.0,
], dtype=np.float32)
DOF_DEFAULT_ROBOT_NP = np.array([
    0.05, -0.35, 0.65, 0.0,
    -0.05, -0.35, 0.65, 0.0,
    0.05, 0.35, -0.65, 0.0,
    -0.05, 0.35, -0.65, 0.0,
], dtype=np.float32)
ACTION_SCALE_ROBOT_NP = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float32)
KP_BASE_NP = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float32)
KD_BASE_NP = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float32)
IS_WHEEL_NP = np.array([False, False, False, True] * 4, dtype=bool)
TAU_LIM_NP = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float32)

MIRROR_PERM_16 = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
MIRROR_SIGN_16 = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def _quat_rot_inv_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[:, 0:1]
    xyz = q[:, 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


class MLPExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(57, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 16),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def load_official_onnx_into_mlp(mlp: MLPExpert, onnx_path: Path):
    m = onnx.load(str(onnx_path))
    inits = [numpy_helper.to_array(t) for t in m.graph.initializer]
    linears = [mod for mod in mlp.net if isinstance(mod, nn.Linear)]
    used = set()
    with torch.no_grad():
        for lin in linears:
            for idx, arr in enumerate(inits):
                if idx in used or arr.ndim != 2:
                    continue
                if arr.shape == tuple(lin.weight.shape):
                    lin.weight.copy_(torch.from_numpy(arr.copy())); used.add(idx); break
                elif arr.T.shape == tuple(lin.weight.shape):
                    lin.weight.copy_(torch.from_numpy(arr.T.copy())); used.add(idx); break
            for idx, arr in enumerate(inits):
                if idx in used or arr.ndim != 1:
                    continue
                if arr.shape == tuple(lin.bias.shape):
                    lin.bias.copy_(torch.from_numpy(arr.copy())); used.add(idx); break


class TemporalHistoryEncoder(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, latent_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(obs_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Sequential(nn.Linear(64 * 5, 64), nn.ELU(), nn.Linear(64, latent_dim), nn.ELU())

    def forward(self, obs_hist_flat: torch.Tensor) -> torch.Tensor:
        b = obs_hist_flat.shape[0]
        x = obs_hist_flat.view(b, HIST_LEN, OBS_DIM).transpose(1, 2)
        x = F.elu(self.conv1(x))
        x = F.elu(self.conv2(x))
        return self.fc(x.reshape(b, -1))


class UnifiedHistoryActor(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.base = MLPExpert()
        self.encoder = TemporalHistoryEncoder(OBS_DIM, latent_dim)
        self.z_to_h1 = nn.Linear(latent_dim, 512, bias=False)
        self.z_to_h2 = nn.Linear(latent_dim, 256, bias=False)

    def forward(self, obs_hist_flat: torch.Tensor) -> torch.Tensor:
        obs_cur = obs_hist_flat[:, -OBS_DIM:]
        z = self.encoder(obs_hist_flat)
        layers = self.base.net
        h1 = F.elu(layers[0](obs_cur) + self.z_to_h1(z))
        h2 = F.elu(layers[2](h1) + self.z_to_h2(z))
        h3 = F.elu(layers[4](h2))
        return layers[6](h3)


class UnifiedHistoryActorCritic(nn.Module):
    def __init__(self, critic_dim: int = 73):
        super().__init__()
        self.actor_net = UnifiedHistoryActor(latent_dim=32)
        self.log_std = nn.Parameter(torch.full((16,), -2.0))
        self.est_head = nn.Linear(32, 6)
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )


class EquivariantV17Actor(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.register_buffer("p16", torch.tensor(MIRROR_PERM_16, dtype=torch.long))
        self.register_buffer("s16", torch.tensor(MIRROR_SIGN_16, dtype=torch.float32))
        self.register_buffer("s_ang", torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32))
        self.register_buffer("s_g", torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32))
        self.register_buffer("s_cmd", torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32))

    def _mirror_obs_hist(self, obs_hist: torch.Tensor) -> torch.Tensor:
        N = obs_hist.shape[0]
        h = obs_hist.view(N, HIST_LEN, OBS_DIM)
        hm = torch.cat([
            h[:, :, 0:3] * self.s_ang,
            h[:, :, 3:6] * self.s_g,
            h[:, :, 6:9] * self.s_cmd,
            h[:, :, 9:25][:, :, self.p16] * self.s16,
            h[:, :, 25:41][:, :, self.p16] * self.s16,
            h[:, :, 41:57][:, :, self.p16] * self.s16,
        ], dim=-1)
        return hm.reshape(N, HIST_OBS_DIM)

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        a1 = self.core(obs_hist)
        a2 = self.core(self._mirror_obs_hist(obs_hist))[:, self.p16] * self.s16
        return 0.5 * (a1 + a2)


def cmd_envelope(obs: torch.Tensor) -> torch.Tensor:
    cmd = obs[..., 6:9]
    mag = torch.sqrt((cmd * cmd).sum(dim=-1) + 1e-10)
    return torch.tanh(60.0 * mag).unsqueeze(-1)


class V19RecurrentActor(nn.Module):
    """Unified Gate-Free GRU-128 Policy over Frozen Official MLP Base."""
    def __init__(self, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.hidden_size = hidden_size
        self.base = MLPExpert()
        self.gru = nn.GRU(OBS_DIM + 3, hidden_size, num_layers=1, batch_first=False)
        self.z_to_h1 = nn.Linear(hidden_size, 512)
        self.z_to_h2 = nn.Linear(hidden_size, 256)
        self.z_to_h3 = nn.Linear(hidden_size, 128)
        self.z_to_act = nn.Linear(hidden_size, 16)
        for lin in (self.z_to_h1, self.z_to_h2, self.z_to_h3, self.z_to_act):
            nn.init.normal_(lin.weight, std=4e-3)
            nn.init.zeros_(lin.bias)

    def _aug(self, obs: torch.Tensor) -> torch.Tensor:
        cmd_amp = torch.tanh(obs[..., 6:9] * 20.0)
        return torch.cat([obs, cmd_amp], dim=-1)

    def forward_step(self, obs_cur: torch.Tensor, h_in: torch.Tensor):
        z, h_out = self.gru(self._aug(obs_cur).unsqueeze(0), h_in)
        z = z.squeeze(0)
        g = cmd_envelope(obs_cur)
        h1 = F.elu(self.base.net[0](obs_cur) + self.z_to_h1(z) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z) * g)
        act = self.base.net[6](h3) + self.z_to_act(z) * g
        return act, h_out

    def forward_seq_fused(self, obs_seq: torch.Tensor, h_init: torch.Tensor, h_noise: float = 0.01):
        """Fused cuDNN GRU forward (100x faster than Python loop). Callers mask post-done steps."""
        gru_in = self._aug(obs_seq)
        if h_noise > 0.0:
            h_init = h_init + torch.randn_like(h_init) * h_noise
            gru_in = gru_in + torch.randn_like(gru_in) * (0.5 * h_noise)
        z_seq, h_out = self.gru(gru_in, h_init)
        g = cmd_envelope(obs_seq)
        h1 = F.elu(self.base.net[0](obs_seq) + self.z_to_h1(z_seq) * g)
        h2 = F.elu(self.base.net[2](h1) + self.z_to_h2(z_seq) * g)
        h3 = F.elu(self.base.net[4](h2) + self.z_to_h3(z_seq) * g)
        act_seq = self.base.net[6](h3) + self.z_to_act(z_seq) * g
        return act_seq, z_seq, h_out


class V19ActorCritic(nn.Module):
    def __init__(self, critic_dim: int = 77, hidden_size: int = GRU_HIDDEN):
        super().__init__()
        self.actor_net = V19RecurrentActor(hidden_size=hidden_size)
        init_stds = torch.tensor([0.14] * 12 + [0.04] * 4, dtype=torch.float32)
        self.log_std = nn.Parameter(init_stds.log())
        self.critic = nn.Sequential(
            nn.Linear(critic_dim + hidden_size, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.vel_head = nn.Linear(hidden_size, 3)   # [v_bx, v_by, wz]
        self.terr_head = nn.Linear(hidden_size, 4)  # [roughness_h, slope_x, slope_y, non_coplanarity]


class V19OnnxWrapper(nn.Module):
    def __init__(self, actor: V19RecurrentActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        return self.actor.forward_step(obs, h_in)


def export_v19_onnx(actor: V19RecurrentActor, out_path: Path):
    actor_cpu = V19RecurrentActor(actor.hidden_size).cpu().eval()
    actor_cpu.load_state_dict(actor.state_dict())
    wrapper = V19OnnxWrapper(actor_cpu).eval()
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


def build_mirror(device: torch.device):
    return (
        torch.tensor(MIRROR_PERM_16, dtype=torch.long, device=device),
        torch.tensor(MIRROR_SIGN_16, dtype=torch.float32, device=device),
        torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=device),
        torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32, device=device),
        torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32, device=device),
    )


def mirror_obs_seq(obs: torch.Tensor, p16, s16, s_ang, s_g, s_cmd) -> torch.Tensor:
    return torch.cat([
        obs[..., 0:3] * s_ang,
        obs[..., 3:6] * s_g,
        obs[..., 6:9] * s_cmd,
        obs[..., 9:25][..., p16] * s16,
        obs[..., 25:41][..., p16] * s16,
        obs[..., 41:57][..., p16] * s16,
    ], dim=-1)


def mirror_act_seq(act: torch.Tensor, p16, s16) -> torch.Tensor:
    return act[..., p16] * s16


class PureFlatWarpEnv:
    def __init__(self, xml_path: Path, nworld: int = 512, device: str = "cuda", seed: int = 1901):
        self.nworld = nworld
        self.device = torch.device(device)
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_model.opt.timestep = 0.002
        self.base_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.m_wp = mjw.put_model(self.mj_model)
        self.d_wp = mjw.make_data(self.mj_model, nworld=nworld, nconmax=12288, njmax=48)

        self.r2p = torch.tensor(ROBOT2POLICY, dtype=torch.long, device=self.device)
        self.p2r = torch.tensor(POLICY2ROBOT, dtype=torch.long, device=self.device)
        self.dof_def_pol = torch.tensor(DOF_DEFAULT_POLICY_NP, device=self.device)
        self.dof_def_rob = torch.tensor(DOF_DEFAULT_ROBOT_NP, device=self.device)
        self.act_scale_rob = torch.tensor(ACTION_SCALE_ROBOT_NP, device=self.device)
        self.kp_base = torch.tensor(KP_BASE_NP, device=self.device)
        self.kd_base = torch.tensor(KD_BASE_NP, device=self.device)
        self.is_wheel = torch.tensor(IS_WHEEL_NP, device=self.device)
        self.tau_lim = torch.tensor(TAU_LIM_NP, device=self.device)
        self.grav_vec = torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand(nworld, 3)

        self.cmd = torch.zeros(nworld, 3, device=self.device)
        self.last_act = torch.zeros(nworld, 16, device=self.device)
        self.obs_hist = torch.zeros(nworld, HIST_LEN, OBS_DIM, device=self.device)
        self.ep_step = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.next_switch = torch.zeros(nworld, dtype=torch.long, device=self.device)

        self._apply_dr(seed)
        self.reset_idx(torch.arange(nworld, device=self.device))

    def _apply_dr(self, seed: int):
        rng = np.random.default_rng(seed)
        m = self.mj_model
        nw = self.nworld
        bid = self.base_id
        ipos_np = np.repeat(m.body_ipos[None, :, :], nw, axis=0).astype(np.float32)
        mass_np = np.repeat(m.body_mass[None, :], nw, axis=0).astype(np.float32)
        fric_np = np.repeat(m.geom_friction[None, :, :], nw, axis=0).astype(np.float32)
        n_nom = nw // 5
        n_dr = nw - n_nom
        nom_ipos = m.body_ipos[bid].astype(np.float32)
        nom_mass = float(m.body_mass[bid])
        ipos_np[n_nom:, bid, 0] = rng.uniform(-0.025, +0.025, size=n_dr).astype(np.float32)
        ipos_np[n_nom:, bid, 1] = rng.uniform(-0.020, +0.070, size=n_dr).astype(np.float32)
        ipos_np[n_nom:, bid, 2] = nom_ipos[2] + rng.uniform(-0.010, +0.010, size=n_dr).astype(np.float32)
        mass_scale = np.ones(nw, dtype=np.float32)
        mass_scale[n_nom:] = rng.uniform(0.92, 1.08, size=n_dr).astype(np.float32)
        mass_np[:, bid] = nom_mass * mass_scale
        fric_scale = np.ones(nw, dtype=np.float32)
        fric_scale[n_nom:] = rng.uniform(0.75, 1.35, size=n_dr).astype(np.float32)
        fric_np[:, :, 0] *= fric_scale[:, None]
        self.m_wp.body_ipos = wp.array(ipos_np, dtype=wp.vec3, device="cuda")
        self.m_wp.body_mass = wp.array(mass_np, dtype=wp.float32, device="cuda")
        self.m_wp.geom_friction = wp.array(fric_np, dtype=wp.vec3, device="cuda")

        kp_s = np.ones((nw, 16), dtype=np.float32)
        kd_s = np.ones((nw, 16), dtype=np.float32)
        kp_s[n_nom:] = rng.uniform(0.92, 1.08, size=(n_dr, 16)).astype(np.float32)
        kd_s[n_nom:] = rng.uniform(0.92, 1.08, size=(n_dr, 16)).astype(np.float32)
        self.kp_world = self.kp_base.unsqueeze(0) * torch.from_numpy(kp_s).to(self.device)
        self.kd_world = self.kd_base.unsqueeze(0) * torch.from_numpy(kd_s).to(self.device)

    def _sample_commands(self, ids: torch.Tensor):
        n = ids.numel()
        u = torch.rand(n, device=self.device)
        cmd = torch.zeros(n, 3, device=self.device)
        signs = torch.where(torch.rand(n, 3, device=self.device) < 0.5, -1.0, 1.0)

        m_vx = (u >= 0.15) & (u < 0.27)
        m_vy = (u >= 0.27) & (u < 0.52)
        m_wz = (u >= 0.52) & (u < 0.77)
        m_cb = (u >= 0.77) & (u < 0.85)
        m_hi = (u >= 0.85)

        if m_vx.any():
            cmd[m_vx, 0] = signs[m_vx, 0] * torch.empty(int(m_vx.sum()), device=self.device).uniform_(0.03, 0.08)
        if m_vy.any():
            cmd[m_vy, 1] = signs[m_vy, 1] * torch.empty(int(m_vy.sum()), device=self.device).uniform_(0.03, 0.08)
        if m_wz.any():
            cmd[m_wz, 2] = signs[m_wz, 2] * torch.empty(int(m_wz.sum()), device=self.device).uniform_(0.03, 0.08)
        if m_cb.any():
            nc = int(m_cb.sum())
            cmd[m_cb, 0] = signs[m_cb, 0] * torch.empty(nc, device=self.device).uniform_(0.0, 0.06)
            cmd[m_cb, 1] = signs[m_cb, 1] * torch.empty(nc, device=self.device).uniform_(0.02, 0.06)
            cmd[m_cb, 2] = signs[m_cb, 2] * torch.empty(nc, device=self.device).uniform_(0.02, 0.06)
        if m_hi.any():
            nh = int(m_hi.sum())
            cmd[m_hi, 0] = torch.empty(nh, device=self.device).uniform_(-0.5, 1.0)
            cmd[m_hi, 1] = torch.empty(nh, device=self.device).uniform_(-0.45, 0.45)
            cmd[m_hi, 2] = torch.empty(nh, device=self.device).uniform_(-0.9, 0.9)
            sp = torch.sqrt((cmd[m_hi] ** 2).sum(dim=-1) + 1e-8)
            low_sp = sp < 0.35
            if low_sp.any():
                hi_idx = torch.nonzero(m_hi, as_tuple=False).squeeze(-1)[low_sp]
                cmd[hi_idx, 0] = torch.empty(hi_idx.numel(), device=self.device).uniform_(0.50, 1.00)

        self.cmd[ids] = cmd
        self.next_switch[ids] = self.ep_step[ids] + torch.randint(150, 260, (n,), device=self.device)

    def reset_idx(self, ids: torch.Tensor):
        if ids.numel() == 0:
            return
        n = ids.numel()
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        qpos[ids, 0:2] = 0.0
        qpos[ids, 2] = 0.435
        yaw = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        qpos[ids, 3] = torch.cos(0.5 * yaw)
        qpos[ids, 4] = 0.0
        qpos[ids, 5] = 0.0
        qpos[ids, 6] = torch.sin(0.5 * yaw)
        qpos[ids, 7:23] = self.dof_def_rob.unsqueeze(0) + torch.empty(n, 16, device=self.device).uniform_(-0.02, 0.02)
        qvel[ids] = 0.0
        self.last_act[ids] = 0.0
        self.ep_step[ids] = 0
        self._sample_commands(ids)
        mjw.forward(self.m_wp, self.d_wp)
        obs_cur = self._obs_cur()
        self.obs_hist[ids] = obs_cur[ids].unsqueeze(1).expand(-1, HIST_LEN, -1)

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

    def get_obs(self):
        obs_cur = self._obs_cur()
        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        v_b = _quat_rot_inv_t(qpos[:, 3:7], qvel[:, 0:3])
        vel_tgt = torch.cat([v_b[:, 0:2], qvel[:, 5:6]], dim=-1)
        return self.obs_hist.reshape(self.nworld, HIST_OBS_DIM).clone(), obs_cur, vel_tgt

    def step(self, action: torch.Tensor):
        act_c = action.clamp(-10.0, 10.0)
        tmp = act_c[:, self.p2r] * self.act_scale_rob.unsqueeze(0) + self.dof_def_rob.unsqueeze(0)
        gpos = torch.where(~self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))
        gvel = torch.where(self.is_wheel.unsqueeze(0), tmp, torch.zeros_like(tmp))

        qpos = wp.to_torch(self.d_wp.qpos)
        qvel = wp.to_torch(self.d_wp.qvel)
        ctrl = wp.to_torch(self.d_wp.ctrl)
        for _ in range(10):
            tau = self.kp_world * (gpos - qpos[:, 7:23]) + self.kd_world * (gvel - qvel[:, 6:22])
            tau = torch.clamp(tau, -self.tau_lim.unsqueeze(0), self.tau_lim.unsqueeze(0))
            ctrl.copy_(tau)
            mjw.step(self.m_wp, self.d_wp)

        self.ep_step += 1
        self.last_act = act_c.clone()

        sw = self.ep_step >= self.next_switch
        if sw.any():
            self._sample_commands(torch.nonzero(sw, as_tuple=False).squeeze(-1))

        g_z = _quat_rot_inv_t(qpos[:, 3:7], self.grav_vec)[:, 2]
        fell = (qpos[:, 2] < 0.16) | (g_z > -0.35) | torch.isnan(qpos).any(dim=-1)
        timeout = self.ep_step >= 600
        done = fell | timeout

        obs_cur = self._obs_cur()
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs_cur

        if done.any():
            self.reset_idx(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return done.float(), fell.float()


def main():
    t0 = time.time()
    wp.init()
    device = torch.device("cuda")
    torch.manual_seed(1901)

    print("[V19-P1] Building Pure-Flat 512-world Warp env...", flush=True)
    env = PureFlatWarpEnv(S10_XML, nworld=256, device="cuda", seed=1901)
    print(f"[V19-P1] Warp env ready in {time.time()-t0:.1f}s", flush=True)

    official = MLPExpert().to(device).eval()
    load_official_onnx_into_mlp(official, OFFICIAL_ONNX)
    for p in official.parameters():
        p.requires_grad_(False)

    t_ac = UnifiedHistoryActorCritic(critic_dim=73).to(device).eval()
    t_ac.load_state_dict(torch.load(OUT_DRIVE / "ckpt_v17sym_s10calm_latest.pt", map_location=device))
    teacher_low = EquivariantV17Actor(t_ac.actor_net).to(device).eval()
    for p in teacher_low.parameters():
        p.requires_grad_(False)

    ac = V19ActorCritic(critic_dim=77, hidden_size=GRU_HIDDEN).to(device)
    load_official_onnx_into_mlp(ac.actor_net.base, OFFICIAL_ONNX)
    for p in ac.actor_net.base.parameters():
        p.requires_grad_(False)

    hh_params, other_params = [], []
    for name, p in ac.named_parameters():
        if not p.requires_grad:
            continue
        if "weight_hh" in name:
            hh_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW([
        {"params": hh_params, "lr": 1.5e-3, "weight_decay": 3.0e-3},
        {"params": other_params, "lr": 1.5e-3, "weight_decay": 1.0e-4},
    ])

    n_rounds = 36
    chunk_len = 32  # 0.96 s fused BPTT
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_rounds, eta_min=1.5e-4)
    p16, s16, s_ang, s_g, s_cmd = build_mirror(device)

    h_roll = torch.zeros(1, env.nworld, GRU_HIDDEN, device=device)

    print(f"[V19-P1] Starting Fast Fused Closed-Loop DAgger ({n_rounds} rds x {chunk_len} steps, 512 worlds + mirror)...", flush=True)
    for rd in range(1, n_rounds + 1):
        beta = max(0.0, 1.0 - (rd - 1) / 22.0)  # 1.0 -> 0.0 over 50 rds, then 30 pure closed-loop

        h_init = h_roll.detach().clone()
        obs_buf = torch.zeros(chunk_len, env.nworld, OBS_DIM, device=device)
        tgt_buf = torch.zeros(chunk_len, env.nworld, 16, device=device)
        vel_buf = torch.zeros(chunk_len, env.nworld, 3, device=device)
        done_buf = torch.zeros(chunk_len, env.nworld, device=device)
        fell_sum = 0.0

        with torch.no_grad():
            for t in range(chunk_len):
                obs_h, obs_c, vel_t = env.get_obs()
                obs_buf[t] = obs_c
                vel_buf[t] = vel_t

                cmd_mag = torch.sqrt((obs_c[:, 6:9] ** 2).sum(dim=-1))
                a_low = teacher_low(obs_h)
                a_hi = official(obs_c)
                a_tea = torch.where((cmd_mag >= 0.30).unsqueeze(-1), a_hi, a_low)
                tgt_buf[t] = a_tea

                a_stu, h_roll = ac.actor_net.forward_step(obs_c, h_roll)
                use_tea = (torch.rand(env.nworld, device=device) < beta).unsqueeze(-1)
                a_exec = torch.where(use_tea, a_tea, a_stu)
                done, fell = env.step(a_exec)
                done_buf[t] = done
                fell_sum += float(fell.sum().item())
                h_roll = h_roll * (1.0 - done).view(1, env.nworld, 1)

        # Mask out steps after first done inside the chunk so fused cuDNN GRU is 100% exact
        valid = torch.ones_like(done_buf)
        valid[1:] = (torch.cumsum(done_buf[:-1], dim=0) == 0).float()

        obs_m = mirror_obs_seq(obs_buf, p16, s16, s_ang, s_g, s_cmd)
        tgt_m = mirror_act_seq(tgt_buf, p16, s16)
        vel_m = vel_buf * torch.tensor([1.0, -1.0, -1.0], device=device)

        obs_all = torch.cat([obs_buf, obs_m], dim=1)
        tgt_all = torch.cat([tgt_buf, tgt_m], dim=1)
        vel_all = torch.cat([vel_buf, vel_m], dim=1)
        val_all = torch.cat([valid, valid], dim=1)
        h0_all = torch.cat([h_init, torch.zeros_like(h_init)], dim=1)

        cmd_all = obs_all[:, :, 6:9]
        is_zero = (cmd_all.abs().sum(dim=-1) < 1e-4).float() * val_all
        is_low = ((cmd_all.abs().sum(dim=-1) >= 1e-4) & (torch.sqrt((cmd_all ** 2).sum(dim=-1)) < 0.25)).float()
        w_step = (1.0 + 1.5 * is_low) * val_all

        tot_bc, tot_h0, tot_vel = 0.0, 0.0, 0.0
        bs = 128
        n_total = obs_all.shape[1]
        for _ep in range(4):
            perm = torch.randperm(n_total, device=device)
            for s in range(0, n_total, bs):
                idx = perm[s : s + bs]
                pred, z_seq, _ = ac.actor_net.forward_seq_fused(obs_all[:, idx], h0_all[:, idx], h_noise=0.01)
                err2 = (pred - tgt_all[:, idx]).pow(2).mean(dim=-1)
                loss_bc = (err2 * w_step[:, idx]).sum() / (w_step[:, idx].sum() + 1.0)

                zm = is_zero[:, idx]
                z_norm2 = (z_seq.pow(2).mean(dim=-1) * zm).sum() / (zm.sum() + 1.0)
                z_diff2 = ((z_seq[1:] - z_seq[:-1]).pow(2).mean(dim=-1) * zm[1:]).sum() / (zm[1:].sum() + 1.0)
                loss_h0 = 0.08 * z_norm2 + 0.15 * z_diff2

                v_pred = ac.vel_head(z_seq)
                loss_vel = ((v_pred - vel_all[:, idx]).pow(2).mean(dim=-1) * val_all[:, idx]).sum() / (val_all[:, idx].sum() + 1.0)

                loss = loss_bc + loss_h0 + 0.05 * loss_vel
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

                tot_bc += float(loss_bc.item())
                tot_h0 += float(loss_h0.item())
                tot_vel += float(loss_vel.item())
        sched.step()

        if rd % 4 == 0 or rd == 1 or rd == n_rounds:
            n_mb = 4 * (n_total // bs)
            print(
                f"rd={rd:02d}/{n_rounds} beta={beta:.2f} "
                f"bc={tot_bc/n_mb:.5f} h0={tot_h0/n_mb:.5f} vel={tot_vel/n_mb:.5f} "
                f"fells={int(fell_sum)} t={time.time()-t0:.1f}s",
                flush=True,
            )

    ckpt_loc = OUT_LOCAL / "ckpt_v19_p1_flat_bc.pt"
    onnx_loc = OUT_LOCAL / "policy_v19_p1_flat_bc.onnx"
    torch.save(ac.state_dict(), ckpt_loc)
    export_v19_onnx(ac.actor_net, onnx_loc)
    shutil.copy2(ckpt_loc, OUT_DRIVE / ckpt_loc.name)
    shutil.copy2(onnx_loc, OUT_DRIVE / onnx_loc.name)
    print(f"[V19-P1] DONE in {time.time()-t0:.1f}s -> {onnx_loc} ({onnx_loc.stat().st_size} bytes) synced to Drive!", flush=True)


if __name__ == "__main__":
    main()
