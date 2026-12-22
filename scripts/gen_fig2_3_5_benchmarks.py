#!/usr/bin/env python3
"""
Generate 3 publication-quality benchmark figures (1000 Hz CPU MuJoCo) comparing Official policy.onnx vs V19 Final:
  1. assets/vel_tracking_sweep.png        : 3-axis warm-start avg velocity vs target velocity (0-0.1 & Mid/High official range)
  2. assets/step_response_005_1s_window.png: 0.05 step command 1.0s sliding-window mean velocity vs time (vx, vy+-, wz+-)
  3. assets/official_metrics_bar_comparison.png: Official bounty metrics grouped bar comparison (Thermal t2, Track +Y, Equivariance/Smoothness, Obstacles)
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_PATH = Path("/mnt/c/Windows/Fonts/msyh.ttc")
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    FONT_NAME = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    plt.rcParams["font.sans-serif"] = [FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import os as _os
SCRIPTS = Path(__file__).resolve().parent
PKG_ROOT = SCRIPTS.parent
BUNDLE = PKG_ROOT
_SDK_CANDIDATES = [
    Path(_os.environ["V19_SDK_S10"]) if "V19_SDK_S10" in _os.environ else None,
    SCRIPTS / "sdk_deploy/src/S10_sdk_deploy",
    PKG_ROOT.parent / "s10_v19_lowspeed_bundle/scripts/sdk_deploy/src/S10_sdk_deploy",
]
SDK_S10 = next((p for p in _SDK_CANDIDATES if p is not None and p.exists()), SCRIPTS / "sdk_deploy/src/S10_sdk_deploy")

sys.path.insert(0, str(SCRIPTS))

from audit_v17_7gates import (
    S10_XML, S10_TRACK_XML, DOF_DEFAULT_ROBOT, ACTION_SCALE_ROBOT,
    KP_BASE, KD_BASE, IS_WHEEL, TAU_LIM, ROBOT2POLICY, POLICY2ROBOT,
    WHEEL_RADIUS, _qri
)
from audit_v19_gru_multiterrain import D3_XML, WHEEL_BODIES

OFFICIAL_ONNX = SDK_S10 / "policy/policy.onnx"


class PolicyRunner:
    def __init__(self, onnx_path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.ins = self.sess.get_inputs()
        self.is_rec = len(self.ins) >= 2
        self.h_dim = int(self.ins[1].shape[2]) if self.is_rec else 0
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, self.h_dim), dtype=np.float32) if self.is_rec else None
        self.last_act = np.zeros(16, dtype=np.float32)

    def act(self, d, cmd_arr):
        q = d.qpos[3:7]
        grav = _qri(q, np.array([0.0, 0.0, -1.0]))
        omega = d.qvel[3:6] * 0.25
        qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]
        qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
        dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
        obs = np.concatenate([omega, grav, cmd_arr, qp, dqp, self.last_act]).astype(np.float32)
        if self.is_rec:
            out_a, self.h = self.sess.run(None, {self.ins[0].name: obs.reshape(1, 57), self.ins[1].name: self.h})
            act_p = out_a[0]
        else:
            act_p = self.sess.run(None, {self.ins[0].name: obs.reshape(1, 57)})[0][0]
        self.last_act = act_p.copy()
        return act_p


def step_1000hz(m, d, act_p):
    act_r = np.clip(act_p, -10.0, 10.0)[POLICY2ROBOT]
    tgt = DOF_DEFAULT_ROBOT + act_r * ACTION_SCALE_ROBOT
    t2_sum = 0.0
    for _ in range(20):
        tau = np.where(
            IS_WHEEL,
            KD_BASE * (act_r * ACTION_SCALE_ROBOT - d.qvel[6:22]),
            KP_BASE * (tgt - d.qpos[7:23]) - KD_BASE * d.qvel[6:22],
        )
        tau = np.clip(tau, -TAU_LIM, TAU_LIM)
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        t2_sum += float(np.sum(tau * tau)) / 20.0
    return t2_sum


def run_warmstart_sweep(runner: PolicyRunner, m: mujoco.MjModel, axis: int, targets: list[float],
                        warmup_s: float = 2.0, eval_s: float = 4.0) -> list[float]:
    """Warm-started velocity sweep: reset once at 0, smoothly ramp/step through targets sequentially
    so GRU/robot carries natural warm-start state at each target velocity."""
    d = mujoco.MjData(m)
    d.qpos[0:3] = [0.0, 0.0, 0.43]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m, d)
    runner.reset()

    # Initial 1.0s standing settle
    cmd0 = np.zeros(3, dtype=np.float32)
    for _ in range(50):
        step_1000hz(m, d, runner.act(d, cmd0))

    means = []
    n_warm = int(warmup_s * 50)
    n_eval = int(eval_s * 50)
    for tgt in targets:
        cmd = np.zeros(3, dtype=np.float32)
        cmd[axis] = tgt
        vs = []
        for k in range(n_warm + n_eval):
            step_1000hz(m, d, runner.act(d, cmd))
            if k >= n_warm:
                vb = _qri(d.qpos[3:7], d.qvel[0:3])
                v_ax = float(vb[0]) if axis == 0 else (float(vb[1]) if axis == 1 else float(d.qvel[5]))
                vs.append(v_ax)
        means.append(float(np.mean(vs)))
    return means


def run_step_response(runner: PolicyRunner, m: mujoco.MjModel, axis: int, val: float,
                      t_pre: float = 1.5, t_step: float = 8.0, t_post: float = 2.5):
    """Exact 1000 Hz step response: 0 -> val -> 0, returning (t_arr, v_inst, v_win1s, t_first_step)."""
    d = mujoco.MjData(m)
    d.qpos[0:3] = [0.0, 0.0, 0.43]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m, d)
    wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]
    runner.reset()

    tot_s = t_pre + t_step + t_post
    n_steps = int(tot_s * 50)
    ts, v_inst, cmds = [], [], []
    t_first = None
    for k in range(n_steps):
        t = k * 0.02
        cmd = np.zeros(3, dtype=np.float32)
        if t_pre <= t < (t_pre + t_step):
            cmd[axis] = val
        step_1000hz(m, d, runner.act(d, cmd))
        vb = _qri(d.qpos[3:7], d.qvel[0:3])
        va = float(vb[0]) if axis == 0 else (float(vb[1]) if axis == 1 else float(d.qvel[5]))
        ts.append(t)
        v_inst.append(va)
        cmds.append(float(cmd[axis]))
        if t >= t_pre and t < t_pre + t_step and t_first is None:
            max_clr = max(float(d.xpos[w][2] - WHEEL_RADIUS) for w in wids)
            if max_clr > 0.015:
                t_first = t - t_pre

    ts = np.array(ts)
    v_inst = np.array(v_inst)
    cmds = np.array(cmds)
    # Causal 1.0s (50-step) sliding-window mean velocity
    v_win = np.zeros_like(v_inst)
    csum = np.cumsum(np.insert(v_inst, 0, 0.0))
    for i in range(len(v_inst)):
        j0 = max(0, i - 49)
        v_win[i] = (csum[i + 1] - csum[j0]) / (i - j0 + 1)
    return ts, v_inst, v_win, cmds, t_first


def eval_bar_metrics(runner: PolicyRunner, is_v19: bool):
    """Run exact 1000 Hz CPU benchmarks for the official-metrics grouped bar chart."""
    m_flat = mujoco.MjModel.from_xml_path(str(S10_XML)); m_flat.opt.timestep = 0.001
    m_trk = mujoco.MjModel.from_xml_path(str(S10_TRACK_XML)); m_trk.opt.timestep = 0.001

    def run_flat_case(cmd, dur=8.0):
        d = mujoco.MjData(m_flat)
        d.qpos[0:3] = [0, 0, 0.43]; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:23] = DOF_DEFAULT_ROBOT
        mujoco.mj_forward(m_flat, d); runner.reset()
        cmd_arr = np.array(cmd, dtype=np.float32)
        t2s, vs = [], []
        for k in range(int(dur * 50)):
            t2 = step_1000hz(m_flat, d, runner.act(d, cmd_arr))
            if k >= 50:
                vb = _qri(d.qpos[3:7], d.qvel[0:3])
                vs.append([vb[0], vb[1], d.qvel[5]])
                t2s.append(t2)
        return np.mean(vs, axis=0), float(np.mean(t2s))

    res = {}
    for nm, cmd, dur in [
        ("zero", [0, 0, 0], 8.0),
        ("vx005", [0.05, 0, 0], 8.0),
        ("vy005", [0, 0.05, 0], 9.0),
        ("wz005", [0, 0, 0.05], 9.0),
        ("vx100", [1.0, 0, 0], 6.0),
        ("vy050", [0, 0.50, 0], 6.0),
        ("wz100", [0, 0, 1.00], 6.0),
    ]:
        vm, t2 = run_flat_case(cmd, dur)
        res[nm] = {"v": vm.tolist(), "t2": t2}

    # Official Obstacle Track +Y (vx=+0.80, 14.5s) + ramp LR_asym (4.8-8.6s)
    d = mujoco.MjData(m_trk)
    d.qpos[0:3] = [0.0, -1.72, 0.405]
    d.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m_trk, d); runner.reset()
    cmd_t = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    t2_trk, lr_asyms = [], []
    for k in range(int(14.5 * 50)):
        t2 = step_1000hz(m_trk, d, runner.act(d, cmd_t))
        t = k * 0.02
        if k >= 50:
            t2_trk.append(t2)
        if 4.8 <= t <= 8.6:
            q = d.qpos[7:23] - DOF_DEFAULT_ROBOT
            asym = (abs(q[0] + q[4]) + abs(q[8] + q[12]) + abs(q[1] - q[5]) + abs(q[9] - q[13]) + abs(q[2] - q[6]) + abs(q[10] - q[14])) / 6.0
            lr_asyms.append(asym)
    res["track"] = {
        "dy": float(d.qpos[1] - (-1.72)),
        "t2": float(np.mean(t2_trk)),
        "lr_asym": float(np.mean(lr_asyms)),
    }
    return res


def plot_vel_tracking(off_data, v19_data, label_v19: str, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=210)
    fig.patch.set_facecolor("#FFFFFF")

    specs = [
        # Row 0: Low speed 0 - 0.10
        (0, 0, "low_vx", "低速段 X 轴 (0 ~ 0.10 m/s)", "目标速度 vx_cmd (m/s)", "实测平均速度 vx (m/s)", 0.05),
        (0, 1, "low_vy", "低速段 Y 轴 (0 ~ 0.10 m/s)", "目标速度 vy_cmd (m/s)", "实测平均速度 vy (m/s)", 0.05),
        (0, 2, "low_wz", "低速段 Yaw 轴 (0 ~ 0.10 rad/s)", "目标角速度 wz_cmd (rad/s)", "实测平均角速度 wz (rad/s)", 0.05),
        # Row 1: Mid/High speed aligned with Official S10 limits
        (1, 0, "hi_vx", "中高速段 X 轴 (0 ~ 1.5 m/s)", "目标速度 vx_cmd (m/s)", "实测平均速度 vx (m/s)", 0.80),
        (1, 1, "hi_vy", "中高速段 Y 轴 (0 ~ 0.6 m/s)", "目标速度 vy_cmd (m/s)", "实测平均速度 vy (m/s)", 0.50),
        (1, 2, "hi_wz", "中高速段 Yaw 轴 (0 ~ 1.5 rad/s)", "目标角速度 wz_cmd (rad/s)", "实测平均角速度 wz (rad/s)", 1.00),
    ]
    for r, c, key, title, xl, yl, ref_x in specs:
        ax = axes[r, c]
        xs = np.array(v19_data[key]["cmd"])
        y_off = np.array(off_data[key]["val"])
        y_v19 = np.array(v19_data[key]["val"])

        ax.plot(xs, xs, "--", color="#94A3B8", lw=1.4, label="理想跟踪 (y = x)")
        ax.plot(xs, y_off, "o-", color="#EF4444", lw=2.0, ms=5.5, alpha=0.85, label="官方原厂 policy.onnx")
        ax.plot(xs, y_v19, "s-", color="#0F766E", lw=2.4, ms=6.0, label=f"本方案 {label_v19}")

        if r == 0:
            ax.axvline(0.05, color="#F59E0B", ls=":", lw=1.6, alpha=0.9)
            idx05 = int(np.argmin(np.abs(xs - 0.05)))
            ax.annotate(
                f"0.05 实测:\nV19={y_v19[idx05]:+.3f}\n原厂={y_off[idx05]:+.3f}",
                xy=(0.05, y_v19[idx05]),
                xytext=(0.054, max(y_v19[idx05] * 0.52, 0.015) if c > 0 else 0.018),
                fontsize=8.2, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1),
            )
            ax.set_xlim(-0.005, 0.106)
            ax.set_ylim(-0.022, max(0.115, float(np.max(y_v19)) * 1.12))
        else:
            ax.set_xlim(-0.03 * xs[-1], xs[-1] * 1.05)
            ax.set_ylim(-0.05 * xs[-1], max(xs[-1], float(np.max(y_v19)), float(np.max(y_off))) * 1.08)

        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=7)
        ax.set_xlabel(xl, fontsize=9.2, color="#334155")
        ax.set_ylabel(yl, fontsize=9.2, color="#334155")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if r == 0 and c == 0:
            ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    fig.suptitle(f"三轴热启动速度跟踪曲线：原厂 vs {label_v19}",
                 fontsize=14.2, fontweight="bold", color="#0F172A", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955], w_pad=2.2)
    fig.savefig(out_path, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def plot_step_response(step_data, label_v19: str, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=210)
    fig.patch.set_facecolor("#FFFFFF")

    configs = [
        (0, "vx+", "X 轴阶跃指令 (0 → +0.05 → 0 m/s)", "1s 滑窗平均 vx (m/s)", +0.05, None),
        (1, "vy+", "Y 轴阶跃指令 (0 → ±0.05 → 0 m/s)", "1s 滑窗平均 vy (m/s)", +0.05, "vy-"),
        (2, "wz+", "Yaw 轴阶跃指令 (0 → ±0.05 → 0 rad/s)", "1s 滑窗平均 wz (rad/s)", +0.05, "wz-"),
    ]
    for idx, k_pos, title, yl, tgt, k_neg in configs:
        ax = axes[idx]
        d_off = step_data["off"][k_pos]
        d_v19 = step_data["v19"][k_pos]
        ts = d_v19["t"]

        ax.axvspan(1.5, 9.5, color="#FEF3C7", alpha=0.35, label="0.05 阶跃指令区间 (1.5~9.5s)")
        ax.plot(ts, d_v19["cmd"], "--", color="#64748B", lw=1.4, label="目标阶跃指令 (+0.05)")
        ax.plot(ts, d_off["v_win"], "-", color="#EF4444", lw=2.0, alpha=0.85, label="原厂 policy.onnx (+0.05)")
        ax.plot(ts, d_v19["v_win"], "-", color="#0F766E", lw=2.5, label=f"{label_v19} (+0.05)")

        if k_neg is not None:
            d_v19_n = step_data["v19"][k_neg]
            ax.plot(ts, d_v19_n["cmd"], "--", color="#94A3B8", lw=1.1)
            ax.plot(ts, d_v19_n["v_win"], "-", color="#2563EB", lw=2.1, alpha=0.90, label=f"{label_v19} (-0.05)")

        # Steady-state & first-step annotation
        m_ss = (ts >= 4.0) & (ts <= 9.5)
        v_ss = float(np.mean(d_v19["v_win"][m_ss]))
        v_off_ss = float(np.mean(d_off["v_win"][m_ss]))
        t1 = d_v19["t1"]
        t1_s = f"首步 t1={t1:.2f}s" if t1 is not None else "纯轮滑 (0 抬腿)"
        note = f"V19 稳态: {v_ss:+.3f}\n{t1_s}\n原厂稳态: {v_off_ss:+.3f}"
        ax.text(0.98, 0.04, note,
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.2, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#0F766E", alpha=0.94))

        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=7)
        ax.set_xlabel("时间 t (s)", fontsize=9.3, color="#334155")
        ax.set_ylabel(yl, fontsize=9.3, color="#334155")
        ax.set_xlim(0.0, 12.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.90)

    fig.suptitle("0.05 阶跃指令 1.0 s 滑窗速度响应",
                 fontsize=13.8, fontweight="bold", color="#0F172A", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def plot_official_bars(bar_off, bar_v19, extra_stats, label_v19: str, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), dpi=210)
    fig.patch.set_facecolor("#FFFFFF")
    c_off, c_v19 = "#E11D48", "#0F766E"

    # (A) Thermal copper-loss proxy t2 = sum(tau^2) across 6 scenarios
    ax = axes[0, 0]
    cats = ["静站\nZero", "低速 X\n0.05", "低速 Y\n0.05", "低速 Yaw\n0.05", "高速 X\n1.00", "官方障碍赛道\nTrack +Y"]
    v_o = [bar_off["zero"]["t2"], bar_off["vx005"]["t2"], bar_off["vy005"]["t2"],
           bar_off["wz005"]["t2"], bar_off["vx100"]["t2"], bar_off["track"]["t2"]]
    v_n = [bar_v19["zero"]["t2"], bar_v19["vx005"]["t2"], bar_v19["vy005"]["t2"],
           bar_v19["wz005"]["t2"], bar_v19["vx100"]["t2"], bar_v19["track"]["t2"]]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w / 2, v_o, w, color=c_off, alpha=0.85, label="官方原厂 policy.onnx")
    b2 = ax.bar(x + w / 2, v_n, w, color=c_v19, alpha=0.92, label=f"本方案 {label_v19}")
    for i, (vo, vn) in enumerate(zip(v_o, v_n)):
        pct = (vn - vo) / vo * 100.0
        ax.text(x[i] - w / 2, vo + 6, f"{vo:.0f}", ha="center", va="bottom", fontsize=8.0, color="#9F1239", fontweight="bold")
        ax.text(x[i] + w / 2, vn + 6, f"{vn:.0f}\n({pct:+.0f}%)", ha="center", va="bottom", fontsize=7.8, color="#065F46", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("关节力矩平方和 t2 = Στ² (越低越凉)", fontsize=9.2)
    ax.set_title("(a) 关节发热代理指标 t2 对比", fontsize=11.0, fontweight="bold")
    ax.set_ylim(0, max(v_o) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5)

    # (B) Low-speed 0.05 3-axis tracking accuracy
    ax = axes[0, 1]
    cats_v = ["vx=+0.05\n(m/s)", "vy=+0.05\n(m/s)", "wz=+0.05\n(rad/s)"]
    vo_v = [bar_off["vx005"]["v"][0], bar_off["vy005"]["v"][1], bar_off["wz005"]["v"][2]]
    vn_v = [bar_v19["vx005"]["v"][0], bar_v19["vy005"]["v"][1], bar_v19["wz005"]["v"][2]]
    x = np.arange(3)
    ax.axhline(0.05, color="#F59E0B", ls="--", lw=1.8, label="悬赏目标值 (+0.050)")
    ax.axhline(0.0, color="#64748B", lw=0.9)
    ax.bar(x - w / 2, vo_v, w, color=c_off, alpha=0.85, label="官方原厂")
    ax.bar(x + w / 2, vn_v, w, color=c_v19, alpha=0.92, label=f"本方案 {label_v19}")
    for i, (vo, vn) in enumerate(zip(vo_v, vn_v)):
        ax.text(x[i] - w / 2, vo + (0.002 if vo >= 0 else -0.0055), f"{vo:+.3f}", ha="center", va="bottom", fontsize=8.5, color="#9F1239", fontweight="bold")
        ax.text(x[i] + w / 2, vn + 0.002, f"{vn:+.3f}", ha="center", va="bottom", fontsize=8.8, color="#065F46", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats_v, fontsize=9.2)
    ax.set_ylabel("稳态平均速度 / 角速度", fontsize=9.2)
    ax.set_title("(b) 单轴 0.05 低速响应对比", fontsize=11.0, fontweight="bold")
    ax.set_ylim(-0.015, 0.092)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # (C) Low-speed parasitic drift of V19 only (no Official comparison since Official is in deadzone)
    ax = axes[1, 0]
    cats_l = ["静站\nZero", "低速 X\n0.05", "低速 Y\n0.05", "低速 Yaw\n0.05"]
    v_lin = [
        math.hypot(bar_v19["zero"]["v"][0], bar_v19["zero"]["v"][1]) * 1000.0,
        abs(bar_v19["vx005"]["v"][1]) * 1000.0,
        abs(bar_v19["vy005"]["v"][0]) * 1000.0,
        math.hypot(bar_v19["wz005"]["v"][0], bar_v19["wz005"]["v"][1]) * 1000.0,
    ]
    rad2deg = 180.0 / math.pi
    v_yaw = [
        abs(bar_v19["zero"]["v"][2]) * rad2deg,
        abs(bar_v19["vx005"]["v"][2]) * rad2deg,
        abs(bar_v19["vy005"]["v"][2]) * rad2deg,
        None,  # wz is commanded axis
    ]
    x = np.arange(len(cats_l))
    c_yaw = "#D97706"
    # Draw linear bars (centered for wz005 which has no parasitic yaw bar)
    x_lin = [x[0] - w / 2, x[1] - w / 2, x[2] - w / 2, x[3]]
    b_lin = ax.bar(x_lin, v_lin, w, color=c_v19, alpha=0.90, label="寄生平移 (mm/s, 左轴)")
    for xi, vl in zip(x_lin, v_lin):
        ax.text(xi, vl + 0.22, f"{vl:.1f}", ha="center", va="bottom", fontsize=8.4, color="#065F46", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats_l, fontsize=8.8)
    ax.set_ylabel("寄生平移线速度 (mm/s, 越低越好)", fontsize=9.2, color="#065F46")
    ax.set_ylim(0, max(v_lin) * 1.32)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.spines["top"].set_visible(False)

    ax_r = ax.twinx()
    x_yaw = [x[0] + w / 2, x[1] + w / 2, x[2] + w / 2]
    y_yaw = [v_yaw[0], v_yaw[1], v_yaw[2]]
    b_yaw = ax_r.bar(x_yaw, y_yaw, w, color=c_yaw, alpha=0.85, label="寄生偏航 |ωz| (°/s, 右轴)")
    for xi, vy_val in zip(x_yaw, y_yaw):
        ax_r.text(xi, vy_val + 0.02, f"{vy_val:.2f}°/s", ha="center", va="bottom", fontsize=8.2, color="#B45309", fontweight="bold")
    ax_r.set_ylabel("寄生偏航角速度 |ωz| (°/s, 越低越好)", fontsize=9.2, color="#B45309")
    ax_r.set_ylim(0, max(y_yaw) * 1.35)
    ax_r.spines["top"].set_visible(False)
    ax.set_title("(c) 低速寄生漂移（本方案 V19）", fontsize=11.0, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # (D) High-speed parasitic drift: Official vs V19 (left axis: linear mm/s; right axis: yaw deg/s)
    ax = axes[1, 1]
    cats_h = ["高速 X 1.0\n平移 |vy|", "高速 Y 0.5\n平移 |vx|", "高速 Yaw 1.0\n平移 XY", "高速 X 1.0\n偏航 |ωz|", "高速 Y 0.5\n偏航 |ωz|"]
    vo_hl = [
        abs(bar_off["vx100"]["v"][1]) * 1000.0,
        abs(bar_off["vy050"]["v"][0]) * 1000.0,
        math.hypot(bar_off["wz100"]["v"][0], bar_off["wz100"]["v"][1]) * 1000.0,
    ]
    vn_hl = [
        abs(bar_v19["vx100"]["v"][1]) * 1000.0,
        abs(bar_v19["vy050"]["v"][0]) * 1000.0,
        math.hypot(bar_v19["wz100"]["v"][0], bar_v19["wz100"]["v"][1]) * 1000.0,
    ]
    vo_hy = [abs(bar_off["vx100"]["v"][2]) * rad2deg, abs(bar_off["vy050"]["v"][2]) * rad2deg]
    vn_hy = [abs(bar_v19["vx100"]["v"][2]) * rad2deg, abs(bar_v19["vy050"]["v"][2]) * rad2deg]

    xh = np.arange(5)
    ax.bar(xh[:3] - w / 2, vo_hl, w, color=c_off, alpha=0.85, label="官方原厂")
    ax.bar(xh[:3] + w / 2, vn_hl, w, color=c_v19, alpha=0.92, label=f"本方案 {label_v19}")
    for i, (vo, vn) in enumerate(zip(vo_hl, vn_hl)):
        ax.text(xh[i] - w / 2, vo + 2.5, f"{vo:.1f}", ha="center", va="bottom", fontsize=8.0, color="#9F1239", fontweight="bold")
        ax.text(xh[i] + w / 2, vn + 2.5, f"{vn:.1f}", ha="center", va="bottom", fontsize=8.0, color="#065F46", fontweight="bold")
    ax.axvline(2.5, color="#94A3B8", ls=":", lw=1.2)
    ax.set_xticks(xh); ax.set_xticklabels(cats_h, fontsize=8.2)
    ax.set_ylabel("寄生平移线速度 (mm/s, 左3组)", fontsize=9.0, color="#0F172A")
    ax.set_ylim(0, max(max(vo_hl), max(vn_hl)) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.spines["top"].set_visible(False)

    ax_r2 = ax.twinx()
    ax_r2.bar(xh[3:] - w / 2, vo_hy, w, color=c_off, alpha=0.85)
    ax_r2.bar(xh[3:] + w / 2, vn_hy, w, color=c_v19, alpha=0.92)
    for j, (vo, vn) in enumerate(zip(vo_hy, vn_hy)):
        idx = 3 + j
        ax_r2.text(xh[idx] - w / 2, vo + 0.018, f"{vo:.2f}°/s", ha="center", va="bottom", fontsize=8.0, color="#9F1239", fontweight="bold")
        pct_s = f"\n({(vn - vo) / vo * 100.0:+.0f}%)" if j == 0 else ""
        ax_r2.text(xh[idx] + w / 2, vn + 0.018, f"{vn:.2f}°/s{pct_s}", ha="center", va="bottom", fontsize=8.0, color="#065F46", fontweight="bold")
    ax_r2.set_ylabel("寄生偏航角速度 |ωz| (°/s, 右2组)", fontsize=9.0, color="#0F172A")
    ax_r2.set_ylim(0, max(max(vo_hy), max(vn_hy)) * 1.32)
    ax_r2.spines["top"].set_visible(False)
    ax.set_title("(d) 高速寄生漂移对比（原厂 vs V19）", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    fig.suptitle(f"核心指标综合对比：原厂 vs {label_v19}",
                 fontsize=14.2, fontweight="bold", color="#0F172A", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955], w_pad=2.2)
    fig.savefig(out_path, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def main():
    v19_onnx = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    label_v19 = sys.argv[3] if len(sys.argv) > 3 else v19_onnx.stem
    step_t_str = sys.argv[4] if len(sys.argv) > 4 else "PASS"
    out_dir.mkdir(parents=True, exist_ok=True)

    m_flat = mujoco.MjModel.from_xml_path(str(S10_XML)); m_flat.opt.timestep = 0.001
    r_off = PolicyRunner(OFFICIAL_ONNX)
    r_v19 = PolicyRunner(v19_onnx)

    # 1. Warm-start velocity sweeps (0-0.1 & Mid/High aligned with Official)
    sweeps = {
        "low_vx": (0, [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10], 1.5, 3.5),
        "low_vy": (1, [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10], 2.0, 4.0),
        "low_wz": (2, [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10], 2.0, 4.0),
        "hi_vx":  (0, [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], 1.2, 2.5),
        "hi_vy":  (1, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 1.5, 2.5),
        "hi_wz":  (2, [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], 1.5, 2.5),
    }
    off_sw, v19_sw = {}, {}
    for k, (ax, tgts, ws, es) in sweeps.items():
        print(f"[SWEEP] {k} ({len(tgts)} pts)...", flush=True)
        off_sw[k] = {"cmd": tgts, "val": run_warmstart_sweep(r_off, m_flat, ax, tgts, ws, es)}
        v19_sw[k] = {"cmd": tgts, "val": run_warmstart_sweep(r_v19, m_flat, ax, tgts, ws, es)}
    plot_vel_tracking(off_sw, v19_sw, label_v19, out_dir / "vel_tracking_sweep.png")

    # 2. 0.05 Step Response (1.0s sliding window)
    step_data = {"off": {}, "v19": {}}
    for nm, ax, val in [("vx+", 0, +0.05), ("vy+", 1, +0.05), ("vy-", 1, -0.05), ("wz+", 2, +0.05), ("wz-", 2, -0.05)]:
        print(f"[STEP 0.05] {nm}...", flush=True)
        if "+" in nm:
            t, vi, vw, cm, t1 = run_step_response(r_off, m_flat, ax, val)
            step_data["off"][nm] = {"t": t, "v_win": vw, "cmd": cm, "t1": t1}
        t, vi, vw, cm, t1 = run_step_response(r_v19, m_flat, ax, val)
        step_data["v19"][nm] = {"t": t, "v_win": vw, "cmd": cm, "t1": t1}
    plot_step_response(step_data, label_v19, out_dir / "step_response_005_1s_window.png")

    # 3. Official metrics grouped bar chart
    print("[BAR METRICS] Evaluating Official vs V19...", flush=True)
    bar_off = eval_bar_metrics(r_off, False)
    bar_v19 = eval_bar_metrics(r_v19, True)
    plot_official_bars(bar_off, bar_v19, {"step_t": step_t_str, "lat_ms": "0.12ms"},
                       label_v19, out_dir / "official_metrics_bar_comparison.png")

    summary = {"off_sweep": off_sw, "v19_sweep": v19_sw, "bar_off": bar_off, "bar_v19": bar_v19}
    (out_dir / "benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ALL BENCHMARK FIGURES DONE!", flush=True)


if __name__ == "__main__":
    main()
