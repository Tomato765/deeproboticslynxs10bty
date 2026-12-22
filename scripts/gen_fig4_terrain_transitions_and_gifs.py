#!/usr/bin/env python3
"""
Generate 3 Terrain-Transition Analysis Figures (PNG) + Synchronized 1.0x Real-Time Composite GIFs:
  1. Flat -> Standard Biarc45 Small Wave (D/5, 18.9 mm) -> Flat : terrain_trans_d5.{png,gif}
  2. Flat -> Standard Biarc45 Large Wave (D/3, 54.0 mm) -> Flat : terrain_trans_d3.{png,gif}
  3. Flat -> 4 cm Vertical Step Block (Held-Out) -> Flat        : terrain_trans_step4cm.{png,gif}

Upgrades:
  - Uses EXACT C1-continuous standard `biarc45` heightfield (.bin) with `MatPlane` checkerboard texture
    identical to `S10_corrugated_d5_45.xml` / `S10_corrugated_d3_45.xml`, verified by MuJoCo mj_ray!
  - Smooth 1.0x REAL-TIME GIF playback (10 Hz capture -> duration=100ms = 10 fps = exact 1.0x speed!).
"""
import math
import struct
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mujoco
from PIL import Image, ImageDraw, ImageFont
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
    S10_XML, DOF_DEFAULT_ROBOT, ACTION_SCALE_ROBOT,
    KP_BASE, KD_BASE, IS_WHEEL, TAU_LIM, ROBOT2POLICY, POLICY2ROBOT,
    WHEEL_RADIUS, _qri
)
from audit_v19_gru_multiterrain import D5_XML, WHEEL_BODIES
from train_s10_v19_p2f_equiv_gru import FULL_H
from train_s10_v19_p3r16_footh_action_ppo import P3r16V19AC
from train_s10_v19_p3r23_film_ytrack_ppo import load_v19_ac


def biarc45_params(H: float):
    theta = math.radians(45.0)
    R = H / (2.0 * (1.0 - math.cos(theta)))
    qP = R * math.sin(theta)
    P = 4.0 * qP
    return R, qP, P


def biarc45_strip_h_and_sec(y: float, H: float, y0: float, y1: float):
    """Exact C1-continuous standard biarc45 wave inside [y0, y1], starting & ending at exact trough (h=0, dh/dy=0)."""
    if H <= 0.0 or y <= y0 or y >= y1:
        return 0.0, 1.0
    R, qP, P = biarc45_params(H)
    # Shift phase by +2*qP so u=2*qP (exact trough h=0, slope=0) sits at y=y0 AND y=y1=y0+n*P!
    u = ((y - y0) + 2.0 * qP) % P
    if u <= qP:
        h = (H - R) + math.sqrt(max(0.0, R * R - u * u)); dy = u
    elif u <= 3.0 * qP:
        dy = u - 2.0 * qP; h = R - math.sqrt(max(0.0, R * R - dy * dy))
    else:
        dy = u - P; h = (H - R) + math.sqrt(max(0.0, R * R - dy * dy))
    denom = math.sqrt(max((0.65 * R) ** 2, R * R - dy * dy))
    return max(0.0, h), min(1.45, max(1.0, R / denom))


def build_biarc45_strip_xml(out_xml: Path, H: float, y_start: float, n_cycles: int, tag: str):
    """Build exact Flat -> Standard Biarc45 Wave (n_cycles) -> Flat hfield XML from S10_corrugated_d5_45.xml template."""
    _, _, P = biarc45_params(H)
    y0 = y_start
    y1 = y_start + n_cycles * P

    # High-resolution hfield covering x in [-2.5, +2.5], y in [-1.5, +2.5] (center y_c = +0.5, radius_y = 2.0)
    rx, ry = 2.5, 2.0
    yc_hf = 0.5
    nrow, ncol = 1601, 41  # dy = 4.0 / 1600 = 2.5 mm ultra-crisp resolution!
    ys = np.linspace(yc_hf - ry, yc_hf + ry, nrow)
    h_1d = np.array([biarc45_strip_h_and_sec(float(yy), H, y0, y1)[0] for yy in ys], dtype=np.float32)
    h_norm = np.clip(h_1d / H, 0.0, 1.0)
    # Ensure exact [0.0, 1.0] bounds so MuJoCo's auto-normalization keeps exact z = H!
    h_norm[0] = 0.0
    if h_norm.max() > 0:
        h_norm = h_norm / float(h_norm.max())
    grid = np.repeat(h_norm[:, None], ncol, axis=1).astype(np.float32)

    bin_path = out_xml.parent / f"trans_biarc45_{tag}.bin"
    with open(bin_path, "wb") as f:
        f.write(struct.pack("ii", nrow, ncol))
        f.write(grid.tobytes())

    # Use S10_corrugated_d5_45.xml as template (already uses hfield floor + MatPlane checkerboard!)
    txt = D5_XML.read_text(encoding="utf-8")
    mesh_dir = (S10_XML.parent / "../meshes").resolve()
    txt = txt.replace('meshdir="sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/meshes/"', f'meshdir="{mesh_dir}/"')
    txt = txt.replace(
        '<hfield name="corr_hf" file="corrugated_biarc_d5_45.bin" size="3.0 3.0 0.018940 0.05"/>',
        f'<hfield name="corr_hf" file="{bin_path}" size="{rx:.4f} {ry:.4f} {H:.6f} 0.05"/>',
    )
    txt = txt.replace(
        '<geom name="floor" type="hfield" hfield="corr_hf" pos="0 0 0"',
        f'<geom name="floor" type="hfield" hfield="corr_hf" pos="0 {yc_hf:.4f} 0"',
    )
    # Add subtle colored side boundary marker strips outside wheel track (contype=0, visual only!) for clear zone visibility
    markers = (
        f'    <geom name="m_start_{tag}" type="box" pos="0 {y0:.4f} 0.001" size="2.4 0.008 0.001" contype="0" conaffinity="0" rgba="0.95 0.62 0.08 0.90"/>\n'
        f'    <geom name="m_end_{tag}" type="box" pos="0 {y1:.4f} 0.001" size="2.4 0.008 0.001" contype="0" conaffinity="0" rgba="0.06 0.72 0.50 0.90"/>\n'
        f'  </worldbody>'
    )
    txt = txt.replace("</worldbody>", markers, 1)
    out_xml.write_text(txt, encoding="utf-8")

    # Verify exact heightfield geometry via MuJoCo mj_ray!
    m_chk = mujoco.MjModel.from_xml_path(str(out_xml))
    d_chk = mujoco.MjData(m_chk)
    mujoco.mj_forward(m_chk, d_chk)
    geomid = np.array([-1], dtype=np.int32)
    y_crest = y0 + 0.5 * P
    dist_flat = mujoco.mj_ray(m_chk, d_chk, np.array([1.5, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    dist_crest = mujoco.mj_ray(m_chk, d_chk, np.array([1.5, y_crest, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    z_flat, z_crest = 1.0 - dist_flat, 1.0 - dist_crest
    assert abs(z_flat - 0.0) < 0.002, f"Expected flat z=0, got {z_flat}"
    assert abs(z_crest - H) < 0.002, f"Expected crest z={H}, got {z_crest}"
    print(f"  [Biarc45 hfield verified] {tag}: y=[{y0:.3f}, {y1:.3f}]m ({n_cycles} cycles, P={P*1000:.1f}mm) | ray z_flat={z_flat*1000:.2f}mm, z_crest={z_crest*1000:.2f}mm", flush=True)
    return y0, y1


def build_step_4cm_xml(out_xml: Path, H: float = 0.040, y0: float = 0.32, y1: float = 0.98):
    txt = S10_XML.read_text(encoding="utf-8")
    mesh_dir = (S10_XML.parent / "../meshes").resolve()
    txt = txt.replace('meshdir="../meshes/"', f'meshdir="{mesh_dir}/"').replace('meshdir="../meshes"', f'meshdir="{mesh_dir}"')
    ym = 0.5 * (y0 + y1); hy = 0.5 * (y1 - y0); hz = 0.5 * H
    block_geom = (
        f'    <geom name="step_block_4cm" type="box" pos="0 {ym:.4f} {hz:.4f}" '
        f'size="2.5 {hy:.4f} {hz:.4f}" rgba="0.86 0.46 0.16 1.0" '
        f'friction="1.0 0.005 0.0001" contype="1" conaffinity="1"/>\n'
        f'  </worldbody>'
    )
    out_xml.write_text(txt.replace("</worldbody>", block_geom, 1), encoding="utf-8")
    return y0, y1


def run_transition_scene(actor, xml_path: Path, scene_type: str, H: float, y0: float, y1: float,
                         title: str, out_png: Path, out_gif: Path, max_dur: float = 55.0, post_s: float = 5.5,
                         vy_cmd: float = 0.05):
    t_start = time.time()
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = 0.001
    m.mat_reflectance[:] = 0.0
    d = mujoco.MjData(m)
    d.qpos[0:3] = [0.0, 0.0, 0.43]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m, d)
    wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]

    ren_w, ren_h = 360, 270
    renderer = mujoco.Renderer(m, height=ren_h, width=ren_w)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 148.0 if vy_cmd >= 0.0 else 32.0
    cam.elevation = -17.0
    cam.distance = 1.58

    h = torch.zeros(1, 1, FULL_H)
    last_act = np.zeros(16, dtype=np.float32)
    cmd_arr = np.array([0.0, vy_cmd, 0.0], dtype=np.float32)

    ts, ys, clr_4, tp0s, fh_mags, als, gt_r = [], [], [], [], [], [], []
    rgb_frames, frame_indices = [], []
    exit_t, enter_t = None, None

    with torch.no_grad():
        for step in range(int(max_dur * 50)):
            t = step * 0.02
            q = d.qpos[3:7]
            grav = _qri(q, np.array([0.0, 0.0, -1.0]))
            omega = d.qvel[3:6] * 0.25
            qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]
            qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
            dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
            obs = np.concatenate([omega, grav, cmd_arr, qp, dqp, last_act]).astype(np.float32)

            act_t, h, _z, _g, al_t, tp_t, _ch, _cs, _swl, fh_t = actor.forward_step_with_aux(
                torch.from_numpy(obs).unsqueeze(0), h, detach_alpha=False
            )
            act_p = act_t.squeeze(0).numpy(); last_act = act_p.copy()

            act_r = np.clip(act_p, -10.0, 10.0)[POLICY2ROBOT]
            tgt = DOF_DEFAULT_ROBOT + act_r * ACTION_SCALE_ROBOT
            for _ in range(20):
                tau = np.where(
                    IS_WHEEL,
                    KD_BASE * (act_r * ACTION_SCALE_ROBOT - d.qvel[6:22]),
                    KP_BASE * (tgt - d.qpos[7:23]) - KD_BASE * d.qvel[6:22],
                )
                d.ctrl[:] = np.clip(tau, -TAU_LIM, TAU_LIM)
                mujoco.mj_step(m, d)

            wys = [float(d.xpos[w][1]) for w in wids]
            wzs = [float(d.xpos[w][2]) for w in wids]
            clrs, hs_g = [], []
            for wy, wz in zip(wys, wzs):
                if scene_type == "step":
                    hg = H if (y0 <= wy <= y1) else 0.0; sec = 1.0
                else:
                    hg, sec = biarc45_strip_h_and_sec(wy, H, y0, y1)
                hs_g.append(hg)
                clrs.append(max(0.0, ((wz - hg) / sec - WHEEL_RADIUS) * 1000.0))

            if vy_cmd >= 0.0:
                if enter_t is None and max(wys) >= y0: enter_t = t
                if enter_t is not None and exit_t is None and min(wys) > y1 + 0.02: exit_t = t
            else:
                if enter_t is None and min(wys) <= y1: enter_t = t
                if enter_t is not None and exit_t is None and max(wys) < y0 - 0.02: exit_t = t

            if scene_type == "step":
                gt_rough = float((max(hs_g) - min(hs_g)) / 0.054)
            else:
                in_cnt = sum(1 for wy in wys if y0 <= wy <= y1)
                gt_rough = float((in_cnt / 4.0) * (H / 0.054))

            ts.append(t); ys.append(float(d.qpos[1])); clr_4.append(clrs)
            tp0s.append(float(tp_t[0, 0]))
            fh_mags.append(float(np.max(np.abs(fh_t[0].numpy()))))
            als.append(float(al_t[0, 0])); gt_r.append(gt_rough)

            # Capture every 8 steps (0.16s/frame -> duration=160ms = exact 1.00x REAL-TIME, compact <8MB for GitHub!)
            if step % 8 == 0:
                cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) - 0.08]
                renderer.update_scene(d, camera=cam)
                rgb_frames.append(renderer.render().copy())
                frame_indices.append(step)

            if exit_t is not None and (t - exit_t) >= post_s:
                break

    renderer.close()

    ts = np.array(ts); ys = np.array(ys); clr_4 = np.array(clr_4)
    tp0s = np.array(tp0s); fh_mags = np.array(fh_mags); als = np.array(als); gt_r = np.array(gt_r)

    win = 75
    avg_lift = np.zeros(len(ts)); max_lift = np.zeros(len(ts)); al_smooth = np.zeros(len(ts))
    for i in range(len(ts)):
        j0 = max(0, i - win // 2); j1 = min(len(ts), i + win // 2 + 1)
        p95_4 = np.percentile(clr_4[j0:j1], 95, axis=0)
        avg_lift[i] = float(np.mean(p95_4)); max_lift[i] = float(np.max(p95_4))
        k0 = max(0, i - 25); k1 = min(len(ts), i + 26)
        al_smooth[i] = float(np.mean(als[k0:k1]))

    # ── 1. High-Res PNG Figure ──
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), dpi=210, sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    def shade_zones(ax):
        if enter_t is not None:
            t_end_obs = exit_t if exit_t is not None else ts[-1]
            ax.axvspan(0, enter_t, color="#EFF6FF", alpha=0.55)
            ax.axvspan(enter_t, t_end_obs, color="#FEF3C7", alpha=0.55)
            if exit_t is not None:
                ax.axvspan(exit_t, ts[-1], color="#ECFDF5", alpha=0.55)
                ax.axvline(exit_t, color="#059669", ls="--", lw=1.5)
            ax.axvline(enter_t, color="#D97706", ls="--", lw=1.5)

    ax0 = axes[0]; shade_zones(ax0)
    ax0.plot(ts, avg_lift, color="#0F766E", lw=2.6, label="四足平均抬腿高度 (1.5s 滑窗 P95 均值)")
    ax0.fill_between(ts, avg_lift, max_lift, color="#14B8A6", alpha=0.18, label="单腿最高抬腿包络 (Max-Leg P95)")
    ax0.axhline(H * 1000.0, color="#EA580C", ls=":", lw=1.6, label=f"障碍特征高度 ({H*1000:.1f} mm)")
    ax0.set_ylabel("法向抬腿高度 (mm)", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax0.set_ylim(0, max(95.0, float(np.max(max_lift)) * 1.15))
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False); ax0.spines["right"].set_visible(False)
    ax0.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#FFFFFF", framealpha=0.92)
    if enter_t is not None:
        ymax = ax0.get_ylim()[1]
        ax0.text(enter_t * 0.5, ymax * 0.93, "平地进入", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1D4ED8")
        t_mid = 0.5 * (enter_t + (exit_t if exit_t is not None else ts[-1]))
        ax0.text(t_mid, ymax * 0.93, "障碍地形区", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#B45309")
        if exit_t is not None:
            ax0.text(0.5 * (exit_t + ts[-1]), ymax * 0.93, "恢复平地", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#047857")

    ax1 = axes[1]; shade_zones(ax1)
    ax1.plot(ts, gt_r, "--", color="#94A3B8", lw=1.7, label="真实地形粗糙度参考 (GT)")
    ax1.plot(ts, tp0s, color="#DC2626", lw=2.4, label="地形预测头实时输出 tp0 (粗糙度)")
    ax1.plot(ts, fh_mags, color="#7C3AED", lw=1.9, alpha=0.88, label="足端高差预测幅值 max(|foot_h_pred|)")
    ax1.plot(ts, al_smooth, color="#2563EB", lw=2.0, ls="-.", alpha=0.85, label="自适应门控均占空比 α_avg (1s 滑窗)")
    ax1.set_xlabel(f"时间 t (s)  [横向指令 vy = {vy_cmd:+.2f} m/s]", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("预测头输出 / 门控 α_avg", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax1.set_xlim(0, ts[-1])
    ax1.set_ylim(-0.15, max(1.15, float(np.max(tp0s)) * 1.15, float(np.max(fh_mags)) * 1.12))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", framealpha=0.92, ncol=2)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_png, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED PNG: {out_png} ({out_png.stat().st_size/1024:.1f} KB, enter={enter_t}, exit={exit_t}, y_end={ys[-1]:.2f}m, dur={ts[-1]:.1f}s)", flush=True)

    # ── 2. Composite 1.0x Real-Time Animated GIF ──
    plot_w, plot_h = 360, 270
    fig_g, (ga0, ga1) = plt.subplots(2, 1, figsize=(plot_w / 100.0, plot_h / 100.0), dpi=100, sharex=True)
    fig_g.patch.set_facecolor("#FFFFFF")
    for ga in (ga0, ga1):
        shade_zones(ga); ga.grid(True, linestyle="--", alpha=0.32)
        ga.spines["top"].set_visible(False); ga.spines["right"].set_visible(False)
        ga.tick_params(labelsize=7.0)
    y0_hi = max(85.0, float(np.max(avg_lift)) * 1.20)
    y1_lo, y1_hi = -0.15, max(1.12, float(np.max(tp0s)) * 1.18, float(np.max(fh_mags)) * 1.12)
    ga0.plot(ts, avg_lift, color="#0F766E", lw=2.0, label="平均抬腿 (mm)")
    ga0.set_ylabel("抬腿 (mm)", fontsize=7.6, fontweight="bold")
    ga0.set_ylim(0, y0_hi); ga0.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.88)
    ga0.set_title("抬腿高度与地形预测输出", fontsize=8.2, fontweight="bold", pad=3)

    ga1.plot(ts, tp0s, color="#DC2626", lw=2.0, label="tp0")
    ga1.plot(ts, fh_mags, color="#7C3AED", lw=1.4, alpha=0.85, label="|foot_h|")
    ga1.plot(ts, al_smooth, color="#2563EB", lw=1.3, ls="-.", alpha=0.8, label="α_avg")
    ga1.set_ylabel("预测 / α", fontsize=7.6, fontweight="bold")
    ga1.set_xlabel("时间 t (s)", fontsize=7.4); ga1.set_xlim(0, ts[-1]); ga1.set_ylim(y1_lo, y1_hi)
    ga1.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.88, ncol=3)

    fig_g.subplots_adjust(left=0.15, right=0.97, top=0.89, bottom=0.16, hspace=0.18)
    fig_g.canvas.draw()
    p0_box = ga0.get_window_extent(); p1_box = ga1.get_window_extent()
    base_plot_rgba = np.asarray(fig_g.canvas.buffer_rgba())
    base_plot_pil = Image.fromarray(base_plot_rgba[:, :, :3]).resize((plot_w, plot_h), Image.BILINEAR)
    plt.close(fig_g)

    def data_x_to_px(t_val, box):
        return int(round(box.x0 + (t_val / max(1e-6, ts[-1])) * (box.x1 - box.x0)))

    def data_y_to_py(y_val, y_lo, y_hi, box):
        frac = (y_val - y_lo) / max(1e-6, y_hi - y_lo)
        return int(round(plot_h - (box.y0 + frac * (box.y1 - box.y0))))

    try:
        hud_font = ImageFont.truetype(str(FONT_PATH), 11)
    except Exception:
        hud_font = ImageFont.load_default()

    gif_frames = []
    for rgb, sidx in zip(rgb_frames, frame_indices):
        t_c = ts[sidx]
        left_im = Image.fromarray(rgb)
        dl = ImageDraw.Draw(left_im, "RGBA")
        dl.rectangle([(0, 0), (ren_w, 26)], fill=(15, 23, 42, 195))
        phase_s = "平地进入" if (enter_t is None or t_c < enter_t) else ("障碍区" if (exit_t is None or t_c <= exit_t) else "平地恢复")
        dl.text((7, 6), f"t={t_c:4.1f}s | {phase_s} | 抬腿={avg_lift[sidx]:4.1f}mm | tp0={tp0s[sidx]:+.2f}",
                fill=(248, 250, 252, 255), font=hud_font)

        right_im = base_plot_pil.copy(); dr = ImageDraw.Draw(right_im)
        px0 = data_x_to_px(t_c, p0_box)
        dr.line([(px0, int(round(plot_h - p0_box.y1))), (px0, int(round(plot_h - p0_box.y0)))], fill=(15, 23, 42), width=2)
        dr.line([(px0, int(round(plot_h - p1_box.y1))), (px0, int(round(plot_h - p1_box.y0)))], fill=(15, 23, 42), width=2)
        cy0 = data_y_to_py(avg_lift[sidx], 0.0, y0_hi, p0_box)
        cy1 = data_y_to_py(tp0s[sidx], y1_lo, y1_hi, p1_box)
        dr.ellipse([(px0 - 4, cy0 - 4), (px0 + 4, cy0 + 4)], fill=(15, 118, 110), outline=(255, 255, 255))
        dr.ellipse([(px0 - 4, cy1 - 4), (px0 + 4, cy1 + 4)], fill=(220, 38, 38), outline=(255, 255, 255))

        comp = Image.new("RGB", (ren_w + plot_w, ren_h), (255, 255, 255))
        comp.paste(left_im, (0, 0)); comp.paste(right_im, (ren_w, 0))
        gif_frames.append(comp.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    gif_frames[0].save(
        str(out_gif), save_all=True, append_images=gif_frames[1:],
        duration=160,  # 8 * 20ms = 160ms/frame = exact 1.00x REAL-TIME!
        loop=0, optimize=True,
    )
    print(f"SAVED GIF: {out_gif} ({out_gif.stat().st_size/1024:.1f} KB, {len(gif_frames)} frames @ 6.25fps=1.0x, {time.time()-t_start:.1f}s)", flush=True)


def render_flat_03_gif(actor, out_gif: Path):
    """Render 3-panel 1.0x real-time steady-state Flat test at 0.3 (vx=+0.30, vy=+0.30, wz=+0.30)."""
    t_start = time.time()
    m = mujoco.MjModel.from_xml_path(str(S10_XML))
    m.opt.timestep = 0.001
    m.mat_reflectance[:] = 0.0
    pw, ph = 260, 210
    renderer = mujoco.Renderer(m, height=ph, width=pw)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    try:
        hud_font = ImageFont.truetype(str(FONT_PATH), 11)
    except Exception:
        hud_font = ImageFont.load_default()

    panels = [
        ("vx = +0.30 m/s", np.array([0.30, 0.0, 0.0], dtype=np.float32), 0, 132.0),
        ("vy = +0.30 m/s", np.array([0.0, 0.30, 0.0], dtype=np.float32), 1, 148.0),
        ("wz = +0.30 rad/s", np.array([0.0, 0.0, 0.30], dtype=np.float32), 2, 140.0),
    ]
    all_frames = []
    with torch.no_grad():
        for title_p, cmd_arr, ax_i, az in panels:
            d = mujoco.MjData(m)
            d.qpos[0:3] = [0.0, 0.0, 0.43]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[7:23] = DOF_DEFAULT_ROBOT
            mujoco.mj_forward(m, d)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.azimuth = az; cam.elevation = -18.0; cam.distance = 1.55
            h = torch.zeros(1, 1, FULL_H)
            last_act = np.zeros(16, dtype=np.float32)
            p_frames = []
            # 2.0s warm-up + 6.0s steady capture (every 6 steps = 0.12s -> 120ms = 1.0x real-time)
            for step in range(int(8.0 * 50)):
                q = d.qpos[3:7]
                grav = _qri(q, np.array([0.0, 0.0, -1.0]))
                omega = d.qvel[3:6] * 0.25
                qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]
                qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
                dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
                obs = np.concatenate([omega, grav, cmd_arr, qp, dqp, last_act]).astype(np.float32)
                act_t, h, *_ = actor.forward_step_with_aux(torch.from_numpy(obs).unsqueeze(0), h, detach_alpha=False)
                act_p = act_t.squeeze(0).numpy(); last_act = act_p.copy()
                act_r = np.clip(act_p, -10.0, 10.0)[POLICY2ROBOT]
                tgt = DOF_DEFAULT_ROBOT + act_r * ACTION_SCALE_ROBOT
                for _ in range(20):
                    tau = np.where(
                        IS_WHEEL,
                        KD_BASE * (act_r * ACTION_SCALE_ROBOT - d.qvel[6:22]),
                        KP_BASE * (tgt - d.qpos[7:23]) - KD_BASE * d.qvel[6:22],
                    )
                    d.ctrl[:] = np.clip(tau, -TAU_LIM, TAU_LIM)
                    mujoco.mj_step(m, d)
                if step >= 100 and (step - 100) % 6 == 0:
                    vb = _qri(d.qpos[3:7], d.qvel[0:3])
                    v_cur = float(vb[0]) if ax_i == 0 else (float(vb[1]) if ax_i == 1 else float(d.qvel[5]))
                    cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) - 0.06]
                    renderer.update_scene(d, camera=cam)
                    im = Image.fromarray(renderer.render().copy())
                    dr = ImageDraw.Draw(im, "RGBA")
                    dr.rectangle([(0, 0), (pw, 24)], fill=(15, 23, 42, 195))
                    dr.text((6, 5), f"{title_p} | 实测 {v_cur:+.2f}", fill=(248, 250, 252, 255), font=hud_font)
                    p_frames.append(im)
            all_frames.append(p_frames)
    renderer.close()

    comp_frames = []
    for f0, f1, f2 in zip(*all_frames):
        comp = Image.new("RGB", (pw * 3, ph), (255, 255, 255))
        comp.paste(f0, (0, 0)); comp.paste(f1, (pw, 0)); comp.paste(f2, (pw * 2, 0))
        comp_frames.append(comp.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    comp_frames[0].save(
        str(out_gif), save_all=True, append_images=comp_frames[1:],
        duration=120, loop=0, optimize=True,
    )
    print(f"SAVED GIF: {out_gif} ({out_gif.stat().st_size/1024:.1f} KB, {len(comp_frames)} frames @ 8.33fps=1.0x, {time.time()-t_start:.1f}s)", flush=True)


def main():
    ckpt_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else "V19"
    only_mode = sys.argv[4] if len(sys.argv) > 4 else "all"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml_dir = Path("/tmp/s10_v19_trans_biarc45_xmls")
    tmp_xml_dir.mkdir(parents=True, exist_ok=True)

    ac = load_v19_ac(ckpt_path, device="cpu"); ac.eval()
    actor = ac.actor_net

    if only_mode in ("all", "wave"):
        # 1. Flat -> Standard Biarc45 Small Wave (D/5, 18.94 mm, 10 cycles = 0.915 m) -> Flat
        d5_xml = tmp_xml_dir / "S10_trans_biarc45_d5.xml"
        y0, y1 = build_biarc45_strip_xml(d5_xml, 0.01894, y_start=0.35, n_cycles=10, tag="d5")
        run_transition_scene(
            actor, d5_xml, "wave", 0.01894, y0, y1,
            "平地 → 小波浪 (D/5, 18.9 mm) → 平地",
            out_dir / "terrain_trans_d5.png", out_dir / "terrain_trans_d5.gif", max_dur=68.0, post_s=6.0, vy_cmd=+0.05,
        )

        # 2. Flat -> Standard Biarc45 Large Wave (D/3, 54.0 mm, 4 cycles = 1.043 m) -> Flat
        d3_xml = tmp_xml_dir / "S10_trans_biarc45_d3.xml"
        y0, y1 = build_biarc45_strip_xml(d3_xml, 0.05400, y_start=0.35, n_cycles=4, tag="d3")
        run_transition_scene(
            actor, d3_xml, "wave", 0.05400, y0, y1,
            "平地 → 大波浪 (D/3, 54.0 mm) → 平地",
            out_dir / "terrain_trans_d3.png", out_dir / "terrain_trans_d3.gif", max_dur=85.0, post_s=6.0, vy_cmd=+0.05,
        )

    if only_mode in ("all", "step"):
        # 3a. Flat (steady lead-in) -> 4 cm Vertical Step Block (1.0 m wide, +Y) -> Flat
        s4_pos_xml = tmp_xml_dir / "S10_trans_step4cm_posY.xml"
        y0, y1 = build_step_4cm_xml(s4_pos_xml, 0.040, y0=0.62, y1=1.62)
        run_transition_scene(
            actor, s4_pos_xml, "step", 0.040, y0, y1,
            "平地 → 4 cm 垂直台阶 (+Y) → 平地",
            out_dir / "terrain_trans_step4cm.png", out_dir / "terrain_trans_step4cm.gif",
            max_dur=75.0, post_s=7.0, vy_cmd=+0.05,
        )

        # 3b. Flat (steady lead-in) -> 4 cm Vertical Step Block (1.0 m wide, -Y) -> Flat
        s4_neg_xml = tmp_xml_dir / "S10_trans_step4cm_negY.xml"
        y0, y1 = build_step_4cm_xml(s4_neg_xml, 0.040, y0=-1.62, y1=-0.62)
        run_transition_scene(
            actor, s4_neg_xml, "step", 0.040, y0, y1,
            "平地 → 4 cm 垂直台阶 (-Y) → 平地",
            out_dir / "terrain_trans_step4cm_neg.png", out_dir / "terrain_trans_step4cm_neg.gif",
            max_dur=75.0, post_s=7.0, vy_cmd=-0.05,
        )

    if only_mode in ("all", "flat03"):
        render_flat_03_gif(actor, out_dir / "flat_steady_03.gif")

    print("TERRAIN TRANSITION PLOTS & GIFS DONE!", flush=True)


if __name__ == "__main__":
    main()
