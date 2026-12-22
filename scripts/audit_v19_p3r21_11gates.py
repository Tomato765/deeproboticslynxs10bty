#!/usr/bin/env python3
"""
V19 P3r21 Comprehensive 11-Gate 1000 Hz CPU MuJoCo Auditor:
  Gate 1 : Cold-start (h=0 & Zero->vy/wz) t1 & 0-2s speed
  Gate 2 : Held-Out 1/3 D (54mm) Vertical Step Block (PASS_FULL, timing, tilt, t2)
  Gate 3 : Post-Step-Down Recovery (2-3 full cycles, synthetic h_d3->Flat)
  Gate 4 : Flat Wheel Scuffing (gndVlat p95, scuffPwr, per-leg lift p95)
  Gate 5 : D/3 7-Yaw 21/21 Sweep (0 falls, min|v|, minP95, maxRP)
  Gate 6 : Core Multi-Terrain & Cadence Ordering (Flat wz < Flat vy, D5/D3 <= Flat, t2)
  Gate 7 : Official Obstacle Track +Y (dy, t2, ramp LR_asym)
  Gate 8 : Exact L-R Mirror Equivariance (0.00e+00) & 1-thread CPU Latency (ms/step)
  Gate 9 : Parasitic Motion & Cross-Axis Drift (Flat/D5/D3 vy & wz)
  Gate 10: D/3 Diagonal Crest-Trough Peak-Leg Lift (CrP95, Cr>12%, fh_r, counterfactual |dAct(fh4)|)
  Gate 11: Symmetric 3-Axis Velocity Tracking (Low 0.02..0.10 & Mid/High Official Range, +- symmetry)
"""
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mujoco
import onnxruntime as ort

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
    WHEEL_RADIUS, _qri,
)
from audit_v19_gru_multiterrain import D5_XML, D3_XML, WHEEL_BODIES
from train_s10_v19_p2f_equiv_gru import FULL_H
from train_s10_v19_p3r16_footh_action_ppo import P3r16V19AC, verify_equivariance
from train_s10_v19_p3r23_film_ytrack_ppo import load_v19_ac


def biarc45_h_and_sec(y: float, H: float):
    if H <= 0.0:
        return 0.0, 1.0
    theta = math.radians(45.0)
    R = H / (2.0 * (1.0 - math.cos(theta)))
    qP = R * math.sin(theta)
    P = 4.0 * qP
    u = y % P
    if u <= qP:
        h = (H - R) + math.sqrt(max(0.0, R * R - u * u)); dy = u
    elif u <= 3.0 * qP:
        dy = u - 2.0 * qP; h = R - math.sqrt(max(0.0, R * R - dy * dy))
    else:
        dy = u - P; h = (H - R) + math.sqrt(max(0.0, R * R - dy * dy))
    denom = math.sqrt(max((0.65 * R) ** 2, R * R - dy * dy))
    return h, min(1.45, max(1.0, R / denom))


def quat_yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def make_obs(d, cmd_arr, last_act):
    q = d.qpos[3:7]
    grav = _qri(q, np.array([0.0, 0.0, -1.0]))
    omega = d.qvel[3:6] * 0.25
    qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]
    qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
    dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
    return np.concatenate([omega, grav, cmd_arr, qp, dqp, last_act]).astype(np.float32)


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
        t2_sum += float(np.sum(tau * tau))
    return t2_sum / 20.0


def reset_robot(m, d, yaw_deg=0.0, H=0.0, xyz=None):
    d.qpos[:] = 0.0; d.qvel[:] = 0.0
    d.qpos[0:3] = [0.0, 0.0, 0.43 + H] if xyz is None else xyz
    rad = math.radians(yaw_deg)
    d.qpos[3:7] = [math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad)]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m, d)


def count_full_cycles(clr_arr, th_mm=12.0, dt=0.02):
    d1 = np.maximum(clr_arr[:, 0], clr_arr[:, 3]) > th_mm
    d2 = np.maximum(clr_arr[:, 1], clr_arr[:, 2]) > th_mm
    last_p, sw_ts = 0, []
    for i in range(len(clr_arr)):
        if d1[i] and not d2[i] and last_p != 1:
            last_p = 1; sw_ts.append(i * dt)
        elif d2[i] and not d1[i] and last_p != 2:
            last_p = 2; sw_ts.append(i * dt)
    if len(sw_ts) < 3:
        return 0.0
    dur = sw_ts[-1] - sw_ts[0]
    return (len(sw_ts) - 1) / (2.0 * max(1e-6, dur))


def ensure_step_xml():
    step_xml = SCRIPTS / "S10_step_block_d3.xml"
    if not step_xml.exists():
        txt = S10_XML.read_text(encoding="utf-8")
        mesh_dir = (S10_XML.parent / "../meshes").resolve()
        txt = txt.replace('meshdir="../meshes/"', f'meshdir="{mesh_dir}/"').replace('meshdir="../meshes"', f'meshdir="{mesh_dir}"')
        block = (
            '    <geom name="step_block_d3" type="box" pos="0 0.7000 0.0270" '
            'size="2.5 0.3500 0.0270" rgba="0.82 0.45 0.18 1.0" '
            'friction="1.0 0.005 0.0001" contype="1" conaffinity="1"/>\n  </worldbody>'
        )
        step_xml.write_text(txt.replace("</worldbody>", block, 1), encoding="utf-8")
    return step_xml


@torch.no_grad()
def run_audit(ckpt_path: Path, onnx_path: Path):
    t0 = time.time()
    ac = load_v19_ac(ckpt_path, device="cpu"); ac.eval()
    actor = ac.actor_net

    m_flat = mujoco.MjModel.from_xml_path(str(S10_XML)); m_flat.opt.timestep = 0.001
    m_d5   = mujoco.MjModel.from_xml_path(str(D5_XML));  m_d5.opt.timestep = 0.001
    m_d3   = mujoco.MjModel.from_xml_path(str(D3_XML));  m_d3.opt.timestep = 0.001
    m_step = mujoco.MjModel.from_xml_path(str(ensure_step_xml())); m_step.opt.timestep = 0.001
    m_trk  = mujoco.MjModel.from_xml_path(str(S10_TRACK_XML)); m_trk.opt.timestep = 0.001
    wids   = [mujoco.mj_name2id(m_flat, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]

    print("=" * 105)
    print(f"11-GATE 1000 Hz CPU AUDIT: {ckpt_path.name}")
    print("=" * 105)

    # ── GATE 8: Equivariance + ONNX 1-thread Latency ──
    ea, eh = verify_equivariance(actor, torch.device("cpu"))
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in0, in1 = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    ob_d = np.zeros((1, 57), dtype=np.float32); h_d = np.zeros((1, 1, FULL_H), dtype=np.float32)
    for _ in range(50):
        _, h_d = sess.run(None, {in0: ob_d, in1: h_d})
    tl = time.perf_counter()
    for _ in range(500):
        _, h_d = sess.run(None, {in0: ob_d, in1: h_d})
    lat_ms = (time.perf_counter() - tl) * 1000.0 / 500.0
    print(f"\n[GATE 8] Equiv=({ea:.1e}, {eh:.1e}) | ONNX 1-thread latency={lat_ms:.3f} ms/step ({1000/lat_ms:.0f} Hz, {lat_ms/20*100:.2f}% of 50Hz)")

    # ── GATE 1: Cold-Start (h=0 & Zero->cmd) ──
    print("\n[GATE 1] Cold-Start & Zero->Cmd Transition:")
    for lbl, cv, pre in [
        ("h0_vy+", [0, 0.05, 0], 0.0), ("h0_vy-", [0, -0.05, 0], 0.0),
        ("h0_wz+", [0, 0, 0.05], 0.0), ("h0_wz-", [0, 0, -0.05], 0.0),
        ("z_vy+",  [0, 0.05, 0], 1.5), ("z_vy-",  [0, -0.05, 0], 1.5),
        ("z_wz+",  [0, 0, 0.05], 1.5), ("z_wz-",  [0, 0, -0.05], 1.5),
    ]:
        d = mujoco.MjData(m_flat); reset_robot(m_flat, d)
        h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32); c0 = np.zeros(3, dtype=np.float32)
        for _ in range(int(pre * 50)):
            at, h, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, c0, la)).unsqueeze(0), h, False)
            la = at.squeeze(0).numpy().copy(); step_1000hz(m_flat, d, la)
        cmd = np.array(cv, dtype=np.float32)
        vs, t1, mt = [], None, 0.0
        for j in range(150):
            at, h, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
            la = at.squeeze(0).numpy().copy(); step_1000hz(m_flat, d, la)
            vb = _qri(d.qpos[3:7], d.qvel[0:3])
            vs.append(float(vb[1]) if abs(cv[1]) > 0 else float(d.qvel[5]))
            cm = max(max(0.0, (float(d.xpos[w][2]) - WHEEL_RADIUS) * 1000.0) for w in wids)
            if t1 is None and cm > 15.0: t1 = (j + 1) * 0.02
            g = _qri(d.qpos[3:7], np.array([0, 0, -1.0]))
            mt = max(mt, math.degrees(math.asin(min(1.0, math.hypot(g[0], g[1])))))
        vs = np.array(vs)
        print(f"  {lbl:7s}: t1={t1 if t1 else -1:5.2f}s | v(0-1s)={vs[:50].mean():+.3f} | v(0-2s)={vs[:100].mean():+.3f} | maxTilt={mt:.1f}d")

    # ── GATE 2 & 3: Held-Out 1/3 D (54mm) Vertical Step Block + Post-Step-Down Recovery ──
    print("\n[GATE 2 & 3] Held-Out 1/3 D (54mm) Vertical Step Block & Post-Step-Down Recovery:")
    d = mujoco.MjData(m_step); reset_robot(m_step, d)
    h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32); cmd = np.array([0, 0.05, 0], dtype=np.float32)
    lead_up = all_up = all_dn = None; max_tilt = 0.0; t2s_s = []; fell_s = False
    post_tp, post_cs, post_al, post_clr, post_t2 = [], [], [], [], []
    for k in range(56 * 50):
        t = k * 0.02
        at, h, _z, _g, al, tp, _ch, cs, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
        la = at.squeeze(0).numpy().copy(); t2 = step_1000hz(m_step, d, la)
        t2s_s.append(t2)
        g = _qri(d.qpos[3:7], np.array([0, 0, -1.0]))
        max_tilt = max(max_tilt, math.degrees(math.asin(min(1.0, math.hypot(g[0], g[1])))))
        if g[2] > -0.35 or d.qpos[2] < 0.16:
            fell_s = True; break
        wys = [float(d.xpos[w][1]) for w in wids]
        wzs = [float(d.xpos[w][2]) for w in wids]
        on_blk = [(0.35 <= wy <= 1.05) and (wz - WHEEL_RADIUS >= 0.035) for wy, wz in zip(wys, wzs)]
        if lead_up is None and any(on_blk): lead_up = t
        if all_up is None and all(on_blk): all_up = t
        if all_up is not None and all_dn is None and all(wy > 1.07 for wy in wys): all_dn = t
        if all_dn is not None:
            dt_p = t - all_dn
            clrs = [max(0.0, (wz - WHEEL_RADIUS) * 1000.0) for wz in wzs]
            post_tp.append((dt_p, float(tp[0, 0]))); post_cs.append((dt_p, float(cs[0, 0])))
            post_al.append((dt_p, float(al[0, 0]))); post_clr.append((dt_p, clrs)); post_t2.append((dt_p, t2))
    status = "FELL" if fell_s else ("PASS_FULL" if all_dn is not None else ("STUCK_ON_TOP" if all_up else "FAILED_UP"))
    print(f"  Status={status} | leadUp={lead_up}s allUp={all_up}s allDn={all_dn}s | y_end={d.qpos[1]:+.2f}m | maxTilt={max_tilt:.1f}d | t2={np.mean(t2s_s):.1f}")
    if all_dn is not None:
        for w0, w1, tag in [(0.0, 0.8, "POST+0.4s"), (1.8, 3.0, "POST+2.4s"), (3.5, 6.0, "POST+4.8s")]:
            tp_w = [v for dt_p, v in post_tp if w0 <= dt_p <= w1]
            cs_w = [v for dt_p, v in post_cs if w0 <= dt_p <= w1]
            al_w = [v for dt_p, v in post_al if w0 <= dt_p <= w1]
            cl_w = np.array([v for dt_p, v in post_clr if w0 <= dt_p <= w1])
            t2_w = [v for dt_p, v in post_t2 if w0 <= dt_p <= w1]
            if len(tp_w) > 5:
                cyc = count_full_cycles(cl_w)
                print(f"  {tag}: tp0={np.mean(tp_w):+.2f} cs={np.mean(cs_w):.2f} al={np.mean(al_w):.2f} cyc={cyc:.2f}Hz clrP95={np.percentile(cl_w,95):.1f}mm t2={np.mean(t2_w):.1f}")

    # ── GATE 4, 6 & 9: Parasitic Drift + Flat Anti-Scuff + Cadence + Thermal ──
    print("\n[GATE 4, 6 & 9] Parasitic Motion, Flat Scuffing, Cadence & Thermal (8s eval, 7s video snapshot):")
    print(f"  {'Case':16s} | {'v_pri':>7s} | {'dx@7s':>7s} {'dy@7s':>7s} {'dyaw@7':>7s} {'dXY@7':>6s} | {'cyc':>5s} {'|dqw|':>5s} {'t2':>5s} | {'scuffV':>6s} {'FL/FR/HL/HR P95':>20s}")
    for nm, m_e, H, cv in [
        ("Flat zero",       m_flat, 0.0,     [0, 0, 0]),
        ("Flat vx+0.05",    m_flat, 0.0,     [0.05, 0, 0]),
        ("Flat vy+0.05",    m_flat, 0.0,     [0, 0.05, 0]),
        ("Flat vy-0.05",    m_flat, 0.0,     [0, -0.05, 0]),
        ("Flat wz+0.05",    m_flat, 0.0,     [0, 0, 0.05]),
        ("Flat wz-0.05",    m_flat, 0.0,     [0, 0, -0.05]),
        ("D/5  vy+0.05",    m_d5,   0.01894, [0, 0.05, 0]),
        ("D/5  wz+0.05",    m_d5,   0.01894, [0, 0, 0.05]),
        ("D/3  vy+0.05",    m_d3,   0.05400, [0, 0.05, 0]),
        ("D/3  wz+0.05",    m_d3,   0.05400, [0, 0, 0.05]),
        ("D/3  wz-0.05",    m_d3,   0.05400, [0, 0, -0.05]),
    ]:
        d = mujoco.MjData(m_e); reset_robot(m_e, d, H=H)
        h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32); cmd = np.array(cv, dtype=np.float32)
        prev_yaw = quat_yaw(d.qpos[3:7]); uyaw = 0.0; xy0 = d.qpos[0:2].copy()
        prev_wp = np.array([d.xpos[w].copy() for w in wids])
        vp_l, clr_l, t2_l, wq_l, gvl_l = [], [], [], [], []
        dx7 = dy7 = dyaw7 = 0.0
        for st in range(400):
            at, h, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
            la = at.squeeze(0).numpy().copy(); t2 = step_1000hz(m_e, d, la)
            cy = quat_yaw(d.qpos[3:7]); da = cy - prev_yaw
            if da > np.pi: da -= 2*np.pi
            elif da < -np.pi: da += 2*np.pi
            uyaw += da; prev_yaw = cy
            wp_now = np.array([d.xpos[w].copy() for w in wids])
            wv_b = np.array([_qri(d.qpos[3:7], (wp_now[i] - prev_wp[i]) / 0.02) for i in range(4)])
            prev_wp = wp_now
            clrs = []
            for i, w in enumerate(wids):
                hg, sec = biarc45_h_and_sec(float(d.xpos[w][1]), H)
                clrs.append(max(0.0, ((float(d.xpos[w][2]) - hg) / sec - WHEEL_RADIUS) * 1000.0))
            if st >= 100:
                vb = _qri(d.qpos[3:7], d.qvel[0:3])
                vp = float(vb[0]) if abs(cv[0]) > 0 else (float(vb[1]) if abs(cv[1]) > 0 else float(d.qvel[5]))
                vp_l.append(vp); clr_l.append(clrs); t2_l.append(t2)
                wq_l.append(float(np.mean(np.abs(d.qvel[6:22][IS_WHEEL]))))
                gnd = np.clip(1.0 - np.array(clrs) / 8.0, 0.0, 1.0)
                gvl_l.append(float(np.mean(gnd * np.abs(wv_b[:, 1]))) * 1000.0)
            if st == 349:
                dx7 = float(d.qpos[0] - xy0[0]); dy7 = float(d.qpos[1] - xy0[1]); dyaw7 = math.degrees(uyaw)
        clr_arr = np.array(clr_l)
        cyc = count_full_cycles(clr_arr)
        p95s = "/".join(f"{np.percentile(clr_arr[:, i], 95):4.1f}" for i in range(4))
        print(f"  {nm:16s} | {np.mean(vp_l):+7.4f} | {dx7:+7.3f} {dy7:+7.3f} {dyaw7:+6.1f}d {math.hypot(dx7,dy7):6.3f} | "
              f"{cyc:5.2f} {np.mean(wq_l):5.2f} {np.mean(t2_l):5.1f} | {np.mean(gvl_l):6.1f} {p95s:>20s}")

    # ── GATE 5 & 10: D/3 7-Yaw 21/21 + Diagonal Crest-Trough Peak Lift + foot_h_pred Counterfactual ──
    print("\n[GATE 5 & 10] D/3 7-Yaw 21/21 & Diagonal Crest-Trough Peak-Leg Lift:")
    falls_21 = 0
    for tag, cv in [("d3_vy+", [0, 0.05, 0]), ("d3_wz+", [0, 0, 0.05]), ("d3_wz-", [0, 0, -0.05])]:
        vs_y, minp95_y, maxrp_y = [], [], []
        for yw in [0, 30, 45, 60, 90, 120, 135]:
            d = mujoco.MjData(m_d3); reset_robot(m_d3, d, yaw_deg=yw, H=0.054)
            h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32); cmd = np.array(cv, dtype=np.float32)
            v_l, clr_l, hg_l, fh_l, rp_l = [], [], [], [], []
            fell = False
            for st in range(400):
                at, h, _z, _g, al, tp, _ch, _cs, _swl, fh = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
                la = at.squeeze(0).numpy().copy(); step_1000hz(m_d3, d, la)
                g = _qri(d.qpos[3:7], np.array([0, 0, -1.0]))
                hb, _ = biarc45_h_and_sec(float(d.qpos[1]), 0.054)
                if (d.qpos[2] - hb) < 0.16 or g[2] > -0.35: fell = True; break
                rp_l.append(math.degrees(math.asin(min(1.0, math.hypot(g[0], g[1])))))
                if st >= 50:
                    vb = _qri(d.qpos[3:7], d.qvel[0:3])
                    v_l.append(float(vb[1]) if abs(cv[1]) > 0 else float(d.qvel[5]))
                    clrs, hgs = [], []
                    for w in wids:
                        hg, sec = biarc45_h_and_sec(float(d.xpos[w][1]), 0.054)
                        clrs.append(max(0.0, ((float(d.xpos[w][2]) - hg) / sec - WHEEL_RADIUS) * 1000.0))
                        hgs.append(hg * 1000.0)
                    clr_l.append(clrs); hg_l.append(hgs); fh_l.append(fh[0].numpy().copy())
            if fell:
                falls_21 += 1; print(f"  {tag} yaw={yw:3d}d: FELL!")
                continue
            clr_a = np.array(clr_l); hg_a = np.array(hg_l); fh_a = np.array(fh_l)
            p95_4 = [float(np.percentile(clr_a[:, i], 95)) for i in range(4)]
            vs_y.append(float(np.mean(v_l[50:]))); minp95_y.append(min(p95_4)); maxrp_y.append(max(rp_l))
            # Diagonal crest-trough breakdown
            diff = 0.5 * (hg_a[:, 0] + hg_a[:, 3]) - 0.5 * (hg_a[:, 1] + hg_a[:, 2])
            mA, mB = diff >= 18.0, diff <= -18.0
            nDg = int(mA.sum() + mB.sum())
            if nDg >= 10:
                cc = np.concatenate(([clr_a[mA][:, [0, 3]]] if mA.any() else []) + ([clr_a[mB][:, [1, 2]]] if mB.any() else []), axis=0)
                tc = np.concatenate(([clr_a[mA][:, [1, 2]]] if mA.any() else []) + ([clr_a[mB][:, [0, 3]]] if mB.any() else []), axis=0)
                hg_rel = (hg_a - hg_a.mean(axis=1, keepdims=True)) / 30.0
                fhr = float(np.corrcoef(hg_rel.ravel(), fh_a.ravel())[0, 1]) if np.std(fh_a) > 1e-4 else 0.0
                print(f"  {tag} yaw={yw:3d}d: v={np.mean(v_l[50:]):+.3f} | nDg={nDg:3d} CrP95={np.percentile(cc,95):5.1f}mm "
                      f"Cr>12%={np.mean(cc.max(1)>12)*100:5.1f}% TrP95={np.percentile(tc,95):5.1f}mm | "
                      f"fh_r={fhr:.2f} fhStd={fh_a.std():.2f}/{hg_rel.std():.2f} | minP95={min(p95_4):4.1f}mm maxRP={max(rp_l):.1f}d")
        print(f"  >> {tag} 7-yaw summary: min|v|={min(abs(v) for v in vs_y):.3f} max|v|={max(abs(v) for v in vs_y):.3f} "
              f"minP95={min(minp95_y):.1f}mm maxRP={max(maxrp_y):.1f}d")
    print(f"  >> 21/21 Falls = {falls_21}/21 | fh_to_h1(fh4) norm = {actor.fh_to_h1.weight[:, :4].norm().item():.4f}")

    # ── GATE 7: Official Track +Y (vx=+0.80, 14.5s) ──
    d = mujoco.MjData(m_trk); reset_robot(m_trk, d, yaw_deg=90.0, xyz=[0.0, -1.72, 0.405])
    h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32); cmd = np.array([0.8, 0, 0], dtype=np.float32)
    t2_trk, lra = [], []
    for k in range(int(14.5 * 50)):
        at, h, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
        la = at.squeeze(0).numpy().copy(); t2 = step_1000hz(m_trk, d, la)
        t = k * 0.02
        if k >= 50: t2_trk.append(t2)
        if 4.8 <= t <= 8.6:
            q = d.qpos[7:23] - DOF_DEFAULT_ROBOT
            lra.append((abs(q[0]+q[4])+abs(q[8]+q[12])+abs(q[1]-q[5])+abs(q[9]-q[13])+abs(q[2]-q[6])+abs(q[10]-q[14])) / 6.0)
    print(f"\n[GATE 7] Track +Y: dy={d.qpos[1]+1.72:+.2f}m | t2={np.mean(t2_trk):.1f} | ramp LR_asym={np.mean(lra):.4f}")

    # ── GATE 11: Symmetric 3-Axis Velocity Tracking (Independent Warm-Start 2.5s + 3.5s) ──
    print("\n[GATE 11] Symmetric 3-Axis Velocity Tracking (Independent Fresh Warm-Start):")
    for ax_nm, ax, vals in [
        ("vx", 0, [0.00, 0.03, 0.05, 0.08, 0.10, 0.20, 0.40, 0.80, 1.20, 1.50]),
        ("vy", 1, [-0.50, -0.30, -0.05, 0.00, 0.03, 0.05, 0.08, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]),
        ("wz", 2, [-1.00, -0.40, -0.05, 0.00, 0.03, 0.05, 0.08, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00, 1.50]),
    ]:
        parts = []
        for v_c in vals:
            d = mujoco.MjData(m_flat); reset_robot(m_flat, d)
            h = torch.zeros(1, 1, FULL_H); la = np.zeros(16, dtype=np.float32)
            cmd = np.zeros(3, dtype=np.float32); cmd[ax] = v_c
            vs = []
            for k in range(300):
                at, h, *_ = actor.forward_step_with_aux(torch.from_numpy(make_obs(d, cmd, la)).unsqueeze(0), h, False)
                la = at.squeeze(0).numpy().copy(); step_1000hz(m_flat, d, la)
                if k >= 125:
                    vb = _qri(d.qpos[3:7], d.qvel[0:3])
                    vs.append(float(vb[0]) if ax == 0 else (float(vb[1]) if ax == 1 else float(d.qvel[5])))
            parts.append(f"{v_c:+.2f}->{np.mean(vs):+.3f}")
        print(f"  {ax_nm}: " + " | ".join(parts))

    print(f"\nAUDIT COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ck_p = Path(sys.argv[1])
    ox_p = Path(sys.argv[2]) if len(sys.argv) > 2 else ck_p.parent / ck_p.name.replace("ckpt_", "policy_").replace(".pt", ".onnx")
    run_audit(ck_p, ox_p)
