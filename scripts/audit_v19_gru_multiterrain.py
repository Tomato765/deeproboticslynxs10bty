#!/usr/bin/env python3
"""1000 Hz CPU Multi-Terrain Auditor for V19 GRU-128 (Flat + D/5 18.9mm + D/3 54.0mm + HighSpeed + Track)."""
import sys, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from audit_v17_7gates import (
    S10_XML, S10_TRACK_XML, DOF_DEFAULT_ROBOT, ACTION_SCALE_ROBOT,
    KP_BASE, KD_BASE, IS_WHEEL, TAU_LIM, ROBOT2POLICY, POLICY2ROBOT,
    WHEEL_RADIUS, _qri
)

D5_XML = ROOT / "S10_corrugated_d5_45.xml"
D3_XML = ROOT / "S10_corrugated_d3_45.xml"
WHEEL_BODIES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]


def _biarc45_h(y: float, H: float) -> float:
    if H <= 0.0:
        return 0.0
    theta = math.radians(45.0)
    R = H / (2.0 * (1.0 - math.cos(theta)))
    qP = R * math.sin(theta)
    P = 4.0 * qP
    u = y % P
    if u <= qP:
        return (H - R) + math.sqrt(max(0.0, R * R - u * u))
    elif u <= 3.0 * qP:
        return R - math.sqrt(max(0.0, R * R - (u - 2.0 * qP) ** 2))
    else:
        return (H - R) + math.sqrt(max(0.0, R * R - (u - P) ** 2))


def run_one(args):
    onnx_path, xml_path, name, cmd_spec, dur, track_y, wave_H = args
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = 0.001
    d = mujoco.MjData(m)
    z0 = 0.45 if track_y else (0.43 + wave_H)
    d.qpos[0:3] = [0.0, 0.0, z0]
    if track_y:
        d.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    else:
        d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    mujoco.mj_forward(m, d)
    wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_obs, in_h = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    out_act, out_h = sess.get_outputs()[0].name, sess.get_outputs()[1].name
    h_dim = int(sess.get_inputs()[1].shape[2])
    h = np.zeros((1, 1, h_dim), dtype=np.float32)
    last_act_p = np.zeros(16, dtype=np.float32)

    t2_all, clrs, vxs, vys, wzs, xys, ddqs, h_norms, rolls, pitches = [], [], [], [], [], [], [], [], [], []
    prev_dq_leg = d.qvel[6:22][~IS_WHEEL].copy()
    fell = False
    n_steps = int(dur * 50)
    for step in range(n_steps):
        t_s = step * 0.02
        if isinstance(cmd_spec, str) and cmd_spec == "switch":
            if t_s < 4.0:
                cmd = np.array([0.0, 0.05, 0.0], dtype=np.float32)
            elif t_s < 8.0:
                cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            else:
                cmd = np.array([0.0, -0.05, 0.0], dtype=np.float32)
        else:
            cmd = np.array(cmd_spec, dtype=np.float32)

        q = d.qpos[3:7]
        grav = _qri(q, np.array([0.0, 0.0, -1.0]))
        omega = d.qvel[3:6] * 0.25
        qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]
        qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
        dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
        obs = np.concatenate([omega, grav, cmd, qp, dqp, last_act_p]).astype(np.float32)

        act_p, h = sess.run([out_act, out_h], {in_obs: obs.reshape(1, 57), in_h: h})
        act_p = act_p[0]
        last_act_p = act_p
        act_r = act_p[POLICY2ROBOT]
        tgt = DOF_DEFAULT_ROBOT + act_r * ACTION_SCALE_ROBOT

        step_t2 = 0.0
        for _ in range(20):
            qv = d.qpos[7:23]; dq = d.qvel[6:22]
            tau = np.where(IS_WHEEL, KD_BASE * (act_r * ACTION_SCALE_ROBOT - dq), KP_BASE * (tgt - qv) - KD_BASE * dq)
            tau = np.clip(tau, -TAU_LIM, TAU_LIM)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            step_t2 += float(np.sum(tau * tau)) / 20.0

        g_z = _qri(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))[2]
        h_base = _biarc45_h(float(d.qpos[1]), wave_H)
        if (d.qpos[2] - h_base) < 0.16 or g_z > -0.35:
            fell = True
            break
        dq_leg = d.qvel[6:22][~IS_WHEEL]
        ddq = float(np.sqrt(np.mean(((dq_leg - prev_dq_leg) / 0.02) ** 2)))
        prev_dq_leg = dq_leg.copy()

        if step >= 50:
            c = [max(0.0, d.xpos[w, 2] - WHEEL_RADIUS - _biarc45_h(float(d.xpos[w, 1]), wave_H)) for w in wids]
            clrs.append(c)
            vb = _qri(d.qpos[3:7], d.qvel[0:3])
            vxs.append(float(vb[0])); vys.append(float(vb[1])); wzs.append(float(d.qvel[5]))
            t2_all.append(step_t2); ddqs.append(ddq)
            xys.append((float(d.qpos[0]), float(d.qpos[1])))
            h_norms.append(float(np.linalg.norm(h)))
            qw,qx,qy,qz = d.qpos[3:7]
            rolls.append(abs(math.degrees(math.atan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy)))))
            pitches.append(abs(math.degrees(math.asin(max(-1.0, min(1.0, 2*(qw*qy-qz*qx)))))))

    clrs = np.array(clrs) if clrs else np.zeros((1, 4))
    p95 = np.percentile(clrs, 95, axis=0) * 1000.0
    air = clrs > 0.005
    d1 = air[:, 0] | air[:, 3]
    d2 = air[:, 1] | air[:, 2]
    both = float(np.mean(d1 & d2) * 100.0)
    ev = []
    cur = 0
    for i in range(len(d1)):
        s = 1 if (d1[i] and not d2[i]) else (2 if (d2[i] and not d1[i]) else 0)
        if s != 0 and s != cur:
            ev.append((i, s)); cur = s
    gaps = [(ev[i + 1][0] - ev[i][0]) * 0.02 for i in range(len(ev) - 1)]
    med_gap = float(np.median(gaps)) if gaps else 0.0
    xys_arr = np.array(xys) if xys else np.zeros((1, 2))
    dx = float(xys_arr[-1, 0] - xys_arr[0, 0])
    dy = float(xys_arr[-1, 1] - xys_arr[0, 1])
    max_dx = float(np.max(np.abs(xys_arr[:, 0] - xys_arr[0, 0])))
    max_r = float(np.max(np.hypot(xys_arr[:, 0] - xys_arr[0, 0], xys_arr[:, 1] - xys_arr[0, 1])))

    extra = ""
    if name == "flat_switch" and len(t2_all) >= 350:
        z_t2 = float(np.mean(t2_all[200:350]))
        z_air = float(np.mean(air[200:350]) * 100.0)
        extra = f" | zero_win: t2={z_t2:.1f} air={z_air:.1f}%"

    return {
        "name": name, "fell": fell,
        "vx": float(np.mean(vxs)), "vy": float(np.mean(vys)), "wz": float(np.mean(wzs)),
        "t2": float(np.mean(t2_all)), "ddq": float(np.mean(ddqs)),
        "both": both, "gap": med_gap, "p95": p95,
        "dx": dx, "dy": dy, "max_dx": max_dx, "max_r": max_r, "rp95": (float(np.percentile(rolls,95)) if rolls else 0.0, float(np.percentile(pitches,95)) if pitches else 0.0), "extra": extra,
    }


def main():
    onnx_path = sys.argv[1]
    tasks = [
        # Flat
        (onnx_path, S10_XML, "flat_zero",   [0.0, 0.0, 0.0],   10.0, False, 0.0),
        (onnx_path, S10_XML, "flat_switch", "switch",          12.0, False, 0.0),
        (onnx_path, S10_XML, "flat_vx+",    [0.05, 0.0, 0.0],  10.0, False, 0.0),
        (onnx_path, S10_XML, "flat_vy+",    [0.0, 0.05, 0.0],  14.0, False, 0.0),
        (onnx_path, S10_XML, "flat_vy-",    [0.0, -0.05, 0.0], 14.0, False, 0.0),
        (onnx_path, S10_XML, "flat_wz+",    [0.0, 0.0, 0.05],  14.0, False, 0.0),
        (onnx_path, S10_XML, "flat_wz-",    [0.0, 0.0, -0.05], 14.0, False, 0.0),
        # D/5 (18.94 mm)
        (onnx_path, D5_XML,  "d5_vy+",      [0.0, 0.05, 0.0],  14.0, False, 0.01894),
        (onnx_path, D5_XML,  "d5_vy-",      [0.0, -0.05, 0.0], 14.0, False, 0.01894),
        (onnx_path, D5_XML,  "d5_wz+",      [0.0, 0.0, 0.05],  14.0, False, 0.01894),
        (onnx_path, D5_XML,  "d5_wz-",      [0.0, 0.0, -0.05], 14.0, False, 0.01894),
        # D/3 (54.00 mm)
        (onnx_path, D3_XML,  "d3_vy+",      [0.0, 0.05, 0.0],  14.0, False, 0.05400),
        (onnx_path, D3_XML,  "d3_vy-",      [0.0, -0.05, 0.0], 14.0, False, 0.05400),
        (onnx_path, D3_XML,  "d3_wz+",      [0.0, 0.0, 0.05],  14.0, False, 0.05400),
        (onnx_path, D3_XML,  "d3_wz-",      [0.0, 0.0, -0.05], 14.0, False, 0.05400),
        # High speed & Obstacle track
        (onnx_path, S10_XML, "hi_vx+1.00",  [1.00, 0.0, 0.0],   6.0, False, 0.0),
        (onnx_path, S10_XML, "hi_vy+0.50",  [0.0, 0.50, 0.0],   6.0, False, 0.0),
        (onnx_path, S10_XML, "hi_wz+1.00",  [0.0, 0.0, 1.00],   6.0, False, 0.0),
        (onnx_path, S10_TRACK_XML, "track_+Y", [0.80, 0.0, 0.0], 16.0, True, 0.0),
    ]
    print(f"=== 1000 Hz CPU MULTI-TERRAIN AUDIT (V19 GRU): {Path(onnx_path).name} ===")
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(run_one, tasks):
            p = r["p95"]
            if r["name"] == "track_+Y":
                print(f"  {r['name']:11s} fell={int(r['fell'])} dy={r['dy']:+6.2f}m t2={r['t2']:5.1f} ddq={r['ddq']:4.1f} RP95={r['rp95'][0]:4.1f}/{r['rp95'][1]:4.1f}d")
            else:
                print(
                    f"  {r['name']:11s} fell={int(r['fell'])} v=({r['vx']:+.3f},{r['vy']:+.3f},{r['wz']:+.3f}) "
                    f"t2={r['t2']:5.1f} ddq={r['ddq']:4.1f} both={r['both']:4.1f}% gap={r['gap']:.2f}s "
                    f"p95=[{p[0]:4.1f},{p[1]:4.1f},{p[2]:4.1f},{p[3]:4.1f}] "
                    f"maxDx={r['max_dx']*100:4.1f}cm RP95={r['rp95'][0]:4.1f}/{r['rp95'][1]:4.1f}d{r['extra']}"
                )


if __name__ == "__main__":
    main()
