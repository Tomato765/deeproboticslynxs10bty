#!/usr/bin/env python3
"""
Local 7-Gate Full 1000 Hz CPU MuJoCo Audit for any S10 ONNX model (57D or 570D H=10).
Runs all 7 gates in parallel across local CPU cores in ~20s per model.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from build_corrugated_env import BASE_DIR, DEPTH_H, OUT_XML as CORR_XML, PERIOD, biarc_height

import os as _os
_SDK_CANDS = [
    Path(_os.environ["V19_SDK_S10"]) if "V19_SDK_S10" in _os.environ else None,
    BASE_DIR / "sdk_deploy/src/S10_sdk_deploy",
    BASE_DIR.parent.parent / "s10_v19_lowspeed_bundle/scripts/sdk_deploy/src/S10_sdk_deploy",
]
_SDK_S10 = next((p for p in _SDK_CANDS if p is not None and p.exists()), BASE_DIR / "sdk_deploy/src/S10_sdk_deploy")
S10_XML = _SDK_S10 / "S10_description/s10_mjcf/mjcf/S10.xml"
S10_TRACK_XML = _SDK_S10 / "S10_description/s10_mjcf/mjcf/S10_track.xml"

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

DOF_DEFAULT_POLICY = np.array([
    0.05, -0.35, 0.65, -0.05, -0.35, 0.65, 0.05, 0.35, -0.65, -0.05, 0.35, -0.65,
    0.0, 0.0, 0.0, 0.0,
], dtype=np.float32)
DOF_DEFAULT_ROBOT = np.array([
    0.05, -0.35, 0.65, 0.0, -0.05, -0.35, 0.65, 0.0, 0.05, 0.35, -0.65, 0.0, -0.05, 0.35, -0.65, 0.0,
], dtype=np.float64)
ACTION_SCALE_ROBOT = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float64)
KP_BASE = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float64)
KD_BASE = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float64)
IS_WHEEL = np.array([False, False, False, True] * 4, dtype=bool)
TAU_LIM = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float64)
WHEEL_RADIUS = 0.081


def _qri(q, v):
    w, x, y, z = q
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rp(q):
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def run_case(args):
    cid, onnx_path, xml_path, cmd, dur, start_pos, start_yaw_deg, com_y, fric_scale, stiction, is_corr = args
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_dim = int(sess.get_inputs()[0].shape[1])
    hist_len = max(1, in_dim // 57)

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = 0.001
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if com_y is not None:
        m.body_ipos[bid, 1] = com_y
    if fric_scale != 1.0:
        m.geom_friction[:, 0] *= fric_scale
    wbids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]]

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = start_pos
    half = np.deg2rad(start_yaw_deg) * 0.5
    d.qpos[3:7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
    d.qpos[7:23] = DOF_DEFAULT_ROBOT
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    cmd_arr = np.asarray(cmd, dtype=np.float32)
    last_act = np.zeros(16, dtype=np.float32)
    hist_buf = None
    prev_leg = None

    n_steps = int(dur * 50)
    vxs, vys, wzs, t2s, jmps, clrs = [], [], [], [], [], []
    fallen = False
    xy0, yaw0 = None, None
    pyaw = _yaw(d.qpos[3:7])
    uyaw = pyaw
    max_z = 0.0

    for k in range(n_steps):
        obs = np.zeros(57, dtype=np.float32)
        obs[0:3] = d.qvel[3:6] * 0.25
        obs[3:6] = _qri(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        obs[6:9] = cmd_arr
        jp = d.qpos[7:23][ROBOT2POLICY].copy()
        jp[12:16] = 0.0
        obs[9:25] = jp - DOF_DEFAULT_POLICY
        obs[25:41] = d.qvel[6:22][ROBOT2POLICY] * 0.05
        obs[41:57] = last_act

        if hist_len > 1:
            if hist_buf is None:
                hist_buf = np.repeat(obs[None, :], hist_len, axis=0)
            else:
                hist_buf[:-1] = hist_buf[1:]
                hist_buf[-1] = obs
            inp = hist_buf.reshape(1, in_dim)
        else:
            inp = obs.reshape(1, 57)

        act = sess.run([out_name], {in_name: inp})[0][0]
        last_act = act.copy()
        tmp = act[POLICY2ROBOT] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
        gpos = np.where(~IS_WHEEL, tmp, 0.0)
        gvel = np.where(IS_WHEEL, tmp, 0.0)

        leg_t = gpos[~IS_WHEEL]
        if k >= 100 and prev_leg is not None:
            jmps.append(float(np.max(np.abs(leg_t - prev_leg))))
        prev_leg = leg_t.copy()

        t2_step = 0.0
        for _ in range(20):
            tau = KP_BASE * (gpos - d.qpos[7:23]) + KD_BASE * (gvel - d.qvel[6:22])
            if stiction > 0.0:
                tau = tau - stiction * np.tanh(d.qvel[6:22] / 0.05)
            tau = np.clip(tau, -TAU_LIM, TAU_LIM)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            t2_step += float(np.sum(tau * tau)) / 20.0

        cyaw = _yaw(d.qpos[3:7])
        uyaw += (cyaw - pyaw + np.pi) % (2 * np.pi) - np.pi
        pyaw = cyaw
        roll, pitch = _rp(d.qpos[3:7])
        max_z = max(max_z, float(d.qpos[2]))
        if d.qpos[2] < 0.22 or abs(roll) > np.deg2rad(60) or abs(pitch) > np.deg2rad(60):
            fallen = True

        if k == 100:
            xy0 = d.qpos[0:2].copy()
            yaw0 = uyaw
        if k >= 100:
            v_b = _qri(d.qpos[3:7], d.qvel[0:3])
            vxs.append(float(v_b[0]))
            vys.append(float(v_b[1]))
            wzs.append(float(d.qvel[5]))
            t2s.append(t2_step)
            wpos = np.array([d.xpos[b] for b in wbids])
            if is_corr:
                # Max terrain height under 37mm tire width
                ys_off = wpos[:, 1:2] + np.linspace(-0.0185, 0.0185, 9)[None, :]
                gz = np.max(biarc_height(ys_off, PERIOD), axis=1)
            else:
                gz = np.zeros(4)
            clrs.append(wpos[:, 2] - WHEEL_RADIUS - gz)

    clrs = np.asarray(clrs)
    peak_clr_cm = np.max(clrs, axis=0) * 100.0
    n_lift = int(np.sum(peak_clr_cm > 0.5))
    air_pct = float(np.mean(np.any(clrs > 0.005, axis=1))) * 100.0

    # Dominant frequency of wz signal (for Gate 3 anti-resonance check)
    wz_arr = np.asarray(wzs) - np.mean(wzs)
    freqs = np.fft.rfftfreq(len(wz_arr), d=0.02)
    spec = np.abs(np.fft.rfft(wz_arr))
    dom_freq = float(freqs[np.argmax(spec[1:]) + 1]) if len(spec) > 1 and np.max(spec[1:]) > 1e-4 else 0.0

    return cid, {
        "vx": float(np.mean(vxs)),
        "vy": float(np.mean(vys)),
        "wz": float(np.mean(wzs)),
        "dx": float(d.qpos[0] - xy0[0]),
        "dy": float(d.qpos[1] - xy0[1]),
        "dyaw_deg": float(np.rad2deg(uyaw - yaw0)),
        "tau2": float(np.mean(t2s)),
        "max_jump": float(np.max(jmps)) if jmps else 0.0,
        "n_lift": n_lift,
        "peak_clr_cm": float(np.mean(peak_clr_cm)),
        "air_pct": air_pct,
        "dom_freq_hz": dom_freq,
        "max_z": max_z,
        "fallen": fallen,
    }


def audit_model(onnx_path: str):
    t0 = time.perf_counter()
    p = str(onnx_path)
    tasks = [
        # Flat nominal
        ("zero", p, str(S10_XML), [0, 0, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("vx+", p, str(S10_XML), [0.05, 0, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("vx-", p, str(S10_XML), [-0.05, 0, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("vy+", p, str(S10_XML), [0, 0.05, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("vy-", p, str(S10_XML), [0, -0.05, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("wz+", p, str(S10_XML), [0, 0, 0.05], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        ("wz-", p, str(S10_XML), [0, 0, -0.05], 10.0, [0, 0, 0.405], 0.0, None, 1.0, 0.0, False),
        # Sim2Real DR
        ("vy+_ccom", p, str(S10_XML), [0, 0.05, 0], 10.0, [0, 0, 0.405], 0.0, 0.0, 1.0, 0.0, False),
        ("vy+_fric", p, str(S10_XML), [0, 0.05, 0], 10.0, [0, 0, 0.405], 0.0, None, 1.4, 0.3, False),
        # Track +Y
        ("trackY", p, str(S10_TRACK_XML), [0.8, 0, 0], 16.0, [0, -1.72, 0.405], 90.0, None, 1.0, 0.0, False),
        # Corrugated Bi-Arc (2 phases + Center CoM)
        ("c_vy+_p0", p, str(CORR_XML), [0, 0.05, 0], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_vy+_p5", p, str(CORR_XML), [0, 0.05, 0], 10.0, [0, PERIOD * 0.5, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_vy-_p0", p, str(CORR_XML), [0, -0.05, 0], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_wz+_p0", p, str(CORR_XML), [0, 0, 0.05], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_wz+_p5", p, str(CORR_XML), [0, 0, 0.05], 10.0, [0, PERIOD * 0.5, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_wz-_p0", p, str(CORR_XML), [0, 0, -0.05], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, None, 1.0, 0.0, True),
        ("c_vy+_ccom", p, str(CORR_XML), [0, 0.05, 0], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, 0.0, 1.0, 0.0, True),
        ("c_wz+_ccom", p, str(CORR_XML), [0, 0, 0.05], 10.0, [0, 0, 0.405 + DEPTH_H], 0.0, 0.0, 1.0, 0.0, True),
    ]
    res = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for cid, r in ex.map(run_case, tasks):
            res[cid] = r

    # Evaluate 7 Hard Gates
    g1 = (0.042 <= res["vx+"]["vx"] <= 0.058 and 0.042 <= res["vy+"]["vy"] <= 0.058 and 0.042 <= res["wz+"]["wz"] <= 0.058)
    g2 = (res["vy+"]["n_lift"] == 4 and 2.0 <= res["vy+"]["peak_clr_cm"] <= 4.5 and res["vy+"]["air_pct"] >= 50.0)
    flat_jmp = max(res[k]["max_jump"] for k in ["vx+", "vy+", "wz+"])
    g3 = (flat_jmp < 0.08 and res["wz+"]["dom_freq_hz"] < 3.0)
    zero_drift = math.hypot(res["zero"]["dx"], res["zero"]["dy"])
    g4 = (abs(res["vy+"]["dyaw_deg"]) < 5.0 and abs(res["wz+"]["dx"]) < 0.10 and zero_drift < 0.03 and res["zero"]["tau2"] < 150)
    g5 = (res["vy+_ccom"]["vy"] >= 0.035 and abs(res["vy+_ccom"]["dyaw_deg"]) < 10.0 and
          res["vy+_fric"]["vy"] >= 0.035 and abs(res["vy+_fric"]["dyaw_deg"]) < 10.0)
    g6 = (res["vy+"]["tau2"] < 220 and res["trackY"]["dy"] >= 10.55 and not res["trackY"]["fallen"])
    c_vy_avg = 0.5 * (res["c_vy+_p0"]["vy"] + res["c_vy+_p5"]["vy"])
    c_wz_avg = 0.5 * (res["c_wz+_p0"]["wz"] + res["c_wz+_p5"]["wz"])
    c_dyaw = max(abs(res["c_vy+_p0"]["dyaw_deg"]), abs(res["c_vy+_p5"]["dyaw_deg"]))
    c_dx = max(abs(res["c_wz+_p0"]["dx"]), abs(res["c_wz+_p5"]["dx"]))
    c_jmp = max(res[k]["max_jump"] for k in ["c_vy+_p0", "c_vy+_p5", "c_wz+_p0", "c_wz+_p5"])
    c_falls = sum(int(res[k]["fallen"]) for k in res if k.startswith("c_"))
    g7 = (0.035 <= c_vy_avg <= 0.065 and -0.065 <= res["c_vy-_p0"]["vy"] <= -0.035 and
          0.035 <= c_wz_avg <= 0.065 and -0.065 <= res["c_wz-_p0"]["wz"] <= -0.035 and
          c_dyaw < 10.0 and c_dx < 0.15 and c_jmp < 0.10 and c_falls == 0)

    gates = {"G1_low": g1, "G2_lift": g2, "G3_smooth": g3, "G4_decouple": g4, "G5_dr": g5, "G6_track": g6, "G7_corr": g7}
    passed = sum(gates.values())
    print(f"\n=== 7-GATE AUDIT: {Path(onnx_path).name} ({passed}/7 PASS, {time.perf_counter()-t0:.1f}s) ===")
    print(f"G1 Low-Speed  [{'PASS' if g1 else 'FAIL'}]: vx+={res['vx+']['vx']:+.3f}, vy+={res['vy+']['vy']:+.3f}, wz+={res['wz+']['wz']:+.3f} (vx-={res['vx-']['vx']:+.3f}, vy-={res['vy-']['vy']:+.3f}, wz-={res['wz-']['wz']:+.3f})")
    print(f"G2 4/4 Lift   [{'PASS' if g2 else 'FAIL'}]: {res['vy+']['n_lift']}/4, peak_clr={res['vy+']['peak_clr_cm']:.2f}cm, air={res['vy+']['air_pct']:.0f}%")
    print(f"G3 Smooth     [{'PASS' if g3 else 'FAIL'}]: flat_jmp={flat_jmp:.3f}rad, wz+_dom_freq={res['wz+']['dom_freq_hz']:.2f}Hz")
    print(f"G4 Decouple   [{'PASS' if g4 else 'FAIL'}]: vy+_dyaw={res['vy+']['dyaw_deg']:+.1f}°, wz+_dx={res['wz+']['dx']:+.2f}m, zero_drift={zero_drift:.3f}m, zero_t2={res['zero']['tau2']:.0f}")
    print(f"G5 Sim2Real   [{'PASS' if g5 else 'FAIL'}]: cCoM vy+={res['vy+_ccom']['vy']:+.3f} ({res['vy+_ccom']['dyaw_deg']:+.1f}°), fric1.4+stic0.3 vy+={res['vy+_fric']['vy']:+.3f} ({res['vy+_fric']['dyaw_deg']:+.1f}°)")
    print(f"G6 Heat/Track [{'PASS' if g6 else 'FAIL'}]: vy+_t2={res['vy+']['tau2']:.0f}, trackY dy={res['trackY']['dy']:+.2f}m, max_z={res['trackY']['max_z']:.2f}m, fall={res['trackY']['fallen']}")
    print(f"G7 Corrugated [{'PASS' if g7 else 'FAIL'}]: vy+={res['c_vy+_p0']['vy']:+.3f}/{res['c_vy+_p5']['vy']:+.3f} (dyaw={c_dyaw:.1f}°), vy-={res['c_vy-_p0']['vy']:+.3f}, wz+={res['c_wz+_p0']['wz']:+.3f}/{res['c_wz+_p5']['wz']:+.3f} (dx={c_dx:.2f}m), wz-={res['c_wz-_p0']['wz']:+.3f}, jmp={c_jmp:.3f}, falls={c_falls}, cCoM vy+={res['c_vy+_ccom']['vy']:+.3f}/wz+={res['c_wz+_ccom']['wz']:+.3f}")
    return {"gates": gates, "passed": passed, "metrics": res}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    out = audit_model(args.onnx_path)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
