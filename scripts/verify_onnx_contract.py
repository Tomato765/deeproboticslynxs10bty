#!/usr/bin/env python3
"""Verify ONNX I/O contract, SHA-256, single-thread CPU latency, L-R mirror equivariance,
and complete 1000 Hz Official MLP baseline metrics for the official bounty submission report."""
import hashlib
import math
import sys
import time
from pathlib import Path
import numpy as np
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
    S10_XML, DOF_DEFAULT_ROBOT, ACTION_SCALE_ROBOT,
    KP_BASE, KD_BASE, IS_WHEEL, TAU_LIM, ROBOT2POLICY, POLICY2ROBOT,
    WHEEL_RADIUS, _qri
)
from audit_v19_gru_multiterrain import D5_XML, D3_XML, S10_TRACK_XML as TRACK_XML, WHEEL_BODIES, _biarc45_h

OFFICIAL_ONNX = SDK_S10 / "policy/policy.onnx"
STEP_XML = SCRIPTS / "S10_step_block_d3.xml"

MIRROR_PERM_16 = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
MIRROR_SIGN_16 = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mirror_obs_np(obs: np.ndarray) -> np.ndarray:
    p16 = np.array(MIRROR_PERM_16, dtype=np.int64)
    s16 = np.array(MIRROR_SIGN_16, dtype=np.float32)
    return np.concatenate([
        obs[0:3] * np.array([-1, 1, -1], np.float32),
        obs[3:6] * np.array([1, -1, 1], np.float32),
        obs[6:9] * np.array([1, -1, -1], np.float32),
        obs[9:25][p16] * s16,
        obs[25:41][p16] * s16,
        obs[41:57][p16] * s16,
    ], axis=0)


def mirror_act_np(act: np.ndarray) -> np.ndarray:
    p16 = np.array(MIRROR_PERM_16, dtype=np.int64)
    s16 = np.array(MIRROR_SIGN_16, dtype=np.float32)
    return act[p16] * s16


def verify_onnx_model(p: Path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    outs = sess.get_outputs()
    is_rec = len(ins) >= 2
    rng = np.random.default_rng(42)
    obs = rng.standard_normal((1, 57)).astype(np.float32) * 0.2
    h = np.zeros((1, 1, 128), dtype=np.float32) if is_rec else None

    # Warmup
    for _ in range(50):
        if is_rec:
            act, h = sess.run(None, {ins[0].name: obs, ins[1].name: h})
        else:
            act = sess.run(None, {ins[0].name: obs})[0]

    # Single-thread CPU latency (1000 calls)
    t0 = time.perf_counter()
    for _ in range(1000):
        if is_rec:
            act, h = sess.run(None, {ins[0].name: obs, ins[1].name: h})
        else:
            act = sess.run(None, {ins[0].name: obs})[0]
    dt_ms = (time.perf_counter() - t0)  # ms per call (since 1000 calls -> seconds * 1000 / 1000 = ms)

    # Exact L-R mirror equivariance test
    obs1 = rng.standard_normal(57).astype(np.float32) * 0.3
    obs1_m = mirror_obs_np(obs1)
    if is_rec:
        ha = rng.standard_normal((1, 1, 64)).astype(np.float32) * 0.2
        hb = rng.standard_normal((1, 1, 64)).astype(np.float32) * 0.2
        h1 = np.concatenate([ha, hb], axis=-1)
        h1_m = np.concatenate([hb, ha], axis=-1)
        a1, ho1 = sess.run(None, {ins[0].name: obs1[None], ins[1].name: h1})
        a2, ho2 = sess.run(None, {ins[0].name: obs1_m[None], ins[1].name: h1_m})
        err_a = float(np.max(np.abs(mirror_act_np(a1[0]) - a2[0])))
        ho1_swap = np.concatenate([ho1[..., 64:], ho1[..., :64]], axis=-1)
        err_h = float(np.max(np.abs(ho1_swap - ho2)))
    else:
        a1 = sess.run(None, {ins[0].name: obs1[None]})[0]
        a2 = sess.run(None, {ins[0].name: obs1_m[None]})[0]
        err_a = float(np.max(np.abs(mirror_act_np(a1[0]) - a2[0])))
        err_h = 0.0

    print(f"\n[ONNX CONTRACT] {p.name}")
    print(f"  Size: {p.stat().st_size:,} bytes | SHA-256: {sha256_file(p)}")
    print(f"  Inputs : {[(i.name, i.shape, i.type) for i in ins]}")
    print(f"  Outputs: {[(o.name, o.shape, o.type) for o in outs]}")
    print(f"  1-Thread CPU Latency: {dt_ms:.3f} ms/step ({1000.0/dt_ms:.0f} Hz max; 50 Hz budget = 20.0 ms -> {dt_ms/20.0*100:.2f}% CPU)")
    print(f"  Exact L-R Mirror Equivariance Error: action={err_a:.2e}, hidden={err_h:.2e}", flush=True)


def run_official_1000hz_suite():
    print("\n=== OFFICIAL MLP 1000 Hz CPU MULTI-TERRAIN BASELINE (policy.onnx) ===", flush=True)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(OFFICIAL_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def run_case(xml_path, H, name, cmd, dur=10.0, init_pos=None, init_yaw=0.0):
        m = mujoco.MjModel.from_xml_path(str(xml_path)); m.opt.timestep = 0.001
        d = mujoco.MjData(m)
        if init_pos is not None:
            d.qpos[0:3] = init_pos
        else:
            d.qpos[0:3] = [0.0, 0.0, 0.43 + H]
        d.qpos[3:7] = [math.cos(0.5 * init_yaw), 0.0, 0.0, math.sin(0.5 * init_yaw)]
        d.qpos[7:23] = DOF_DEFAULT_ROBOT
        mujoco.mj_forward(m, d)
        wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]
        last_act = np.zeros(16, dtype=np.float32); cmd_arr = np.array(cmd, dtype=np.float32)
        prev_dq_leg = d.qvel[6:22][~IS_WHEEL].copy()
        vs, t2s, ddqs, rps = [], [], [], []
        fell = False
        for step in range(int(dur * 50)):
            q = d.qpos[3:7]; grav = _qri(q, np.array([0, 0, -1.0])); omega = d.qvel[3:6] * 0.25
            qp = (d.qpos[7:23] - DOF_DEFAULT_ROBOT)[ROBOT2POLICY]; qp[IS_WHEEL[ROBOT2POLICY]] = 0.0
            dqp = d.qvel[6:22][ROBOT2POLICY] * 0.05
            obs = np.concatenate([omega, grav, cmd_arr, qp, dqp, last_act]).astype(np.float32)
            act_p = sess.run(None, {in_name: obs.reshape(1, 57)})[0][0]
            last_act = act_p.copy(); act_r = np.clip(act_p, -10.0, 10.0)[POLICY2ROBOT]
            tgt = DOF_DEFAULT_ROBOT + act_r * ACTION_SCALE_ROBOT
            t2_step = 0.0
            for _ in range(20):
                tau = np.where(IS_WHEEL, KD_BASE * (act_r * ACTION_SCALE_ROBOT - d.qvel[6:22]),
                               KP_BASE * (tgt - d.qpos[7:23]) - KD_BASE * d.qvel[6:22])
                tau = np.clip(tau, -TAU_LIM, TAU_LIM)
                d.ctrl[:] = tau; mujoco.mj_step(m, d)
                t2_step += float(np.sum(tau * tau)) / 20.0
            if grav[2] > -0.5 or d.qpos[2] < 0.15:
                fell = True
            if step >= 50:
                vb = _qri(d.qpos[3:7], d.qvel[0:3])
                vs.append([vb[0], vb[1], d.qvel[5]])
                t2s.append(t2_step)
                dq_leg = d.qvel[6:22][~IS_WHEEL]
                ddqs.append(float(np.mean(np.abs(dq_leg - prev_dq_leg)) / 0.02))
                prev_dq_leg = dq_leg.copy()
                qw, qx, qy, qz = d.qpos[3:7]
                roll = math.degrees(math.atan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy)))
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2*(qw*qy-qz*qx)))))
                rps.append([abs(roll), abs(pitch)])
        vm = np.mean(vs, 0); rp95 = np.percentile(rps, 95, 0)
        dy_tot = d.qpos[1] - (init_pos[1] if init_pos is not None else 0.0)
        print(f"  {name:12s} | fell={int(fell)} v=({vm[0]:+.3f},{vm[1]:+.3f},{vm[2]:+.3f}) t2={np.mean(t2s):5.1f} ddq={np.mean(ddqs):4.1f} RP95={rp95[0]:4.1f}/{rp95[1]:4.1f}d dy={dy_tot:+.2f}m", flush=True)

    run_case(S10_XML, 0.0, "flat_zero",   [0, 0, 0], 10.0)
    run_case(S10_XML, 0.0, "flat_vx+",    [0.05, 0, 0], 10.0)
    run_case(S10_XML, 0.0, "flat_vy+",    [0, 0.05, 0], 10.0)
    run_case(S10_XML, 0.0, "flat_vy-",    [0, -0.05, 0], 10.0)
    run_case(S10_XML, 0.0, "flat_wz+",    [0, 0, 0.05], 10.0)
    run_case(S10_XML, 0.0, "flat_wz-",    [0, 0, -0.05], 10.0)
    run_case(D3_XML, 0.054, "d3_vy+",     [0, 0.05, 0], 10.0)
    run_case(D3_XML, 0.054, "d3_wz+",     [0, 0, 0.05], 10.0)
    run_case(S10_XML, 0.0, "hi_vx+1.00",  [1.0, 0, 0], 6.0)
    run_case(S10_XML, 0.0, "hi_vy+0.50",  [0, 0.5, 0], 6.0)
    run_case(S10_XML, 0.0, "hi_wz+1.00",  [0, 0, 1.0], 6.0)
    run_case(TRACK_XML, 0.0, "track_+Y",  [0.8, 0, 0], 14.5, init_pos=[0.0, -1.72, 0.405], init_yaw=math.pi / 2.0)


def main():
    quick = ("--quick" in sys.argv)
    if OFFICIAL_ONNX.exists():
        verify_onnx_model(OFFICIAL_ONNX)
    for nm in ("policy_v19_p3r23_final.onnx", "policy_v19_p3r21m_final.onnx", "policy_v19_p3r18c_it08.onnx"):
        wp = PKG_ROOT / "weights" / nm
        if wp.exists():
            verify_onnx_model(wp)
    if not quick and OFFICIAL_ONNX.exists():
        run_official_1000hz_suite()


if __name__ == "__main__":
    main()
