#!/usr/bin/env python3
"""
Extreme Test Case: Blind Lateral (+Y, vy=+0.05 m/s) Traversal Over a 1/3 D (54mm) Vertical Step Block.
Geometry matches user diagram:
  - Robot starts on flat ground at y=0 facing +X (leading FL/HL wheels at y=+0.20m, trailing FR/HR at y=-0.20m)
  - Rectangular vertical step block: height H = D/3 = 0.054m (54mm), y in [0.35m, 1.05m] (0.70m wide), x in [-2.5m, +2.5m]
  - Phases: Flat approach -> FL/HL step UP 54mm -> Straddle -> FR/HR step UP 54mm -> Walk on +54mm top
            -> FL/HL step DOWN 54mm -> Straddle -> FR/HR step DOWN 54mm -> Flat exit (y_base > 1.30m)
"""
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

S10_XML = SDK_S10 / "S10_description/s10_mjcf/mjcf/S10.xml"
STEP_XML = SCRIPTS / "S10_step_block_d3.xml"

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
R2P = np.array([ROBOT_ORDER.index(j) for j in POLICY_ORDER], dtype=np.int64)
P2R = np.array([POLICY_ORDER.index(j) for j in ROBOT_ORDER], dtype=np.int64)
DEF_ROB = np.array([
    0.05, -0.35, 0.65, 0.0,
    -0.05, -0.35, 0.65, 0.0,
    0.05, 0.35, -0.65, 0.0,
    -0.05, 0.35, -0.65, 0.0,
], dtype=np.float64)
ACT_SCALE_ROB = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float64)
KP_ROB = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float64)
KD_ROB = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float64)
TAU_LIM = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float64)
IS_WHEEL = np.array([False, False, False, True] * 4, dtype=bool)
WHEEL_RADIUS = 0.081
WHEEL_BODIES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]

STEP_H = 0.054   # 1/3 D = 1/3 * 162mm = 54mm
STEP_Y0 = 0.35   # step-up vertical edge
STEP_Y1 = 1.05   # step-down vertical edge (width = 0.70m, robot width ~0.40m)


def build_step_block_xml(out_xml: Path):
    txt = S10_XML.read_text(encoding="utf-8")
    # Fix relative mesh/asset paths to absolute so XML works from scripts/
    mesh_dir = (S10_XML.parent / "../meshes").resolve()
    txt = txt.replace('meshdir="../meshes/"', f'meshdir="{mesh_dir}/"').replace('meshdir="../meshes"', f'meshdir="{mesh_dir}"')
    cy = 0.5 * (STEP_Y0 + STEP_Y1)
    hy = 0.5 * (STEP_Y1 - STEP_Y0)
    hz = 0.5 * STEP_H
    block_geom = (
        f'    <geom name="step_block_d3" type="box" pos="0 {cy:.4f} {hz:.4f}" '
        f'size="2.5 {hy:.4f} {hz:.4f}" rgba="0.82 0.45 0.18 1.0" '
        f'friction="1.0 0.005 0.0001" contype="1" conaffinity="1"/>\n'
        f'  </worldbody>'
    )
    assert "</worldbody>" in txt
    txt = txt.replace("</worldbody>", block_geom, 1)
    out_xml.write_text(txt, encoding="utf-8")
    return out_xml


def qri(q, v):
    w, x, y, z = q
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def step_block_h(y: float) -> float:
    return STEP_H if (STEP_Y0 <= y <= STEP_Y1) else 0.0


def eval_policy_on_step_block(onnx_path: Path, vy_cmd: float = 0.05, dur: float = 55.0):
    m = mujoco.MjModel.from_xml_path(str(STEP_XML))
    m.opt.timestep = 0.001  # 1000 Hz CPU MuJoCo
    d = mujoco.MjData(m)
    d.qpos[0:3] = [0.0, 0.0, 0.42]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:23] = DEF_ROB
    mujoco.mj_forward(m, d)

    wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEEL_BODIES]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    is_rec = len(ins) >= 2
    h = np.zeros((1, 1, int(ins[1].shape[2])), dtype=np.float32) if is_rec else None
    last_act = np.zeros(16, dtype=np.float64)
    cmd = np.array([0.0, vy_cmd, 0.0], dtype=np.float64)

    n_steps = int(dur * 50)
    fell = False
    max_y = 0.0
    max_tilt = 0.0
    t_lead_up = None
    t_all_up = None
    t_lead_dn = None
    t_all_dn = None
    t2_list = []
    max_clr_at_wall = np.zeros(4)

    for k in range(n_steps):
        t = k * 0.02
        ang = d.qvel[3:6] * 0.25
        grav = qri(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        jp = d.qpos[7:23] - DEF_ROB
        jp[IS_WHEEL] = 0.0
        jv = d.qvel[6:22] * 0.05
        obs = np.concatenate([ang, grav, cmd, jp[R2P], jv[R2P], last_act]).astype(np.float32)

        if is_rec:
            outs = sess.run(None, {ins[0].name: obs.reshape(1, 57), ins[1].name: h})
            act = np.clip(outs[0][0].astype(np.float64), -10.0, 10.0)
            h = outs[1]
        else:
            act = np.clip(sess.run(None, {ins[0].name: obs.reshape(1, 57)})[0][0].astype(np.float64), -10.0, 10.0)
        last_act = act.copy()

        tmp = act[P2R] * ACT_SCALE_ROB + DEF_ROB
        gpos = np.where(~IS_WHEEL, tmp, 0.0)
        gvel = np.where(IS_WHEEL, tmp, 0.0)
        t2 = 0.0
        for _ in range(20):
            tau = np.clip(KP_ROB * (gpos - d.qpos[7:23]) + KD_ROB * (gvel - d.qvel[6:22]), -TAU_LIM, TAU_LIM)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            t2 += float(np.sum(tau * tau)) / 20.0
        t2_list.append(t2)

        wy = [float(d.xpos[w][1]) for w in wids]
        wz_bot = [float(d.xpos[w][2]) - WHEEL_RADIUS for w in wids]
        max_y = max(max_y, float(d.qpos[1]))

        # Track wall clearance attempts when leading wheels approach/touch step-up edge
        if 0.15 <= d.qpos[1] <= 0.30:
            for i in range(4):
                max_clr_at_wall[i] = max(max_clr_at_wall[i], wz_bot[i] * 100.0)

        # Milestones
        if t_lead_up is None and wy[0] > STEP_Y0 + 0.02 and wy[2] > STEP_Y0 + 0.02 and wz_bot[0] > 0.045 and wz_bot[2] > 0.045:
            t_lead_up = t
        if t_all_up is None and all(y > STEP_Y0 + 0.02 and zb > 0.045 for y, zb in zip(wy, wz_bot)):
            t_all_up = t
        if t_all_up is not None and t_lead_dn is None and wy[0] > STEP_Y1 + 0.04 and wy[2] > STEP_Y1 + 0.04:
            t_lead_dn = t
        if t_all_up is not None and t_all_dn is None and all(y > STEP_Y1 + 0.04 for y in wy):
            t_all_dn = t

        g_cur = qri(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g_cur[2]))))
        max_tilt = max(max_tilt, tilt)
        h_b = step_block_h(float(d.qpos[1]))
        if (d.qpos[2] - h_b) < 0.16 or g_cur[2] > -0.35:
            fell = True
            break

    status = "PASS_FULL" if (not fell and t_all_dn is not None) else (
        "FELL" if fell else (
            "STUCK_ON_TOP" if t_all_up is not None else (
                "STUCK_STRADDLE" if t_lead_up is not None else "STUCK_AT_WALL"
            )
        )
    )
    print(
        f"{onnx_path.name:32s} | {status:14s} | y_end={d.qpos[1]:+.2f}m (max={max_y:.2f}m) | "
        f"leadUp={str(round(t_lead_up,1))+'s' if t_lead_up else '-':>5s} "
        f"allUp={str(round(t_all_up,1))+'s' if t_all_up else '-':>5s} "
        f"allDn={str(round(t_all_dn,1))+'s' if t_all_dn else '-':>5s} | "
        f"maxTilt={max_tilt:4.1f}d | wallClr(cm)=[{max_clr_at_wall[0]:.1f},{max_clr_at_wall[1]:.1f},{max_clr_at_wall[2]:.1f},{max_clr_at_wall[3]:.1f}] | "
        f"t2={np.mean(t2_list):5.1f}",
        flush=True,
    )


def main():
    build_step_block_xml(STEP_XML)
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        ck = BUNDLE / "checkpoints"
        paths = [
            SDK_S10 / "policy/policy.onnx",
            ck / "policy_v19_p3r15c_it26.onnx",
            ck / "policy_v19_p3r15d_it24.onnx",
        ]
    print(f"=== Extreme Test: 1/3 D ({STEP_H*1000:.0f}mm) Vertical Step Block | Lateral vy=+0.05 m/s | y in [{STEP_Y0},{STEP_Y1}]m ===", flush=True)
    for p in paths:
        if p.exists():
            eval_policy_on_step_block(p)


if __name__ == "__main__":
    main()
