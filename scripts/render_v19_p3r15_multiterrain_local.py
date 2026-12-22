#!/usr/bin/env python3
"""Local 1000 Hz CPU MuJoCo multi-terrain demo video renderer for V19 P3r15 checkpoints."""
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import onnxruntime as ort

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
DOF_DEFAULT_ROBOT = np.array([
    0.05, -0.35, 0.65, 0.0,
    -0.05, -0.35, 0.65, 0.0,
    0.05, 0.35, -0.65, 0.0,
    -0.05, 0.35, -0.65, 0.0,
], dtype=np.float64)
ACTION_SCALE_ROBOT = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float64)
KP_BASE = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float64)
KD_BASE = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float64)
IS_WHEEL = np.array([False, False, False, True] * 4, dtype=bool)
TAU_LIM = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float64)
WHEEL_RADIUS = 0.081
WHEEL_BODIES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]


def qri(q, v):
    w, x, y, z = q
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def biarc45_h_and_sec(y: float, H: float):
    if H <= 0.0:
        return 0.0, 1.0
    theta = math.radians(45.0)
    R = H / (2.0 * (1.0 - math.cos(theta)))
    qP = R * math.sin(theta)
    P = 4.0 * qP
    u = y % P
    if u <= qP:
        h = (H - R) + math.sqrt(max(0.0, R * R - u * u))
        dy = u
    elif u <= 3.0 * qP:
        dy = u - 2.0 * qP
        h = R - math.sqrt(max(0.0, R * R - dy * dy))
    else:
        dy = u - P
        h = (H - R) + math.sqrt(max(0.0, R * R - dy * dy))
    denom = math.sqrt(max((0.65 * R) ** 2, R * R - dy * dy))
    sec = min(1.45, max(1.0, R / denom))
    return h, sec


def to_win_path(p: str) -> str:
    if p.startswith("/mnt/") and len(p) > 6 and p[6] == "/":
        drive = p[5].upper()
        return f"{drive}:{p[6:]}"
    return p


def render_demo(onnx_path: str, out_mp4: str, label: str = "V19 P3r15c-it26", width=640, height=480, fps=25):
    t0 = time.time()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    in_name = ins[0].name
    h_in_name = ins[1].name
    h_dim = int(ins[1].shape[2])

    scripts_dir = Path(__file__).resolve().parent
    _sdk_cands = [
        Path(os.environ["V19_SDK_S10"]) if "V19_SDK_S10" in os.environ else None,
        scripts_dir / "sdk_deploy/src/S10_sdk_deploy",
        scripts_dir.parent.parent / "s10_v19_lowspeed_bundle/scripts/sdk_deploy/src/S10_sdk_deploy",
    ]
    _sdk_s10 = next((p for p in _sdk_cands if p is not None and p.exists()), scripts_dir / "sdk_deploy/src/S10_sdk_deploy")
    s10_xml = _sdk_s10 / "S10_description/s10_mjcf/mjcf/S10.xml"
    d5_xml = scripts_dir / "S10_corrugated_d5_45.xml"
    d3_xml = scripts_dir / "S10_corrugated_d3_45.xml"
    track_xml = _sdk_s10 / "S10_description/s10_mjcf/mjcf/S10_track.xml"
    step_xml = scripts_dir / "S10_step_block_d3.xml"
    if not step_xml.exists():
        txt = s10_xml.read_text(encoding="utf-8")
        mesh_dir = (s10_xml.parent / "../meshes").resolve()
        txt = txt.replace('meshdir="../meshes/"', f'meshdir="{mesh_dir}/"').replace('meshdir="../meshes"', f'meshdir="{mesh_dir}"')
        block_geom = (
            '    <geom name="step_block_d3" type="box" pos="0 0.7000 0.0270" '
            'size="2.5 0.3500 0.0270" rgba="0.82 0.45 0.18 1.0" '
            'friction="1.0 0.005 0.0001" contype="1" conaffinity="1"/>\n'
            '  </worldbody>'
        )
        step_xml.write_text(txt.replace("</worldbody>", block_geom, 1), encoding="utf-8")

    segments = [
        {"title": "Flat | vy=+0.05", "xml": s10_xml, "H": 0.0, "cmd_fn": lambda t: [0.0, +0.05, 0.0], "dur": 7.0, "cam_azim": 145.0, "cam_dist": 1.45},
        {"title": "Flat | wz=+0.05", "xml": s10_xml, "H": 0.0, "cmd_fn": lambda t: [0.0, 0.0, +0.05], "dur": 7.0, "cam_azim": 135.0, "cam_dist": 1.45},
        {
            "title": "Flat | Switch: vy+ -> Zero -> vy-",
            "xml": s10_xml, "H": 0.0,
            "cmd_fn": lambda t: [0.0, +0.05, 0.0] if t < 3.5 else ([0.0, 0.0, 0.0] if t < 7.0 else [0.0, -0.05, 0.0]),
            "dur": 10.5, "cam_azim": 145.0, "cam_dist": 1.45,
        },
        {"title": "D/5 (18.9mm) | vy=+0.05", "xml": d5_xml, "H": 0.01894, "cmd_fn": lambda t: [0.0, +0.05, 0.0], "dur": 6.5, "cam_azim": 145.0, "cam_dist": 1.50},
        {"title": "D/5 (18.9mm) | wz=+0.05", "xml": d5_xml, "H": 0.01894, "cmd_fn": lambda t: [0.0, 0.0, +0.05], "dur": 6.5, "cam_azim": 135.0, "cam_dist": 1.50},
        {"title": "D/3 (54mm) | vy=+0.05 yaw=0d", "xml": d3_xml, "H": 0.05400, "cmd_fn": lambda t: [0.0, +0.05, 0.0], "dur": 7.0, "cam_azim": 145.0, "cam_dist": 1.55},
        {"title": "D/3 (54mm) | vy=+0.05 yaw=135d (Diag)", "xml": d3_xml, "H": 0.05400, "yaw0": 135.0, "cmd_fn": lambda t: [0.0, +0.05, 0.0], "dur": 7.5, "cam_azim": 225.0, "cam_dist": 1.55},
        {"title": "D/3 (54mm) | wz=+0.05 yaw=0d", "xml": d3_xml, "H": 0.05400, "cmd_fn": lambda t: [0.0, 0.0, +0.05], "dur": 7.0, "cam_azim": 135.0, "cam_dist": 1.55},
        {"title": "D/3 (54mm) | wz=+0.05 yaw=90d (Trough)", "xml": d3_xml, "H": 0.05400, "yaw0": 90.0, "cmd_fn": lambda t: [0.0, 0.0, +0.05], "dur": 8.0, "cam_azim": 180.0, "cam_dist": 1.55},
        {"title": "D/3 (54mm) | wz=-0.05 yaw=0d", "xml": d3_xml, "H": 0.05400, "cmd_fn": lambda t: [0.0, 0.0, -0.05], "dur": 7.0, "cam_azim": 135.0, "cam_dist": 1.55},
        {"title": "Obstacle Track +Y | vx=+0.80", "xml": track_xml, "H": 0.0, "cmd_fn": lambda t: [+0.80, 0.0, 0.0], "dur": 12.0, "track_y": True, "cam_azim": 155.0, "cam_dist": 2.1, "cam_elev": -18.0},
        {"title": "EXTREME (Held-Out): 1/3 D (54mm) Step Block | vy=+0.05", "xml": step_xml, "H": 0.0, "step_block": True, "cmd_fn": lambda t: [0.0, +0.05, 0.0], "dur": 46.0, "cam_azim": 150.0, "cam_dist": 1.65, "cam_elev": -15.0},
    ]

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    tmp_avi = str(out_mp4).replace(".mp4", "_raw.avi")
    writer = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))

    for seg in segments:
        m = mujoco.MjModel.from_xml_path(str(seg["xml"]))
        m.opt.timestep = 0.001
        m.mat_reflectance[:] = 0.0
        d = mujoco.MjData(m)
        if seg.get("track_y", False):
            d.qpos[0:3] = [0.0, -1.72, 0.405]
            d.qpos[3:7] = [np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)]
        else:
            yr = math.radians(seg.get("yaw0", 0.0))
            d.qpos[0:3] = [0.0, 0.0, 0.43 + seg["H"]]
            d.qpos[3:7] = [math.cos(0.5 * yr), 0.0, 0.0, math.sin(0.5 * yr)]
        d.qpos[7:23] = DOF_DEFAULT_ROBOT
        mujoco.mj_forward(m, d)

        wids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEEL_BODIES]
        renderer = mujoco.Renderer(m, height=height, width=width)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        cam.distance = seg.get("cam_dist", 1.50)
        cam.elevation = seg.get("cam_elev", -16.0)
        cam.azimuth = seg.get("cam_azim", 135.0)

        h_state = np.zeros((1, 1, h_dim), dtype=np.float32)
        last_act = np.zeros(16, dtype=np.float64)
        n_pol_steps = int(seg["dur"] * 50)
        start_xy = d.qpos[0:2].copy()
        prev_yaw = quat_yaw(d.qpos[3:7])
        unwrapped_yaw = 0.0

        for step in range(n_pol_steps):
            t_sec = step * 0.02
            cmd = np.array(seg["cmd_fn"](t_sec), dtype=np.float64)
            ang_vel = d.qvel[3:6] * 0.25
            proj_g = qri(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            jp_rob = d.qpos[7:23] - DOF_DEFAULT_ROBOT
            jp_rob[IS_WHEEL] = 0.0
            jv_rob = d.qvel[6:22] * 0.05
            obs_cur = np.concatenate([
                ang_vel, proj_g, cmd,
                jp_rob[ROBOT2POLICY], jv_rob[ROBOT2POLICY], last_act
            ]).astype(np.float32)

            outs = sess.run(None, {in_name: obs_cur.reshape(1, 57), h_in_name: h_state})
            act = np.clip(outs[0][0].astype(np.float64), -10.0, 10.0)
            h_state = outs[1]
            last_act = act.copy()

            tmp = act[POLICY2ROBOT] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
            gpos = np.where(~IS_WHEEL, tmp, 0.0)
            gvel = np.where(IS_WHEEL, tmp, 0.0)

            tau2_sum = 0.0
            for _ in range(20):
                q, dq = d.qpos[7:23], d.qvel[6:22]
                tau = np.clip(KP_BASE * (gpos - q) + KD_BASE * (gvel - dq), -TAU_LIM, TAU_LIM)
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
                tau2_sum += float(np.sum(tau * tau))
            tau2_mean = tau2_sum / 20.0

            cur_yaw = quat_yaw(d.qpos[3:7])
            dyaw = cur_yaw - prev_yaw
            if dyaw > np.pi:
                dyaw -= 2.0 * np.pi
            elif dyaw < -np.pi:
                dyaw += 2.0 * np.pi
            unwrapped_yaw += dyaw
            prev_yaw = cur_yaw

            if step % (50 // fps) == 0:
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                v_b = qri(d.qpos[3:7], d.qvel[0:3])
                wz = d.qvel[5]
                clrs_n = []
                for wid in wids:
                    wy = float(d.xpos[wid][1])
                    if seg.get("step_block", False):
                        hg = 0.054 if (0.35 <= wy <= 1.05) else 0.0
                        sec = 1.0
                    else:
                        hg, sec = biarc45_h_and_sec(wy, seg["H"])
                    clrs_n.append(max(0.0, ((d.xpos[wid][2] - hg) / sec - WHEEL_RADIUS) * 100.0))

                overlay = bgr.copy()
                cv2.rectangle(overlay, (0, 0), (width, 74), (18, 22, 28), -1)
                cv2.addWeighted(overlay, 0.74, bgr, 0.26, 0, bgr)
                cv2.putText(bgr, f"{label} | {seg['title']}", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 235, 160), 1, cv2.LINE_AA)
                qw_, qx_, qy_, qz_ = d.qpos[3:7]
                roll_d = math.degrees(math.atan2(2*(qw_*qx_+qy_*qz_), 1-2*(qx_*qx_+qy_*qy_)))
                pitch_d = math.degrees(math.asin(max(-1.0, min(1.0, 2*(qw_*qy_-qz_*qx_)))))
                cv2.putText(bgr, f"t={t_sec:4.1f}s | cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] | v=[{v_b[0]:+.3f},{v_b[1]:+.3f},{wz:+.3f}] | RP={roll_d:+.1f}/{pitch_d:+.1f}d | dyaw={np.degrees(unwrapped_yaw):+5.1f}d",
                            (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(bgr, f"NormClr(cm): FL={clrs_n[0]:.2f} FR={clrs_n[1]:.2f} HL={clrs_n[2]:.2f} HR={clrs_n[3]:.2f} | dxy=({d.qpos[0]-start_xy[0]:+.2f},{d.qpos[1]-start_xy[1]:+.2f})m | t2={tau2_mean:3.0f}",
                            (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (140, 210, 255), 1, cv2.LINE_AA)
                writer.write(bgr)
        renderer.close()
        print(f"Finished: {seg['title']} ({time.time()-t0:.1f}s)", flush=True)

    writer.release()
    win_ffmpeg = "/mnt/d/Software/FFmpeg/ffmpeg-master-latest-win64-gpl-shared/bin/ffmpeg.EXE"
    if shutil.which("ffmpeg"):
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_avi, "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "23", "-preset", "fast", str(out_mp4)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(tmp_avi)
    elif Path(win_ffmpeg).exists():
        subprocess.run([
            win_ffmpeg, "-y", "-i", to_win_path(tmp_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "23", "-preset", "fast", to_win_path(str(out_mp4))
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(tmp_avi)
    else:
        os.rename(tmp_avi, out_mp4)
    print(f"DONE: {out_mp4} ({Path(out_mp4).stat().st_size/1024:.1f} KB, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    onnx_p = sys.argv[1]
    out_p = sys.argv[2]
    lbl = sys.argv[3] if len(sys.argv) > 3 else Path(onnx_p).stem
    render_demo(onnx_p, out_p, label=lbl)
