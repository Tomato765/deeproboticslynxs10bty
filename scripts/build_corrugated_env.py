#!/usr/bin/env python3
"""
Generate S10_corrugated.xml with exact bi-arc corrugated terrain:
- Vehicle width W = wheel center-to-center track width from S10.xml default standing pose: 327.982 mm
- Period P = W / 5 = 65.5964 mm
- Bi-arc C1 inflection tangent angle = 60 deg to horizontal
  => R = P / (4 * sin(60 deg)) = P / (2 * sqrt(3)) = 18.9361 mm
  => Peak-to-peak depth H = 2 * R * (1 - cos(60 deg)) = R = 18.9361 mm
  <= D_wheel / 5 = 162.0 / 5 = 32.40 mm (strictly satisfied)
- Corrugation cylinder axes along world +X (z = z(y)), so robot facing +X has
  front-rear axis parallel to cylinder axes and Vy moves perpendicular to ridges.
"""
import struct
import time
from pathlib import Path
import numpy as np
import mujoco

BASE_DIR = Path(__file__).resolve().parent
S10_XML_ORIG = BASE_DIR / "sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml"
OUT_XML = BASE_DIR / "S10_corrugated.xml"
OUT_HFIELD = BASE_DIR / "corrugated_biarc.bin"

# Exact parameters from S10.xml default standing pose
W_TRACK = 0.32798202  # m (2 * 0.16399101)
D_WHEEL = 0.16200000  # m (2 * 0.081)
PERIOD = W_TRACK / 5.0  # 0.0655964 m
ARC_R = PERIOD / (2.0 * np.sqrt(3.0))  # 0.01893605 m
DEPTH_H = ARC_R  # 0.01893605 m


def biarc_height(y: np.ndarray, period: float = PERIOD) -> np.ndarray:
    """Exact C1 symmetric bi-arc profile with 60 deg inflection slope, z in [0, R]."""
    R = period / (2.0 * np.sqrt(3.0))
    q = period / 4.0  # R * sin(60 deg)
    u = np.mod(y, period)
    z = np.empty_like(u, dtype=np.float64)
    m1 = u <= q
    m2 = (u > q) & (u < 3.0 * q)
    m3 = u >= 3.0 * q
    z[m1] = np.sqrt(np.maximum(R * R - u[m1] ** 2, 0.0))
    z[m2] = R - np.sqrt(np.maximum(R * R - (u[m2] - 2.0 * q) ** 2, 0.0))
    z[m3] = np.sqrt(np.maximum(R * R - (period - u[m3]) ** 2, 0.0))
    return z


def build_corrugated_xml(half_x: float = 2.0, half_y: float = 2.0, dy: float = 0.002, ncol: int = 8):
    nrow = int(round((2.0 * half_y) / dy)) + 1
    ys = np.linspace(-half_y, half_y, nrow, dtype=np.float64)
    zs = biarc_height(ys, PERIOD)
    z_norm = (zs / DEPTH_H).astype(np.float32)

    # Verify geometry numerically
    dz_dy = np.gradient(zs, ys)
    max_slope_deg = np.rad2deg(np.arctan(np.max(np.abs(dz_dy))))
    print(f"Bi-arc terrain: W_track={W_TRACK*1000:.2f} mm, P={PERIOD*1000:.3f} mm, "
          f"R=H={DEPTH_H*1000:.3f} mm (<= D/5={D_WHEEL/5*1000:.2f} mm)")
    print(f"HField grid: nrow={nrow} (dy={dy*1000:.2f} mm, {PERIOD/dy:.1f} pts/period), "
          f"ncol={ncol}, max_slope={max_slope_deg:.2f} deg, z_range=[{zs.min()*1000:.3f}, {zs.max()*1000:.3f}] mm")

    # MuJoCo hfield binary format: int32 nrow, int32 ncol, float32[nrow*ncol] (row=Y, col=X)
    grid = np.repeat(z_norm[:, None], ncol, axis=1).astype(np.float32)
    with open(OUT_HFIELD, "wb") as f:
        f.write(struct.pack("<ii", nrow, ncol))
        f.write(grid.tobytes())

    xml_text = S10_XML_ORIG.read_text(encoding="utf-8")
    # Fix meshdir to absolute path so OUT_XML can live in BASE_DIR
    mesh_abs = str((S10_XML_ORIG.parent / "../meshes").resolve()) + "/"
    xml_text = xml_text.replace('meshdir="../meshes/"', f'meshdir="{mesh_abs}"')

    # Inject hfield asset
    hfield_asset = (
        f'    <hfield name="corrugated_hf" file="{OUT_HFIELD.resolve()}" '
        f'size="{half_x:.4f} {half_y:.4f} {DEPTH_H:.6f} 0.05"/>\n'
        f'    <material name="MatCorrugated" reflectance="0.1" rgba="0.35 0.42 0.48 1"/>\n'
        f'  </asset>'
    )
    assert "</asset>" in xml_text
    xml_text = xml_text.replace("</asset>", hfield_asset, 1)

    # Replace flat floor geom with corrugated hfield geom (identical friction & condim)
    old_floor = (
        '<geom name=\'floor\' pos=\'0 0 0\' size=\'100 100 .125\' type=\'plane\' material="MatPlane" condim=\'3\'\n'
        '          friction="1 0.01 0.01" group="0"/>'
    )
    old_floor_crlf = old_floor.replace("\n", "\r\n")
    new_floor = (
        '<geom name="floor" pos="0 0 0" type="hfield" hfield="corrugated_hf" '
        'material="MatCorrugated" condim="3" friction="1 0.01 0.01" group="0"/>'
    )
    if old_floor_crlf in xml_text:
        xml_text = xml_text.replace(old_floor_crlf, new_floor, 1)
    elif old_floor in xml_text:
        xml_text = xml_text.replace(old_floor, new_floor, 1)
    else:
        raise RuntimeError("Could not locate original floor geom in S10.xml")

    OUT_XML.write_text(xml_text, encoding="utf-8")
    print(f"Saved {OUT_XML} and {OUT_HFIELD}")


def sanity_test():
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    DOF_DEFAULT = np.array([
        0.05, -0.35, 0.65, 0.0,
        -0.05, -0.35, 0.65, 0.0,
        0.05, 0.35, -0.65, 0.0,
        -0.05, 0.35, -0.65, 0.0,
    ], dtype=np.float64)
    KP = np.array([80, 80, 80, 0] * 4, dtype=np.float64)
    KD = np.array([2, 2, 2, 0.8] * 4, dtype=np.float64)
    TAU_LIM = np.array([50, 50, 50, 14] * 4, dtype=np.float64)

    mujoco.mj_resetData(model, data)
    # Place robot slightly above crest (0.405 + DEPTH_H)
    data.qpos[0:3] = [0.0, 0.0, 0.405 + DEPTH_H]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = DOF_DEFAULT
    mujoco.mj_forward(model, data)

    t0 = time.perf_counter()
    for _ in range(2000):  # 2.0 s @ 1000 Hz
        tau = np.clip(KP * (DOF_DEFAULT - data.qpos[7:23]) - KD * data.qvel[6:22], -TAU_LIM, TAU_LIM)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t0
    print(f"2.0s (2000 steps) PD stand on corrugated hfield took {dt:.3f}s "
          f"(~{dt*5:.2f}s per 10s ep) | final base_z={data.qpos[2]:.4f}m, ncon={data.ncon}")


if __name__ == "__main__":
    build_corrugated_xml(half_x=2.0, half_y=2.0, dy=0.002, ncol=8)
    sanity_test()
