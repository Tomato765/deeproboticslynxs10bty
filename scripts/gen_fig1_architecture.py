#!/usr/bin/env python3
"""Ultra-clean zero-crossing V19 Architecture Diagram (6 boxes, 7 straight arrows, <70 chars)."""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

FONT_PATH = Path("/mnt/c/Windows/Fonts/msyh.ttc")
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    FONT_NAME = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    plt.rcParams["font.sans-serif"] = [FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, sub="", fc="#FFFFFF", ec="#1E3A5F", tc="#0F172A", sc="#475569", ts=12.5, ss=10.0, lw=2.0):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.020",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4,
    ))
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc, zorder=5)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=ss, color=sc, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc, zorder=5)


def arrow(ax, p0, p1, color="#334155", lw=2.2, label="", lx=None, ly=None):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=16,
        color=color, linewidth=lw, zorder=5,
    ))
    if label:
        tx = (p0[0] + p1[0]) / 2 if lx is None else lx
        ty = (p0[1] + p1[1]) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=9.8, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="none", alpha=0.95), zorder=6)


def ortho(ax, pts, color="#334155", lw=2.2, label="", lx=None, ly=None):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, zorder=5, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=16, color=color, linewidth=lw, zorder=5))
    if label and lx is not None:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=9.8, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="none", alpha=0.95), zorder=6)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.0, 5.2), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.50, 0.915, "Lynx S10 V19 控制架构", ha="center", va="center", fontsize=17.5, fontweight="bold", color="#0F172A")

    # Subtle highlight box around V19 core
    ax.add_patch(FancyBboxPatch(
        (0.285, 0.14), 0.435, 0.69, boxstyle="round,pad=0.008,rounding_size=0.024",
        facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=1.6, linestyle="--", zorder=1,
    ))

    # Main horizontal row (y=0.22..0.46, center y=0.34)
    box(ax, 0.020, 0.22, 0.115, 0.24, "本体输入", "obs · h_in", fc="#EFF6FF", ec="#2563EB", tc="#1D4ED8")
    box(ax, 0.162, 0.22, 0.105, 0.24, "左右镜像", "A / B 分支", fc="#DBEAFE", ec="#2563EB", tc="#1E40AF")

    box(ax, 0.305, 0.22, 0.185, 0.24, "等变 GRU + FiLM", "步频 α · 起伏调制 z", fc="#FFFFFF", ec="#0F766E", tc="#0F766E")
    box(ax, 0.525, 0.22, 0.178, 0.24, "冻结原厂 MLP", "+ z 残差 + foot_h", fc="#FFFFFF", ec="#475569", tc="#1E293B")

    box(ax, 0.740, 0.22, 0.110, 0.24, "等变融合", "符号一致", fc="#F5F3FF", ec="#7C3AED", tc="#6D28D9")
    box(ax, 0.875, 0.22, 0.108, 0.24, "控制输出", "actions · h_out", fc="#F5F3FF", ec="#7C3AED", tc="#6D28D9")

    # Upper perception & cost-gate block (centered over GRU + MLP)
    box(ax, 0.365, 0.59, 0.285, 0.20, "地形感知 + 代价门控", "tp0 · foot_h · C_hold vs C_step → α", fc="#FFFBEB", ec="#D97706", tc="#B45309")

    # Clean non-crossing straight horizontal arrows
    arrow(ax, (0.135, 0.34), (0.162, 0.34), color="#2563EB")
    arrow(ax, (0.267, 0.34), (0.305, 0.34), color="#0F766E")
    arrow(ax, (0.490, 0.34), (0.525, 0.34), color="#059669")
    arrow(ax, (0.703, 0.34), (0.740, 0.34), color="#7C3AED")
    arrow(ax, (0.850, 0.34), (0.875, 0.34), color="#7C3AED")

    # 3 clean upper-branch arrows (ZERO crossings!)
    ortho(ax, [(0.214, 0.46), (0.214, 0.69), (0.365, 0.69)], color="#D97706")
    arrow(ax, (0.430, 0.59), (0.430, 0.46), color="#DC2626", label="α · tp0", lx=0.430, ly=0.525)
    arrow(ax, (0.595, 0.59), (0.595, 0.46), color="#D97706", label="foot_h", lx=0.595, ly=0.525)

    out_png = out_dir / "v19_architecture_control_flow.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {out_png} ({out_png.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
