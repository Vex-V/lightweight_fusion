"""
Generate two fusion comparison figures for the paper.

Fig A -- conf_paper/fig_fusion_inputs.png
    Side-by-side: Visible (RGB)  |  Infrared
    (fits in one column, ~3.5" wide)

Fig B -- conf_paper/fig_fusion_outputs.png
    2x2 grid of all four fused outputs:
    MedBright-v2  |  Otsu-v2
    LwAVG         |  stack_4ch (IR ch.)
    (fits in one column, ~3.5" wide)

Run from the project root:
    python evaluation/gen_fusion_comparison.py [--idx N]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_CONF = _ROOT / "conf_paper"
_CONF.mkdir(exist_ok=True)

# ── Load fusion modules ───────────────────────────────────────────────────────
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

sys.path.insert(0, str(_ROOT / "methods" / "lwavg_fusion"))
sys.path.insert(0, str(_ROOT / "methods" / "stack_4ch_fusion"))

mb_mod   = _load("med_bright_v2_merge", _ROOT / "methods" / "med_bright_merge" / "merge2.py")
otsu_mod = _load("otsu_v2_merge",       _ROOT / "methods" / "otsu_merge"       / "merge2.py")

from luminance_weighted_avg import fuse_luminance_weighted
from channel_stack_4ch import stack_4ch as _stack_4ch
from channel_stack_4ch import DEFAULT_IR_MEAN, DEFAULT_IR_STD

_ir_stats = _ROOT / "methods" / "stack_4ch_fusion" / "ir_stats.json"
_ir_mean, _ir_std = DEFAULT_IR_MEAN, DEFAULT_IR_STD
if _ir_stats.exists():
    s = json.loads(_ir_stats.read_text())
    _ir_mean, _ir_std = s["ir_mean"], s["ir_std"]


# ── Per-method fuse functions ─────────────────────────────────────────────────
def fuse_mb(vis_bgr, ir_gray):
    vis_g = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY)
    return mb_mod.fuse(vis_g, ir_gray)          # (H,W) uint8


def fuse_otsu(vis_bgr, ir_gray):
    vis_g = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY)
    return otsu_mod.fuse(vis_g, ir_gray)        # (H,W) uint8


def fuse_lwavg(vis_bgr, ir_gray):
    rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ir  = ir_gray.astype(np.float32)
    ir  = (ir - ir.min()) / (ir.max() - ir.min() + 1e-7)
    out = fuse_luminance_weighted(rgb, ir)
    return (out * 255.0).astype(np.uint8)       # (H,W,3) uint8 RGB


def fuse_stack(vis_bgr, ir_gray):
    rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    arr = _stack_4ch(rgb, ir_gray, _ir_mean, _ir_std)  # (H,W,4) float32
    ir_ch = arr[:, :, 3]
    lo, hi = ir_ch.min(), ir_ch.max()
    if hi > lo:
        ir_ch = (ir_ch - lo) / (hi - lo)
    return (ir_ch * 255).astype(np.uint8)       # (H,W) uint8 greyscale IR channel


# ── Image picker ─────────────────────────────────────────────────────────────
def pick_image(idx=None):
    """
    Return (vis_bgr, ir_gray, stem) for one image.
    If idx is None, picks the image with median IR brightness (representative scene).
    """
    vis_dir = _ROOT / "data" / "visible" / "train"
    ir_dir  = _ROOT / "data" / "infrared" / "train"
    exts = {".jpg", ".jpeg", ".png"}

    candidates = []
    for vp in sorted(vis_dir.iterdir()):
        if vp.suffix.lower() not in exts:
            continue
        ip = ir_dir / vp.name
        if not ip.exists():
            continue
        candidates.append((vp, ip))
        if len(candidates) >= 400:
            break

    if not candidates:
        raise RuntimeError("No images found in data/visible/train/")

    if idx is not None:
        vp, ip = candidates[idx % len(candidates)]
    else:
        # pick the one with median IR mean brightness (representative, not too dark or bright)
        scored = []
        for vp, ip in candidates:
            ir = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if ir is not None:
                scored.append((float(ir.mean()), vp, ip))
        scored.sort(key=lambda x: x[0])
        _, vp, ip = scored[len(scored) // 2]

    vis_bgr = cv2.imread(str(vp), cv2.IMREAD_COLOR)      # BGR uint8 — keep color
    ir_gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
    return vis_bgr, ir_gray, vp.stem


# ── Shared helpers ────────────────────────────────────────────────────────────
def _thumb(img, w):
    h_orig, w_orig = img.shape[:2]
    h = int(w * h_orig / w_orig)
    return cv2.resize(img, (w, h))

def _to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ── Figure A: input pair ──────────────────────────────────────────────────────
def make_inputs_figure(vis_bgr, ir_gray, thumb_w=310):
    """Side-by-side: Visible (RGB) | Infrared. Fits in one IEEE column."""
    h_orig, w_orig = vis_bgr.shape[:2]
    thumb_h = int(thumb_w * h_orig / w_orig)

    fig, (ax_vis, ax_ir) = plt.subplots(1, 2, figsize=(3.5, thumb_h / 96 + 0.3))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.04)

    ax_vis.axis("off")
    ax_vis.set_title("Visible (RGB)", fontsize=7, pad=3)
    ax_vis.imshow(_to_rgb(_thumb(vis_bgr, thumb_w)))

    ax_ir.axis("off")
    ax_ir.set_title("Infrared", fontsize=7, pad=3)
    ax_ir.imshow(_thumb(ir_gray, thumb_w), cmap="gray", vmin=0, vmax=255)

    return fig


# ── Figure B: 2×2 fusion outputs ─────────────────────────────────────────────
def make_outputs_figure(vis_bgr, ir_gray, thumb_w=310):
    """2x2 grid of the four fused outputs. Fits in one IEEE column."""
    h_orig, w_orig = vis_bgr.shape[:2]
    thumb_h = int(thumb_w * h_orig / w_orig)

    out_mb   = fuse_mb(vis_bgr, ir_gray)
    out_otsu = fuse_otsu(vis_bgr, ir_gray)
    out_lw   = fuse_lwavg(vis_bgr, ir_gray)    # uint8 RGB
    out_st   = fuse_stack(vis_bgr, ir_gray)

    GRID = [
        [("Median-Brightness\nFusion (ours)", "gray", out_mb),
         ("Otsu Fusion (ours)",               "gray", out_otsu)],
        [("LwAVG",                            "rgb",  cv2.cvtColor(out_lw, cv2.COLOR_RGB2BGR)),
         ("stack_4ch (IR ch.)",               "gray", out_st)],
    ]

    panel_w_in = thumb_w / 96
    panel_h_in = thumb_h / 96
    fig, axes = plt.subplots(2, 2,
                             figsize=(panel_w_in * 2 + 0.05, panel_h_in * 2 + 0.55))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01,
                        hspace=0.12, wspace=0.04)

    for r, row in enumerate(GRID):
        for c, (label, kind, img) in enumerate(row):
            ax = axes[r, c]
            ax.axis("off")
            ax.set_title(label, fontsize=7, pad=3)
            t = _thumb(img, thumb_w)
            if kind == "rgb":
                ax.imshow(_to_rgb(t))
            else:
                ax.imshow(t, cmap="gray", vmin=0, vmax=255)

    return fig


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=None,
                    help="index into sorted train list (default: median IR brightness)")
    args = ap.parse_args()

    print("Loading image pair...")
    vis_bgr, ir_gray, stem = pick_image(args.idx)
    print(f"  Using: {stem}  ({vis_bgr.shape[1]}x{vis_bgr.shape[0]})")

    print("Generating input pair figure...")
    fig_a = make_inputs_figure(vis_bgr, ir_gray)
    out_a = _CONF / "fig_fusion_inputs.png"
    fig_a.savefig(out_a, dpi=200, bbox_inches="tight")
    plt.close(fig_a)
    print(f"  Saved {out_a}")

    print("Running all 4 fusion methods...")
    fig_b = make_outputs_figure(vis_bgr, ir_gray)
    out_b = _CONF / "fig_fusion_outputs.png"
    fig_b.savefig(out_b, dpi=200, bbox_inches="tight")
    plt.close(fig_b)
    print(f"  Saved {out_b}")


if __name__ == "__main__":
    main()
