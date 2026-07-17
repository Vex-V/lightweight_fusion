"""
Generate all paper figures from training results and benchmark data.

Creates in conf_paper/:
  fig_training.png   -- training box loss + val mAP50 for the 3 detection methods
  fig_benchmark.png  -- runtime and peak memory bar charts for all 4 methods

Run from the project root:
    python evaluation/gen_figures.py
"""

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_CONF = _ROOT / "conf_paper"
_CONF.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.3,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Style map ────────────────────────────────────────────────────────────────
METHOD_STYLE = {
    "Median-Brightness Fusion": {"color": "#2166ac", "ls": "-",  "lw": 1.4},
    "Otsu Fusion":              {"color": "#d6604d", "ls": "--", "lw": 1.4},
    "LwAVG":                    {"color": "#1a9850", "ls": ":",  "lw": 1.6},
}

# Map display name -> results CSV
RUNS = {
    "Median-Brightness Fusion": _ROOT / "runs" / "detect" / "med_bright_v2" / "results.csv",
    "Otsu Fusion":              _ROOT / "runs" / "detect" / "otsu_v2"       / "results.csv",
    "LwAVG":                    _ROOT / "runs" / "detect" / "lwavg-3"       / "results.csv",
}


def load_results(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): float(v.strip()) for k, v in row.items()})
    return rows


def smooth(vals, w=5):
    if len(vals) <= w:
        return np.array(vals)
    return np.convolve(vals, np.ones(w) / w, mode="valid")


# ── Figure 1: Training curves ─────────────────────────────────────────────────
SMOOTH_W = 4
fig, (ax_loss, ax_map) = plt.subplots(1, 2, figsize=(6.5, 2.5))

for name, csv_path in RUNS.items():
    if not csv_path.exists():
        print(f"  WARNING: {csv_path} not found -- skipping {name}")
        continue
    rows = load_results(csv_path)
    epochs   = np.array([r["epoch"] for r in rows])
    box_loss = np.array([r["train/box_loss"] for r in rows])
    map50    = np.array([r["metrics/mAP50(B)"] for r in rows])
    sty = METHOD_STYLE[name]

    # smooth, keeping epoch alignment
    e_sm  = epochs[SMOOTH_W - 1:]
    bl_sm = smooth(box_loss, SMOOTH_W)
    m_sm  = smooth(map50,    SMOOTH_W)

    ax_loss.plot(e_sm, bl_sm, label=name, **sty)
    ax_map.plot( e_sm, m_sm,  label=name, **sty)

ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Box Loss")
ax_loss.set_title("(a) Training Box Loss")
ax_loss.legend(loc="upper right")
ax_loss.set_xlim(left=1)

ax_map.set_xlabel("Epoch")
ax_map.set_ylabel("mAP@0.5")
ax_map.set_title("(b) Validation mAP@0.5")
ax_map.set_ylim([0.80, 1.00])
ax_map.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
ax_map.legend(loc="lower right")
ax_map.set_xlim(left=1)

fig.tight_layout(pad=1.2)
out = _CONF / "fig_training.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {out}")


# ── Figure 2: Benchmark bar charts ───────────────────────────────────────────
BENCH = {
    "Median-Brightness\nFusion": {"ms": 50.959, "mem": 15.69,  "out": 1.311,  "ch": 1},
    "Otsu Fusion":               {"ms": 57.281, "mem": 14.86,  "out": 1.311,  "ch": 1},
    "stack_4ch":                 {"ms": 65.528, "mem": 62.99,  "out": 20.972, "ch": 4},
    "LwAVG":                     {"ms": 90.412, "mem": 89.26,  "out": 3.932,  "ch": 3},
}

labels = list(BENCH.keys())
ms_vals  = [BENCH[k]["ms"]  for k in labels]
mem_vals = [BENCH[k]["mem"] for k in labels]
out_vals = [BENCH[k]["out"] for k in labels]
BAR_COLORS = ["#2166ac", "#d6604d", "#762a83", "#1a9850"]

x = np.arange(len(labels))
W = 0.55

fig, (ax_rt, ax_mem) = plt.subplots(1, 2, figsize=(6.5, 2.5))

bars = ax_rt.bar(x, ms_vals, W, color=BAR_COLORS, edgecolor="k", linewidth=0.5, zorder=3)
ax_rt.set_xticks(x)
ax_rt.set_xticklabels(labels, fontsize=7)
ax_rt.set_ylabel("ms / image")
ax_rt.set_title("(a) Fusion Runtime")
ax_rt.grid(axis="y", zorder=0)
ax_rt.set_axisbelow(True)
for bar, val in zip(bars, ms_vals):
    ax_rt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
               f"{val:.1f}", ha="center", va="bottom", fontsize=6.5)

bars = ax_mem.bar(x, mem_vals, W, color=BAR_COLORS, edgecolor="k", linewidth=0.5, zorder=3)
ax_mem.set_xticks(x)
ax_mem.set_xticklabels(labels, fontsize=7)
ax_mem.set_ylabel("Peak RSS (MB / image)")
ax_mem.set_title("(b) Peak Preprocessing Memory")
ax_mem.grid(axis="y", zorder=0)
ax_mem.set_axisbelow(True)
for bar, val in zip(bars, mem_vals):
    ax_mem.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=6.5)

fig.tight_layout(pad=1.2)
out = _CONF / "fig_benchmark.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {out}")


# ── Figure 3: Output representation size bar chart ───────────────────────────
# Shows the per-frame buffer size difference (relevant for video pipeline)
fig, ax = plt.subplots(figsize=(3.4, 3.0))   # taller to prevent label/title overlap

bars = ax.bar(x, out_vals, W, color=BAR_COLORS, edgecolor="k", linewidth=0.5, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel("MB / image")
ax.set_title("Output Buffer Size per Frame", pad=10)
ax.set_ylim(0, max(out_vals) * 1.45)          # 45 % headroom above tallest bar
ax.grid(axis="y", zorder=0)
ax.set_axisbelow(True)

# Annotate channel type — two-line label above each bar
ch_label = ["1ch\nuint8", "1ch\nuint8", "4ch\nfloat32", "3ch\nuint8"]
for bar, val, cl in zip(bars, out_vals, ch_label):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{val:.2f}\n{cl}", ha="center", va="bottom", fontsize=5.5)

fig.tight_layout(pad=1.0)
out = _CONF / "fig_outsize.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {out}")
