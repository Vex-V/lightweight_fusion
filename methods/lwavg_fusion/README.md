# Luminance-Weighted Average Fusion (lwavg)

**Baseline — pixel-level averaging strategy.** YUV-space luminance replacement
with adaptive per-pixel blending, based on the Multispectral Luminance Weighted
Fusion (MLWF) principle from FMPFNet (Wang & Zhang, *Sensors* 2025,
[DOI:10.3390/s25103039](https://doi.org/10.3390/s25103039)).

## How it works

For each registered RGB+IR pair:

1. Convert the visible RGB image to YUV (BT.601).
2. Compute an adaptive blend weight per pixel: `α = IR / (Y + IR + ε)`. IR
   dominates the luminance where it is bright and the visible image is dark
   (the low-light case); the visible luminance is preserved where it is already
   bright.
3. Blend luminance: `Y_fused = (1 - α)·Y + α·IR`.
4. Reconstruct RGB from `(Y_fused, U, V)` and clip to `[0, 1]`.

Output is a standard **3-channel** image — no downstream model changes needed.
If the IR frame is all zeros, `α = 0` everywhere and the output is the original
visible image (graceful fallback).

## Files

| File | Purpose |
|---|---|
| `luminance_weighted_avg.py` | Core, vectorized fusion function `fuse_luminance_weighted(rgb, ir)` |
| `run_lwavg.py` | Batch processor over the LLVIP pairs |
| `convert.py` | VOC → YOLO conversion + 80/20 split |
| `train.py` | Fine-tune YOLOv8n on the fused dataset |

## Usage

Run from the project root:

```bash
# 1. Fuse: data/visible + data/infrared -> data/fused_images/lwavg/
python methods/lwavg_fusion/run_lwavg.py

# 2. Build YOLO dataset -> data/fused_datasets/lwavg/
python methods/lwavg_fusion/convert.py

# 3. Train (results -> runs/detect/lwavg/)
python methods/lwavg_fusion/train.py
```

`run_lwavg.py` accepts `--visible_dir`, `--infrared_dir`, `--output_dir`,
`--ext`, and `--limit` overrides; defaults point at the repo's `data/` tree.
