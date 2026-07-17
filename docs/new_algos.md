# LLVIP RGB+IR Fusion Baselines — Implementation Spec for Claude Code

## Context

We are working with the **LLVIP dataset** (Low-Light Visible–Infrared Paired dataset). It contains **16,836 aligned pairs** of visible RGB images (3-channel, 1280×1024) and infrared images (single-channel grayscale, often stored as 3-channel duplicate). All images are spatially and temporally registered. The dataset is primarily night/low-light surveillance scenes with labeled pedestrians.

We already have **2 custom fusion implementations**. We need **2 additional baseline methods** — one channel-averaging approach and one channel-stacking approach — so we can compare all four. The two baselines below are drawn from peer-reviewed, well-cited methods and represent the current best practice for each strategy.

---

## Shared Requirements (both methods)

### Dataset I/O

```
dataset/
├── visible/        # RGB images (*.jpg or *.png), 3-channel uint8
├── infrared/       # IR images (*.jpg or *.png), 1-channel or 3-ch grayscale uint8
└── labels/         # YOLO-format .txt annotations (class cx cy w h)
```

- Pair matching: filenames are identical across `visible/` and `infrared/` directories.
- If IR images are stored as 3-channel, extract only the first channel (`ir = ir[:, :, 0]`).
- Output fused images go to a new directory alongside the originals.

### Preprocessing Contract

Both methods must:

1. **Load RGB** as float32 `[0, 1]` — divide uint8 by 255.
2. **Load IR** as single-channel float32 `[0, 1]` — min-max normalize per image:
   ```python
   ir = (ir - ir.min()) / (ir.max() - ir.min() + 1e-7)
   ```
3. Ensure **spatial alignment** — assert `rgb.shape[:2] == ir.shape[:2]`.
4. The fusion output must be saveable as standard image formats for downstream detection training.

### Dependencies

Use only lightweight, commonly available libraries:

- Python 3.8+
- NumPy
- OpenCV (`cv2`)
- Pillow (optional fallback)
- scikit-image (only for metrics)

**No deep learning frameworks required** — these are pixel-level, non-learned methods.

---

## Method 1: Luminance-Weighted Average Fusion (4 → 3 channels)

### What It Is

This is a **YUV-space luminance replacement with weighted blending**, based on the Multispectral Luminance Weighted Fusion (MLWF) principle from **FMPFNet** (Wang & Zhang, Sensors 2025, DOI: 10.3390/s25103039). It is the current best-practice pixel-level averaging approach for RGB+IR fusion, specifically designed to handle the modality imbalance problem where visible-spectrum features dominate over thermal features.

The core idea: rather than naively averaging RGB and IR channels (which washes out thermal saliency), convert RGB to YUV color space, replace/blend the luminance (Y) channel with the IR signal, then convert back. This preserves chrominance from the visible image while injecting thermal contrast into the intensity channel where it matters most.

### Why This Method

- **Luminance-aware**: standard averaging treats R, G, B, IR equally, losing color fidelity. YUV-space fusion targets only the brightness axis.
- **Proven on LLVIP-class data**: FMPFNet demonstrated this outperforms naive averaging and simple alpha blending on visible-infrared datasets for downstream detection.
- **Zero parameters to learn**: entirely deterministic, pixel-level operation.
- **Outputs standard 3-channel images**: no architecture modifications needed downstream.

### Algorithm

```
Input:  RGB image (H, W, 3) float32 [0,1]
        IR  image (H, W, 1) float32 [0,1]

1. Convert RGB → YUV (BT.601):
     Y  = 0.299*R + 0.587*G + 0.114*B
     U  = -0.169*R - 0.331*G + 0.500*B + 0.5
     V  =  0.500*R - 0.419*G - 0.081*B + 0.5

2. Compute adaptive blending weight α per pixel:
     α = IR / (Y + IR + ε)          where ε = 1e-7
     — When IR is bright (hot target) and Y is dark (low light),
       α → 1.0, so IR dominates luminance.
     — When Y is bright (daytime visible) and IR is dim,
       α → 0.0, so visible luminance is preserved.

3. Blend luminance:
     Y_fused = (1 - α) * Y + α * IR

4. Reconstruct: replace Y with Y_fused, keep U and V.
     Convert YUV → RGB (BT.601 inverse):
       R = Y_fused + 1.403*(V - 0.5)
       G = Y_fused - 0.344*(U - 0.5) - 0.714*(V - 0.5)
       B = Y_fused + 1.770*(U - 0.5)

5. Clip to [0, 1] and convert back to uint8.

Output: Fused RGB image (H, W, 3) uint8
```

### Implementation Notes

- The adaptive weight α is the key differentiator from naive averaging. It is essentially an attention map derived from the ratio of IR intensity to total intensity, naturally up-weighting IR in dark regions.
- For batch processing, vectorize across the full image — no loops over pixels.
- Edge case: if IR is all zeros (broken sensor), α = 0 everywhere and the output is the original visible image (graceful fallback).
- Output filename convention: `{original_name}_lwavg.png`

### File Structure

```
fusion/
├── luminance_weighted_avg.py    # Core fusion function
├── run_lwavg.py                 # CLI batch processor
└── README.md
```

### CLI Interface

```bash
python run_lwavg.py \
  --visible_dir dataset/visible \
  --infrared_dir dataset/infrared \
  --output_dir dataset/fused_lwavg \
  --ext png
```

---

## Method 2: Normalized 4-Channel Stack (3 + 1 → 4 channels)

### What It Is

This is an **input-level channel concatenation** producing a 4-channel (R, G, B, IR) tensor, following the protocol established by **EGD-YOLO** (Arxiv 2510.10765) and validated across multiple multispectral detection papers including **Illumination-aware Faster R-CNN** (Li et al., Pattern Recognition 2019) and **SuperYOLO** (Zhang et al., IEEE TNNLS 2023). It is the current standard for early fusion via channel stacking.

The critical detail that separates good implementations from bad: **per-channel normalization with modality-aligned statistics**. RGB channels use ImageNet statistics (or dataset-computed statistics), while the IR channel uses separate per-image min-max normalization to align intensity ranges before concatenation.

### Why This Method

- **Most widely used early-fusion baseline** in multispectral detection literature.
- **Preserves all information**: no pixel averaging means zero information loss — the network decides how to weight modalities.
- **Minimal architecture change**: only the first conv layer input channels change from 3 → 4.
- **Peer-reviewed and benchmarked**: used as a baseline in virtually every RGB-T detection paper on LLVIP and KAIST.

### Algorithm

```
Input:  RGB image (H, W, 3) uint8
        IR  image (H, W, 1) uint8

1. Normalize RGB channels independently (ImageNet convention):
     For each channel c in {R, G, B}:
       rgb_norm[:,:,c] = (rgb[:,:,c] / 255.0 - mean[c]) / std[c]
     where mean = [0.485, 0.456, 0.406]
           std  = [0.229, 0.224, 0.225]

2. Normalize IR channel (per-image min-max → [0, 1]):
     ir_norm = (ir - ir.min()) / (ir.max() - ir.min() + ε)

   Then standardize with IR dataset statistics:
     ir_norm = (ir_norm - ir_mean) / ir_std
   where ir_mean and ir_std are computed over the training set.
   If not precomputed, use ir_mean = 0.5, ir_std = 0.25 as robust defaults.

3. Stack:
     fused = np.concatenate([rgb_norm, ir_norm[:,:,np.newaxis]], axis=2)
     # Result shape: (H, W, 4)

4. Save as .npy (float32) for direct dataloader consumption.
   Optionally, also save a visualization-friendly uint8 PNG for inspection:
     vis = np.concatenate([rgb_uint8, ir_uint8_3ch], axis=1)  # side-by-side

Output: 4-channel float32 array (H, W, 4)
```

### Implementation Notes

- **Do NOT save 4-channel data as standard image formats** (JPEG/PNG only support 1/3/4 channels, and 4-ch PNG alpha semantics are wrong). Use `.npy` or `.npz`.
- Provide a **dataset statistics computation script** that walks the training split and computes `ir_mean` and `ir_std`. This is important — using ImageNet stats on the IR channel is a common mistake that degrades performance.
- For downstream detection training, the dataloader must load `.npy` files and the model's first conv layer must accept `in_channels=4`. Provide a helper function that patches a standard model:

```python
def patch_first_conv(model, new_in_channels=4):
    """Replace first conv layer to accept 4 channels.
    
    Copies pretrained RGB weights and initializes the IR channel
    weight as the mean of the RGB channel weights (Kaiming-aware).
    """
    old_conv = model.conv1  # or model.backbone.stem[0], etc.
    new_conv = nn.Conv2d(
        new_in_channels, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None
    )
    with torch.no_grad():
        # Copy RGB weights
        new_conv.weight[:, :3, :, :] = old_conv.weight
        # Initialize IR channel as mean of RGB weights
        new_conv.weight[:, 3:, :, :] = old_conv.weight.mean(dim=1, keepdim=True)
        if old_conv.bias is not None:
            new_conv.bias = old_conv.bias
    model.conv1 = new_conv
    return model
```

- **Weight initialization for the 4th channel matters**. Using the mean of pretrained RGB weights is the established best practice (from EGD-YOLO and Illumination-aware Faster R-CNN). Random init for the IR channel while other channels have pretrained weights causes training instability.

### File Structure

```
fusion/
├── channel_stack_4ch.py         # Core stacking + normalization
├── compute_ir_stats.py          # Compute dataset IR mean/std
├── patch_first_conv.py          # Model patching utility
├── run_stack.py                 # CLI batch processor
└── README.md
```

### CLI Interface

```bash
# Step 1: Compute IR statistics from training set
python compute_ir_stats.py \
  --infrared_dir dataset/infrared \
  --split_file dataset/train.txt \
  --output ir_stats.json

# Step 2: Generate 4-channel stacked arrays
python run_stack.py \
  --visible_dir dataset/visible \
  --infrared_dir dataset/infrared \
  --output_dir dataset/fused_4ch \
  --ir_stats ir_stats.json
```

---

## Evaluation Plan

To fairly compare all 4 methods (2 custom + 2 baselines), run the same downstream detector on each fused dataset:

| Method | Output Channels | Needs Model Patch? | Type |
|---|---|---|---|
| Custom Method A | (your spec) | (your spec) | Custom |
| Custom Method B | (your spec) | (your spec) | Custom |
| Luminance-Weighted Avg | 3 | No | Baseline (averaging) |
| 4-Channel Stack | 4 | Yes (first conv) | Baseline (stacking) |

### Metrics to Report

- **mAP@0.5** and **mAP@0.5:0.95** on LLVIP test set
- **Inference FPS** (fusion preprocessing + model forward pass)
- **Fusion preprocessing time** per image (ms)
- Visual comparison grid: pick 10 representative pairs (5 very dark, 5 moderate light) and show all 4 fusion outputs side by side

### Ablation Worth Running

For the Luminance-Weighted Average method, compare against:
- Naive RGB-IR average (simple `(R+G+B+IR)/4` flattened to 3ch) — to show the YUV-space approach is not trivially replaceable
- Fixed α = 0.5 blending — to show adaptive weighting matters

For the 4-Channel Stack method, compare against:
- No IR normalization (raw uint8 concat) — to show normalization matters
- Random init for 4th channel weight — to show mean-init matters

---

## References

1. **LLVIP Dataset**: Jia et al., "LLVIP: A Visible-infrared Paired Dataset for Low-light Vision," ICCV 2021 Workshop. [arXiv:2108.10831](https://arxiv.org/abs/2108.10831)
2. **FMPFNet / MLWF**: Wang & Zhang, "Real-Time Aerial Multispectral Object Detection with Dynamic Modality-Balanced Pixel-Level Fusion," Sensors 2025. [DOI:10.3390/s25103039](https://doi.org/10.3390/s25103039)
3. **EGD-YOLO (4ch stack)**: "EGD-YOLO: A Lightweight Multimodal Framework for Robust Drone-Bird Discrimination," arXiv 2510.10765
4. **SuperYOLO (pixel fusion)**: Zhang et al., "SuperYOLO: Super Resolution Assisted Object Detection in Multimodal Remote Sensing Imagery," IEEE TNNLS 2023. [GitHub](https://github.com/icey-zhang/SuperYOLO)
5. **Illumination-aware Faster R-CNN**: Li et al., "Illumination-aware Faster R-CNN for Robust Multispectral Pedestrian Detection," Pattern Recognition 2019.