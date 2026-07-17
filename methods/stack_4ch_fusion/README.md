# Normalized 4-Channel Stack (stack_4ch)

**Baseline — input-level channel-stacking strategy.** Concatenates the visible
RGB image and the IR channel into a 4-channel `(R, G, B, IR)` tensor, following
EGD-YOLO (arXiv:2510.10765), Illumination-aware Faster R-CNN (Li et al., *Pattern
Recognition* 2019), and SuperYOLO (Zhang et al., IEEE TNNLS 2023).

## How it works

1. **RGB**: divide by 255, standardize with ImageNet statistics
   (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`).
2. **IR**: per-image min-max to `[0,1]`, then standardize with **IR dataset**
   statistics (computed by `compute_ir_stats.py`) — *not* ImageNet stats. Using
   ImageNet stats on the IR channel is a common mistake that degrades accuracy.
3. **Stack** to `(H, W, 4)` float32 and save as `.npy`.

No pixel averaging means zero information loss — the network learns how to weight
the modalities.

## Why this method needs a custom training path

Unlike the other three methods, the output is a **4-channel float32 array**, not
an image. 4-channel data must be saved as `.npy` (PNG/JPEG alpha semantics are
wrong), and stock Ultralytics YOLO can neither load `.npy` nor accept a 4-channel
input. So instead of the shared `convert.py`/`train.py`, this folder ships its
own dataset builder, dataloader, and trainer that reuse Ultralytics' **model and
detection loss** while controlling the data path ourselves.

How `train_4ch.py` works:
- builds a YOLOv8n `DetectionModel` with `ch=4, nc=1`,
- transfers every shape-compatible pretrained tensor from `models/yolov8n.pt`,
  seeding the IR (4th) input channel as the **mean of the pretrained RGB
  weights** (the EGD-YOLO / Illumination-aware best practice),
- trains in a plain PyTorch loop, tracking val loss + mAP@0.5,
- writes weights and `results.json` to `runs/detect/stack_4ch/` — which
  [`evaluation/evaluate.py`](../../evaluation/) reads to include this method in the
  comparison table.

## Files

| File | Purpose |
|---|---|
| `channel_stack_4ch.py` | Core stacking + per-channel normalization |
| `compute_ir_stats.py` | Compute `ir_mean`/`ir_std` over the training split → `ir_stats.json` |
| `run_stack.py` | Batch processor → `data/fused_images/stack_4ch/*.npy` |
| `build_dataset_4ch.py` | Pair `.npy` with VOC labels, 80/20 split (list files, no copy) |
| `dataset_4ch.py` | Torch `Dataset` + collate for 4-channel `.npy` |
| `train_4ch.py` | Custom 4-channel YOLOv8n trainer |
| `patch_first_conv.py` | First-conv 3→4 channel weight-surgery helpers |

## Usage

Run from the project root:

```bash
# 1. Compute IR statistics over the training split -> ir_stats.json
python methods/stack_4ch_fusion/compute_ir_stats.py

# 2. Generate 4-channel arrays -> data/fused_images/stack_4ch/*.npy
python methods/stack_4ch_fusion/run_stack.py

# 3. Train (auto-builds the dataset; --limit caps the image count)
python methods/stack_4ch_fusion/train_4ch.py --limit 5000 --epochs 100 --batch 16
```

Quick wiring check without any data (builds the 4ch model, runs one
forward/backward/step on synthetic input):

```bash
python methods/stack_4ch_fusion/train_4ch.py --smoke
```

`train_4ch.py` flags: `--limit`, `--epochs`, `--batch`, `--imgsz`, `--device`,
`--build` (force dataset rebuild), `--smoke`.
