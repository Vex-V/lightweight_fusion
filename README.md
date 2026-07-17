# LLVIP RGB+IR Fusion — Person Detection Benchmark

A benchmark that compares **four RGB+IR fusion strategies** on the
[LLVIP dataset](https://bupt-ai-cz.github.io/LLVIP/), then trains a YOLOv8 person
detector on each fused dataset to see which fusion helps detection most.

The motivation: infrared is good at finding people in low light but lacks fine
structural detail; the visible image has detail but fails in the dark. Fusing the
two should give the detector the best of both. There are many ways to fuse — this
repo implements four and compares them head-to-head on identical input pairs.

---

## The four methods

| Folder | Method | Strategy | Output | Trainer |
|---|---|---|---|---|
| `methods/med_bright_merge/` | Median-brightness Canny edge overlay | Custom (edges) | 3-ch image | stock YOLO (`train.py`) |
| `methods/otsu_merge/` | Otsu-threshold Canny edge overlay | Custom (edges) | 3-ch image | stock YOLO (`train.py`) |
| `methods/lwavg_fusion/` | Luminance-Weighted Average (YUV blend) | Baseline (averaging) | 3-ch image | stock YOLO (`train.py`) |
| `methods/stack_4ch_fusion/` | Normalized 4-channel `(R,G,B,IR)` stack | Baseline (stacking) | 4-ch `.npy` | custom 4ch YOLO (`train_4ch.py`) |

- **med_bright / otsu** overlay Canny edges from the visible image onto the IR
  image; they differ only in how the per-tile Canny threshold is chosen.
- **lwavg** replaces the visible luminance with an adaptive IR/visible blend in
  YUV space (FMPFNet MLWF principle).
- **stack_4ch** concatenates RGB + IR into a 4-channel tensor with
  modality-aligned normalization (EGD-YOLO protocol). Stock YOLO can't ingest
  4-channel `.npy`, so it ships its own dataset/dataloader/trainer that reuse
  Ultralytics' model + loss — see [`methods/stack_4ch_fusion/README.md`](methods/stack_4ch_fusion/README.md).

---

## Common pipeline

Every image-based method follows the same three steps, reading the **same**
registered pairs in `data/visible/` + `data/infrared/`:

```
data/visible/ + data/infrared/
        │   (fuse)
        ▼
data/fused_images/<method>/          # intermediate fused outputs
        │   (convert.py: VOC → YOLO, 80/20 split)
        ▼
data/fused_datasets/<method>/        # YOLO-format training dataset
        │   (train.py)
        ▼
runs/detect/<method>/                # trained YOLOv8n model
```

Then `evaluation/` compares all trained models.

---

## Project structure

```
LLVIP/
├── data/
│   ├── Annotations/            Pascal VOC XML annotations (shared by all methods)
│   ├── infrared/               Raw IR images — train/ and test/
│   ├── visible/                Raw visible images — train/ and test/
│   ├── fused_images/           Intermediate fused outputs, one subfolder per method
│   │   ├── med_bright/  otsu/  lwavg/   (images)
│   │   └── stack_4ch/          (.npy 4-channel arrays)
│   └── fused_datasets/         YOLO-format training datasets, one per method
│       ├── med_bright/  otsu/  lwavg/
│       │   ├── images/{train,val}/  labels/{train,val}/  data.yaml
│
├── methods/
│   ├── med_bright_merge/       Method 1 — merge2.py, convert.py, train.py, visualize_annotations.py
│   ├── otsu_merge/             Method 2 — same scripts, Otsu thresholding
│   ├── lwavg_fusion/           Method 3 — luminance_weighted_avg.py, run_lwavg.py, convert.py, train.py
│   └── stack_4ch_fusion/       Method 4 — channel_stack_4ch.py, compute_ir_stats.py, run_stack.py, patch_first_conv.py
├── evaluation/                 evaluate.py — compares all trained methods
│
├── models/yolov8n.pt           YOLOv8 Nano base weights
├── runs/detect/                Training outputs, one run per method
├── dvclive/                    Training metrics and plots (DVC)
├── dvc.yaml
└── README.md
```

---

## Controlling the image count (`--limit`)

Training four models on all ~15k images is slow. Every fusion, convert, and
training entrypoint accepts `--limit N` so you can train each model on the same
smaller subset (e.g. 5k). Pass the **same** `--limit` to the fusion step and the
convert/train step.

## Usage

Run each method from the project root, then evaluate. The examples below use a
5,000-image subset. Each `*/README.md` has the per-method detail.

```bash
# --- Method 1: median-brightness edges ---
python methods/med_bright_merge/merge2.py  --limit 5000
python methods/med_bright_merge/convert.py --limit 5000
python methods/med_bright_merge/train.py

# --- Method 2: Otsu edges ---
python methods/otsu_merge/merge2.py  --limit 5000
python methods/otsu_merge/convert.py --limit 5000
python methods/otsu_merge/train.py

# --- Method 3: luminance-weighted average ---
python methods/lwavg_fusion/run_lwavg.py --limit 5000
python methods/lwavg_fusion/convert.py   --limit 5000
python methods/lwavg_fusion/train.py

# --- Method 4: 4-channel stack (custom trainer) ---
python methods/stack_4ch_fusion/compute_ir_stats.py
python methods/stack_4ch_fusion/run_stack.py        --limit 5000
python methods/stack_4ch_fusion/train_4ch.py        --limit 5000 --epochs 100 --batch 16

# --- Compare everything (run last) ---
python evaluation/evaluate.py
```

`evaluate.py` writes `evaluation/comparison.csv` (mAP@0.5, mAP@0.5:0.95, FPS,
fusion ms/image) and `evaluation/visual_grid.png`. It auto-skips methods that
have not been trained yet, so you can run it incrementally.

## Smoke test

Before a long run, verify every pipeline's core works (synthetic data, seconds,
does not touch `data/`):

```bash
python smoke_test.py
```

It checks all four fusion cores plus a full build → forward → backward → step of
the custom 4-channel model. Exit code 0 = all good.

---

## Dataset

LLVIP contains 30,976 images (15,488 visible/IR pairs): 12,025 pairs for training,
3,463 for test. All pairs are spatially and temporally registered. Annotations are
person bounding boxes in Pascal VOC format.

> Jia et al., *LLVIP: A Visible-infrared Paired Dataset for Low-light Vision*, ICCV 2021 Workshop.
> [Paper](https://arxiv.org/abs/2108.10831) · [Homepage](https://bupt-ai-cz.github.io/LLVIP/) · [GitHub](https://github.com/bupt-ai-cz/LLVIP)

Download LLVIP from the homepage above and place it under `data/` matching this layout:

```
data/
├── Annotations/       Pascal VOC XML, shared by all methods
├── infrared/{train,test}/
└── visible/{train,test}/
```

`data/`, `runs/`, `dvclive/`, and `models/` are gitignored (dataset + generated
training artifacts — `models/yolov8n.pt` auto-downloads via `ultralytics` on
first training run).
