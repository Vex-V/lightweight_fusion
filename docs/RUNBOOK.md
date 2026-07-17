# Runbook — Train the fusion methods and evaluate

Step-by-step commands to fuse, convert, train, and compare every method.
Commands are written for **PowerShell 5.1** (uses `; if ($?) { ... }` instead of
`&&`) and assume you run them from the project root:

```
C:\Users\.a\codes\.vscode\python\IRmerge\LLVIP\LLVIP
```

All examples train on a **5,000-image subset** (`--limit 5000`). Change the number
to train on more/fewer images — but use the **same** `--limit` for a method's
fusion and convert steps, and the same value across all methods so the
comparison stays fair.

---

## 0. One-time checks

```powershell
# Dependencies (skip if already installed)
python -m pip install --user ultralytics opencv-python numpy pyyaml tqdm

# Confirm the GPU is visible
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Fast wiring check for all 4 pipelines (synthetic data, ~seconds, safe)
python smoke_test.py
```

> torch/torchvision must be a matched pair. For torch 2.11 use torchvision 0.26;
> if you ever reinstall, do both together:
> `python -m pip install --user --index-url https://download.pytorch.org/whl/cu130 torch torchvision`

---

## 1. Method 1 — Median-brightness Canny edges (`med_bright_v2`)

Single-channel, segmented-Canny edge overlay with non-destructive blending
(brighten instead of erase), dark/low-contrast tile gating, denoising, edge
cleanup, and true 1-channel I/O, using per-tile **linear** adaptive thresholds.
Uses a **fixed split seed (42)**.

```powershell
python med_bright_merge/merge2.py --limit 5000; if ($?) { python med_bright_merge/convert.py --limit 5000; if ($?) { python med_bright_merge/train.py } }
```

## 2. Method 2 — Otsu-threshold Canny edges (`otsu_v2`)

Same design as Method 1 but with an Otsu bimodality fallback for the per-tile
threshold instead of a fixed linear fit. Shares the same fixed split seed (42)
so it's directly comparable to Method 1.

```powershell
python otsu_merge/merge2.py --limit 5000; if ($?) { python otsu_merge/convert.py --limit 5000; if ($?) { python otsu_merge/train.py } }
```

## 3. Method 3 — Luminance-Weighted Average (`lwavg`)

```powershell
python lwavg_fusion/run_lwavg.py --limit 5000; if ($?) { python lwavg_fusion/convert.py --limit 5000; if ($?) { python lwavg_fusion/train.py } }
```

## 4. Method 4 — Normalized 4-channel stack (`stack_4ch`, custom trainer)

```powershell
python stack_4ch_fusion/compute_ir_stats.py; if ($?) { python stack_4ch_fusion/run_stack.py --limit 5000; if ($?) { python stack_4ch_fusion/train_4ch.py --limit 5000 --epochs 100 --batch 16 } }
```

---

## 5. Evaluate / compare methods (run last)

```powershell
# All trained methods
python evaluation/evaluate.py

# Or pick a subset
python evaluation/evaluate.py --methods med_bright_v2 otsu_v2 lwavg
```

Outputs:
- `evaluation/comparison.csv` — per-method mAP@0.5, mAP@0.5:0.95, FPS, fusion ms/image
- `evaluation/visual_grid.png` — side-by-side fused outputs on dark + moderate scenes

`evaluate.py` skips any method not yet trained, so you can run it incrementally.

---

## What each step writes

| Step | Reads | Writes |
|---|---|---|
| `med_bright_merge/merge2.py`, `otsu_merge/merge2.py` | `data/visible/`, `data/infrared/` | `data/fused_images/<method>_v2/` (1-channel) |
| `run_lwavg.py` | `data/visible/`, `data/infrared/` | `data/fused_images/lwavg/` |
| `run_stack.py` | `data/visible/`, `data/infrared/`, `ir_stats.json` | `data/fused_images/stack_4ch/*.npy` |
| `convert.py` | `data/fused_images/<method>/`, `data/Annotations/` | `data/fused_datasets/<method>/` |
| `build_dataset_4ch.py` (auto-run by `train_4ch.py`) | `data/fused_images/stack_4ch/`, `data/Annotations/` | `data/fused_datasets/stack_4ch/` (list files + labels) |
| `train.py` / `train_4ch.py` | `data/fused_datasets/<method>/` | `runs/detect/<method>/` |
| `evaluate.py` | `runs/detect/<method>/`, `data/fused_images/` | `evaluation/comparison.csv`, `evaluation/visual_grid.png` |

---

## Notes

- **GPU**: the trainers auto-select GPU 0 and print the device on start; they fall
  back to CPU with a warning if CUDA is unavailable.
- **Speed**: YOLOv8n is often data-bound. To speed up training, add
  `cache='disk'` and `workers=8` to the `model.train(...)` call in each
  `train.py` (and `--workers 8` for `train_4ch.py`). Keep these identical across
  all four methods.
- **VRAM (4060, 8 GB)**: if you hit CUDA out-of-memory, lower `batch` (e.g. 16)
  in the `train.py` files, or `--batch 8` for `train_4ch.py`. `batch=-1` lets
  Ultralytics auto-pick.
- **stack_4ch caveat**: it uses a from-scratch training loop with stretch-resize
  (no letterbox/augmentation), so its absolute mAP isn't perfectly comparable to
  the three stock-YOLO methods — treat it as a faithful baseline, not a tuned one.
- **Fusion tunables**: the fusion params (`EDGE_BOOST`, `TILE_MEAN_MIN`,
  `TILE_STD_MIN`, `CANNY_SIGMA`, `BIMODAL_STD`, `EDGE_MIN_AREA`) are reasonable
  defaults at the top of each `merge2.py`, not tuned — adjust there if results
  disappoint. The 1-channel memory win lands in fusion + live inference;
  Ultralytics still re-expands to 3ch at train time.

---

## Quick reference — line-by-line (no auto-stop on failure)

If you prefer plain sequential commands without the `if ($?)` guards:

```powershell
python smoke_test.py

python med_bright_merge/merge2.py --limit 5000
python med_bright_merge/convert.py --limit 5000
python med_bright_merge/train.py

python otsu_merge/merge2.py --limit 5000
python otsu_merge/convert.py --limit 5000
python otsu_merge/train.py

python lwavg_fusion/run_lwavg.py --limit 5000
python lwavg_fusion/convert.py --limit 5000
python lwavg_fusion/train.py

python stack_4ch_fusion/compute_ir_stats.py
python stack_4ch_fusion/run_stack.py --limit 5000
python stack_4ch_fusion/train_4ch.py --limit 5000 --epochs 100 --batch 16

python evaluation/evaluate.py
```
