# Evaluation

Compares all four fusion methods once each has been fused, converted, and
trained. Run this **last**.

## Prerequisites

For the three image-based methods, run their three steps first so a trained
model exists under `runs/detect/<method>/`:

```bash
# med_bright
python methods/med_bright_merge/merge2.py && python methods/med_bright_merge/convert.py && python methods/med_bright_merge/train.py
# otsu
python methods/otsu_merge/merge2.py && python methods/otsu_merge/convert.py && python methods/otsu_merge/train.py
# lwavg
python methods/lwavg_fusion/run_lwavg.py && python methods/lwavg_fusion/convert.py && python methods/lwavg_fusion/train.py
# stack_4ch (fusion only; training needs a custom 4ch path)
python methods/stack_4ch_fusion/compute_ir_stats.py && python methods/stack_4ch_fusion/run_stack.py
```

## Run

```bash
python evaluation/evaluate.py
```

## Outputs

| File | Contents |
|---|---|
| `comparison.csv` | Per-method table: type, channels, mAP@0.5, mAP@0.5:0.95, inference FPS, fusion ms/image |
| `visual_grid.png` | Side-by-side fused outputs for a few dark + moderate-light scenes |

The script auto-skips any method that has not been trained yet (printing a note
in its row), so you can run it incrementally. `stack_4ch` is reported for fusion
cost and metadata only — its detector metrics require the custom 4-channel
training path described in [`../methods/stack_4ch_fusion/README.md`](../methods/stack_4ch_fusion/README.md).

## Metrics reported

- **mAP@0.5** and **mAP@0.5:0.95** on each method's validation split
- **Inference FPS** (detector forward pass)
- **Fusion preprocessing time** per image (ms), measured over a sample
