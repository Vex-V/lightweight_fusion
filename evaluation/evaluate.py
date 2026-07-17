"""
Compare all fusion methods after each has been fused, converted, and trained.

For every image-based method that has a trained model
(runs/detect/<name>/weights/best.pt) and a dataset (data/fused_datasets/<name>),
this script:

  1. Runs the detector's validation -> mAP@0.5, mAP@0.5:0.95, inference speed.
  2. Times the fusion preprocessing cost per image on a small sample.
  3. Writes a comparison table (comparison.csv + printed) to evaluation/.
  4. Builds a side-by-side visual grid of the fused outputs for a handful of
     dark and moderate-light scenes -> evaluation/visual_grid.png.

The 4-channel stack (stack_4ch) is not run through the stock detector here
(it needs a custom 4ch model/dataloader -- see methods/stack_4ch_fusion/README.md), but
its fusion preprocessing time is still measured for the table.

Run from the project root, after training all methods:
    python evaluation/evaluate.py
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_EVAL_DIR = Path(__file__).resolve().parent

# Make sibling fusion packages importable for preprocessing-time measurement.
sys.path.insert(0, str(_ROOT / "methods" / "lwavg_fusion"))
sys.path.insert(0, str(_ROOT / "methods" / "stack_4ch_fusion"))

# (key, run_name, dataset_dir, type, output_channels, needs_patch)
ALL_METHODS = [
    ("med_bright_v2", "med_bright_v2", _ROOT / "data" / "fused_datasets" / "med_bright_v2", "custom",   3, False),
    ("otsu_v2",       "otsu_v2",       _ROOT / "data" / "fused_datasets" / "otsu_v2",       "custom",   3, False),
    ("lwavg",         "lwavg",         _ROOT / "data" / "fused_datasets" / "lwavg",         "baseline", 3, False),
    ("stack_4ch",     None,            None,                                                "baseline", 4, True),
]
ALL_KEYS = [m[0] for m in ALL_METHODS]


def find_weights(run_name):
    """Return the best.pt for the MOST RECENTLY TRAINED matching run.

    Ultralytics suffixes repeated runs (name, name2, name-2, ...). Different runs
    may be trained on different datasets/splits, so recorded mAP is NOT comparable
    across them (a high-scoring run on an easier split would be picked wrongly).
    The newest run (by best.pt mtime) is the model that matches the dataset the
    user most recently built/trained -- that's the one we want. The regex avoids
    matching unrelated names like '<name>_v2'.
    """
    if run_name is None:
        return None
    detect = _ROOT / "runs" / "detect"
    if not detect.exists():
        return None
    pat = re.compile(rf"^{re.escape(run_name)}([ _-]?\d+)?$")
    candidates = [d / "weights" / "best.pt" for d in detect.iterdir()
                  if d.is_dir() and pat.match(d.name)
                  and (d / "weights" / "best.pt").exists()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def run_validation(weights, data_yaml):
    """Validate one model; return dict of metrics or None."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        print("  ultralytics not installed -- skipping detector validation.")
        return None
    device = 0 if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(weights))
    res = model.val(data=str(data_yaml), device=device, verbose=False)
    speed = getattr(res, "speed", {}) or {}
    infer_ms = float(speed.get("inference", 0.0))
    return {
        "map50": round(float(res.box.map50), 5),
        "map50_95": round(float(res.box.map), 5),
        "infer_ms": round(infer_ms, 3),
        "fps": round(1000.0 / infer_ms, 1) if infer_ms else None,
    }


def sample_pairs(n=10):
    """Return up to n (vis_path, ir_path) pairs, biased to span dark + moderate scenes."""
    vis_root = _ROOT / "data" / "visible"
    ir_root = _ROOT / "data" / "infrared"
    exts = (".jpg", ".jpeg", ".png")

    pairs = []
    for vp in vis_root.rglob("*"):
        if vp.suffix.lower() not in exts:
            continue
        ip = ir_root / vp.relative_to(vis_root)
        if ip.exists():
            pairs.append((vp, ip))
    if not pairs:
        return []

    # Rank by mean brightness of the visible image, then take the darkest half
    # and a moderate slice so the grid shows both regimes.
    scored = []
    for vp, ip in pairs[:300]:               # cap the scan for speed
        img = cv2.imread(str(vp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        scored.append((float(img.mean()), vp, ip))
    scored.sort(key=lambda x: x[0])
    if not scored:
        return []

    half = max(1, n // 2)
    dark = scored[:half]
    mid_start = len(scored) // 2
    moderate = scored[mid_start:mid_start + (n - half)]
    chosen = dark + moderate
    return [(vp, ip) for _, vp, ip in chosen]


def time_fusion_preprocessing(samples):
    """Return {method_key: ms_per_image} measured over the sample pairs."""
    times = {}
    if not samples:
        return times

    try:
        from luminance_weighted_avg import fuse_luminance_weighted
        from run_lwavg import load_pair as lw_load
    except Exception:
        fuse_luminance_weighted = None

    try:
        import channel_stack_4ch as cs
        from run_stack import load_pair as st_load
    except Exception:
        cs = None

    # lwavg
    if fuse_luminance_weighted is not None:
        t0 = time.perf_counter()
        k = 0
        for vp, ip in samples:
            rgb, ir = lw_load(vp, ip)
            if rgb is None:
                continue
            fuse_luminance_weighted(rgb, ir)
            k += 1
        if k:
            times["lwavg"] = round((time.perf_counter() - t0) * 1000 / k, 3)

    # stack_4ch
    if cs is not None:
        t0 = time.perf_counter()
        k = 0
        for vp, ip in samples:
            rgb, ir = st_load(vp, ip)
            if rgb is None:
                continue
            cs.stack_4ch(rgb, ir)
            k += 1
        if k:
            times["stack_4ch"] = round((time.perf_counter() - t0) * 1000 / k, 3)

    return times


def build_visual_grid(samples, out_path, thumb_w=320, included_methods=None):
    """Grid: each row = one sample; columns = visible | IR | each fused output present."""
    if not samples:
        print("  No sample pairs found -- skipping visual grid.")
        return

    all_fused_dirs = {
        "med_bright_v2": _ROOT / "data" / "fused_images" / "med_bright_v2",
        "otsu_v2":       _ROOT / "data" / "fused_images" / "otsu_v2",
        "lwavg":         _ROOT / "data" / "fused_images" / "lwavg",
    }
    if included_methods is not None:
        fused_dirs = {k: v for k, v in all_fused_dirs.items() if k in included_methods}
    else:
        fused_dirs = all_fused_dirs
    present = {k: d for k, d in fused_dirs.items() if d.exists()}
    col_labels = ["visible", "infrared"] + list(present.keys())

    def load_thumb(path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h = int(img.shape[0] * thumb_w / img.shape[1])
        return cv2.resize(img, (thumb_w, h))

    def find_fused(d, stem):
        for ext in (".jpg", ".jpeg", ".png"):
            p = d / (stem + ext)
            if p.exists():
                return p
        return None

    rows = []
    for vp, ip in samples:
        stem = vp.stem
        cells = [load_thumb(vp), load_thumb(ip)]
        for k in present:
            fp = find_fused(present[k], stem)
            cells.append(load_thumb(fp) if fp else None)

        h = next((c.shape[0] for c in cells if c is not None), thumb_w)
        cells = [c if c is not None else np.zeros((h, thumb_w, 3), np.uint8) for c in cells]
        h = min(c.shape[0] for c in cells)
        cells = [c[:h] for c in cells]
        rows.append(np.concatenate(cells, axis=1))

    w = min(r.shape[1] for r in rows)
    grid = np.concatenate([r[:, :w] for r in rows], axis=0)

    # Header strip with column labels.
    header = np.full((30, w, 3), 30, np.uint8)
    col_w = w // len(col_labels)
    for i, lab in enumerate(col_labels):
        cv2.putText(header, lab, (i * col_w + 6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    grid = np.concatenate([header, grid], axis=0)

    cv2.imwrite(str(out_path), grid)
    print(f"  Visual grid ({len(rows)} rows x {len(col_labels)} cols) -> {out_path}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Compare fusion methods. Default: all trained methods.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=f"Available methods: {', '.join(ALL_KEYS)}",
    )
    ap.add_argument(
        "--methods", "-m",
        nargs="+",
        metavar="METHOD",
        default=None,
        help="Methods to compare (e.g. --methods med_bright lwavg). Default: all.",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    if args.methods:
        unknown = [k for k in args.methods if k not in ALL_KEYS]
        if unknown:
            print(f"Unknown method(s): {unknown}. Available: {ALL_KEYS}")
            sys.exit(1)
        METHODS = [m for m in ALL_METHODS if m[0] in args.methods]
        print(f"=== Fusion method comparison: {', '.join(args.methods)} ===\n")
    else:
        METHODS = ALL_METHODS
        print("=== Fusion method comparison ===\n")

    samples = sample_pairs(n=10)
    fusion_ms = time_fusion_preprocessing(samples)

    rows = []
    for key, run_name, dataset_dir, mtype, channels, needs_patch in METHODS:
        row = {
            "method": key,
            "type": mtype,
            "channels": channels,
            "needs_model_patch": needs_patch,
            "map50": "", "map50_95": "", "infer_ms": "", "fps": "",
            "fusion_ms_per_img": fusion_ms.get(key, ""),
            "note": "",
        }

        if channels == 4:
            # stack_4ch trains via its own custom loop (methods/stack_4ch_fusion/train_4ch.py),
            # which writes runs/detect/stack_4ch/results.json. Read it if present.
            res_json = _ROOT / "runs" / "detect" / "stack_4ch" / "results.json"
            if res_json.exists():
                import json
                r = json.loads(res_json.read_text())
                row["map50"] = r.get("map50", "")
                row["map50_95"] = r.get("map50_95") or ""
                row["note"] = "custom 4ch trainer (train_4ch.py)"
                print(f"[{key}] read results.json -> mAP50={row['map50']}")
            else:
                row["note"] = "4ch: run methods/stack_4ch_fusion/train_4ch.py (custom 4ch path)"
                print(f"[{key}] no results.json yet -- train with train_4ch.py.")
            rows.append(row)
            continue

        weights = find_weights(run_name)
        data_yaml = dataset_dir / "data.yaml" if dataset_dir else None
        if weights is None or data_yaml is None or not data_yaml.exists():
            row["note"] = "not trained yet (run fuse -> convert -> train)"
            print(f"[{key}] no trained model / dataset found -- skipping.")
            rows.append(row)
            continue

        print(f"[{key}] validating {weights.relative_to(_ROOT)} ...")
        metrics = run_validation(weights, data_yaml)
        if metrics:
            row.update(metrics)
            print(f"    mAP50={metrics['map50']}  mAP50-95={metrics['map50_95']}  "
                  f"{metrics['fps']} FPS")
        rows.append(row)

    # Write CSV.
    csv_path = _EVAL_DIR / "comparison.csv"
    fields = ["method", "type", "channels", "needs_model_patch",
              "map50", "map50_95", "infer_ms", "fps", "fusion_ms_per_img", "note"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nComparison table -> {csv_path}")

    # Printed table.
    print("\n{:<12} {:<9} {:>5} {:>8} {:>10} {:>7} {:>10}".format(
        "method", "type", "ch", "mAP50", "mAP50-95", "FPS", "fuse_ms"))
    for r in rows:
        print("{:<12} {:<9} {:>5} {:>8} {:>10} {:>7} {:>10}".format(
            r["method"], r["type"], r["channels"],
            str(r["map50"]), str(r["map50_95"]), str(r["fps"]), str(r["fusion_ms_per_img"])))

    selected_keys = [m[0] for m in METHODS if m[4] != 4]  # exclude stack_4ch (no RGB fused images)
    build_visual_grid(samples, _EVAL_DIR / "visual_grid.png", included_methods=selected_keys)
    print("\nDone.")


if __name__ == "__main__":
    main()
