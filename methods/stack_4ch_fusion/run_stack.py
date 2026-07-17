"""
Batch processor for the normalized 4-channel stack.

Reads the registered LLVIP pairs and writes one float32 .npy array of shape
(H, W, 4) per pair into data/fused_images/stack_4ch/. Optionally writes a
side-by-side uint8 PNG (visible | IR) for visual inspection.

Run from the project root:
    python methods/stack_4ch_fusion/run_stack.py
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from channel_stack_4ch import stack_4ch, DEFAULT_IR_MEAN, DEFAULT_IR_STD

_ROOT = Path(__file__).resolve().parent.parent.parent
IMG_EXTS = ('.jpg', '.jpeg', '.png')


def print_progress(current, total, bar_len=40):
    pct = current / total if total else 1.0
    filled = int(bar_len * pct)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\rProgress: |{bar}| {pct*100:6.2f}% ({current}/{total})")
    sys.stdout.flush()


def gather_files(visible_dir):
    subs = [d.name for d in visible_dir.iterdir() if d.is_dir()] if visible_dir.exists() else []
    if subs:
        for sub in subs:
            for f in (visible_dir / sub).iterdir():
                if f.suffix.lower() in IMG_EXTS:
                    yield sub, f.name
    else:
        for f in visible_dir.iterdir():
            if f.suffix.lower() in IMG_EXTS:
                yield "", f.name


def load_pair(vis_path, ir_path):
    img_vis = cv2.imread(str(vis_path), cv2.IMREAD_COLOR)        # BGR uint8
    img_ir = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
    if img_vis is None or img_ir is None:
        return None, None
    if img_ir.ndim == 3:
        img_ir = img_ir[:, :, 0]
    if img_vis.shape[:2] != img_ir.shape[:2]:
        img_ir = cv2.resize(img_ir, (img_vis.shape[1], img_vis.shape[0]))
    rgb = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB)              # R,G,B uint8
    return rgb, img_ir


def main():
    ap = argparse.ArgumentParser(description="Normalized 4-channel RGB+IR stack")
    ap.add_argument("--visible_dir", default=str(_ROOT / "data" / "visible"))
    ap.add_argument("--infrared_dir", default=str(_ROOT / "data" / "infrared"))
    ap.add_argument("--output_dir", default=str(_ROOT / "data" / "fused_images" / "stack_4ch"))
    ap.add_argument("--ir_stats", default=str(Path(__file__).resolve().parent / "ir_stats.json"))
    ap.add_argument("--save_vis", action="store_true", help="also save side-by-side PNG previews")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    ir_mean, ir_std = DEFAULT_IR_MEAN, DEFAULT_IR_STD
    stats_path = Path(args.ir_stats)
    if stats_path.exists():
        with open(stats_path) as f:
            s = json.load(f)
        ir_mean, ir_std = s["ir_mean"], s["ir_std"]
        print(f"Loaded IR stats: mean={ir_mean}, std={ir_std}")
    else:
        print(f"WARNING: {stats_path} not found -- using defaults "
              f"(mean={ir_mean}, std={ir_std}). Run compute_ir_stats.py first.")

    visible_dir = Path(args.visible_dir)
    infrared_dir = Path(args.infrared_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "previews"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    work = list(gather_files(visible_dir))
    if args.limit is not None:
        work = work[: args.limit]
    total = len(work)
    print(f"Total images to process: {total}\n")

    count = 0
    for sub, filename in work:
        vis_path = visible_dir / sub / filename
        ir_path = infrared_dir / sub / filename
        if not ir_path.exists():
            continue

        rgb, ir = load_pair(vis_path, ir_path)
        if rgb is None:
            continue

        fused = stack_4ch(rgb, ir, ir_mean, ir_std)             # (H, W, 4) float32
        out_name = Path(filename).stem + ".npy"
        np.save(output_dir / out_name, fused)

        if args.save_vis:
            ir_3ch = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            side = np.concatenate([rgb_bgr, ir_3ch], axis=1)
            cv2.imwrite(str(vis_dir / (Path(filename).stem + ".png")), side)

        count += 1
        print_progress(count, total)

    print(f"\n\nFinished! Wrote {count} .npy arrays to {output_dir}")


if __name__ == "__main__":
    main()
