"""
Compute IR dataset statistics (mean / std) over the training split.

Using ImageNet statistics on the IR channel is a common mistake that degrades
performance. This walks the training IR images, applies per-image min-max
normalization to [0, 1], and accumulates the global mean and std of those
normalized values. The result is written to ir_stats.json for run_stack.py.

Run from the project root:
    python methods/stack_4ch_fusion/compute_ir_stats.py
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
IMG_EXTS = ('.jpg', '.jpeg', '.png')
EPS = 1e-7


def iter_ir_images(infrared_dir, split):
    """Yield IR image paths for the given split.

    `split` may be a subfolder name (e.g. 'train') or '*' to use everything.
    Falls back to a flat directory if no subfolders exist.
    """
    infrared_dir = Path(infrared_dir)
    if split and split != "*" and (infrared_dir / split).exists():
        roots = [infrared_dir / split]
    else:
        subs = [d for d in infrared_dir.iterdir() if d.is_dir()]
        roots = subs if subs else [infrared_dir]
    for root in roots:
        for f in root.rglob("*"):
            if f.suffix.lower() in IMG_EXTS:
                yield f


def main():
    ap = argparse.ArgumentParser(description="Compute IR mean/std over the training split")
    ap.add_argument("--infrared_dir", default=str(_ROOT / "data" / "infrared"))
    ap.add_argument("--split", default="train", help="subfolder to use, or '*' for all")
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "ir_stats.json"))
    args = ap.parse_args()

    # Welford-style running mean/variance over all pixels of all images.
    n = 0
    mean = 0.0
    m2 = 0.0
    img_count = 0

    for path in iter_ir_images(args.infrared_dir, args.split):
        ir = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if ir is None:
            continue
        if ir.ndim == 3:
            ir = ir[:, :, 0]
        ir = ir.astype(np.float32)
        ir = (ir - ir.min()) / (ir.max() - ir.min() + EPS)   # per-image min-max

        flat = ir.reshape(-1)
        # Batch update of running stats with this image's pixels.
        b_n = flat.size
        b_mean = float(flat.mean())
        b_var = float(flat.var())
        delta = b_mean - mean
        tot = n + b_n
        mean += delta * b_n / tot
        m2 += b_var * b_n + delta * delta * n * b_n / tot
        n = tot
        img_count += 1
        if img_count % 500 == 0:
            sys.stdout.write(f"\rProcessed {img_count} IR images...")
            sys.stdout.flush()

    if n == 0:
        raise SystemExit("No IR images found -- check --infrared_dir / --split.")

    std = (m2 / n) ** 0.5
    stats = {"ir_mean": round(mean, 6), "ir_std": round(std, 6), "num_images": img_count}

    with open(args.output, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nIR stats over {img_count} images: {stats}")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
