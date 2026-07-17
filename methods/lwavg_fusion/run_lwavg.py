"""
Batch processor for Luminance-Weighted Average fusion.

Reads the registered LLVIP pairs from data/visible/{train,test} and
data/infrared/{train,test}, fuses each pair, and writes a 3-channel image
(same filename) flat into data/fused_images/lwavg/.

Run from anywhere:
    python methods/lwavg_fusion/run_lwavg.py
or override paths:
    python methods/lwavg_fusion/run_lwavg.py --visible_dir ... --infrared_dir ... --output_dir ...
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from luminance_weighted_avg import fuse_luminance_weighted

_ROOT = Path(__file__).resolve().parent.parent.parent
IMG_EXTS = ('.jpg', '.jpeg', '.png')
# Fixed sub-folder order so --limit selects the SAME first-N images as the other
# methods' merge2.py (which iterate ['train', 'test'] explicitly). Without this,
# iterdir() yields 'test' first on Windows and --limit would pick a different set.
PREFERRED_SUBS = ('train', 'test')


def print_progress(current, total, bar_len=40):
    pct = current / total if total else 1.0
    filled = int(bar_len * pct)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\rProgress: |{bar}| {pct*100:6.2f}% ({current}/{total})")
    sys.stdout.flush()


def load_pair(vis_path, ir_path):
    """Return (rgb float[0,1] HxWx3, ir float[0,1] HxW) or (None, None)."""
    img_vis = cv2.imread(str(vis_path), cv2.IMREAD_COLOR)        # BGR uint8
    img_ir = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
    if img_vis is None or img_ir is None:
        return None, None

    # IR may be stored as 3-channel duplicate -> take first channel.
    if img_ir.ndim == 3:
        img_ir = img_ir[:, :, 0]

    if img_vis.shape[:2] != img_ir.shape[:2]:
        img_ir = cv2.resize(img_ir, (img_vis.shape[1], img_vis.shape[0]))

    rgb = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    ir = img_ir.astype(np.float32)
    ir = (ir - ir.min()) / (ir.max() - ir.min() + 1e-7)         # per-image min-max
    return rgb, ir


def gather_files(visible_dir):
    """Yield (subfolder, filename) for every image, supporting train/test splits.

    Subfolders are visited in a fixed order (train, then test, then any others)
    and filenames via os.listdir, so a given --limit selects exactly the same
    images as med_bright_v2/otsu_v2 -- a prerequisite for a shared val split.
    """
    if not visible_dir.exists():
        return
    subdirs = [d.name for d in visible_dir.iterdir() if d.is_dir()]
    if subdirs:
        ordered = [s for s in PREFERRED_SUBS if s in subdirs] + \
                  sorted(s for s in subdirs if s not in PREFERRED_SUBS)
        for sub in ordered:
            for name in os.listdir(visible_dir / sub):
                if Path(name).suffix.lower() in IMG_EXTS:
                    yield sub, name
    else:  # flat layout
        for name in os.listdir(visible_dir):
            if Path(name).suffix.lower() in IMG_EXTS:
                yield "", name


def main():
    ap = argparse.ArgumentParser(description="Luminance-Weighted Average RGB+IR fusion")
    ap.add_argument("--visible_dir", default=str(_ROOT / "data" / "visible"))
    ap.add_argument("--infrared_dir", default=str(_ROOT / "data" / "infrared"))
    ap.add_argument("--output_dir", default=str(_ROOT / "data" / "fused_images" / "lwavg"))
    ap.add_argument("--ext", default="jpg", help="output extension (jpg/png)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N images")
    args = ap.parse_args()

    visible_dir = Path(args.visible_dir)
    infrared_dir = Path(args.infrared_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

        fused = fuse_luminance_weighted(rgb, ir)
        fused_bgr = cv2.cvtColor((fused * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        out_name = Path(filename).stem + "." + args.ext
        cv2.imwrite(str(output_dir / out_name), fused_bgr)

        count += 1
        print_progress(count, total)

    print(f"\n\nFinished! Wrote {count} fused images to {output_dir}")


if __name__ == "__main__":
    main()
