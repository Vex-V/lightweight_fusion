"""
Otsu-threshold Canny edge overlay -- single-channel grayscale.

Design notes (all preserve 1-channel output):
  #1 non-destructive overlay  -- brighten IR at edges instead of erasing to white
  #2 dark/low-contrast gating -- skip near-black, flat tiles (night noise source)
  #3 denoise before Canny     -- GaussianBlur (already present, kept)
  #4 Otsu bimodality fallback -- trust Otsu only on clearly bimodal tiles, else use a
                                 linear median-based threshold (Otsu is meaningless on
                                 the unimodal dark histograms that dominate LLVIP nights)
  #5 edge cleanup             -- drop tiny noise components, dilate survivors 1px
  #7 true grayscale I/O       -- load IR as 1-channel, scalar overlay, save 1-channel
"""

import cv2
import numpy as np
import os
from pathlib import Path
import sys

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent

VISIBLE_DIR = BASE_DIR / 'data' / 'visible'
INFRARED_DIR = BASE_DIR / 'data' / 'infrared'
OUTPUT_DIR = BASE_DIR / 'data' / 'fused_images' / 'otsu_v2'

GRID_ROWS = 8
GRID_COLS = 8
PROCESS_LIMIT = None

# --- TUNABLE PARAMETERS ---
GAUSS_KSIZE = (5, 5)      # (#3) denoise visible before Canny
GAUSS_SIGMA = 1.2
TILE_MEAN_MIN = 12.0      # (#2) skip near-black tiles
TILE_STD_MIN = 6.0        # (#2) skip flat / low-contrast tiles
BIMODAL_STD = 18.0        # (#4) trust Otsu only when the tile histogram is clearly bimodal
FALLBACK_SIGMA = 0.33     # (#4) else fall back to linear median-based thresholds
OTSU_FLOOR = 10           # don't let the Otsu threshold collapse toward 0 (orig behavior)
EDGE_MIN_AREA = 8         # (#5) drop connected edge components smaller than this
EDGE_DILATE = True        # (#5) thicken survivors by 1px
EDGE_BOOST = 90           # (#1) how much to brighten IR at edge pixels (non-destructive)


def tile_thresholds(roi):
    """(#4) Otsu on clearly bimodal tiles; linear median-based fallback otherwise."""
    if roi.std() >= BIMODAL_STD:
        otsu_val, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if otsu_val < OTSU_FLOOR:
            otsu_val = OTSU_FLOOR
        lower = 0.5 * otsu_val
        upper = 1.0 * otsu_val          # original: upper = 2.0*lower = otsu_val
    else:
        median = np.median(roi)
        lower = (1.0 - FALLBACK_SIGMA) * median
        upper = (1.0 + FALLBACK_SIGMA) * median
    lower = int(max(0, lower))
    upper = int(min(255, upper))
    if upper <= lower:
        upper = min(255, lower + 1)
    return lower, upper


def print_progress(current, total, bar_len=40):
    percent = current / total
    filled_len = int(bar_len * percent)
    bar = "█" * filled_len + "-" * (bar_len - filled_len)
    sys.stdout.write(f"\rProgress: |{bar}| {percent*100:6.2f}% ({current}/{total})")
    sys.stdout.flush()


def clean_edges(edges):
    """(#5) Remove tiny noise components, then optionally dilate the survivors."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    if num <= 1:
        return edges
    # Vectorized: build a per-label keep mask, then index it with the label image
    # in one shot (avoids a Python loop with a full-image scan per component).
    keep = stats[:, cv2.CC_STAT_AREA] >= EDGE_MIN_AREA
    keep[0] = False  # label 0 is background
    cleaned = (keep[labels].astype(np.uint8)) * 255
    if EDGE_DILATE:
        cleaned = cv2.dilate(cleaned, np.ones((2, 2), np.uint8), iterations=1)
    return cleaned


def process_segmented_canny(image, rows, cols):
    h, w = image.shape
    combined_edges = np.zeros_like(image)

    dy = h // rows
    dx = w // cols

    for r in range(rows):
        for c in range(cols):
            y_start = r * dy
            x_start = c * dx
            y_end = h if (r == rows - 1) else (y_start + dy)
            x_end = w if (c == cols - 1) else (x_start + dx)

            roi = image[y_start:y_end, x_start:x_end]
            if roi.size == 0:
                continue

            # (#2) Gate out dark / flat tiles.
            if roi.mean() < TILE_MEAN_MIN or roi.std() < TILE_STD_MIN:
                continue

            # (#4) Adaptive thresholds: Otsu when bimodal, else linear median fallback.
            lower, upper = tile_thresholds(roi)

            # (#3) Denoise before edge detection.
            blurred = cv2.GaussianBlur(roi, GAUSS_KSIZE, GAUSS_SIGMA)
            edge_roi = cv2.Canny(blurred, lower, upper)
            combined_edges[y_start:y_end, x_start:x_end] = edge_roi

    # (#5) Clean noise specks across the whole reassembled frame.
    return clean_edges(combined_edges)


def fuse(img_vis, img_ir):
    """Production fusion path: grayscale visible + grayscale IR -> single-channel uint8.

    img_vis, img_ir : (H, W) uint8 (same shape). Returns (H, W) uint8.
    No debug drawing or disk I/O -- this is exactly what the benchmark times.
    """
    edges = process_segmented_canny(img_vis, GRID_ROWS, GRID_COLS)
    out = img_ir.copy()
    mask = edges > 0
    out[mask] = np.clip(out[mask].astype(np.int16) + EDGE_BOOST, 0, 255).astype(np.uint8)
    return out


def run_overlay():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sub_folders = ['train', 'test']

    # --- COUNT TOTAL IMAGES FIRST ---
    total_images = 0
    for sub in sub_folders:
        v_sub_path = VISIBLE_DIR / sub
        if v_sub_path.exists():
            total_images += len([f for f in os.listdir(v_sub_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    if PROCESS_LIMIT is not None:
        total_images = min(total_images, PROCESS_LIMIT)
    print(f"Total images to process: {total_images}\n")

    count = 0
    for sub in sub_folders:
        v_sub_path = VISIBLE_DIR / sub
        i_sub_path = INFRARED_DIR / sub
        if not v_sub_path.exists():
            continue

        images = [f for f in os.listdir(v_sub_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for filename in images:
            if PROCESS_LIMIT is not None and count >= PROCESS_LIMIT:
                break

            v_path = v_sub_path / filename
            i_path = i_sub_path / filename
            if not i_path.exists():
                continue

            # (#7) Single-channel grayscale end to end.
            img_vis = cv2.imread(str(v_path), cv2.IMREAD_GRAYSCALE)
            img_ir = cv2.imread(str(i_path), cv2.IMREAD_GRAYSCALE)
            if img_vis is None or img_ir is None:
                continue

            if img_vis.shape[:2] != img_ir.shape[:2]:
                img_vis = cv2.resize(img_vis, (img_ir.shape[1], img_ir.shape[0]))

            fused = fuse(img_vis, img_ir)
            cv2.imwrite(str(OUTPUT_DIR / filename), fused)

            count += 1
            print_progress(count, total_images)

    print("\n\nFinished!")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Otsu-threshold Canny edge overlay (improved, grayscale)")
    ap.add_argument("--limit", type=int, default=None,
                    help="process at most N images (default: all)")
    args = ap.parse_args()
    PROCESS_LIMIT = args.limit
    run_overlay()
