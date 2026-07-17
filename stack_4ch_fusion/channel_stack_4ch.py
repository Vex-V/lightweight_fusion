"""
Normalized 4-Channel Stack (3 + 1 -> 4 channels).

Input-level channel concatenation producing an (R, G, B, IR) tensor, following
the protocol from EGD-YOLO (arXiv:2510.10765) and validated in Illumination-aware
Faster R-CNN (Li et al., Pattern Recognition 2019) and SuperYOLO (Zhang et al.,
IEEE TNNLS 2023).

The detail that separates good implementations from bad ones: per-channel
normalization with modality-aligned statistics. RGB channels use ImageNet
statistics; the IR channel uses per-image min-max followed by IR dataset
statistics (NOT ImageNet stats).

Output is a 4-channel float32 array -- saved as .npy, never as a standard image
(PNG/JPEG 4-channel alpha semantics are wrong for this).
"""

import numpy as np

# ImageNet RGB statistics (channels in R, G, B order).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Robust defaults if dataset IR stats are not precomputed.
DEFAULT_IR_MEAN = 0.5
DEFAULT_IR_STD = 0.25

EPS = 1e-7


def normalize_rgb(rgb_uint8):
    """rgb_uint8: (H, W, 3) uint8 in R,G,B order -> (H, W, 3) float32 standardized."""
    rgb = rgb_uint8.astype(np.float32) / 255.0
    return (rgb - IMAGENET_MEAN) / IMAGENET_STD


def normalize_ir(ir_uint8, ir_mean=DEFAULT_IR_MEAN, ir_std=DEFAULT_IR_STD):
    """ir_uint8: (H, W) uint8 -> (H, W) float32: per-image min-max then standardize."""
    ir = ir_uint8.astype(np.float32)
    ir = (ir - ir.min()) / (ir.max() - ir.min() + EPS)   # per-image min-max -> [0,1]
    return (ir - ir_mean) / ir_std                        # dataset standardize


def stack_4ch(rgb_uint8, ir_uint8, ir_mean=DEFAULT_IR_MEAN, ir_std=DEFAULT_IR_STD):
    """
    Build a normalized 4-channel (R, G, B, IR) array.

    Parameters
    ----------
    rgb_uint8 : (H, W, 3) uint8, R,G,B order
    ir_uint8  : (H, W)    uint8  (single channel)
    ir_mean, ir_std : IR dataset statistics (see compute_ir_stats.py)

    Returns
    -------
    (H, W, 4) float32
    """
    assert rgb_uint8.shape[:2] == ir_uint8.shape[:2], \
        f"shape mismatch: rgb {rgb_uint8.shape[:2]} vs ir {ir_uint8.shape[:2]}"

    rgb_norm = normalize_rgb(rgb_uint8)
    ir_norm = normalize_ir(ir_uint8, ir_mean, ir_std)
    return np.concatenate([rgb_norm, ir_norm[:, :, np.newaxis]], axis=2).astype(np.float32)
