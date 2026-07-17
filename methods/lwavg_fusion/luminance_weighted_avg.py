"""
Luminance-Weighted Average Fusion (4 -> 3 channels).

YUV-space luminance replacement with adaptive per-pixel blending, based on the
Multispectral Luminance Weighted Fusion (MLWF) principle from FMPFNet
(Wang & Zhang, Sensors 2025, DOI: 10.3390/s25103039).

Core idea: convert the visible RGB image to YUV, blend the luminance (Y) channel
with the IR signal using an adaptive weight that up-weights IR in dark regions,
then convert back to RGB. Chrominance from the visible image is preserved while
thermal contrast is injected into the intensity channel.

The output is a standard 3-channel uint8 image, so no downstream model changes
are needed.
"""

import numpy as np

EPS = 1e-7

# BT.601 forward (RGB -> YUV) with U,V offset by +0.5 into [0,1].
_M_RGB2YUV = np.array([
    [0.299,  0.587,  0.114],
    [-0.169, -0.331, 0.500],
    [0.500, -0.419, -0.081],
], dtype=np.float32)


def rgb_to_yuv(rgb):
    """rgb: (H, W, 3) float32 [0,1] -> yuv: (H, W, 3) with U,V centered at 0.5."""
    yuv = rgb @ _M_RGB2YUV.T
    yuv[..., 1] += 0.5
    yuv[..., 2] += 0.5
    return yuv


def yuv_to_rgb(y, u, v):
    """Inverse BT.601. y,u,v are (H,W) float32; u,v centered at 0.5."""
    u0 = u - 0.5
    v0 = v - 0.5
    r = y + 1.403 * v0
    g = y - 0.344 * u0 - 0.714 * v0
    b = y + 1.770 * u0
    return np.stack([r, g, b], axis=-1)


def fuse_luminance_weighted(rgb, ir):
    """
    Adaptive luminance-weighted fusion.

    Parameters
    ----------
    rgb : (H, W, 3) float32 in [0, 1]
    ir  : (H, W)   float32 in [0, 1]

    Returns
    -------
    (H, W, 3) float32 in [0, 1] -- fused RGB image.
    """
    assert rgb.shape[:2] == ir.shape[:2], \
        f"shape mismatch: rgb {rgb.shape[:2]} vs ir {ir.shape[:2]}"

    yuv = rgb_to_yuv(rgb)
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]

    # Adaptive blend weight: IR dominates where it is bright and Y is dark.
    # If IR is all zeros (broken sensor) alpha == 0 everywhere -> output == visible.
    alpha = ir / (y + ir + EPS)

    y_fused = (1.0 - alpha) * y + alpha * ir

    fused = yuv_to_rgb(y_fused, u, v)
    return np.clip(fused, 0.0, 1.0)
