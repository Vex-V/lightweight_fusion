"""
Model patching utility for 4-channel input.

Replaces the first convolution of a pretrained detector so it accepts 4 input
channels (R, G, B, IR). Pretrained RGB weights are copied as-is, and the new IR
channel is initialized as the mean of the RGB channel weights -- the established
best practice from EGD-YOLO and Illumination-aware Faster R-CNN. Random init for
the 4th channel while the others are pretrained causes training instability.

This is a reference utility: stock Ultralytics YOLO does not expose `model.conv1`
and its dataloader does not read .npy, so wiring this into a real training run
requires a custom dataloader + a model whose first conv you can locate. See
README.md in this folder.
"""

import torch
import torch.nn as nn


def patch_first_conv(model, new_in_channels=4):
    """Replace `model.conv1` to accept `new_in_channels` channels.

    Copies pretrained RGB weights and initializes any extra channel(s) as the
    mean of the RGB channel weights.
    """
    old_conv = model.conv1  # adapt to your architecture, e.g. model.backbone.stem[0]
    new_conv = nn.Conv2d(
        new_in_channels, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        # Copy RGB weights.
        new_conv.weight[:, :3, :, :] = old_conv.weight
        # Initialize extra channel(s) as the mean of the RGB weights.
        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, 3:, :, :] = mean_w.repeat(1, new_in_channels - 3, 1, 1)
        if old_conv.bias is not None:
            new_conv.bias = old_conv.bias
    model.conv1 = new_conv
    return model


def _surgery(old_conv, new_in_channels):
    """Build a Conv2d with `new_in_channels`, copying RGB weights + mean-init extras."""
    new_conv = nn.Conv2d(
        new_in_channels, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = old_conv.weight
        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, 3:, :, :] = mean_w.repeat(1, new_in_channels - 3, 1, 1)
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def patch_yolo_first_conv(detection_model, new_in_channels=4):
    """Patch the first conv of an Ultralytics DetectionModel to accept N channels.

    In YOLOv8/YOLO11 the stem is `model.model[0]` (a `Conv` module) whose actual
    `nn.Conv2d` is at `.conv`. Pretrained RGB weights are preserved and the extra
    channel is initialized as the mean of the RGB weights.

    Accepts either a `YOLO` wrapper or a raw `DetectionModel`.
    """
    # Unwrap ultralytics YOLO wrapper -> nn.Module.
    core = getattr(detection_model, "model", detection_model)
    # core.model is the nn.Sequential of layers; first layer is the stem Conv.
    stem = core.model[0]
    if not hasattr(stem, "conv"):
        raise AttributeError(
            "Could not locate stem conv at model.model[0].conv; "
            "adapt patch_yolo_first_conv to your architecture."
        )
    stem.conv = _surgery(stem.conv, new_in_channels)
    # Record the new channel count where ultralytics looks for it.
    try:
        core.yaml["ch"] = new_in_channels
    except Exception:
        pass
    return detection_model
