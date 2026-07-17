"""
Custom 4-channel YOLOv8n trainer for the stack_4ch fusion.

Stock Ultralytics YOLO cannot train on 4-channel .npy data, so this script wires
up the pieces itself while reusing Ultralytics' model and detection loss:

  * builds a YOLOv8n DetectionModel with ch=4, nc=1 (random init),
  * transfers all shape-compatible pretrained weights from models/yolov8n.pt,
    seeding the IR (4th) input channel as the mean of the pretrained RGB weights,
  * trains with Ultralytics' v8DetectionLoss in a plain PyTorch loop,
  * tracks val loss + mAP@0.5, saves weights and results.json under
    runs/detect/stack_4ch/.

Usage (from project root):
    # quick end-to-end wiring check (synthetic data, no dataset needed):
    python methods/stack_4ch_fusion/train_4ch.py --smoke

    # real training on a capped number of images:
    python methods/stack_4ch_fusion/train_4ch.py --limit 5000 --epochs 100 --batch 16

If the dataset has not been built yet, pass --build to run build_dataset_4ch
first (honoring --limit).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_HERE))

from patch_first_conv import _surgery  # noqa: E402

DATASET_DIR = _ROOT / "data" / "fused_datasets" / "stack_4ch"
PT_PATH = _ROOT / "models" / "yolov8n.pt"
RUN_DIR = _ROOT / "runs" / "detect" / "stack_4ch"
FIRST_CONV_KEY = "model.0.conv.weight"


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def build_model(nc=1, ch=4, device="cpu", load_pretrained=True):
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolov8n.yaml", ch=ch, nc=nc, verbose=False)

    transferred = 0
    if load_pretrained and PT_PATH.exists():
        ckpt = torch.load(str(PT_PATH), map_location="cpu", weights_only=False)
        src = ckpt["model"].float().state_dict()
        dst = model.state_dict()
        for k, v in src.items():
            if k == FIRST_CONV_KEY:
                continue
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                transferred += 1
        # First-conv surgery: copy RGB weights, mean-init the IR channel.
        if FIRST_CONV_KEY in src and FIRST_CONV_KEY in dst:
            w = dst[FIRST_CONV_KEY].clone()
            w[:, :3] = src[FIRST_CONV_KEY]
            w[:, 3:] = src[FIRST_CONV_KEY].mean(dim=1, keepdim=True)
            dst[FIRST_CONV_KEY] = w
            transferred += 1
        model.load_state_dict(dst)
        print(f"Transferred {transferred} pretrained tensors from {PT_PATH.name} "
              f"(IR channel mean-initialized).")
    else:
        # No pretrained weights -> still patch first conv shape via _surgery for clarity.
        _ = _surgery  # kept importable; DetectionModel already built with ch=4
        print("Training first conv from scratch (no pretrained weights loaded).")

    # Hyperparameters the detection loss reads.
    from types import SimpleNamespace
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    model.nc = nc
    return model.to(device)


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


# --------------------------------------------------------------------------- #
# mAP@0.5 (single class, best effort)
# --------------------------------------------------------------------------- #
def _box_iou_xyxy(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def compute_map50(model, loader, device, imgsz):
    """Single-class mAP@0.5. Returns float or None if it cannot be computed."""
    try:
        from ultralytics.utils.ops import non_max_suppression
    except Exception:
        return None

    model.eval()
    confs, tps, n_gt = [], [], 0
    with torch.no_grad():
        for batch in loader:
            imgs = batch["img"].to(device)
            preds = model(imgs)
            preds = preds[0] if isinstance(preds, (list, tuple)) else preds
            dets = non_max_suppression(preds, conf_thres=0.001, iou_thres=0.6, max_det=300)
            bi = batch["batch_idx"].numpy()
            allb = batch["bboxes"].numpy()
            for i, det in enumerate(dets):
                gt = allb[bi == i]
                gt_xyxy = np.zeros((len(gt), 4), np.float32)
                if len(gt):
                    gt_xyxy[:, 0] = (gt[:, 0] - gt[:, 2] / 2) * imgsz
                    gt_xyxy[:, 1] = (gt[:, 1] - gt[:, 3] / 2) * imgsz
                    gt_xyxy[:, 2] = (gt[:, 0] + gt[:, 2] / 2) * imgsz
                    gt_xyxy[:, 3] = (gt[:, 1] + gt[:, 3] / 2) * imgsz
                n_gt += len(gt)

                if det is None or len(det) == 0:
                    continue
                det = det.cpu().numpy()
                order = det[:, 4].argsort()[::-1]
                det = det[order]
                matched = set()
                ious = _box_iou_xyxy(det[:, :4], gt_xyxy) if len(gt) else None
                for di in range(len(det)):
                    confs.append(float(det[di, 4]))
                    if ious is None or ious.shape[1] == 0:
                        tps.append(0)
                        continue
                    j = int(ious[di].argmax())
                    if ious[di, j] >= 0.5 and j not in matched:
                        tps.append(1)
                        matched.add(j)
                    else:
                        tps.append(0)

    if n_gt == 0 or not confs:
        return 0.0
    order = np.argsort(confs)[::-1]
    tps = np.array(tps)[order]
    fps = 1 - tps
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recall = tp_cum / (n_gt + 1e-9)
    precision = tp_cum / (tp_cum + fp_cum + 1e-9)
    # 101-point interpolation.
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = precision[recall >= t].max() if np.any(recall >= t) else 0.0
        ap += p / 101
    return float(ap)


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #
def run_smoke(device):
    print("[smoke] building 4-channel model ...")
    model = build_model(nc=1, ch=4, device=device, load_pretrained=PT_PATH.exists())
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    imgsz = 64
    imgs = torch.rand(2, 4, imgsz, imgsz, device=device)
    batch = {
        "img": imgs,
        "cls": torch.tensor([[0.0], [0.0]], device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.4, 0.4, 0.2, 0.2]], device=device),
        "batch_idx": torch.tensor([0.0, 1.0], device=device),
    }
    for step in range(3):
        opt.zero_grad()
        loss, items = model.loss(batch)
        loss = loss.sum()                      # criterion may return a per-component vector
        loss.backward()
        opt.step()
        print(f"[smoke] step {step}: loss={float(loss):.4f}")
        assert torch.isfinite(loss), "non-finite loss"

    print("[smoke] verifying first conv accepts 4 channels ...")
    assert model.model[0].conv.weight.shape[1] == 4, "first conv is not 4-channel"
    print("[smoke] PASS -- 4-channel model builds, ingests 4ch input, and trains.")
    return True


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Custom 4-channel YOLOv8n trainer")
    ap.add_argument("--smoke", action="store_true", help="quick synthetic wiring check")
    ap.add_argument("--build", action="store_true", help="(re)build the dataset first")
    ap.add_argument("--limit", type=int, default=None, help="cap total images (passed to builder)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    if torch.cuda.is_available() and str(device) != "cpu":
        torch.backends.cudnn.benchmark = True
        print(f"Training on GPU: {torch.cuda.get_device_name(0)} (device={device})")
    else:
        device = "cpu"
        print("WARNING: CUDA not available -- training on CPU (slow).")

    if args.smoke:
        run_smoke(device)
        return

    # Build dataset if requested or missing.
    if args.build or not (DATASET_DIR / "train.txt").exists():
        cmd = [sys.executable, str(_HERE / "build_dataset_4ch.py")]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        print("Building dataset:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    from torch.utils.data import DataLoader
    from dataset_4ch import Stack4chDataset, collate_fn

    meta = json.loads((DATASET_DIR / "meta.json").read_text())
    labels_dir = meta["labels_dir"]
    nc = meta["nc"]

    train_ds = Stack4chDataset(DATASET_DIR / "train.txt", labels_dir, imgsz=args.imgsz)
    val_ds = Stack4chDataset(DATASET_DIR / "val.txt", labels_dir, imgsz=args.imgsz)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, collate_fn=collate_fn, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_fn)
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | classes={nc}")

    model = build_model(nc=nc, ch=4, device=device, load_pretrained=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.937, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    (RUN_DIR / "weights").mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    history = []

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        for bi, batch in enumerate(train_ld):
            batch = to_device(batch, device)
            opt.zero_grad()
            loss, items = model.loss(batch)
            loss = loss.sum()                  # criterion may return a per-component vector
            loss.backward()
            opt.step()
            running += float(loss)
            if bi % 50 == 0:
                sys.stdout.write(f"\rEpoch {epoch+1}/{args.epochs}  batch {bi}/{len(train_ld)}  "
                                 f"loss={float(loss):.3f}")
                sys.stdout.flush()
        sched.step()
        train_loss = running / max(1, len(train_ld))

        map50 = compute_map50(model, val_ld, device, args.imgsz)
        dt = time.time() - t0
        print(f"\rEpoch {epoch+1}/{args.epochs}  train_loss={train_loss:.3f}  "
              f"mAP50={map50}  ({dt:.0f}s)")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "map50": map50})

        ckpt = {"model_state": model.state_dict(), "nc": nc, "ch": 4, "imgsz": args.imgsz}
        torch.save(ckpt, RUN_DIR / "weights" / "last.pt")
        if map50 is not None and map50 > best_map:
            best_map = map50
            torch.save(ckpt, RUN_DIR / "weights" / "best.pt")

    results = {
        "method": "stack_4ch", "channels": 4,
        "map50": round(best_map, 5) if best_map >= 0 else None,
        "map50_95": None,
        "epochs": args.epochs, "imgsz": args.imgsz,
        "train_images": len(train_ds), "val_images": len(val_ds),
        "history": history,
    }
    (RUN_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nDone. Best mAP50={best_map:.5f}. Results -> {RUN_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
