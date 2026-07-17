"""
Torch Dataset + collate for the 4-channel stack.

Reads a split list file (train.txt / val.txt) whose lines are absolute paths to
(H, W, 4) float32 .npy arrays, plus the matching YOLO label .txt under a labels
directory. Arrays are stretched to a square `imgsz` (boxes are normalized, so
stretching leaves them valid) and returned as (4, imgsz, imgsz) tensors.

The collate function emits the batch dict expected by Ultralytics' detection
loss: keys 'img', 'batch_idx', 'cls', 'bboxes'.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class Stack4chDataset(Dataset):
    def __init__(self, list_file, labels_dir, imgsz=640):
        self.imgsz = imgsz
        self.labels_dir = Path(labels_dir)
        with open(list_file) as f:
            self.items = [ln.strip() for ln in f if ln.strip()]

    def __len__(self):
        return len(self.items)

    def _load_labels(self, stem):
        p = self.labels_dir / (stem + ".txt")
        if not p.exists() or p.stat().st_size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        rows = []
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                rows.append([float(x) for x in parts])  # cls cx cy w h
        return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), np.float32)

    def __getitem__(self, idx):
        npy_path = self.items[idx]
        arr = np.load(npy_path).astype(np.float32)          # (H, W, 4)
        arr = cv2.resize(arr, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        img = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()  # (4, H, W)

        labels = self._load_labels(Path(npy_path).stem)
        cls = torch.from_numpy(labels[:, 0:1]) if len(labels) else torch.zeros((0, 1))
        boxes = torch.from_numpy(labels[:, 1:5]) if len(labels) else torch.zeros((0, 4))
        return {"img": img, "cls": cls, "bboxes": boxes}


def collate_fn(batch):
    imgs = torch.stack([b["img"] for b in batch], 0)
    cls, boxes, batch_idx = [], [], []
    for i, b in enumerate(batch):
        n = b["cls"].shape[0]
        if n:
            cls.append(b["cls"])
            boxes.append(b["bboxes"])
            batch_idx.append(torch.full((n,), i, dtype=torch.float32))
    return {
        "img": imgs,
        "cls": torch.cat(cls, 0) if cls else torch.zeros((0, 1)),
        "bboxes": torch.cat(boxes, 0) if boxes else torch.zeros((0, 4)),
        "batch_idx": torch.cat(batch_idx, 0) if batch_idx else torch.zeros((0,)),
    }
