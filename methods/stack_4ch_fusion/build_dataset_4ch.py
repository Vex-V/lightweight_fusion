"""
Build a 4-channel training dataset for stack_4ch.

Matches each .npy array in data/fused_images/stack_4ch/ with its Pascal VOC
annotation, converts the boxes to YOLO format, and writes an 80/20 split.

To avoid duplicating the (large) float32 .npy arrays, this does NOT copy them.
Instead it writes:

    data/fused_datasets/stack_4ch/
    ├── train.txt        # absolute paths to .npy arrays, one per line
    ├── val.txt
    ├── labels/<stem>.txt   # YOLO labels (class cx cy w h)
    └── meta.json        # nc, names, counts

Run from the project root:
    python methods/stack_4ch_fusion/build_dataset_4ch.py --limit 5000
"""

import argparse
import json
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
NPY_DIR = _ROOT / "data" / "fused_images" / "stack_4ch"
XML_DIR = _ROOT / "data" / "Annotations"
OUT_DIR = _ROOT / "data" / "fused_datasets" / "stack_4ch"


def convert_xml_to_yolo(xml_file, classes):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find("size")
    w_img = int(size.find("width").text)
    h_img = int(size.find("height").text)

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in classes:
            continue
        cls_id = classes.index(name)
        bb = obj.find("bndbox")
        xmin, xmax = float(bb.find("xmin").text), float(bb.find("xmax").text)
        ymin, ymax = float(bb.find("ymin").text), float(bb.find("ymax").text)
        cx = ((xmin + xmax) / 2.0) / w_img
        cy = ((ymin + ymax) / 2.0) / h_img
        w = (xmax - xmin) / w_img
        h = (ymax - ymin) / h_img
        lines.append(f"{cls_id} {cx} {cy} {w} {h}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Build the 4-channel stack dataset")
    ap.add_argument("--npy_dir", default=str(NPY_DIR))
    ap.add_argument("--xml_dir", default=str(XML_DIR))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the total number of pairs (before the split)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    npy_dir = Path(args.npy_dir)
    xml_dir = Path(args.xml_dir)
    out_dir = Path(args.out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    if not npy_dir.exists():
        raise SystemExit(f"{npy_dir} not found -- run run_stack.py first.")

    # Discover classes.
    classes = set()
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith(".xml")]
    for xf in xml_files:
        for nm in ET.parse(xml_dir / xf).findall(".//object/name"):
            classes.add(nm.text)
    class_list = sorted(classes)
    print(f"Classes: {class_list}")

    # Match .npy <-> annotation.
    pairs = []
    for xf in xml_files:
        stem = os.path.splitext(xf)[0]
        npy = npy_dir / (stem + ".npy")
        if npy.exists():
            pairs.append((npy, xf))

    random.seed(args.seed)
    random.shuffle(pairs)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    split = int(len(pairs) * args.train_ratio)
    train, val = pairs[:split], pairs[split:]
    print(f"Total {len(pairs)} pairs -> {len(train)} train / {len(val)} val")

    def write_split(subset, list_name):
        with open(out_dir / list_name, "w") as lf:
            for npy, xf in subset:
                stem = npy.stem
                yolo = convert_xml_to_yolo(xml_dir / xf, class_list)
                with open(labels_dir / (stem + ".txt"), "w") as f:
                    f.write("\n".join(yolo))
                lf.write(str(npy.resolve()) + "\n")

    write_split(train, "train.txt")
    write_split(val, "val.txt")

    meta = {"nc": len(class_list), "names": class_list,
            "train": len(train), "val": len(val),
            "labels_dir": str(labels_dir.resolve())}
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Dataset written to {out_dir}  (meta.json, train.txt, val.txt, labels/)")


if __name__ == "__main__":
    main()
