import os
import shutil
import random
import xml.etree.ElementTree as ET
import yaml
from pathlib import Path
from tqdm import tqdm  # Import the progress bar library

# --- CONFIGURATION ---
_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_IMG_DIR = str(_ROOT / 'data' / 'fused_images' / 'med_bright_v2')
INPUT_XML_DIR = str(_ROOT / 'data' / 'Annotations')
OUTPUT_DIR = str(_ROOT / 'data' / 'fused_datasets' / 'med_bright_v2')
TRAIN_RATIO = 0.8
SPLIT_SEED = 42  # fixed so med_bright_v2 and otsu_v2 get the SAME train/val split


def convert_xml_to_yolo(xml_file, classes):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find('size')
    w_img = int(size.find('width').text)
    h_img = int(size.find('height').text)

    yolo_lines = []

    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in classes:
            continue

        cls_id = classes.index(name)
        xmlbox = obj.find('bndbox')

        # Pascal VOC (xmin, ymin, xmax, ymax) -> YOLO (x_center, y_center, w, h)
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))

        # Math to normalize
        x_center = ((b[0] + b[1]) / 2.0) / w_img
        y_center = ((b[2] + b[3]) / 2.0) / h_img
        width = (b[1] - b[0]) / w_img
        height = (b[3] - b[2]) / h_img

        yolo_lines.append(f"{cls_id} {x_center} {y_center} {width} {height}")

    return yolo_lines

def prepare_dataset(max_images=None):
    # 1. Detect Classes automatically
    print("Scanning classes...")
    found_classes = set()
    xml_files = [f for f in os.listdir(INPUT_XML_DIR) if f.endswith('.xml')]

    for xf in tqdm(xml_files, desc="Scanning XMLs"):
        tree = ET.parse(os.path.join(INPUT_XML_DIR, xf))
        for obj in tree.findall('.//object/name'):
            found_classes.add(obj.text)

    class_list = sorted(list(found_classes))
    print(f"Classes found: {class_list}")

    # 2. Clear and recreate output directory so stale images from previous runs don't persist
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split))
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split))

    # 3. Match Files
    pairs = []
    for xf in xml_files:
        basename = os.path.splitext(xf)[0]
        img_found = None
        for ext in ['.jpg', '.jpeg', '.png']:
            if os.path.exists(os.path.join(INPUT_IMG_DIR, basename + ext)):
                img_found = basename + ext
                break

        if img_found:
            pairs.append((img_found, xf))

    random.seed(SPLIT_SEED)
    random.shuffle(pairs)
    if max_images is not None:
        pairs = pairs[:max_images]
        print(f"Capping dataset to {len(pairs)} images (--limit).")
    split_idx = int(len(pairs) * TRAIN_RATIO)
    train_set = pairs[:split_idx]
    val_set = pairs[split_idx:]

    print(f"Splitting: {len(train_set)} train, {len(val_set)} val")

    # 4. Process Files with Progress Bar
    sets_to_process = [(train_set, 'train'), (val_set, 'val')]

    for subset, split_name in sets_to_process:
        print(f"\nProcessing {split_name} set...")
        for img_file, xml_file in tqdm(subset, unit="img", colour='green'):
            # Copy Image
            shutil.copy(
                os.path.join(INPUT_IMG_DIR, img_file),
                os.path.join(OUTPUT_DIR, 'images', split_name, img_file)
            )

            # Convert and Save Label
            yolo_data = convert_xml_to_yolo(os.path.join(INPUT_XML_DIR, xml_file), class_list)
            txt_filename = os.path.splitext(img_file)[0] + ".txt"
            with open(os.path.join(OUTPUT_DIR, 'labels', split_name, txt_filename), 'w') as f:
                f.write("\n".join(yolo_data))

    # 5. Create YAML config
    yaml_content = {
        'path': os.path.abspath(OUTPUT_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(class_list),
        'names': class_list
    }

    yaml_path = os.path.join(OUTPUT_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)

    print(f"\nDataset prepared successfully!")
    print(f"Config file created at: {yaml_path}")
    return yaml_path

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Convert fused images + VOC annotations to a YOLO dataset")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the total number of images before the train/val split")
    args = ap.parse_args()
    prepare_dataset(max_images=args.limit)
