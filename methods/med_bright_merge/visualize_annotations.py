import os
import cv2
import random
import xml.etree.ElementTree as ET
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent

def overlay_pascal_voc(img_folder, ann_folder, output_folder, num_to_process):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Filter for image files
    img_files = [f for f in os.listdir(img_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    selected_files = random.sample(img_files, min(num_to_process, len(img_files)))

    for filename in selected_files:
        basename = os.path.splitext(filename)[0]
        img_path = os.path.join(img_folder, filename)
        ann_path = os.path.join(ann_folder, f"{basename}.xml")

        if not os.path.exists(ann_path):
            print(f"Skipping: No XML found for {filename}")
            continue

        # Load image
        image = cv2.imread(img_path)

        # Parse XML
        tree = ET.parse(ann_path)
        root = tree.getroot()

        for obj in root.findall('object'):
            label = obj.find('name').text
            bbox = obj.find('bndbox')

            # Extract coordinates
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)

            # Draw Bounding Box (Blue color, thickness 2)
            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)

            # Add Label
            cv2.putText(image, label, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Save to the new folder
        cv2.imwrite(os.path.join(output_folder, f"annotated_{filename}"), image)

    print(f"Done! Check the '{output_folder}' directory.")

# Example Run
overlay_pascal_voc(
    img_folder=str(_ROOT / 'data' / 'fused_images' / 'med_bright_v2'),
    ann_folder=str(_ROOT / 'data' / 'Annotations'),
    output_folder=str(_ROOT / 'data' / 'fused_images' / 'med_bright_v2_annotated'),
    num_to_process=5
)
