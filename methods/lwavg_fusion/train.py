from pathlib import Path
import torch
from ultralytics import YOLO

_ROOT = Path(__file__).resolve().parent.parent.parent

def train_yolo_nano():
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("WARNING: CUDA not available -- training on CPU (slow).")
    else:
        print(f"Training on GPU 0: {torch.cuda.get_device_name(0)}")

    model = YOLO(str(_ROOT / 'models' / 'yolov8n.pt'))

    model.train(
        data=str(_ROOT / 'data' / 'fused_datasets' / 'lwavg' / 'data.yaml'),
        epochs=100,           # More epochs for 13k images
        imgsz=640,            # Standard resolution
        batch=32,
        patience=20,
        workers=4,
        device=device,        # GPU 0 if available, else CPU
        name='lwavg'          # Folder name for results
    )

    print("Training Complete!")

if __name__ == "__main__":
    train_yolo_nano()
