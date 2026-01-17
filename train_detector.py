import os
import torch
from ultralytics import YOLO


DATA_YAML = "dataset_yolo/data.yaml"
RUNS_DIR = "runs"
RUN_NAME = "plate_detector"

EPOCHS = 60
IMGSZ = 960
BATCH = 8

WORKERS = 2


def pick_device() -> str:
    return "0" if torch.cuda.is_available() else "cpu"


def main() -> None:
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError("Missing dataset_yolo/data.yaml. Run prepare_dataset.py first.")

    device = pick_device()
    print(f"Using device: {device}")

    model = YOLO("yolov8n.pt")

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        project=RUNS_DIR,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        workers=WORKERS,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=2,
        patience=0,
        close_mosaic=5,
    )

    best = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")
    if not os.path.isfile(best):
        raise RuntimeError("Training finished but best.pt not found.")
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
