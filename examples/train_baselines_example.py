"""Reference training workflow for six YOLO baselines on VisDrone2019-DET."""
import argparse
from pathlib import Path
from ultralytics import YOLO

MODELS = ("yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "yolo11m")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="configs/visdrone.example.yaml")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not Path(args.data).is_file():
        parser.error(f"Dataset configuration not found: {args.data}")
    for name in args.models:
        model = YOLO(f"{name}.pt")
        model.train(
            data=args.data,
            epochs=300, patience=50,
            imgsz=640, batch=args.batch,
            optimizer="SGD", lr0=0.01,
            cos_lr=True, seed=42,
            device=args.device, workers=args.workers,
            project="results/baseline_full",
            name=f"{name}_seed42",
        )

if __name__ == "__main__":
    main()
