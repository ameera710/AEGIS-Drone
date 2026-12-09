"""Reference final evaluation on the independent VisDrone Test-dev split."""
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO

MODELS = ("yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "yolo11m")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="configs/visdrone.example.yaml")
    parser.add_argument("--weights-root", default="results/baseline_full")
    parser.add_argument("--output", default="results/new_test_runs")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    rows = []
    for name in MODELS:
        checkpoint = Path(args.weights_root) / f"{name}_seed42" / "weights" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        m = YOLO(str(checkpoint)).val(
            data=args.data, split="test", imgsz=640, batch=8,
            device=args.device, workers=0,
            conf=0.001, iou=0.7, max_det=902,
            plots=True, project=args.output, name=f"{name}_test",
        )
        rows.append({
            "Model": name,
            "Precision": m.box.mp,
            "Recall": m.box.mr,
            "mAP50": m.box.map50,
            "mAP50-95": m.box.map,
        })
    path = Path(args.output) / "final_test_metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)

if __name__ == "__main__":
    main()
