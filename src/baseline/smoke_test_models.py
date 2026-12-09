from pathlib import Path
import argparse

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG = ROOT / "configs" / "visdrone.yaml"

MODELS = [
    "yolov8n", "yolov8s", "yolov8m",
    "yolo11n", "yolo11s", "yolo11m"
]

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=MODELS)
parser.add_argument("--batch", type=int, default=4)
args = parser.parse_args()

if not DATA_CONFIG.exists():
    raise FileNotFoundError(DATA_CONFIG)

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available")

print("Project: AEGIS-Drone")
print("Model:", args.model)
print("Device: MPS")
print("Dataset:", DATA_CONFIG)

model = YOLO(f"{args.model}.pt")

model.train(
    data=str(DATA_CONFIG),
    epochs=1,
    imgsz=640,
    batch=args.batch,
    device="mps",
    workers=0,
    fraction=0.02,
    val=True,
    plots=False,
    seed=42,
    max_det=902,
    project=str(ROOT / "results" / "baseline"),
    name=f"{args.model}_smoke_test",
    exist_ok=False,
)

print(f"\n{args.model} smoke test completed!")
