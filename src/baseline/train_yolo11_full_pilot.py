from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "configs" / "visdrone.yaml"

assert DATA.exists(), "Dataset YAML not found"
assert torch.backends.mps.is_available(), "MPS unavailable"

print("AEGIS-Drone | Full Dataset Pilot")
print("Model: YOLO11n")
print("Training images: 6471")
print("Validation images: 548")
print("Device: MPS")

model = YOLO("yolo11n.pt")

model.train(
    data=str(DATA),
    epochs=1,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    fraction=1.0,
    val=True,
    plots=True,
    seed=42,
    deterministic=True,
    optimizer="AdamW",
    lr0=0.001,
    close_mosaic=0,
    project=str(ROOT / "results" / "baseline"),
    name="yolo11n_full_data_pilot",
    exist_ok=False
)

print("Full dataset pilot completed!")
