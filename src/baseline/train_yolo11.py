from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG = ROOT / "configs" / "visdrone.yaml"

# Check environment
if not DATA_CONFIG.exists():
    raise FileNotFoundError(DATA_CONFIG)

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available")

print("Project: AEGIS-Drone")
print("Model: YOLO11n")
print("Device: MPS")
print("Dataset:", DATA_CONFIG)

# Load pretrained model
model = YOLO("yolo11n.pt")

# Small training test
model.train(
    data=str(DATA_CONFIG),
    epochs=1,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    fraction=0.02,
    val=False,
    plots=False,
    seed=42,
    project=str(ROOT / "results" / "baseline"),
    name="yolo11n_smoke_test",
    exist_ok=True,
)

print("\nTraining smoke test completed!")
