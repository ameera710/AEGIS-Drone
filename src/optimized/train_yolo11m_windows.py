from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "converted"
CONFIG = ROOT / "configs" / "visdrone_1280.yaml"

def main():
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(f"""
path: {DATA.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
""", encoding="utf-8")
    model = YOLO("yolo11m.pt")
    model.train(
        data=str(CONFIG), epochs=200, imgsz=1280, batch=2,
        optimizer="AdamW", patience=50, seed=42, workers=4,
        device=0, max_det=902, pretrained=True, val=True,
        save=True, plots=True,
        project=str(ROOT / "results" / "baseline_full"),
        name="YOLO11m_AdamW_1280_2", exist_ok=False,
    )

if __name__ == "__main__":
    main()
