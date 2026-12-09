from pathlib import Path
import gc

import torch
from ultralytics import YOLO


# ==========================================
# AEGIS-Drone Project Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_CONFIG = ROOT / "configs" / "visdrone.yaml"

OUTPUT_DIR = ROOT / "results" / "baseline_full"


# ==========================================
# Baseline Models
# ==========================================

MODELS = [
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolo11n",
    "yolo11s",
    "yolo11m",
]

SEED = 42

# A previously completed Windows baseline to retain without retraining
COMPLETED_MODELS = {"yolov8n"}


# ==========================================
# Training Configuration
# Based on RTUAV-YOLO (2025)
# ==========================================

TRAIN_CONFIG = {

    # Training
    "epochs": 300,
    "patience": 50,

    # Dataset and image settings
    "imgsz": 640,
    "batch": 16,
    "fraction": 1.0,

    # NVIDIA CUDA device
    "device": 0,
    "workers": 8,

    # Optimization
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "cos_lr": True,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,

    # Data augmentation
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "flipud": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 10,

    # Reproducibility
    "seed": SEED,
    "deterministic": True,

    # Validation
    "val": True,
    "max_det": 902,

    # Save training results
    "save": True,
    "plots": True,
    "cache": False,
}


# ==========================================
# Train Individual Model
# ==========================================

def train_model(model_name, index, total):

    run_name = f"{model_name}_seed{SEED}"

    run_dir = OUTPUT_DIR / run_name

    best_weights = run_dir / "weights" / "best.pt"

    last_weights = run_dir / "weights" / "last.pt"

    completed_file = run_dir / "training_completed.txt"

    print("\n" + "=" * 60)
    print(f"MODEL {index}/{total}: {model_name}")
    print("=" * 60)

    # Preserve the previously completed YOLOv8n checkpoint
    if model_name in COMPLETED_MODELS:
        if not best_weights.exists():
            raise RuntimeError(f"Completed model missing best.pt: {run_dir}")
        print(f"Skipping completed model: {model_name}")
        return

    # Skip models that already completed training
    if completed_file.exists():

        if not best_weights.exists():
            raise RuntimeError(
                f"Completed run is missing best.pt: {run_dir}"
            )

        print(f"Training already completed: {model_name}")
        return

    model = None

    try:

        # Resume interrupted training
        if run_dir.exists():

            if not last_weights.exists():

                raise RuntimeError(
                    f"Existing run has no checkpoint: {run_dir}"
                )

            print(f"Resuming training: {model_name}")

            model = YOLO(str(last_weights))

            # Resuming requires an unstripped checkpoint with optimizer state
            if (model.ckpt or {}).get("optimizer") is None:
                raise RuntimeError(f"Checkpoint lacks optimizer state: {last_weights}")

            model.train(
                resume=True,
                device=0,
                workers=8,
            )

        # Start new training
        else:

            print(f"Starting full training: {model_name}")

            model = YOLO(f"{model_name}.pt")

            model.train(
                data=str(DATA_CONFIG),
                project=str(OUTPUT_DIR),
                name=run_name,
                exist_ok=False,
                **TRAIN_CONFIG,
            )

        # Verify best checkpoint
        if not best_weights.exists():

            raise RuntimeError(
                f"Best checkpoint not found: {model_name}"
            )

        # Record successful completion
        completed_file.write_text(
            f"Model: {model_name}\n"
            f"Seed: {SEED}\n"
            f"Status: completed\n",
            encoding="utf-8",
        )

        print("\nTraining completed successfully!")
        print("Model:", model_name)
        print("Best weights:", best_weights)

    finally:

        # Free memory before training next model
        del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================================
# Main Training Pipeline
# ==========================================

def main():

    # Verify dataset configuration
    if not DATA_CONFIG.exists():

        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_CONFIG}"
        )

    # Verify NVIDIA CUDA GPU availability
    if not torch.cuda.is_available():

        raise RuntimeError(
            "NVIDIA CUDA acceleration is not available."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("AEGIS-DRONE")
    print("FULL BASELINE OBJECT DETECTION TRAINING")
    print("=" * 60)

    print("Dataset:", DATA_CONFIG)
    print("Device:", torch.cuda.get_device_name(0))
    print("Models:", len(MODELS))
    print("Epochs:", TRAIN_CONFIG["epochs"])
    print("Batch Size:", TRAIN_CONFIG["batch"])
    print("Workers:", TRAIN_CONFIG["workers"])
    print("Image Size:", TRAIN_CONFIG["imgsz"])
    print("Optimizer:", TRAIN_CONFIG["optimizer"])
    print("Random Seed:", SEED)

    # Train all six models sequentially
    for index, model_name in enumerate(
        MODELS,
        start=1,
    ):

        train_model(
            model_name=model_name,
            index=index,
            total=len(MODELS),
        )

    print("\n" + "=" * 60)
    print("ALL SIX BASELINE MODELS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
