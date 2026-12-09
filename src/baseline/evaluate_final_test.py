"""Evaluate the six validation-selected YOLO checkpoints on VisDrone Test-dev."""
from pathlib import Path
import csv
import gc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "configs" / "visdrone.yaml"
OUT = ROOT / "results" / "final_test"

MODELS = (
    "yolov8n", "yolov8s", "yolov8m",
    "yolo11n", "yolo11s", "yolo11m",
)


def main():
    if not DATA.is_file():
        raise FileNotFoundError(DATA)
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA GPU is not available.")

    test_dir = ROOT / "data" / "converted" / "images" / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(test_dir)

    test_images = [
        p for p in test_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    print("Test-dev images:", len(test_images))
    if len(test_images) != 1610:
        raise RuntimeError("Test-dev should contain 1610 images.")

    weights = {}
    for name in MODELS:
        path = ROOT / "results" / "baseline_full" / f"{name}_seed42" / "weights" / "best.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing weights: {path}")
        weights[name] = path

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    records = []

    for index, name in enumerate(MODELS):
        print(f"\n===== FINAL TEST: {name} =====", flush=True)

        model = YOLO(str(weights[name]))
        metrics = model.val(
            data=str(DATA),
            split="test",
            imgsz=640,
            batch=8,
            device=0,
            workers=0,
            conf=0.001,
            iou=0.7,
            max_det=902,
            plots=True,
            project=str(OUT),
            name=f"{name}_test",
            exist_ok=True,
        )

        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map5095 = float(metrics.box.map)
        records.append([name, p, r, map50, map5095])

        # The first curve group contains per-class precision-recall values.
        x, curves, _, _ = metrics.curves_results[0]
        x = np.asarray(x, dtype=float)
        curves = np.asarray(curves, dtype=float)
        if curves.shape[-1] != len(x):
            curves = curves.T
        mean_pr = curves.mean(axis=0)

        ax = axes.flat[index]
        ax.plot(x, mean_pr, linewidth=2)
        ax.set_title(f"{name.upper()} | mAP@50 = {map50:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(alpha=0.25)

        print(
            f"{name}: P={p:.4f}, R={r:.4f}, "
            f"mAP50={map50:.4f}, mAP50-95={map5095:.4f}",
            flush=True,
        )

        # Persist completed results if a later model fails.
        with (OUT / "final_test_metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Model", "Precision", "Recall", "mAP50", "mAP50-95"])
            writer.writerows(records)

        del model, metrics
        gc.collect()
        torch.cuda.empty_cache()

    fig.suptitle("Final Test Precision-Recall Curves on VisDrone2019-DET", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "six_models_test_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "six_models_test_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    print("\nALL SIX MODELS EVALUATED SUCCESSFULLY")
    print("Results saved to:", OUT)


if __name__ == "__main__":
    main()
