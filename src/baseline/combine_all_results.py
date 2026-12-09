"""Create a consolidated summary figure from final test and training plots."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results" / "final_test"
OUT = ROOT / "results" / "final_summary"

MODELS = [
    "yolov8n", "yolov8s", "yolov8m",
    "yolo11n", "yolo11s", "yolo11m",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = FINAL / "six_models_test_curves.png"
    training = {
        name: ROOT / "results" / "baseline_full" /
        f"{name}_seed42" / "results.png"
        for name in MODELS
    }

    required = [test] + list(training.values())
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    chart_candidates = [
        FINAL / "baseline_test_metrics_chart.png",
        ROOT / "baseline_test_metrics_chart.png",
        OUT / "baseline_test_metrics_chart.png",
    ]
    chart = next((p for p in chart_candidates if p.is_file()), None)
    csv_path = FINAL / "final_test_metrics.csv"

    if chart is None and not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    fig = plt.figure(figsize=(20, 38))
    grid = fig.add_gridspec(
        5, 2, height_ratios=[2.5, 1.9, 1, 1, 1],
        hspace=0.25, wspace=0.08,
    )

    ax = fig.add_subplot(grid[0, :])
    ax.imshow(mpimg.imread(test))
    ax.axis("off")
    ax.set_title("A. Final Test Precision-Recall Curves", fontsize=19, pad=12)

    ax = fig.add_subplot(grid[1, :])
    if chart is not None:
        ax.imshow(mpimg.imread(chart))
        ax.axis("off")
    else:
        with csv_path.open(newline="", encoding="utf-8") as file:
            data = {row["Model"]: row for row in csv.DictReader(file)}

        metric_keys = [
            ("Precision", "Precision"),
            ("Recall", "Recall"),
            ("mAP50", "mAP@50"),
            ("mAP50-95", "mAP@50-95"),
        ]
        x = np.arange(len(MODELS))
        width = 0.19

        for j, (key, label) in enumerate(metric_keys):
            values = [float(data[m][key]) * 100 for m in MODELS]
            bars = ax.bar(
                x + (j - 1.5) * width, values, width, label=label,
            )
            ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in MODELS], fontsize=12)
        ax.set_ylabel("Performance (%)", fontsize=13)
        ax.set_ylim(0, 65)
        ax.legend(ncol=4, loc="upper center")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    ax.set_title("B. Final Test Performance Metrics", fontsize=19, pad=14)

    for i, name in enumerate(MODELS):
        row, col = 2 + i // 2, i % 2
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(mpimg.imread(training[name]))
        ax.axis("off")
        ax.set_title(
            f"C{i + 1}. {name.upper()} Training Results",
            fontsize=15, pad=8,
        )

    fig.suptitle(
        "AEGIS-Drone: Baseline Training and Final Test Results",
        fontsize=24, fontweight="bold", y=0.995,
    )
    fig.subplots_adjust(
        top=0.965, bottom=0.025, left=0.035, right=0.965,
    )

    png = OUT / "all_six_models_complete_results.png"
    pdf = OUT / "all_six_models_complete_results.pdf"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("\nSUCCESS: All results combined.")
    print("PNG:", png)
    print("PDF:", pdf)
    print("Training models included:", len(MODELS))


if __name__ == "__main__":
    main()
