# Training and evaluation artifact inventory

## Initial compatibility runs

The six **smoke-test** CSVs under `results/baseline/` were generated using one epoch and a small fraction of the training dataset. These are environment and pipeline checks, **not** final detection results.

| Run | Available CSV epochs |
|---|---:|
| YOLOv8n smoke test | 1 |
| YOLOv8s smoke test | 1 |
| YOLOv8m smoke test | 1 |
| YOLO11n smoke test | 1 |
| YOLO11s smoke test | 1 |
| YOLO11m smoke test | 1 |
| YOLO11n full-data pilot | 1 |

## Full baseline training snapshot

The supplied experiment archive includes `results/baseline_full/yolov8n_seed42/results.csv` for epochs **1–29**. This is a partial training-history snapshot from the Apple MPS workspace. The complete full-training CSVs for all six models and model checkpoints were **not** present in the supplied archive.

## Recorded final Test-dev metrics

Final results for six baselines are preserved in `results/final_test/final_test_metrics.csv`. The exported final evaluation metrics are separate from the smoke-test logs and partial Mac training history. The Test-dev evaluation script and full checkpoint directories used for that evaluation are not included in the current project archive.

For reproducibility, keep the checkpoint SHA, full training history and dataset configuration together with each completed experiment.
