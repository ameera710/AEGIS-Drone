# AEGIS-Drone

**UAV surveillance object detection and security evaluation**

AEGIS-Drone studies object detection for UAV imagery and provides a baseline for subsequent security and robustness experiments. The baseline phase evaluates six pretrained YOLO detectors on VisDrone2019-DET without adversarial perturbations.

## Baseline models

- YOLOv8n, YOLOv8s, YOLOv8m
- YOLO11n, YOLO11s, YOLO11m

## Dataset

| Split | Images | Annotated objects | Use |
|---|---:|---:|---|
| Train | 6,471 | 343,204 | Model training |
| Validation | 548 | 38,759 | Training monitoring and checkpoint selection |
| Test-dev | 1,610 | 75,102 | Final clean-data evaluation |

The VisDrone dataset is not redistributed in this repository. See the official dataset source for access and licensing details. The dataset contains ten evaluated object categories: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor.

## Training configuration

The baseline experiments used pretrained weights, image size 640, batch size 16, SGD optimizer (initial learning rate 0.01), cosine learning-rate scheduling, seed 42, up to 300 epochs, and early stopping patience 50. The archived local training scripts in this repository use Apple MPS with Ultralytics 8.4.216. The separately recorded final Test-dev evaluation was conducted using the validation-selected checkpoints. The checkpoint files and complete six-model histories are not included in the supplied Mac archive.

## Final Test-dev results

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50–95 (%) |
|---|---:|---:|---:|---:|
| YOLOv8n | 42.05 | 31.01 | 28.32 | 15.72 |
| YOLOv8s | 45.77 | 35.13 | 32.72 | 18.59 |
| YOLOv8m | 47.53 | 38.27 | 34.98 | 20.15 |
| YOLO11n | 41.67 | 31.47 | 28.58 | 15.81 |
| YOLO11s | 45.47 | 36.16 | 32.91 | 18.65 |
| **YOLO11m** | **51.22** | **39.19** | **37.38** | **21.65** |

All values are clean Test-dev results. The full-precision measurements are in [final_test_metrics.csv](results/final_test/final_test_metrics.csv). These measurements are baseline results, not a claim of deployment readiness.

## Repository organization

- `src/baseline/` — eight original dataset preparation, validation, visualization, smoke-test and training scripts from the local project.
- `configs/` — portable VisDrone dataset YAML example and local Mac dependency snapshot.
- `results/baseline/` — six one-epoch smoke-test CSVs and one full-data pilot CSV.
- `results/baseline_full/` — partial YOLOv8n full-training history (epochs 1–29).
- `results/data_validation/` — training class distribution.
- `results/final_test/` — previously recorded six-model Test-dev metric summary.
- `figures/` — final test performance comparison.
- `docs/` — evaluation protocol, experiment inventory and source review.

## Reproducibility

The final evaluation used `YOLO(best.pt).val(split="test", imgsz=640, batch=8, conf=0.001, iou=0.7, max_det=902)`. The final evaluation script, full six-model training histories, and checkpoints are not present in the currently supplied Mac archive. See [experiment logs](docs/EXPERIMENT_LOGS.md) for the exact inventory.

Run `python -m pip install -r requirements.txt` after installing an appropriate PyTorch/CUDA build. Run `src/baseline/prepare_visdrone.py` on the downloaded original VisDrone dataset to generate `configs/visdrone.yaml` for the current machine. A local Mac package snapshot is preserved in `configs/requirements-original.txt`.

![Final test performance comparison](figures/final_test_metrics.svg)

## Scope and next experiments

The initial baseline comparison is recorded. A separate audit of annotation conversion and small-object detection is planned before extending the project to adversarial security evaluation.

**Research context:** Liu et al., *WCD-YOLOv11: A lightweight YOLOv11 model for the real-time image processing in UAV*, Alexandria Engineering Journal (2025), [DOI: 10.1016/j.aej.2025.10.045](https://doi.org/10.1016/j.aej.2025.10.045). This paper uses a modified architecture and a different reported protocol, so its figures are not treated as direct baseline comparisons.
