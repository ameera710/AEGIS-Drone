# AEGIS-Drone

**UAV Surveillance: Baseline Object Detection and Security Evaluation**

This project evaluates six pretrained YOLO detectors on VisDrone2019-DET to establish a reference for subsequent UAV security experiments. Baseline training and independent test evaluation use **Windows with an NVIDIA CUDA GPU**.

## Baseline models

- YOLOv8n, YOLOv8s, YOLOv8m
- YOLO11n, YOLO11s, YOLO11m

## Dataset

| Split | Images | Annotated objects | Purpose |
|---|---:|---:|---|
| Train | 6,471 | 343,204 | Training |
| Validation | 548 | 38,759 | Model selection |
| Test-dev | 1,610 | 75,102 | Final evaluation |

The original VisDrone dataset is not redistributed. Place the original image and annotation folders under `data/original/`. Run `src/baseline/prepare_visdrone.py` to convert them to YOLO format and generate the local `configs/visdrone.yaml`.

## Training and evaluation environment

- Windows, Python 3.12
- NVIDIA RTX 4070 SUPER (12 GB), CUDA-enabled PyTorch
- Ultralytics 8.4.216
- Training: image size 640, batch 16, SGD, initial learning rate 0.01, seed 42, maximum 300 epochs, early stopping patience 50
- Test-dev: image size 640, batch 8, `conf=0.001`, `iou=0.7`, `max_det=902`
- Best checkpoints chosen on validation and evaluated on Test-dev without adversarial changes

## Recorded final results

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50–95 (%) |
|---|---:|---:|---:|---:|
| YOLOv8n | 42.05 | 31.01 | 28.32 | 15.72 |
| YOLOv8s | 45.77 | 35.13 | 32.72 | 18.59 |
| YOLOv8m | 47.53 | 38.27 | 34.98 | 20.15 |
| YOLO11n | 41.67 | 31.47 | 28.58 | 15.81 |
| YOLO11s | 45.47 | 36.16 | 32.91 | 18.65 |
| **YOLO11m** | **51.22** | **39.19** | **37.38** | **21.65** |

Full-precision measurements: [results/final_test/final_test_metrics.csv](results/final_test/final_test_metrics.csv).

![Final Test Performance Comparison](figures/final_test_metrics.svg)

## Source structure

- `src/baseline/prepare_visdrone.py` — convert VisDrone annotations.
- `src/baseline/check_dataset.py` — validate boxes and class labels.
- `src/baseline/dataset_statistics.py` — class distribution.
- `src/baseline/visualize_visdrone.py` — visualize labels.
- `src/baseline/train_all_baselines.py` — Windows/CUDA training and resume.
- `src/baseline/evaluate_final_test.py` — final independent Test-dev evaluation.
- `src/baseline/combine_all_results.py` — consolidate training and test figures.
- `docs/` — concise directory, source-code and training-settings reference.

## Usage (Windows PowerShell)

Install CUDA-enabled PyTorch appropriate for the GPU driver and then run:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"

python src/baseline/prepare_visdrone.py
python src/baseline/check_dataset.py
python src/baseline/train_all_baselines.py
python src/baseline/evaluate_final_test.py
python src/baseline/combine_all_results.py
```

Training expects local data under `data/converted/`. Evaluation requires six `best.pt` checkpoints in `results/baseline_full/<model>_seed42/weights/`. The combined-figure script additionally requires the six saved `results.png` training figures and the final PR plot. Large datasets and weights are not committed.

The training script contains a completed-model setting for YOLOv8n, matching the existing baseline workstation. Update this setting only if intentionally restarting training from scratch.

## Research context

Liu et al., *WCD-YOLOv11: A lightweight YOLOv11 model for the real-time image processing in UAV*, Alexandria Engineering Journal (2025). [DOI: 10.1016/j.aej.2025.10.045](https://doi.org/10.1016/j.aej.2025.10.045). Modified models and their reported evaluation setups should not be compared directly to baseline models without protocol alignment.
