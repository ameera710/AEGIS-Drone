# Baseline reproducibility

## Platform

- Windows and NVIDIA GeForce RTX 4070 SUPER
- CUDA-enabled PyTorch, Python 3.12
- Ultralytics 8.4.216

## Dataset and model selection

The VisDrone2019-DET splits used are Train (6,471 images), Validation (548 images), and Test-dev (1,610 images). The experiment uses the validation split for model selection. The reported final detection results are computed on clean Test-dev images.

## Training

Six pretrained baselines: YOLOv8n/s/m and YOLO11n/s/m.

- Image size 640, batch size 16
- SGD, initial learning rate 0.01, cosine learning-rate schedule
- Epoch limit 300; early stopping patience 50
- Seed 42 and deterministic execution
- NVIDIA CUDA device 0

The training file uses the local run directory `results/baseline_full/<model>_seed42/`. Existing run folders are resumed only when an appropriate `last.pt` checkpoint is available.

## Final evaluation

The `evaluate_final_test.py` script loads validation-selected `best.pt` files and uses `split="test"`, `imgsz=640`, `batch=8`, `device=0`, `workers=0`, `conf=0.001`, `iou=0.7`, and `max_det=902`.

The CSV under `results/final_test/` preserves the reported final Precision, Recall, mAP@50 and mAP@50–95 values.

## Files required to reproduce all experiments

The official VisDrone dataset, per-run `args.yaml`, complete training `results.csv`, trained checkpoints and original evaluation log are retained separately from this repository. Model checkpoints must be obtained before rerunning final evaluation.
