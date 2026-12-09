# AEGIS-Drone — Project Files and Training Settings

## Directories

| Directory | Purpose |
|---|---|
| `src/baseline/` | Dataset preparation, model training, evaluation, and plots |
| `data/original/` | Original VisDrone images and annotations (local only) |
| `data/converted/` | YOLO-format images and labels (local only) |
| `configs/` | Generated `visdrone.yaml` dataset configuration |
| `results/baseline_full/` | Training runs, checkpoints, and training plots |
| `results/final_test/` | Final Test-dev metrics and evaluation plots |
| `results/data_validation/` | Dataset class statistics |
| `figures/` | Final performance comparison figures |

## Python Scripts

| Script | Purpose |
|---|---|
| `prepare_visdrone.py` | Convert VisDrone annotations to YOLO format and generate dataset YAML |
| `check_dataset.py` | Check labels, class IDs, bounding boxes, and image/label matching |
| `dataset_statistics.py` | Calculate training-set class counts |
| `visualize_visdrone.py` | Visualize annotated bounding boxes |
| `train_all_baselines.py` | Train/resume the six YOLO models |
| `evaluate_final_test.py` | Evaluate the six best checkpoints on Test-dev |
| `combine_all_results.py` | Combine training and test-result figures |

## Training Configuration

| Parameter | Value |
|---|---|
| Models | YOLOv8n, YOLOv8s, YOLOv8m, YOLO11n, YOLO11s, YOLO11m |
| Platform | Windows, NVIDIA CUDA (GPU 0) |
| Image size / batch | 640 / 16 |
| Epochs / early stopping patience | 300 / 50 |
| Optimizer / initial learning rate | SGD / 0.01 |
| Final learning rate factor / cosine LR | 0.01 / True |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warmup epochs | 3.0 |
| Data fraction / workers | 1.0 / 8 |
| Seed / deterministic | 42 / True |
| HSV (h, s, v) | 0.015, 0.7, 0.4 |
| Translation / scale | 0.1 / 0.5 |
| Horizontal / vertical flip | 0.5 / 0.0 |
| Mosaic / close mosaic | 1.0 / 10 |
| Validation / max detections | True / 902 |
| Save / plots / cache | True / True / False |
| Pre-completed model | YOLOv8n (requires existing `best.pt`) |
