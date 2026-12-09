# Code review: Windows CUDA baseline

## Main pipeline

- `prepare_visdrone.py`: converts VisDrone annotations into normalized YOLO boxes and writes the dataset configuration.
- `check_dataset.py`: checks image/label matching, category IDs, and box coordinates.
- `dataset_statistics.py`: records the training-set class distribution.
- `visualize_visdrone.py`: previews the annotation boxes.
- `train_all_baselines.py`: trains or resumes YOLOv8 and YOLO11 baselines using NVIDIA CUDA device 0.
- `evaluate_final_test.py`: evaluates six `best.pt` checkpoints on the 1,610-image Test-dev split.
- `combine_all_results.py`: combines saved training figures and final detection results.

## Training checks

The CUDA training configuration uses 300 maximum epochs, patience 50, batch size 16, `imgsz=640`, SGD, and seed 42.

- CUDA availability must be verified before training.
- The configured `COMPLETED_MODELS` entry skips YOLOv8n and expects its existing `best.pt`. Clear that setting if preparing a genuinely new training run.
- Resumption requires `last.pt` with optimizer state; `best.pt` alone does not permit exact resumption.
- Dataset conversion and ignored-region handling should be checked visually before further optimization.

## Evaluation checks

- Validation is used for checkpoint selection; Test-dev is used for final reporting.
- The final testing code uses CUDA GPU 0, `workers=0`, and `max_det=902`.
- The stored Test-dev metrics are complete for six baselines; model weights and full histories are not included in this repository.
- Syntax validity does not establish that a script has been executed successfully on this machine.
