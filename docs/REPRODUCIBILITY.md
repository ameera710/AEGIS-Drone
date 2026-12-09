# Experimental record and reproducibility

## Completed baseline experiments

Six pretrained object detection baselines were evaluated: `yolov8n`, `yolov8s`, `yolov8m`, `yolo11n`, `yolo11s`, and `yolo11m`.

- Training images: 6,471; validation images: 548; Test-dev images: 1,610.
- Test-dev annotated objects: 75,102.
- Training: batch 16, image size 640, SGD, `lr0=0.01`, seed 42, cosine learning-rate schedule, up to 300 epochs, patience 50.
- Testing: batch 8, image size 640, `split="test"`, `conf=0.001`, `iou=0.7`, `max_det=902`, `workers=0`.
- Framework: Ultralytics 8.4.216. The archived training scripts use Apple MPS, while the separately recorded final evaluation configuration used a CUDA environment with an NVIDIA RTX 4070 SUPER.

The reported final results used validation-selected weights evaluated on Test-dev without adversarial modifications. The full-precision metrics are recorded in `results/final_test/final_test_metrics.csv`. The supplied Mac archive contains partial training logs and does not include the six final best checkpoints or the full final-test evaluation script.

## Evaluation and limitations

- The final Test-dev measurements must not be conflated with validation metrics.
- The reported results are single-run observations; no standard deviations are claimed.
- Small-object recall, class mapping, ignored regions, and label conversion should be audited before attempting optimization.
- Improvements must be selected on the validation split, with a separately documented final test.
- Complete training run CSVs, run-specific `args.yaml`, evaluation logs and checkpoints are still needed for strict reproduction; the currently supplied snapshot includes an incomplete 29-epoch YOLOv8n log and short pilot tests.

## Planned analysis

1. Inspect bounding box conversion against original VisDrone annotations.
2. Validate per-class labels and ignored regions.
3. Compare image sizes on the validation set.
4. Perform a controlled model-configuration ablation before another final evaluation.
