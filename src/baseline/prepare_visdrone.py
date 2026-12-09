from pathlib import Path
from shutil import copy2
from PIL import Image

# Project paths
ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "data" / "original"
CONVERTED = ROOT / "data" / "converted"

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}

CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

for split, folder in SPLITS.items():

    source = ORIGINAL / folder
    image_dir = source / "images"
    annotation_dir = source / "annotations"

    output_images = CONVERTED / "images" / split
    output_labels = CONVERTED / "labels" / split

    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(f"Dataset folders missing: {source}")

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    total_boxes = 0
    skipped_boxes = 0

    print(f"\nProcessing {split}...")

    for image_path in images:

        annotation = annotation_dir / f"{image_path.stem}.txt"

        if not annotation.exists():
            raise FileNotFoundError(annotation)

        with Image.open(image_path) as img:
            width, height = img.size

        labels = []

        for line in annotation.read_text().splitlines():

            if not line.strip():
                continue

            values = line.strip().removesuffix(",").split(",")

            if len(values) != 8:
                raise ValueError(f"Invalid annotation: {annotation}")

            x, y, w, h = map(float, values[:4])
            score = int(values[4])
            category = int(values[5])

            # Ignore regions and unused classes
            if score == 0 or category not in range(1, 11):
                skipped_boxes += 1
                continue

            # Clip bounding boxes to image boundaries
            x1 = max(0, min(width, x))
            y1 = max(0, min(height, y))
            x2 = max(0, min(width, x + w))
            y2 = max(0, min(height, y + h))

            if x2 <= x1 or y2 <= y1:
                skipped_boxes += 1
                continue

            # Convert to normalized YOLO coordinates
            xc = (x1 + x2) / (2 * width)
            yc = (y1 + y2) / (2 * height)
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height

            class_id = category - 1

            labels.append(
                f"{class_id} {xc:.6f} {yc:.6f} "
                f"{bw:.6f} {bh:.6f}\n"
            )

            total_boxes += 1

        # Save converted labels
        label_path = output_labels / f"{image_path.stem}.txt"
        label_path.write_text("".join(labels), encoding="utf-8")

        # Copy original image without modifying it
        output_image = output_images / image_path.name

        if not output_image.exists():
            copy2(image_path, output_image)

    print(f"Images: {len(images)}")
    print(f"Converted boxes: {total_boxes}")
    print(f"Skipped boxes: {skipped_boxes}")

# Create YOLO dataset configuration
config = ROOT / "configs" / "visdrone.yaml"
config.parent.mkdir(parents=True, exist_ok=True)

yaml_text = (
    f'path: "{CONVERTED.as_posix()}"\n'
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
)

for i, name in enumerate(CLASSES):
    yaml_text += f"  {i}: {name}\n"

config.write_text(yaml_text, encoding="utf-8")

print("\nVisDrone conversion completed successfully!")
print("Original dataset:", ORIGINAL)
print("Converted dataset:", CONVERTED)
print("Configuration:", config)
