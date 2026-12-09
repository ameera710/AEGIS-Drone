from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

images_dir = ROOT / "data/converted/images/val"
labels_dir = ROOT / "data/converted/labels/val"
output_dir = ROOT / "results/data_validation"

output_dir.mkdir(parents=True, exist_ok=True)

classes = [
    "pedestrian", "people", "bicycle", "car",
    "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor"
]

images = sorted(images_dir.glob("*.jpg"))

# Select three reproducible samples
samples = [
    images[0],
    images[len(images) // 2],
    images[-1]
]

for image_path in samples:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    label_path = labels_dir / f"{image_path.stem}.txt"

    boxes = 0

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        class_id, xc, yc, bw, bh = map(float, line.split())
        class_id = int(class_id)

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=2
        )

        draw.text(
            (x1, max(0, y1 - 12)),
            classes[class_id],
            fill="yellow"
        )

        boxes += 1

    output = output_dir / image_path.name
    image.save(output)

    print(f"Saved: {output.name} | Boxes: {boxes}")

print("\nVisualization completed!")
