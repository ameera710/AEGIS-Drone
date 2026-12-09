from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "converted"

report = {}
errors = []

for split in ["train", "val", "test"]:

    image_dir = DATA / "images" / split
    label_dir = DATA / "labels" / split

    images = {
        p.stem for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    labels = {
        p.stem for p in label_dir.glob("*.txt")
    }

    missing = images - labels
    extra = labels - images
    total_boxes = 0

    for label_file in sorted(label_dir.glob("*.txt")):
        for number, line in enumerate(
            label_file.read_text().splitlines(), 1
        ):
            if not line.strip():
                continue

            try:
                values = line.split()

                if len(values) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])

                tolerance = 1e-5

                valid = (
                    0 <= class_id < 10
                    and 0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                    and x - w / 2 >= -tolerance
                    and y - h / 2 >= -tolerance
                    and x + w / 2 <= 1 + tolerance
                    and y + h / 2 <= 1 + tolerance
                )

                if not valid:
                    raise ValueError("Invalid class or box")

                total_boxes += 1

            except ValueError as e:
                errors.append(
                    f"{label_file.name}:{number}: {e}"
                )

    report[split] = {
        "images": len(images),
        "labels": len(labels),
        "boxes": total_boxes,
        "missing_labels": len(missing),
        "extra_labels": len(extra),
    }

    print(f"\n{split.upper()}")
    print(report[split])

output = ROOT / "results/data_validation"
output.mkdir(parents=True, exist_ok=True)

(output / "dataset_report.json").write_text(
    json.dumps(
        {"splits": report, "errors": errors},
        indent=2
    )
)

print("\nTotal errors:", len(errors))

if errors:
    print("First errors:", errors[:10])
    raise SystemExit("Dataset validation failed")

if any(
    item["missing_labels"] or item["extra_labels"]
    for item in report.values()
):
    raise SystemExit("Image/label mismatch found")

print("Dataset integrity check PASSED!")
