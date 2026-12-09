from pathlib import Path
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parents[2]

LABELS = ROOT / "data/converted/labels/train"
OUTPUT = ROOT / "results/data_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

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
    "motor"
]

counts = Counter()

for label_file in sorted(LABELS.glob("*.txt")):
    for line in label_file.read_text().splitlines():
        if line.strip():
            class_id = int(line.split()[0])
            counts[class_id] += 1

total = sum(counts.values())

print("\nVisDrone Training Class Distribution")
print("-" * 55)

rows = []

for class_id, name in enumerate(CLASSES):
    count = counts[class_id]
    percentage = count / total * 100

    rows.append([class_id, name, count, round(percentage, 2)])

    print(f"{name:20} {count:8} {percentage:7.2f}%")

print("-" * 55)
print(f"Total objects: {total}")

# Save results for the methodology
csv_path = OUTPUT / "visdrone_class_distribution.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["ID", "Category", "Instances", "Share (%)"])
    writer.writerows(rows)

print("\nSaved:", csv_path)
