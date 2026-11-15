
from pathlib import Path
import csv
import random
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisA"
SOURCE_CSV = DATASET / "split_csv" / "1cls.csv"
OUTPUT_DIR = ROOT / "configs" / "splits"

CATEGORIES = ("candle", "capsules", "pcb1")
SEED = 42
TRAIN_RATIO = 0.80

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
    original_rows = list(csv.DictReader(f))

selected_rows = [
    row for row in original_rows
    if row["object"] in CATEGORIES
]

rng = random.Random(SEED)
result_rows = []

for category in CATEGORIES:
    normal_train = [
        row for row in selected_rows
        if row["object"] == category
        and row["split"] == "train"
        and row["label"] == "normal"
    ]

    normal_train.sort(key=lambda row: row["image"])
    rng.shuffle(normal_train)

    train_count = int(len(normal_train) * TRAIN_RATIO)

    for index, row in enumerate(normal_train):
        updated = dict(row)
        updated["split"] = (
            "train" if index < train_count else "val"
        )
        result_rows.append(updated)

    official_test = [
        row for row in selected_rows
        if row["object"] == category
        and row["split"] == "test"
    ]

    result_rows.extend(dict(row) for row in official_test)

output_path = OUTPUT_DIR / "visa_splits_seed42.csv"

with output_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["object", "split", "label", "image", "mask"],
    )
    writer.writeheader()
    writer.writerows(result_rows)

counts = Counter(
    (row["object"], row["split"], row["label"])
    for row in result_rows
)

print(f"Kaydedildi: {output_path}")
print(f"Random seed: {SEED}")

for category in CATEGORIES:
    print(f"\n{category}")
    print(f"  Train normal: {counts[(category, 'train', 'normal')]}")
    print(f"  Val normal:   {counts[(category, 'val', 'normal')]}")
    print(f"  Test normal:  {counts[(category, 'test', 'normal')]}")
    print(f"  Test anomaly: {counts[(category, 'test', 'anomaly')]}")

train_images = {
    row["image"] for row in result_rows if row["split"] == "train"
}
val_images = {
    row["image"] for row in result_rows if row["split"] == "val"
}
test_images = {
    row["image"] for row in result_rows if row["split"] == "test"
}

assert train_images.isdisjoint(val_images)
assert train_images.isdisjoint(test_images)
assert val_images.isdisjoint(test_images)

print("\nVeri sizintisi kontrolu: BASARILI")
