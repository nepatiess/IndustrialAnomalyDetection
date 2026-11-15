
from pathlib import Path
import csv
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisA"
CSV_PATH = DATASET / "split_csv" / "1cls.csv"

CATEGORIES = {"candle", "capsules", "pcb1"}

with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
    rows = [
        row for row in csv.DictReader(file)
        if row["object"] in CATEGORIES
    ]

counts = Counter(
    (row["object"], row["split"], row["label"])
    for row in rows
)

print("VisA Veri Seti Analizi")
print("-" * 45)

for category in sorted(CATEGORIES):
    print(f"\nKategori: {category}")

    for split, label in [
        ("train", "normal"),
        ("test", "normal"),
        ("test", "anomaly"),
    ]:
        count = counts[(category, split, label)]
        print(f"  {split:5} | {label:7} | {count:4}")

missing_images = []
missing_masks = []

for row in rows:
    if not (DATASET / row["image"]).is_file():
        missing_images.append(row["image"])

    if row["mask"] and not (DATASET / row["mask"]).is_file():
        missing_masks.append(row["mask"])

print("\n" + "-" * 45)
print(f"Toplam görüntü: {len(rows)}")
print(f"Eksik görüntü: {len(missing_images)}")
print(f"Eksik maske:   {len(missing_masks)}")
