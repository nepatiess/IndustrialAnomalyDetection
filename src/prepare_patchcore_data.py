
from pathlib import Path
import csv
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisA"
SPLITS = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"

CATEGORY = "candle"
OUTPUT = ROOT / "datasets" / "prepared" / CATEGORY / "train" / "good"

OUTPUT.mkdir(parents=True, exist_ok=True)

with SPLITS.open("r", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

train_rows = [
    row for row in rows
    if row["object"] == CATEGORY
    and row["split"] == "train"
    and row["label"] == "normal"
]

linked = 0
copied = 0

for row in train_rows:
    source = DATASET / row["image"]
    destination = OUTPUT / source.name

    if destination.exists():
        continue

    try:
        os.link(source, destination)
        linked += 1
    except OSError:
        shutil.copy2(source, destination)
        copied += 1

print(f"Kategori: {CATEGORY}")
print(f"Egitim goruntusu: {len(train_rows)}")
print(f"Baglanan: {linked}")
print(f"Kopyalanan: {copied}")
print(f"Hedef: {OUTPUT}")
