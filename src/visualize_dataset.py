
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisA"
SPLIT_CSV = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"
OUTPUT_DIR = ROOT / "results" / "visualizations"

CATEGORIES = ("candle", "capsules", "pcb1")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with SPLIT_CSV.open("r", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

fig, axes = plt.subplots(
    len(CATEGORIES), 3, figsize=(12, 11)
)

for index, category in enumerate(CATEGORIES):
    normal = next(
        row for row in rows
        if row["object"] == category
        and row["split"] == "train"
        and row["label"] == "normal"
    )

    anomaly = next(
        row for row in rows
        if row["object"] == category
        and row["split"] == "test"
        and row["label"] == "anomaly"
    )

    normal_image = Image.open(
        DATASET / normal["image"]
    ).convert("RGB")

    anomaly_image = Image.open(
        DATASET / anomaly["image"]
    ).convert("RGB")

    anomaly_mask = Image.open(
        DATASET / anomaly["mask"]
    ).convert("L")

    images = [
        normal_image,
        anomaly_image,
        anomaly_mask,
    ]

    titles = [
        "Normal",
        "Anomaly",
        "Ground Truth Mask",
    ]

    for col, (image, title) in enumerate(zip(images, titles)):
        axes[index, col].imshow(
            image,
            cmap="gray" if col == 2 else None
        )
        axes[index, col].set_title(f"{category} - {title}")
        axes[index, col].axis("off")

plt.tight_layout()

output_path = OUTPUT_DIR / "visa_samples.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()

print(f"Gorsel kaydedildi: {output_path}")
