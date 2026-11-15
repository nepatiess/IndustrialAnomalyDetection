
from pathlib import Path
import csv

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = ROOT / "datasets" / "VisA"
SPLITS_PATH = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"

SYNTHETIC_ROOT = (
    ROOT / "datasets" / "synthetic_validation" / "candle"
)

OUTPUT_PATH = (
    ROOT / "results" / "visualizations"
    / "synthetic_anomalies.png"
)


def main():
    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ]

    # Farkli konumlardan 5 ornek sec.
    indices = [0, 35, 70, 105, 140]

    fig, axes = plt.subplots(5, 3, figsize=(11, 16))

    for row_index, sample_index in enumerate(indices):
        original_path = DATASET_ROOT / rows[sample_index]["image"]

        filename = f"synthetic_{sample_index + 1:04d}.png"

        anomaly_path = SYNTHETIC_ROOT / "images" / filename
        mask_path = SYNTHETIC_ROOT / "masks" / filename

        with Image.open(original_path) as image:
            original = image.convert("RGB").resize((256, 256))

        with Image.open(anomaly_path) as image:
            anomaly = image.convert("RGB").copy()

        with Image.open(mask_path) as image:
            mask = image.convert("L").copy()

        axes[row_index, 0].imshow(original)
        axes[row_index, 1].imshow(anomaly)
        axes[row_index, 2].imshow(mask, cmap="gray", vmin=0, vmax=255)

        for ax in axes[row_index]:
            ax.axis("off")

    axes[0, 0].set_title("Normal")
    axes[0, 1].set_title("Sentetik kusur")
    axes[0, 2].set_title("Kusur maskesi")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()

    print(f"Gorsel kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
