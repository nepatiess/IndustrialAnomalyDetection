
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "datasets" / "VisA"
SPLITS_PATH = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"

OUTPUT_PATH = (
    ROOT / "results" / "visualizations"
    / "lighting_transformations.png"
)

IMAGE_SIZE = 256


def add_shadow(image):
    pixels = np.asarray(image).astype(np.float32)

    height, width = pixels.shape[:2]

    yy, xx = np.mgrid[0:height, 0:width]

    # Goruntunun sag tarafinda yumusak bolgesel golge.
    center_x = width * 0.75
    center_y = height * 0.5

    sigma_x = width * 0.25
    sigma_y = height * 0.4

    distance = (
        ((xx - center_x) / sigma_x) ** 2
        + ((yy - center_y) / sigma_y) ** 2
    )

    shadow = np.exp(-0.5 * distance)

    # Merkezde maksimum %40 karartma.
    factor = 1.0 - 0.4 * shadow

    result = pixels * factor[..., None]

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )


def main():
    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "train"
            and row["label"] == "normal"
        ]

    image_path = DATASET_ROOT / rows[0]["image"]

    with Image.open(image_path) as source:
        original = source.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

    variants = [
        ("Orijinal", original),
        ("Parlaklik 0.7", ImageEnhance.Brightness(original).enhance(0.7)),
        ("Parlaklik 1.3", ImageEnhance.Brightness(original).enhance(1.3)),
        ("Kontrast 0.8", ImageEnhance.Contrast(original).enhance(0.8)),
        ("Kontrast 1.2", ImageEnhance.Contrast(original).enhance(1.2)),
        ("Bolgesel golge", add_shadow(original)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for ax, (title, image) in zip(axes.flat, variants):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()

    print(f"Gorsel kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
