
from pathlib import Path
import csv
import random

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]

SPLITS_PATH = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"
DATASET_ROOT = ROOT / "datasets" / "VisA"

OUTPUT_ROOT = ROOT / "datasets" / "synthetic_validation" / "candle"

IMAGE_DIR = OUTPUT_ROOT / "images"
MASK_DIR = OUTPUT_ROOT / "masks"

SEED = 42
IMAGE_SIZE = 256



def create_anomaly(image, rng):
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")

    pixels = np.asarray(image).copy()

    # Acik renkli mum yuzeylerini yaklasik olarak belirle.
    red = pixels[:, :, 0].astype(np.int16)
    green = pixels[:, :, 1].astype(np.int16)
    blue = pixels[:, :, 2].astype(np.int16)

    candle_mask = (
        (red > 140)
        & (green > 95)
        & (blue > 45)
        & (red > green)
        & (green > blue)
    )

    # Kusurun tamaminin mum yuzeyinde kalmasi icin
    # kenarlardan guvenlik payi birak.
    from PIL import ImageFilter

    surface_image = Image.fromarray(
        (candle_mask * 255).astype(np.uint8)
    )

    safe_surface = surface_image.filter(
        ImageFilter.MinFilter(21)
    )

    valid_y, valid_x = np.where(
        np.asarray(safe_surface) == 255
    )

    if len(valid_x) == 0:
        raise RuntimeError(
            "Kusur yerlestirilecek mum yuzeyi bulunamadi."
        )

    selected = rng.randrange(len(valid_x))
    x = int(valid_x[selected])
    y = int(valid_y[selected])

    radius_x = rng.randint(3, 8)
    radius_y = rng.randint(3, 8)

    box = [
        x - radius_x,
        y - radius_y,
        x + radius_x,
        y + radius_y,
    ]

    image_draw = ImageDraw.Draw(image)

    # Mum yuzeyinde koyu renkli yapay kusur.
    color = (
        rng.randint(35, 90),
        rng.randint(20, 65),
        rng.randint(10, 45),
    )

    image_draw.ellipse(box, fill=color)

    mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse(box, fill=255)

    return image, mask



def main():
    rng = random.Random(SEED)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ]

    for index, row in enumerate(rows, start=1):
        source_path = DATASET_ROOT / row["image"]

        with Image.open(source_path) as image:
            anomaly_image, anomaly_mask = create_anomaly(
                image, rng
            )

        filename = f"synthetic_{index:04d}.png"

        anomaly_image.save(IMAGE_DIR / filename)
        anomaly_mask.save(MASK_DIR / filename)

        if index % 30 == 0:
            print(f"Olusturulan: {index}/{len(rows)}")

    print("\nSentetik veri olusturma tamamlandi!")
    print(f"Normal goruntu kaynagi: {len(rows)}")
    print(f"Sentetik kusurlu goruntu: {len(rows)}")
    print(f"Maske: {len(rows)}")
    print(f"Kayit klasoru: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
