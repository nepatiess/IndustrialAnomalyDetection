
from pathlib import Path
import csv
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from torchvision.transforms import v2, InterpolationMode


ROOT = Path(__file__).resolve().parents[1]

SPLITS_PATH = (
    ROOT / "configs" / "splits"
    / "visa_splits_seed42.csv"
)

DATASET_ROOT = ROOT / "datasets" / "VisA"

OUTPUT_DIR = (
    ROOT / "datasets" / "synthetic_validation"
    / "candle_hard_controlled"
)

IMAGE_SIZE = 256
SEED = 42

DEFECT_TYPES = [
    "low_contrast_spot",
    "thin_scratch",
    "color_shift",
]


def find_candle_mask(image):
    pixels = np.asarray(image).astype(np.int16)

    r = pixels[:, :, 0]
    g = pixels[:, :, 1]
    b = pixels[:, :, 2]

    surface = (
        (r > 140)
        & (g > 95)
        & (b > 45)
        & (r > g)
        & (g > b)
    )

    mask = Image.fromarray(
        (surface.astype(np.uint8) * 255),
        mode="L",
    )

    return mask.filter(ImageFilter.MinFilter(21))


def create_shape(defect_type, center, rng):
    x, y = center

    shape = Image.new(
        "L", (IMAGE_SIZE, IMAGE_SIZE), 0
    )

    draw = ImageDraw.Draw(shape)

    if defect_type == "low_contrast_spot":
        radius_x = rng.randint(4, 8)
        radius_y = rng.randint(3, 7)

        draw.ellipse(
            (
                x - radius_x,
                y - radius_y,
                x + radius_x,
                y + radius_y,
            ),
            fill=255,
        )

    elif defect_type == "thin_scratch":
        length = rng.randint(12, 24)
        width = rng.choice([1, 2])

        angle = rng.uniform(0, 2 * np.pi)

        dx = int(round(np.cos(angle) * length / 2))
        dy = int(round(np.sin(angle) * length / 2))

        draw.line(
            [(x - dx, y - dy), (x + dx, y + dy)],
            fill=255,
            width=width,
        )

    elif defect_type == "color_shift":
        radius_x = rng.randint(6, 11)
        radius_y = rng.randint(5, 9)

        draw.ellipse(
            (
                x - radius_x,
                y - radius_y,
                x + radius_x,
                y + radius_y,
            ),
            fill=255,
        )

    else:
        raise ValueError(defect_type)

    return shape


def choose_valid_shape(safe_mask, defect_type, rng):
    safe = np.asarray(safe_mask) > 0

    valid_centers = np.argwhere(safe)

    if len(valid_centers) == 0:
        raise RuntimeError(
            "Mum yuzeyinde uygun alan bulunamadi."
        )

    for _ in range(1000):
        index = rng.randrange(len(valid_centers))
        y, x = valid_centers[index]

        shape = create_shape(
            defect_type, (int(x), int(y)), rng
        )

        shape_pixels = np.asarray(shape) > 0

        if np.all(safe[shape_pixels]):
            return shape

    raise RuntimeError(
        f"{defect_type} icin uygun konum bulunamadi."
    )


def create_defect(image, defect_type, rng):
    original = np.asarray(image).astype(np.float32)

    safe_mask = find_candle_mask(image)

    shape = choose_valid_shape(
        safe_mask, defect_type, rng
    )

    binary_mask = np.asarray(shape) > 0

    modified = original.copy()

    if defect_type == "low_contrast_spot":
        # Her piksel kendi rengini korur.
        # Yalnizca parlaklik hafifce azalir.
        modified[binary_mask] *= 0.88

    elif defect_type == "thin_scratch":
        # Ince ve dusuk kontrastli cizik.
        modified[binary_mask] *= 0.82

    elif defect_type == "color_shift":
        # Yuzey dokusunu koruyan renk kaymasi.
        offset = np.array(
            [8.0, -12.0, 5.0],
            dtype=np.float32,
        )

        modified[binary_mask] += offset

    modified = np.clip(
        modified, 0, 255
    ).astype(np.uint8)

    defective_image = Image.fromarray(
        modified, mode="RGB"
    )

    return defective_image, shape


def main():
    rng = random.Random(SEED)

    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ]

    rows = sorted(
        rows, key=lambda row: row["image"]
    )

    if len(rows) != 180:
        raise RuntimeError(
            f"180 normal goruntu bekleniyordu: {len(rows)}"
        )

    image_dir = OUTPUT_DIR / "images"
    mask_dir = OUTPUT_DIR / "masks"

    image_dir.mkdir(
        parents=True, exist_ok=True
    )

    mask_dir.mkdir(
        parents=True, exist_ok=True
    )

    counts = {
        defect_type: 0
        for defect_type in DEFECT_TYPES
    }

    manifest = []

    for index, row in enumerate(rows):
        defect_type = DEFECT_TYPES[
            index % len(DEFECT_TYPES)
        ]

        source_path = DATASET_ROOT / row["image"]

        with Image.open(source_path) as source:
            original = v2.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BILINEAR, antialias=True)(source.convert('RGB'))
            # Removed old resize(


        defective, mask = create_defect(
            original, defect_type, rng
        )

        filename = f"hard_{index + 1:04d}.png"

        defective.save(image_dir / filename)
        mask.save(mask_dir / filename)

        counts[defect_type] += 1

        manifest.append({
            "filename": filename,
            "source_image": row["image"],
            "defect_type": defect_type,
            "seed": SEED,
        })

    manifest_path = OUTPUT_DIR / "manifest.csv"

    with manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "source_image",
                "defect_type",
                "seed",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("--- ZOR SENTETIK KUSURLAR ---")

    for defect_type, count in counts.items():
        print(f"{defect_type}: {count}")

    print(f"Toplam: {sum(counts.values())}")
    print(f"Kayit konumu: {OUTPUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

