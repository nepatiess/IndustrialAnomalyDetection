
from pathlib import Path
import csv
import math

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]

VISA_ROOT = ROOT / "datasets" / "VisA"

SPLITS = (
    ROOT / "configs" / "splits"
    / "visa_splits_seed42.csv"
)

OUT = (
    ROOT / "results" / "controlled_experiment"
    / "tiled_exploratory" / "inspection"
)

CATEGORIES = ["capsules", "pcb1"]

IMAGE_SIZE = 256
OVERLAP = 0.25
SEED = 42
PREVIEW_COUNT = 6


def get_tile_boxes(width, height):

    tile_w = math.ceil(width / (2 - OVERLAP))
    tile_h = math.ceil(height / (2 - OVERLAP))

    xs = [0, width - tile_w]
    ys = [0, height - tile_h]

    boxes = []

    for y in ys:
        for x in xs:
            boxes.append(
                (x, y, x + tile_w, y + tile_h)
            )

    return boxes


def extract_tiles(image):

    boxes = get_tile_boxes(*image.size)

    tiles = [
        image.crop(box).resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )
        for box in boxes
    ]

    return boxes, tiles


def verify_coverage(width, height, boxes):

    coverage = np.zeros(
        (height, width), dtype=np.uint8
    )

    for x1, y1, x2, y2 in boxes:
        coverage[y1:y2, x1:x2] += 1

    assert coverage.min() >= 1, (
        "Uncovered image region"
    )

    return float((coverage > 1).mean())


def save_preview(image, boxes, tiles, path):

    colors = [
        "deepskyblue",
        "limegreen",
        "orange",
        "magenta"
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 8)
    )

    axes = axes.ravel()

    axes[0].imshow(image)
    axes[0].set_title("Original + tile boundaries")

    for i, (x1, y1, x2, y2) in enumerate(boxes):

        rect = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor=colors[i],
            facecolor="none"
        )

        axes[0].add_patch(rect)

        axes[0].text(
            x1 + 10,
            y1 + 25,
            f"Tile {i + 1}",
            color=colors[i],
            fontsize=10,
            fontweight="bold"
        )

    full = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    axes[1].imshow(full)
    axes[1].set_title("Full image 256 x 256")

    for i, tile in enumerate(tiles):

        axes[i + 2].imshow(tile)
        axes[i + 2].set_title(
            f"Tile {i + 1} - 256 x 256",
            color=colors[i]
        )

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    with SPLITS.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    rng = np.random.default_rng(SEED)

    records = []

    for category in CATEGORIES:

        samples = sorted(
            [
                row for row in rows
                if row["object"] == category
                and row["split"] == "train"
                and row["label"] == "normal"
            ],
            key=lambda row: row["image"]
        )

        assert len(samples) >= PREVIEW_COUNT

        indices = rng.choice(
            len(samples),
            size=PREVIEW_COUNT,
            replace=False
        )

        category_out = OUT / category
        category_out.mkdir(exist_ok=True)

        print(f"\nCATEGORY: {category}")
        print(f"Normal training images: {len(samples)}")

        for index in indices:

            row = samples[int(index)]
            path = VISA_ROOT / row["image"]

            assert path.is_file(), path

            with Image.open(path) as source:
                image = source.convert("RGB")

            width, height = image.size

            boxes, tiles = extract_tiles(image)

            overlap_area = verify_coverage(
                width, height, boxes
            )

            assert len(tiles) == 4
            assert all(
                tile.size == (256, 256)
                for tile in tiles
            )

            tile_w = boxes[0][2] - boxes[0][0]
            tile_h = boxes[0][3] - boxes[0][1]

            gain_x = width / tile_w
            gain_y = height / tile_h

            preview = (
                category_out
                / f"{path.stem}_tiles.png"
            )

            save_preview(
                image, boxes, tiles, preview
            )

            records.append({
                "category": category,
                "filename": row["image"],
                "original_width": width,
                "original_height": height,
                "tile_width": tile_w,
                "tile_height": tile_h,
                "tile_count": len(tiles),
                "model_input": IMAGE_SIZE,
                "detail_gain_x": gain_x,
                "detail_gain_y": gain_y,
                "overlap_area_ratio": overlap_area,
                "coverage": 1.0
            })

            print(
                f"{path.name} | "
                f"Original={width}x{height} | "
                f"Tile={tile_w}x{tile_h} | "
                f"Detail gain={gain_x:.2f}x"
                f"/{gain_y:.2f}x | "
                f"Coverage=100% | PASS"
            )

    csv_path = OUT / "tile_inspection.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 60)
    print("TILE INSPECTION: PASS")
    print(f"Images inspected: {len(records)}")
    print(f"Tiles generated: {len(records) * 4}")
    print(f"Results: {OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
