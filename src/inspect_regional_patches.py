
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "results/controlled_experiment/regional_patch_pilot"
OUT.mkdir(parents=True, exist_ok=True)

GRID = 32
PATCH_COUNT = 64
SEED = 42


def get_region(rgb):
    h, w = rgb.shape[:2]

    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)

    mask = (
        (b > r + 25)
        & (g > r + 20)
        & (b > 65)
    ).astype(np.uint8) * 255

    k = max(3, int(min(h, w) * 0.008) | 1)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((k, k), np.uint8)
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    if n < 2:
        raise ValueError("Board not found")

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    board = (labels == largest).astype(np.uint8)

    ys, xs = np.where(board > 0)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    bw = x1 - x0 + 1
    bh = y1 - y0 + 1

    # Board and component region
    region = np.zeros((h, w), np.uint8)

    mx = round(bw * 0.08)
    my = round(bh * 0.08)

    region[
        max(0, y0 - my):min(h, y1 + my + 1),
        max(0, x0 - mx):min(w, x1 + mx + 1)
    ] = 1

    # Candidate pin regions on both sides
    left = int(x0 + 0.25 * bw)
    right = int(x0 + 0.75 * bw)
    depth = int(0.50 * bh)

    region[
        max(0, y0 - depth):y0,
        left:right
    ] = 1

    region[
        y1 + 1:min(h, y1 + 1 + depth),
        left:right
    ] = 1

    return region


def get_patch_grid(region):
    coverage = cv2.resize(
        region.astype(np.float32),
        (GRID, GRID),
        interpolation=cv2.INTER_AREA
    )

    return coverage >= 0.25


def main():
    df = pd.read_csv(
        ROOT / "configs/splits/visa_splits_seed42.csv"
    )

    rows = df[
        (df.object == "pcb1")
        & (df.split == "train")
        & (df.label == "normal")
    ].sort_values("image")

    assert len(rows) == 723

    rng = np.random.default_rng(SEED)

    preview_indices = set(
        rng.choice(len(rows), 12, replace=False)
    )

    records = []
    failures = []

    for i, row in enumerate(rows.itertuples()):
        path = ROOT / "datasets/VisA" / row.image

        with Image.open(path) as source:
            rgb = np.array(source.convert("RGB"))

        try:
            region = get_region(rgb)
            grid = get_patch_grid(region)

            candidates = np.flatnonzero(grid.ravel())

            count = len(candidates)

            records.append({
                "filename": path.name,
                "source_image": row.image,
                "candidate_patches": count,
                "region_coverage": float(region.mean()),
                "grid_coverage": float(grid.mean()),
                "enough_patches": count >= PATCH_COUNT
            })

            if count < PATCH_COUNT:
                failures.append(path.name)
                continue

            if i in preview_indices:
                selected = rng.choice(
                    candidates,
                    PATCH_COUNT,
                    replace=False
                )

                original = Image.fromarray(rgb).resize(
                    (384, 384)
                )

                overlay = np.array(original).copy()

                resized_region = cv2.resize(
                    region,
                    (384, 384),
                    interpolation=cv2.INTER_NEAREST
                ) > 0

                overlay[resized_region] = (
                    overlay[resized_region] * 0.65
                    + np.array([255, 50, 50]) * 0.35
                ).astype(np.uint8)

                patches = original.copy()
                draw = ImageDraw.Draw(patches)

                for index in selected:
                    y, x = divmod(int(index), GRID)

                    draw.rectangle(
                        (
                            x * 12,
                            y * 12,
                            (x + 1) * 12 - 1,
                            (y + 1) * 12 - 1
                        ),
                        outline="yellow",
                        width=2
                    )

                sheet = Image.new(
                    "RGB", (1152, 414), "white"
                )

                sheet.paste(original, (0, 0))
                sheet.paste(Image.fromarray(overlay), (384, 0))
                sheet.paste(patches, (768, 0))

                draw = ImageDraw.Draw(sheet)

                draw.text(
                    (5, 390),
                    f"{path.name} | Original / ROI / Selected patches"
                    f" | Candidates: {count}",
                    fill="black"
                )

                sheet.save(
                    OUT / f"{path.stem}_preview.png"
                )

        except ValueError as error:
            failures.append(path.name)
            print(path.name, error)

        if (i + 1) % 100 == 0:
            print(f"Processed: {i + 1}/723", flush=True)

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUT / "regional_patch_summary.csv",
        index=False
    )

    print("\nPATCH STATISTICS")
    print(summary["candidate_patches"].describe())

    print("\nREGIONAL PATCH AUDIT")
    print("Total images:", len(rows))
    print("Processed images:", len(summary))
    print("Failures:", len(failures))
    print("Failed images:", failures)

    assert len(summary) == 723
    assert not failures

    print("REGIONAL PATCH AUDIT: PASS")


if __name__ == "__main__":
    main()
