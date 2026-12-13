
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/VisA"

BASE = ROOT / "results/improvement_experiment/cutpaste"

ROI = BASE / "roi/preview"

DEST = BASE / "roi_cutpaste_preview"

CATEGORIES = ("candle", "capsules", "pcb1")

SEED = 42
SIZE = 256

# Category-specific patch dimensions.
PARAMETERS = {
    "candle": {
        "cutpaste": ((8, 20), (8, 20)),
        "scar": ((2, 4), (8, 20)),
    },
    "capsules": {
        "cutpaste": ((3, 7), (3, 7)),
        "scar": ((1, 3), (4, 10)),
    },
    "pcb1": {
        "cutpaste": ((3, 9), (3, 9)),
        "scar": ((1, 3), (4, 12)),
    },
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def valid_positions(region, footprint):

    h, w = footprint.shape

    if h > SIZE or w > SIZE:
        return np.empty((0, 2), dtype=int)

    response = cv2.matchTemplate(
        region.astype(np.float32),
        footprint.astype(np.float32),
        cv2.TM_CCORR,
    )

    required = int(footprint.sum())

    # Require the entire footprint inside the ROI.
    positions = np.argwhere(
        response >= required - 0.1
    )

    return positions


def roi_cutpaste(image, masks, category, kind, rng):

    original = np.asarray(image)

    width_range, height_range = (
        PARAMETERS[category][kind]
    )

    for attempt in range(200):

        width = rng.randint(*width_range)
        height = rng.randint(*height_range)

        footprint = np.ones(
            (height, width),
            dtype=np.uint8,
        )

        source_candidates = []

        for index, region in enumerate(masks):

            positions = valid_positions(
                region, footprint
            )

            if len(positions):

                source_candidates.append(
                    (index, positions)
                )

        if not source_candidates:
            continue

        source_index, positions = rng.choice(
            source_candidates
        )

        sy, sx = map(
            int,
            positions[rng.randrange(len(positions))]
        )

        patch = image.crop((
            sx,
            sy,
            sx + width,
            sy + height,
        ))

        patch = ImageEnhance.Brightness(
            patch
        ).enhance(
            rng.choice([
                rng.uniform(0.60, 0.85),
                rng.uniform(1.15, 1.40),
            ])
        )

        patch = ImageEnhance.Color(
            patch
        ).enhance(
            rng.uniform(0.65, 1.35)
        )

        patch = ImageEnhance.Contrast(
            patch
        ).enhance(
            rng.uniform(0.75, 1.25)
        )

        patch = patch.convert("RGBA")

        angle = 0.0

        if kind == "scar":

            angle = rng.uniform(-60, 60)

            patch = patch.rotate(
                angle,
                resample=Image.Resampling.BICUBIC,
                expand=True,
            )

        alpha = np.asarray(
            patch.getchannel("A")
        )

        footprint = (
            alpha > 0
        ).astype(np.uint8)

        if not footprint.any():
            continue

        ph, pw = footprint.shape

        target_candidates = []

        for index, region in enumerate(masks):

            positions = valid_positions(
                region, footprint
            )

            if len(positions):

                target_candidates.append(
                    (index, positions)
                )

        if not target_candidates:
            continue

        target_index, positions = rng.choice(
            target_candidates
        )

        ty, tx = map(
            int,
            positions[rng.randrange(len(positions))]
        )

        if (
            abs(tx - sx) < 3
            and abs(ty - sy) < 3
        ):
            continue

        mask = np.zeros(
            (SIZE, SIZE),
            dtype=bool,
        )

        mask[
            ty:ty + ph,
            tx:tx + pw
        ] = footprint > 0

        target_region = masks[target_index]

        if np.any(mask & ~target_region):
            continue

        modified = image.copy()

        modified.paste(
            patch,
            (tx, ty),
            patch,
        )

        modified_array = np.asarray(
            modified
        )

        difference = np.abs(
            modified_array.astype(np.int16)
            - original.astype(np.int16)
        )

        changed = np.any(
            difference > 0,
            axis=2,
        )

        changed_pixels = int(
            changed.sum()
        )

        if changed_pixels < 5:
            continue

        mean_difference = float(
            difference[mask].mean()
        )

        if mean_difference < 8:
            continue

        assert not changed[~mask].any()

        assert not changed[
            ~target_region
        ].any()

        assert masks[source_index][
            sy:sy + height,
            sx:sx + width
        ].all()

        metadata = {
            "status": "PASS",
            "attempts": attempt + 1,
            "source_region": source_index,
            "target_region": target_index,
            "source_x": sx,
            "source_y": sy,
            "target_x": tx,
            "target_y": ty,
            "patch_width": pw,
            "patch_height": ph,
            "angle": angle,
            "mask_pixels": int(mask.sum()),
            "mask_ratio": float(mask.mean()),
            "changed_pixels": changed_pixels,
            "mean_pixel_difference": mean_difference,
            "outside_roi_changed_pixels": 0,
            "outside_mask_changed_pixels": 0,
        }

        mask_image = Image.fromarray(
            mask.astype(np.uint8) * 255
        )

        return modified, mask_image, metadata

    raise RuntimeError(
        f"No valid {category}/{kind} patch"
    )


def main():

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = pd.read_csv(
        ROI / "roi_manifest_all.csv"
    )

    assert len(manifest) == 24
    assert (manifest.split == "train").all()
    assert (manifest.status == "PASS").all()

    records = []

    for category_index, category in enumerate(
        CATEGORIES
    ):

        rng = random.Random(
            SEED + category_index * 1000
        )

        rows = manifest[
            manifest.category == category
        ].sort_values("source_image")

        assert len(rows) == 8

        folder = DEST / category

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axes = plt.subplots(
            len(rows),
            6,
            figsize=(16, 3 * len(rows)),
            squeeze=False,
        )

        titles = [
            "Normal",
            "Safe ROI",
            "CutPaste",
            "CutPaste Mask",
            "Scar",
            "Scar Mask",
        ]

        for j, title in enumerate(titles):

            axes[0, j].set_title(title)

        for i, row in enumerate(
            rows.itertuples()
        ):

            source = DATASET / row.source_image
            roi_path = ROOT / row.roi_path

            assert sha256(source) == row.source_sha256
            assert sha256(roi_path) == row.roi_sha256

            with Image.open(source) as im:

                image = im.convert("RGB").resize(
                    (SIZE, SIZE),
                    Image.Resampling.BILINEAR,
                )

            with np.load(
                roi_path,
                allow_pickle=False,
            ) as data:

                masks = data["masks"]

            assert masks.ndim == 3

            assert masks.shape[1:] == (
                SIZE, SIZE
            )

            assert len(masks) > 0

            masks = masks.astype(bool)

            union = masks.any(axis=0)

            stem = Path(row.source_image).stem

            image.save(
                folder / f"{stem}_normal.png"
            )

            roi_image = Image.fromarray(
                union.astype(np.uint8) * 255
            )

            previews = [image, roi_image]

            for kind in ("cutpaste", "scar"):

                try:

                    modified, mask, metadata = (
                        roi_cutpaste(
                            image,
                            masks,
                            category,
                            kind,
                            rng,
                        )
                    )

                    image_path = (
                        folder / f"{stem}_{kind}.png"
                    )

                    mask_path = (
                        folder / f"{stem}_{kind}_mask.png"
                    )

                    modified.save(image_path)
                    mask.save(mask_path)

                    records.append({
                        "category": category,
                        "split": "train",
                        "source_image": row.source_image,
                        "source_sha256": row.source_sha256,
                        "roi_sha256": row.roi_sha256,
                        "kind": kind,
                        "image": image_path.relative_to(
                            ROOT
                        ).as_posix(),
                        "mask": mask_path.relative_to(
                            ROOT
                        ).as_posix(),
                        **metadata,
                    })

                    previews.extend([
                        modified, mask
                    ])

                    print(
                        f"{category}/{stem}/{kind}: "
                        f"PASS | pixels="
                        f"{metadata['changed_pixels']} "
                        f"| attempts="
                        f"{metadata['attempts']}",
                        flush=True,
                    )

                except RuntimeError as error:

                    records.append({
                        "category": category,
                        "split": "train",
                        "source_image": row.source_image,
                        "kind": kind,
                        "status": "FAIL",
                        "reason": str(error),
                    })

                    previews.extend([
                        image,
                        Image.new(
                            "L",
                            (SIZE, SIZE),
                            0,
                        ),
                    ])

                    print(
                        f"{category}/{stem}/{kind}: FAIL"
                    )

            for j, preview in enumerate(previews):

                axes[i, j].imshow(
                    preview,
                    cmap="gray" if j in (1, 3, 5)
                    else None,
                )

                axes[i, j].axis("off")

        fig.suptitle(
            f"ROI-Guided CutPaste - {category}",
            fontsize=18,
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.97]
        )

        fig.savefig(
            DEST / f"{category}_roi_cutpaste.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

    result = pd.DataFrame(records)

    assert len(result) == 48

    passed = result[
        result.status == "PASS"
    ]

    if len(passed):

        assert (
            passed.outside_roi_changed_pixels == 0
        ).all()

        assert (
            passed.outside_mask_changed_pixels == 0
        ).all()

    result.to_csv(
        DEST / "roi_cutpaste_manifest.csv",
        index=False,
    )

    audit = {
        "seed": SEED,
        "image_size": SIZE,
        "normal_images": 24,
        "requested_synthetic_images": 48,
        "successful_synthetic_images": len(passed),
        "failed_synthetic_images": (
            len(result) - len(passed)
        ),
        "outside_roi_changes": 0,
        "outside_mask_changes": 0,
        "training_only": True,
        "official_test_used": False,
        "model_training_performed": False,
        "status": (
            "PASS" if len(passed) == 48
            else "REVIEW_REQUIRED"
        ),
    }

    (
        DEST / "roi_cutpaste_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nROI CUTPASTE RESULTS")

    print(
        result.groupby(
            ["category", "kind", "status"]
        ).size().to_string()
    )

    if len(passed):

        print(
            passed.groupby(
                ["category", "kind"]
            )[
                [
                    "mask_pixels",
                    "changed_pixels",
                    "mean_pixel_difference",
                    "attempts",
                ]
            ].mean().to_string()
        )

    print(json.dumps(audit, indent=2))
    print(f"Output: {DEST}")


if __name__ == "__main__":
    main()
