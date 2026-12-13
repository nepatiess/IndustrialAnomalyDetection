
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/VisA"

SPLIT = ROOT / "configs/splits/visa_splits_seed42.csv"

DEST = (
    ROOT
    / "results/improvement_experiment/cutpaste/preview"
)

CATEGORIES = ("candle", "capsules", "pcb1")

SEED = 42
SIZE = 256
SAMPLES_PER_CATEGORY = 8


def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def cutpaste(image, rng, scar=False):

    width, height = image.size

    if scar:

        patch_width = rng.randint(3, 12)
        patch_height = rng.randint(15, 45)

    else:

        area = rng.uniform(0.02, 0.10)
        area *= width * height

        ratio = rng.uniform(0.3, 3.3)

        patch_width = int(
            np.sqrt(area * ratio)
        )

        patch_height = int(
            np.sqrt(area / ratio)
        )

    patch_width = max(
        2, min(patch_width, width - 1)
    )

    patch_height = max(
        2, min(patch_height, height - 1)
    )

    source_x = rng.randint(
        0, width - patch_width
    )

    source_y = rng.randint(
        0, height - patch_height
    )

    patch = image.crop((
        source_x,
        source_y,
        source_x + patch_width,
        source_y + patch_height,
    ))

    # Introduce a moderate appearance difference.
    patch = ImageEnhance.Brightness(
        patch
    ).enhance(
        rng.uniform(0.75, 1.25)
    )

    patch = ImageEnhance.Color(
        patch
    ).enhance(
        rng.uniform(0.75, 1.25)
    )

    patch = ImageEnhance.Contrast(
        patch
    ).enhance(
        rng.uniform(0.75, 1.25)
    )

    patch = patch.convert("RGBA")

    angle = 0

    if scar:

        angle = rng.uniform(-45, 45)

        patch = patch.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    pw, ph = patch.size

    result = image.copy()

    original_array = np.asarray(image)

    # Retry if the transformation produces
    # no visible change.
    for _ in range(50):

        target_x = rng.randint(
            0, width - pw
        )

        target_y = rng.randint(
            0, height - ph
        )

        if (
            abs(target_x - source_x) < 5
            and abs(target_y - source_y) < 5
        ):
            continue

        result = image.copy()

        result.paste(
            patch,
            (target_x, target_y),
            patch,
        )

        changed = np.any(
            np.asarray(result) != original_array,
            axis=2,
        )

        if changed.sum() >= 10:
            break

    else:

        raise RuntimeError(
            "No visible CutPaste change"
        )

    mask = Image.new(
        "L", image.size, 0
    )

    alpha = patch.getchannel("A")

    mask.paste(
        alpha,
        (target_x, target_y),
    )

    mask_array = np.asarray(mask) > 0

    assert not changed[~mask_array].any()

    mask = Image.fromarray(
        mask_array.astype(np.uint8) * 255
    )

    metadata = {
        "source_x": source_x,
        "source_y": source_y,
        "target_x": target_x,
        "target_y": target_y,
        "patch_width": pw,
        "patch_height": ph,
        "angle": angle,
        "mask_pixels": int(mask_array.sum()),
        "changed_pixels": int(changed.sum()),
        "mask_ratio": float(mask_array.mean()),
        "outside_mask_changed_pixels": int(
            changed[~mask_array].sum()
        ),
    }

    return result, mask, metadata


def load_training_rows(category):

    df = pd.read_csv(SPLIT)

    rows = df[
        (df.object == category)
        & (df.split == "train")
        & (df.label == "normal")
    ].sort_values("image")

    expected = {
        "candle": 720,
        "capsules": 433,
        "pcb1": 723,
    }

    assert len(rows) == expected[category]

    assert not rows.image.duplicated().any()

    return rows


def main():

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    for category in CATEGORIES:

        rng = random.Random(SEED)

        rows = load_training_rows(category)

        selected = rng.sample(
            rows.image.tolist(),
            SAMPLES_PER_CATEGORY,
        )

        folder = DEST / category

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axes = plt.subplots(
            SAMPLES_PER_CATEGORY,
            5,
            figsize=(14, 3 * SAMPLES_PER_CATEGORY),
            squeeze=False,
        )

        titles = [
            "Normal",
            "CutPaste",
            "CutPaste Mask",
            "Scar",
            "Scar Mask",
        ]

        for j, title in enumerate(titles):

            axes[0, j].set_title(
                title,
                fontsize=12,
            )

        for i, relative_path in enumerate(selected):

            path = DATASET / relative_path

            assert path.is_file()

            with Image.open(path) as source:

                image = source.convert("RGB").resize(
                    (SIZE, SIZE),
                    Image.Resampling.BILINEAR,
                )

            stem = Path(relative_path).stem

            image.save(
                folder / f"{stem}_normal.png"
            )

            normal_patch, normal_mask, normal_meta = (
                cutpaste(image, rng, scar=False)
            )

            scar_patch, scar_mask, scar_meta = (
                cutpaste(image, rng, scar=True)
            )

            variants = [
                ("cutpaste", normal_patch,
                 normal_mask, normal_meta),

                ("scar", scar_patch,
                 scar_mask, scar_meta),
            ]

            for kind, modified, mask, metadata in variants:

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
                    "source_image": relative_path,
                    "source_sha256": sha256(path),
                    "kind": kind,
                    "image": image_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "mask": mask_path.relative_to(
                        ROOT
                    ).as_posix(),
                    **metadata,
                })

            images = [
                image,
                normal_patch,
                normal_mask,
                scar_patch,
                scar_mask,
            ]

            for j, preview in enumerate(images):

                axes[i, j].imshow(
                    preview,
                    cmap="gray" if j in (2, 4)
                    else None,
                )

                axes[i, j].axis("off")

            print(
                f"{category}: "
                f"{i + 1}/{SAMPLES_PER_CATEGORY}"
            )

        fig.suptitle(
            f"CutPaste Preview - {category}",
            fontsize=18,
        )

        fig.tight_layout()

        fig.savefig(
            DEST / f"{category}_preview.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

    manifest = pd.DataFrame(records)

    assert len(manifest) == 48

    assert (
        manifest.outside_mask_changed_pixels == 0
    ).all()

    assert (
        manifest.changed_pixels > 0
    ).all()

    manifest.to_csv(
        DEST / "preview_manifest.csv",
        index=False,
    )

    audit = {
        "seed": SEED,
        "image_size": SIZE,
        "categories": list(CATEGORIES),
        "normal_images": 24,
        "cutpaste_images": 24,
        "scar_images": 24,
        "synthetic_images": 48,
        "outside_mask_changes": 0,
        "training_only": True,
        "official_test_used": False,
        "model_training_performed": False,
    }

    (
        DEST / "preview_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nCUTPASTE PREVIEW: PASS")

    print(
        manifest.groupby(
            ["category", "kind"]
        )[["mask_ratio", "changed_pixels"]]
        .mean()
        .to_string()
    )

    print(json.dumps(audit, indent=2))
    print(f"Output: {DEST}")


if __name__ == "__main__":
    main()
