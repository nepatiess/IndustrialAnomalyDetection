
import hashlib
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from PIL import Image

import train_cutpaste as v1

from preview_roi_cutpaste import roi_cutpaste


ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/improvement_experiment/cutpaste"

DEST = BASE / "training_v2"

SIZE = 256
CROP_SIZE = 64
SEED = 42


def crop_coordinates(mask, rng):

    ys, xs = np.where(mask)

    if len(xs) == 0:

        raise RuntimeError("Empty defect mask")

    xmin = int(xs.min())
    xmax = int(xs.max())

    ymin = int(ys.min())
    ymax = int(ys.max())

    # Keep the entire defect inside the crop.
    left_min = max(0, xmax - CROP_SIZE + 1)
    left_max = min(xmin, SIZE - CROP_SIZE)

    top_min = max(0, ymax - CROP_SIZE + 1)
    top_max = min(ymin, SIZE - CROP_SIZE)

    if left_min > left_max or top_min > top_max:

        raise RuntimeError(
            "Defect does not fit inside crop"
        )

    left = rng.randint(left_min, left_max)
    top = rng.randint(top_min, top_max)

    return (
        left,
        top,
        left + CROP_SIZE,
        top + CROP_SIZE,
    )


class RegionalCutPasteDataset(v1.CutPasteDataset):

    def __init__(self, category):

        super().__init__(category)

        # Include V2 source in the checkpoint identity.
        code_hash = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()

        self.manifest_hash = hashlib.sha256(
            (
                self.manifest_hash
                + code_hash
            ).encode("utf-8")
        ).hexdigest()

    def set_epoch(self, epoch):

        super().set_epoch(epoch)

        self.create_pair.cache_clear()

    @lru_cache(maxsize=128)
    def create_pair(self, image_index, kind_id):

        row = self.rows.iloc[image_index]

        source = v1.DATASET / row.source_image

        with Image.open(source) as im:

            normal = im.convert("RGB").resize(
                (SIZE, SIZE),
                Image.Resampling.BILINEAR,
            )

        with np.load(
            ROOT / row.roi_path,
            allow_pickle=False,
        ) as data:

            masks = data["masks"].astype(bool)

        rng = random.Random(
            SEED
            + self.epoch * 1_000_000
            + image_index * 3
            + kind_id
        )

        kind = v1.CLASS_NAMES[kind_id]

        modified, mask, metadata = roi_cutpaste(
            normal,
            masks,
            self.category,
            kind,
            rng,
        )

        assert metadata[
            "outside_roi_changed_pixels"
        ] == 0

        assert metadata[
            "outside_mask_changed_pixels"
        ] == 0

        mask_array = np.asarray(mask) > 0

        coordinates = crop_coordinates(
            mask_array,
            rng,
        )

        left, top, right, bottom = coordinates

        assert (
            mask_array[top:bottom, left:right].sum()
            == mask_array.sum()
        )

        normal_crop = normal.crop(coordinates)

        anomaly_crop = modified.crop(coordinates)

        normal_crop = normal_crop.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )

        anomaly_crop = anomaly_crop.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )

        assert normal_crop.size == (SIZE, SIZE)
        assert anomaly_crop.size == (SIZE, SIZE)

        assert np.any(
            np.asarray(normal_crop)
            != np.asarray(anomaly_crop)
        )

        return normal_crop, anomaly_crop

    def __getitem__(self, index):

        image_index = index // 3
        label = index % 3

        if label == 0:

            # Alternate the source of normal crops
            # between CutPaste and Scar each epoch.
            kind_id = 1 + (
                (image_index + self.epoch) % 2
            )

            normal, _ = self.create_pair(
                image_index,
                kind_id,
            )

            image = normal

        else:

            _, anomaly = self.create_pair(
                image_index,
                label,
            )

            image = anomaly

        return v1.TRANSFORM(image), label


def main():

    # Reuse the original training loop.
    # Keep V1 checkpoints untouched.
    v1.DEST = DEST

    v1.CutPasteDataset = RegionalCutPasteDataset

    print("=" * 60)
    print("CUTPASTE V2 - REGIONAL TRAINING")
    print(f"Crop size: {CROP_SIZE}x{CROP_SIZE}")
    print(f"Model input: {SIZE}x{SIZE}")
    print(f"Output: {DEST}")
    print("=" * 60)

    v1.main()


if __name__ == "__main__":
    main()
