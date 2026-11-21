
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "datasets" / "synthetic_validation"
    / "candle_hard"
)

OUTPUT_PATH = (
    ROOT / "results" / "visualizations"
    / "hard_synthetic_anomalies.png"
)

DEFECT_TYPES = [
    "low_contrast_spot",
    "thin_scratch",
    "color_shift",
]

SEED = 42


def main():
    rng = random.Random(SEED)

    image_paths = sorted(
        (DATA_DIR / "images").glob("hard_*.png")
    )

    if len(image_paths) != 180:
        raise RuntimeError(
            f"180 goruntu bekleniyordu: {len(image_paths)}"
        )

    fig, axes = plt.subplots(
        9, 3, figsize=(12, 27)
    )

    for type_index, defect_type in enumerate(DEFECT_TYPES):
        # Uretim kodunda turler index % 3 ile atandi.
        candidates = [
            path for index, path in enumerate(image_paths)
            if index % 3 == type_index
        ]

        selected = rng.sample(candidates, 3)

        for sample_index, image_path in enumerate(selected):
            row = type_index * 3 + sample_index

            mask_path = (
                DATA_DIR / "masks" / image_path.name
            )

            with Image.open(image_path) as source:
                image = np.asarray(source.convert("RGB"))

            with Image.open(mask_path) as source:
                mask = np.asarray(source.convert("L"))

            axes[row, 0].imshow(image)
            axes[row, 0].set_title(
                f"{defect_type}\n{image_path.name}"
            )

            axes[row, 1].imshow(mask, cmap="gray")
            axes[row, 1].set_title("Gercek maske")

            axes[row, 2].imshow(image)

            axes[row, 2].contour(
                mask > 0,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
            )

            axes[row, 2].set_title("Kusur siniri")

            for ax in axes[row]:
                ax.axis("off")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    plt.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight",
    )

    plt.show()

    print("--- GORSELLESTIRME TAMAMLANDI ---")
    print(f"Goruntu sayisi: {len(image_paths)}")
    print(f"Ornek sayisi: 9")
    print(f"Gorsel kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
