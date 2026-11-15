
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import v2

from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT / "datasets" / "synthetic_validation"
    / "candle" / "images" / "synthetic_0023.png"
)

MASK_PATH = (
    ROOT / "datasets" / "synthetic_validation"
    / "candle" / "masks" / "synthetic_0023.png"
)

MODEL_DIR = (
    ROOT / "results" / "models"
    / "patchcore" / "candle"
)

OUTPUT_PATH = (
    ROOT / "results" / "visualizations"
    / "failure_case_0023.png"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONDITIONS = [
    "original",
    "brightness_07",
    "contrast_08",
    "contrast_12",
]

preprocess = v2.Compose([
    v2.Resize((256, 256)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def apply_lighting(image, condition):
    if condition == "original":
        return image

    if condition == "brightness_07":
        return ImageEnhance.Brightness(image).enhance(0.7)

    if condition == "contrast_08":
        return ImageEnhance.Contrast(image).enhance(0.8)

    if condition == "contrast_12":
        return ImageEnhance.Contrast(image).enhance(1.2)

    raise ValueError(condition)


def load_model(filename):
    checkpoint = torch.load(
        MODEL_DIR / filename,
        map_location="cpu",
        weights_only=True,
    )

    model = Patchcore(
        backbone=checkpoint["backbone"],
        layers=checkpoint["layers"],
        pre_trained=True,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE)

    model.model.memory_bank = (
        checkpoint["memory_bank"].to(DEVICE)
    )

    model.eval()
    return model


def predict(model, image):
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        prediction = model.model(tensor)

    score = float(prediction.pred_score.item())

    anomaly_map = (
        prediction.anomaly_map
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    return score, anomaly_map


def main():
    with Image.open(IMAGE_PATH) as source:
        original = source.convert("RGB").resize((256, 256))

    with Image.open(MASK_PATH) as source:
        mask = source.convert("L").resize(
            (256, 256),
            Image.Resampling.NEAREST,
        )

    models = {
        "Baseline": load_model("baseline_memory_bank.pt"),
        "Lighting": load_model("lighting_memory_bank.pt"),
    }

    fig, axes = plt.subplots(
        len(CONDITIONS), 4, figsize=(15, 14)
    )

    for row, condition in enumerate(CONDITIONS):
        image = apply_lighting(original, condition)

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{condition}\nGoruntu")

        axes[row, 1].imshow(mask, cmap="gray")
        axes[row, 1].set_title("Gercek maske")

        maps = {}

        for name, model in models.items():
            maps[name] = predict(model, image)

        # Iki modelin haritalari ayni renk olceginde.
        vmin = min(
            maps[name][1].min() for name in models
        )
        vmax = max(
            maps[name][1].max() for name in models
        )

        for column, name in [(2, "Baseline"), (3, "Lighting")]:
            score, anomaly_map = maps[name]

            axes[row, column].imshow(
                anomaly_map,
                cmap="inferno",
                vmin=vmin,
                vmax=vmax,
            )

            axes[row, column].set_title(
                f"{name}\nSkor: {score:.3f}"
            )

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()

    print(f"Gorsel kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
