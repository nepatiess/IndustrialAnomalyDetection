
from pathlib import Path
import csv
import json

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import v2
from sklearn.metrics import roc_auc_score

from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "results" / "models"
    / "patchcore" / "candle"
)

SPLITS_PATH = (
    ROOT / "configs" / "splits"
    / "visa_splits_seed42.csv"
)

SYNTHETIC_DIR = (
    ROOT / "datasets" / "synthetic_validation"
    / "candle" / "images"
)

OUTPUT_DIR = ROOT / "results" / "validation"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONDITIONS = [
    "original",
    "brightness_07",
    "brightness_13",
    "contrast_08",
    "contrast_12",
    "local_shadow",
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


def add_shadow(image):
    pixels = np.asarray(image).astype(np.float32)

    height, width = pixels.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]

    center_x = width * 0.75
    center_y = height * 0.5

    sigma_x = width * 0.25
    sigma_y = height * 0.4

    distance = (
        ((xx - center_x) / sigma_x) ** 2
        + ((yy - center_y) / sigma_y) ** 2
    )

    shadow = np.exp(-0.5 * distance)
    factor = 1.0 - 0.4 * shadow

    result = pixels * factor[..., None]

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )


def apply_lighting(image, condition):
    if condition == "original":
        return image

    if condition == "brightness_07":
        return ImageEnhance.Brightness(image).enhance(0.7)

    if condition == "brightness_13":
        return ImageEnhance.Brightness(image).enhance(1.3)

    if condition == "contrast_08":
        return ImageEnhance.Contrast(image).enhance(0.8)

    if condition == "contrast_12":
        return ImageEnhance.Contrast(image).enhance(1.2)

    if condition == "local_shadow":
        return add_shadow(image)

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


def get_normal_paths():
    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ]

    return [
        ROOT / "datasets" / "VisA" / row["image"]
        for row in rows
    ]


def evaluate(model, paths, condition):
    scores = []

    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("RGB").resize(
                    (256, 256)
                )

            image = apply_lighting(image, condition)

            tensor = preprocess(image).unsqueeze(0).to(DEVICE)

            prediction = model.model(tensor)

            scores.append(
                float(prediction.pred_score.item())
            )

    return np.asarray(scores)


def main():
    normal_paths = get_normal_paths()

    synthetic_paths = sorted(
        SYNTHETIC_DIR.glob("synthetic_*.png")
    )

    if len(normal_paths) != 180 or len(synthetic_paths) != 180:
        raise RuntimeError("Goruntu sayilari beklenen degil.")

    labels = np.array(
        [0] * len(normal_paths)
        + [1] * len(synthetic_paths)
    )

    results = []

    for model_name, filename in [
        ("Baseline", "baseline_memory_bank.pt"),
        ("Lighting", "lighting_memory_bank.pt"),
    ]:
        model = load_model(filename)

        print(f"\n--- {model_name} ---")

        for condition in CONDITIONS:
            print(f"Kosul: {condition}")

            normal_scores = evaluate(
                model, normal_paths, condition
            )

            synthetic_scores = evaluate(
                model, synthetic_paths, condition
            )

            scores = np.concatenate([
                normal_scores,
                synthetic_scores,
            ])

            auroc = roc_auc_score(labels, scores)

            results.append({
                "model": model_name,
                "condition": condition,
                "image_auroc": round(float(auroc), 6),
                "normal_mean": round(
                    float(normal_scores.mean()), 4
                ),
                "synthetic_mean": round(
                    float(synthetic_scores.mean()), 4
                ),
            })


            score_dir = (
                OUTPUT_DIR / "lighting_scores"
                / model_name.lower()
            )
            score_dir.mkdir(parents=True, exist_ok=True)

            score_path = score_dir / f"{condition}.csv"

            with score_path.open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["label", "anomaly_score"])

                for score in normal_scores:
                    writer.writerow([0, float(score)])

                for score in synthetic_scores:
                    writer.writerow([1, float(score)])


            print(f"Image AUROC: {auroc:.4f}")

        del model

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / "lighting_robustness_results.csv"
    )

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "condition",
                "image_auroc",
                "normal_mean",
                "normal_mean",
                "synthetic_mean",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n--- AYDINLATMA DAYANIKLILIGI ---")

    for result in results:
        print(
            f"{result['model']:8s} | "
            f"{result['condition']:15s} | "
            f"AUROC: {result['image_auroc']:.4f}"
        )

    print(f"\nSonuclar: {output_path}")


if __name__ == "__main__":
    main()

