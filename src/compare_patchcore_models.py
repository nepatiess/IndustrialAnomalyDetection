
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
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

transform = v2.Compose([
    v2.Resize((256, 256)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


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

    paths = [
        ROOT / "datasets" / "VisA" / row["image"]
        for row in rows
    ]

    return paths


def evaluate(model, paths):
    scores = []

    with torch.inference_mode():
        for index, path in enumerate(paths, start=1):
            with Image.open(path) as image:
                tensor = transform(
                    image.convert("RGB")
                ).unsqueeze(0).to(DEVICE)

            prediction = model.model(tensor)
            scores.append(
                float(prediction.pred_score.item())
            )

            if index % 60 == 0:
                print(f"Islenen: {index}/{len(paths)}")

    return np.asarray(scores)


def main():
    normal_paths = get_normal_paths()

    synthetic_paths = sorted(
        SYNTHETIC_DIR.glob("synthetic_*.png")
    )

    if len(normal_paths) != 180:
        raise RuntimeError(
            f"180 normal bekleniyordu: {len(normal_paths)}"
        )

    if len(synthetic_paths) != 180:
        raise RuntimeError(
            f"180 sentetik bekleniyordu: "
            f"{len(synthetic_paths)}"
        )

    labels = np.array(
        [0] * len(normal_paths)
        + [1] * len(synthetic_paths)
    )

    results = []

    for name, filename in [
        ("Baseline", "baseline_memory_bank.pt"),
        ("Lighting", "lighting_memory_bank.pt"),
    ]:
        print(f"\n--- {name} ---")

        model = load_model(filename)

        normal_scores = evaluate(
            model, normal_paths
        )

        synthetic_scores = evaluate(
            model, synthetic_paths
        )

        scores = np.concatenate([
            normal_scores,
            synthetic_scores,
        ])

        auroc = roc_auc_score(labels, scores)

        results.append({
            "model": name,
            "image_auroc": float(auroc),
            "normal_mean": float(
                normal_scores.mean()
            ),
            "synthetic_mean": float(
                synthetic_scores.mean()
            ),
        })

        print(f"Image AUROC: {auroc:.4f}")
        print(
            f"Normal ortalama: "
            f"{normal_scores.mean():.4f}"
        )
        print(
            f"Sentetik ortalama: "
            f"{synthetic_scores.mean():.4f}"
        )

        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / "patchcore_model_comparison.csv"
    )

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "image_auroc",
                "normal_mean",
                "synthetic_mean",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n--- KARSILASTIRMA TAMAMLANDI ---")

    for result in results:
        print(
            f"{result['model']}: "
            f"AUROC={result['image_auroc']:.4f}"
        )

    print(f"Sonuclar: {output_path}")


if __name__ == "__main__":
    main()
