from pathlib import Path
import argparse
import csv

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision.transforms import v2
from anomalib.models import Patchcore

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SPLITS_PATH = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"
VISA_ROOT = ROOT / "datasets" / "VisA"
RESULTS_DIR = ROOT / "results" / "test"

TRANSFORM = v2.Compose([
    v2.Resize((384, 384)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(checkpoint_path):
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=True,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.model.memory_bank = checkpoint["memory_bank"].to(DEVICE)
    model.eval()

    return model


def load_test_samples(category):
    with SPLITS_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    test_rows = sorted(
        [
            row for row in rows
            if row["object"] == category
            and row["split"] == "test"
        ],
        key=lambda row: (row["label"], row["image"]),
    )

    normal_count = sum(
        row["label"] == "normal" for row in test_rows
    )
    anomaly_count = sum(
        row["label"] == "anomaly" for row in test_rows
    )

    print(f"Kategori: {category}")
    print(f"Normal test: {normal_count}")
    print(f"Anomaly test: {anomaly_count}")

    if normal_count == 0 or anomaly_count == 0:
        raise RuntimeError(
            f"{category} icin normal/anomaly test verisi eksik."
        )

    samples = []

    for row in test_rows:
        is_anomaly = row["label"] == "anomaly"

        image_path = VISA_ROOT / row["image"]

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        mask_path = None

        if is_anomaly:
            if not row["mask"]:
                raise RuntimeError(
                    f"Maske tanimlanmamis: {row['image']}"
                )

            mask_path = VISA_ROOT / row["mask"]

            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)

        samples.append({
            "filename": row["image"],
            "image_path": image_path,
            "mask_path": mask_path,
            "label": int(is_anomaly),
        })

    return samples


def predict(model, image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model.model(tensor)

    score = float(output.pred_score.item())

    anomaly_map = (
        output.anomaly_map
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    return score, anomaly_map


def load_mask(mask_path, shape):
    if mask_path is None:
        return np.zeros(shape, dtype=np.uint8)

    with Image.open(mask_path) as source:
        mask = source.convert("L")
        mask = mask.resize(
            (shape[1], shape[0]),
            resample=Image.Resampling.NEAREST,
        )

    return (np.asarray(mask) > 0).astype(np.uint8)


def evaluate_category(category):
    samples = load_test_samples(category)

    summary_rows = []
    detail_rows = []

    for model_name in ["resolution384_patch256"]:
        print(f"\n--- {category.upper()} / {model_name.upper()} ---")

        checkpoint_path = (
            ROOT
            / "results"
            / "models"
            / "patchcore"
            / category
            / f"{model_name}_memory_bank.pt"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        model = load_model(checkpoint_path)

        labels = []
        scores = []
        pixel_labels = []
        pixel_scores = []

        for index, sample in enumerate(samples, start=1):
            score, anomaly_map = predict(
                model, sample["image_path"]
            )

            mask = load_mask(
                sample["mask_path"],
                anomaly_map.shape,
            )

            labels.append(sample["label"])
            scores.append(score)
            pixel_labels.append(mask.ravel())
            pixel_scores.append(anomaly_map.ravel())

            detail_rows.append({
                "category": category,
                "model": model_name,
                "filename": sample["filename"],
                "label": sample["label"],
                "anomaly_score": score,
            })

            if index % 50 == 0 or index == len(samples):
                print(f"Islenen: {index}/{len(samples)}")

        labels = np.asarray(labels)
        scores = np.asarray(scores)

        image_auroc = roc_auc_score(labels, scores)
        average_precision = average_precision_score(
            labels, scores
        )
        pixel_auroc = roc_auc_score(
            np.concatenate(pixel_labels),
            np.concatenate(pixel_scores),
        )

        summary_rows.append({
            "category": category,
            "model": model_name,
            "sample_count": len(samples),
            "image_auroc": image_auroc,
            "average_precision": average_precision,
            "pixel_auroc": pixel_auroc,
        })

        print(f"Image AUROC: {image_auroc:.4f}")
        print(f"Pixel AUROC: {pixel_auroc:.4f}")
        print(f"Average Precision: {average_precision:.4f}")

        del model

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    return summary_rows, detail_rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=["capsules", "pcb1"],
        required=True,
    )

    args = parser.parse_args()

    print(f"Cihaz: {DEVICE}")

    summary_rows, detail_rows = evaluate_category(
        args.category
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = (
        RESULTS_DIR / f"{args.category}_resolution384_patch256_test_summary.csv"
    )
    scores_path = (
        RESULTS_DIR / f"{args.category}_resolution384_patch256_test_scores.csv"
    )

    pd.DataFrame(summary_rows).to_csv(
        summary_path, index=False
    )
    pd.DataFrame(detail_rows).to_csv(
        scores_path, index=False
    )

    print("\n--- TEST TAMAMLANDI ---")
    print(f"Ozet: {summary_path}")
    print(f"Skorlar: {scores_path}")


if __name__ == "__main__":
    main()


