
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anomalib.models import Padim
from sklearn.metrics import roc_auc_score, average_precision_score

from evaluate_multicategory_test import (
    ROOT,
    DEVICE,
    load_test_samples,
    predict,
    load_mask,
)


RESULTS_DIR = ROOT / "results" / "test"


def load_padim(category):
    checkpoint_path = (
        ROOT
        / "results"
        / "models"
        / "padim"
        / category
        / "padim_model.pt"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = Padim(
        backbone="resnet18",
        layers=["layer1", "layer2", "layer3"],
        pre_trained=False,
        n_features=100,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model = model.to(DEVICE)
    model.eval()
    model.model.eval()

    return model


def evaluate_category(category):
    print(f"\n--- PADIM / {category.upper()} ---")
    print(f"Cihaz: {DEVICE}")

    samples = load_test_samples(category)
    model = load_padim(category)

    labels = []
    scores = []

    pixel_labels = []
    pixel_scores = []

    detail_rows = []

    for index, sample in enumerate(samples, start=1):
        score, anomaly_map = predict(
            model,
            sample["image_path"],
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
            "model": "padim",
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

    summary = {
        "category": category,
        "model": "padim",
        "sample_count": len(samples),
        "image_auroc": image_auroc,
        "average_precision": average_precision,
        "pixel_auroc": pixel_auroc,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = (
        RESULTS_DIR / f"{category}_padim_summary.csv"
    )

    scores_path = (
        RESULTS_DIR / f"{category}_padim_scores.csv"
    )

    pd.DataFrame([summary]).to_csv(
        summary_path,
        index=False,
    )

    pd.DataFrame(detail_rows).to_csv(
        scores_path,
        index=False,
    )

    print("\n--- PADIM TEST SONUCLARI ---")
    print(f"Image AUROC: {image_auroc:.4f}")
    print(f"Pixel AUROC: {pixel_auroc:.4f}")
    print(f"Average Precision: {average_precision:.4f}")

    print(f"Ozet: {summary_path}")
    print(f"Skorlar: {scores_path}")

    del model

    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=["candle", "capsules", "pcb1"],
        required=True,
    )

    args = parser.parse_args()

    evaluate_category(args.category)


if __name__ == "__main__":
    main()
