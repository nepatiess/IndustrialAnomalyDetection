
import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageEnhance

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

from evaluate_multicategory_test import (
    ROOT,
    DEVICE,
    TRANSFORM,
    load_model,
    load_test_samples,
    load_mask,
)

from evaluate_padim_test import load_padim

from evaluate_lighting_robustness import (
    apply_lighting,
)


CATEGORIES = [
    "candle",
    "capsules",
    "pcb1",
]

MODELS = [
    "baseline",
    "lighting",
    "padim",
]

CONDITIONS = [
    "brightness_05",
    "brightness_15",
    "contrast_06",
    "contrast_14",
    "strong_shifted_shadow",
    "combined_dark_contrast",
    "combined_bright_shadow",
]

OUTPUT_DIR = (
    ROOT / "results" / "unseen_robustness"
)

THRESHOLD_PATH = (
    ROOT / "results" / "calibration"
    / "calibrated_thresholds.csv"
)


def load_thresholds():
    df = pd.read_csv(THRESHOLD_PATH)

    if df.duplicated(
        subset=["category", "model"]
    ).any():
        raise RuntimeError(
            "Tekrarlanan esik kaydi bulundu."
        )

    thresholds = {
        (row.category, row.model):
            float(row.threshold)
        for row in df.itertuples()
    }

    for category in CATEGORIES:
        for model_name in MODELS:
            key = (category, model_name)

            if key not in thresholds:
                raise RuntimeError(
                    f"Eksik esik: {key}"
                )

            if not np.isfinite(thresholds[key]):
                raise RuntimeError(
                    f"Gecersiz esik: {key}"
                )

    return thresholds


def get_model(category, model_name):

    if model_name == "padim":
        return load_padim(category)

    checkpoint_path = (
        ROOT
        / "results"
        / "models"
        / "patchcore"
        / category
        / f"{model_name}_memory_bank.pt"
    )

    return load_model(checkpoint_path)


def add_unseen_shadow(image):

    pixels = np.asarray(image).astype(np.float32)

    height, width = pixels.shape[:2]

    yy, xx = np.mgrid[0:height, 0:width]

    center_x = width * 0.30
    center_y = height * 0.65

    sigma_x = width * 0.25
    sigma_y = height * 0.40

    distance = (
        ((xx - center_x) / sigma_x) ** 2
        + ((yy - center_y) / sigma_y) ** 2
    )

    shadow = np.exp(-0.5 * distance)

    factor = 1.0 - 0.6 * shadow

    result = pixels * factor[..., None]

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )


def apply_unseen_lighting(image, condition):

    if condition == "brightness_05":
        return ImageEnhance.Brightness(image).enhance(0.5)

    if condition == "brightness_15":
        return ImageEnhance.Brightness(image).enhance(1.5)

    if condition == "contrast_06":
        return ImageEnhance.Contrast(image).enhance(0.6)

    if condition == "contrast_14":
        return ImageEnhance.Contrast(image).enhance(1.4)

    if condition == "strong_shifted_shadow":
        return add_unseen_shadow(image)

    if condition == "combined_dark_contrast":

        image = ImageEnhance.Brightness(image).enhance(0.7)

        return ImageEnhance.Contrast(image).enhance(0.8)

    if condition == "combined_bright_shadow":

        image = ImageEnhance.Brightness(image).enhance(1.3)

        return add_unseen_shadow(image)

    raise ValueError(condition)


def predict_condition(
    model,
    image_path,
    condition,
):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image = apply_unseen_lighting(
        image,
        condition,
    )

    tensor = (
        TRANSFORM(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():
        output = model.model(tensor)

    score = float(
        output.pred_score.item()
    )

    anomaly_map = (
        output.anomaly_map
        .detach()
        .cpu()
        .numpy()
        .squeeze()
    )

    return score, anomaly_map


def evaluate_condition(
    category,
    model_name,
    model,
    samples,
    condition,
    threshold,
):

    print(
        f"\n--- {category.upper()} / "
        f"{model_name.upper()} / "
        f"{condition.upper()} ---"
    )

    start = time.perf_counter()

    labels = []
    scores = []

    pixel_labels = []
    pixel_scores = []

    detail_rows = []

    for index, sample in enumerate(
        samples, start=1
    ):

        score, anomaly_map = predict_condition(
            model,
            sample["image_path"],
            condition,
        )

        if (
            not np.isfinite(score)
            or not np.isfinite(anomaly_map).all()
        ):
            raise RuntimeError(
                "Gecersiz anomali skoru bulundu."
            )

        mask = load_mask(
            sample["mask_path"],
            anomaly_map.shape,
        )

        label = int(sample["label"])

        prediction = int(
            score >= threshold
        )

        labels.append(label)
        scores.append(score)

        pixel_labels.append(
            mask.ravel().astype(np.uint8)
        )

        pixel_scores.append(
            anomaly_map.ravel().astype(np.float32)
        )

        detail_rows.append({
            "category": category,
            "model": model_name,
            "condition": condition,
            "filename": sample["filename"],
            "label": label,
            "anomaly_score": score,
            "threshold": threshold,
            "prediction": prediction,
            "correct": int(label == prediction),
        })

        if (
            index % 50 == 0
            or index == len(samples)
        ):
            print(
                f"Islenen: {index}/{len(samples)}"
            )

    labels = np.asarray(labels)
    scores = np.asarray(scores)

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    pixel_auroc = roc_auc_score(
        np.concatenate(pixel_labels),
        np.concatenate(pixel_scores),
    )

    summary = {
        "category": category,
        "model": model_name,
        "condition": condition,
        "sample_count": len(samples),
        "normal_count": int(
            np.sum(labels == 0)
        ),
        "anomaly_count": int(
            np.sum(labels == 1)
        ),
        "threshold": threshold,

        "image_auroc": float(
            roc_auc_score(labels, scores)
        ),

        "pixel_auroc": float(pixel_auroc),

        "average_precision": float(
            average_precision_score(
                labels, scores
            )
        ),

        "accuracy": float(
            accuracy_score(
                labels, predictions
            )
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels, predictions
            )
        ),

        "fpr": float(
            fp / (fp + tn)
        ) if fp + tn else 0.0,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "evaluation_seconds": round(
            time.perf_counter() - start,
            2,
        ),
    }

    print(
        f"Image AUROC: "
        f"{summary['image_auroc']:.4f}"
    )

    print(
        f"Pixel AUROC: "
        f"{summary['pixel_auroc']:.4f}"
    )

    print(
        f"Average Precision: "
        f"{summary['average_precision']:.4f}"
    )

    print(
        f"Recall: {summary['recall']:.4f}"
    )

    print(
        f"F1-score: {summary['f1_score']:.4f}"
    )

    print(
        f"FPR: {summary['fpr']:.4f}"
    )

    return summary, detail_rows


def evaluate_category(
    category,
    thresholds,
):

    samples = load_test_samples(category)

    print(f"\nKategori: {category}")
    print(f"Test goruntusu: {len(samples)}")

    summary_rows = []
    detail_rows = []

    for model_name in MODELS:

        model = get_model(
            category,
            model_name,
        )

        threshold = thresholds[
            (category, model_name)
        ]

        try:

            for condition in CONDITIONS:

                summary, details = (
                    evaluate_condition(
                        category,
                        model_name,
                        model,
                        samples,
                        condition,
                        threshold,
                    )
                )

                summary_rows.append(summary)
                detail_rows.extend(details)

                pd.DataFrame(
                    summary_rows
                ).to_csv(
                    OUTPUT_DIR
                    / f"{category}_robustness_summary.csv",
                    index=False,
                )

                pd.DataFrame(
                    detail_rows
                ).to_csv(
                    OUTPUT_DIR
                    / f"{category}_robustness_scores.csv",
                    index=False,
                )

        finally:

            del model
            gc.collect()

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    print(
        f"\n{category.upper()} tamamlandi."
    )

    print(
        f"Deney sayisi: {len(summary_rows)}"
    )

    print(
        f"Tahmin sayisi: {len(detail_rows)}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=CATEGORIES + ["all"],
        default="all",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    thresholds = load_thresholds()

    protocol = {
        "dataset": "VisA",
        "split": "official_1cls_test",
        "categories": CATEGORIES,
        "models": MODELS,
        "conditions": CONDITIONS,
        "image_size": [256, 256],
        "threshold_method":
            "normal_validation_percentile_95",
        "threshold_fixed_across_conditions": True,
        "decision_rule": "score >= threshold",
        "transform_before_preprocessing": True,
        "geometric_transform": False,
        "brightness_factors": [0.5, 1.5],
        "contrast_factors": [0.6, 1.4],
        "shadow_max_darkening": 0.6,
        "shadow_center": [0.30, 0.65],
        "shadow_sigma": [0.25, 0.4],
        "combined_dark_contrast": [0.7, 0.8],
        "combined_bright_shadow": [1.3, 0.6],
        "experiment_type": "exploratory_unseen_lighting",
        "device": DEVICE,
    }

    with (
        OUTPUT_DIR / "experiment_protocol.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            protocol,
            file,
            indent=4,
        )

    categories = (
        CATEGORIES
        if args.category == "all"
        else [args.category]
    )

    print(f"Cihaz: {DEVICE}")
    print("Esik kontrolu: BASARILI")

    for category in categories:

        evaluate_category(
            category,
            thresholds,
        )

    if args.category == "all":

        summaries = []
        details = []

        for category in CATEGORIES:

            summaries.append(
                pd.read_csv(
                    OUTPUT_DIR
                    / f"{category}_robustness_summary.csv"
                )
            )

            details.append(
                pd.read_csv(
                    OUTPUT_DIR
                    / f"{category}_robustness_scores.csv"
                )
            )

        pd.concat(
            summaries,
            ignore_index=True,
        ).to_csv(
            OUTPUT_DIR / "all_robustness_summary.csv",
            index=False,
        )

        pd.concat(
            details,
            ignore_index=True,
        ).to_csv(
            OUTPUT_DIR / "all_robustness_scores.csv",
            index=False,
        )

    print("\n--- DENEY TAMAMLANDI ---")
    print(f"Sonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

