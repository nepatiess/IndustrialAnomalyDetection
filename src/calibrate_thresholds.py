
import csv
import gc

import numpy as np
import pandas as pd
import torch

from evaluate_multicategory_test import (
    ROOT,
    DEVICE,
    SPLITS_PATH,
    VISA_ROOT,
    load_model,
    predict,
)

from evaluate_padim_test import load_padim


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

PERCENTILE = 95

OUTPUT_DIR = ROOT / "results" / "calibration"


def load_validation_samples(category):

    with SPLITS_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    samples = []

    for row in rows:

        if (
            row["object"] == category
            and row["split"] in ["val", "validation"]
            and row["label"] == "normal"
        ):

            image_path = VISA_ROOT / row["image"]

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            samples.append({
                "filename": row["image"],
                "image_path": image_path,
            })

    if not samples:
        raise RuntimeError(
            f"{category} icin dogrulama verisi bulunamadi."
        )

    return samples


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


def calibrate_model(category, model_name, samples):

    print(
        f"\n--- {category.upper()} / "
        f"{model_name.upper()} ---"
    )

    model = get_model(category, model_name)

    scores = []
    details = []

    try:

        for index, sample in enumerate(
            samples, start=1
        ):

            score, _ = predict(
                model,
                sample["image_path"],
            )

            scores.append(score)

            details.append({
                "category": category,
                "model": model_name,
                "filename": sample["filename"],
                "anomaly_score": score,
            })

            if (
                index % 50 == 0
                or index == len(samples)
            ):
                print(
                    f"Islenen: {index}/{len(samples)}"
                )

        scores = np.asarray(
            scores,
            dtype=np.float64,
        )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Gecersiz anomali skoru bulundu."
            )

        threshold = float(
            np.percentile(scores, PERCENTILE)
        )

        false_positives = int(
            np.sum(scores >= threshold)
        )

        false_positive_rate = (
            false_positives / len(scores)
        )

        summary = {
            "category": category,
            "model": model_name,
            "method": "normal_validation_percentile",
            "percentile": PERCENTILE,
            "validation_count": len(scores),
            "threshold": threshold,
            "min_score": float(scores.min()),
            "max_score": float(scores.max()),
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "median_score": float(np.median(scores)),
            "validation_false_positives": false_positives,
            "validation_fpr": false_positive_rate,
        }

        print(f"Esik: {threshold:.4f}")

        print(
            f"Normal dogrulama FPR: "
            f"%{false_positive_rate * 100:.2f}"
        )

        return summary, details

    finally:

        del model
        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def main():

    print(f"Cihaz: {DEVICE}")
    print(f"Kalibrasyon yuzdeligi: {PERCENTILE}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []
    detail_rows = []

    for category in CATEGORIES:

        samples = load_validation_samples(
            category
        )

        print(
            f"\nKategori: {category}"
        )

        print(
            f"Normal dogrulama goruntusu: "
            f"{len(samples)}"
        )

        for model_name in MODELS:

            summary, details = calibrate_model(
                category,
                model_name,
                samples,
            )

            summary_rows.append(summary)
            detail_rows.extend(details)

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_path = (
        OUTPUT_DIR / "calibrated_thresholds.csv"
    )

    details_path = (
        OUTPUT_DIR / "validation_scores.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    detail_df.to_csv(
        details_path,
        index=False,
    )

    print("\n--- KALIBRASYON SONUCLARI ---")

    print(
        summary_df[
            [
                "category",
                "model",
                "validation_count",
                "threshold",
                "validation_fpr",
            ]
        ].to_string(index=False)
    )

    print(f"\nEsikler: {summary_path}")
    print(f"Skorlar: {details_path}")

    print("\nKalibrasyon tamamlandi.")


if __name__ == "__main__":
    main()
