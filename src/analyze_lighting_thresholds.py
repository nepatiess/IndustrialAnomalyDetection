
from pathlib import Path
import csv

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]

SCORE_DIR = (
    ROOT / "results" / "validation"
    / "lighting_scores"
)

OUTPUT_DIR = ROOT / "results" / "validation"

MODELS = ["baseline", "lighting"]

CONDITIONS = [
    "original",
    "brightness_07",
    "brightness_13",
    "contrast_08",
    "contrast_12",
    "local_shadow",
]


def load_scores(model, condition):
    path = SCORE_DIR / model / f"{condition}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    labels = np.array([
        int(row["label"]) for row in rows
    ])

    scores = np.array([
        float(row["anomaly_score"]) for row in rows
    ])

    if len(labels) != 360:
        raise RuntimeError(
            f"360 ornek bekleniyordu: {path}"
        )

    return labels, scores


def select_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels, scores
    )

    # Youden J: TPR - FPR
    best_index = np.argmax(tpr - fpr)

    return float(thresholds[best_index])


def main():
    results = []

    for model in MODELS:
        original_labels, original_scores = (
            load_scores(model, "original")
        )

        # Esik yalnizca orijinal kosulda secilir.
        threshold = select_threshold(
            original_labels, original_scores
        )

        print(f"\n--- {model.upper()} ---")
        print(f"Sabit esik: {threshold:.4f}")

        for condition in CONDITIONS:
            labels, scores = load_scores(
                model, condition
            )

            predictions = (
                scores >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                labels,
                predictions,
                labels=[0, 1],
            ).ravel()

            precision = precision_score(
                labels, predictions,
                zero_division=0,
            )

            recall = recall_score(
                labels, predictions,
                zero_division=0,
            )

            f1 = f1_score(
                labels, predictions,
                zero_division=0,
            )

            results.append({
                "model": model,
                "condition": condition,
                "threshold": round(threshold, 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            })

            print(
                f"{condition:15s} | "
                f"FP: {fp:3d} | "
                f"FN: {fn:3d} | "
                f"F1: {f1:.4f}"
            )

    output_path = (
        OUTPUT_DIR / "lighting_threshold_results.csv"
    )

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "condition",
                "threshold",
                "tn",
                "fp",
                "fn",
                "tp",
                "precision",
                "recall",
                "f1",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n--- ANALIZ TAMAMLANDI ---")
    print(f"Sonuclar: {output_path}")


if __name__ == "__main__":
    main()
