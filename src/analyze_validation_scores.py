
from pathlib import Path
import csv

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "validation"


def read_scores(filename):
    path = RESULTS / filename

    with path.open("r", encoding="utf-8", newline="") as file:
        return np.array([
            float(row["anomaly_score"])
            for row in csv.DictReader(file)
        ])


def main():
    normal = read_scores("candle_normal_scores.csv")
    synthetic = read_scores("candle_synthetic_scores.csv")

    labels = np.concatenate([
        np.zeros(len(normal), dtype=int),
        np.ones(len(synthetic), dtype=int),
    ])

    scores = np.concatenate([normal, synthetic])

    auroc = roc_auc_score(labels, scores)

    fpr, tpr, thresholds = roc_curve(labels, scores)

    # Youden J: TPR - FPR
    best_index = np.argmax(tpr - fpr)
    threshold = thresholds[best_index]

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions
    ).ravel()

    print("--- DOGRULAMA ANALIZI ---")
    print(f"Normal sayisi: {len(normal)}")
    print(f"Sentetik kusurlu sayisi: {len(synthetic)}")
    print(f"Image AUROC: {auroc:.4f}")
    print(f"Secilen esik: {threshold:.4f}")

    print("\nKarisiklik matrisi:")
    print(f"TN: {tn}, FP: {fp}")
    print(f"FN: {fn}, TP: {tp}")

    print(
        "\nNot: Bu sonuclar yalnizca "
        "sentetik dogrulama verilerine aittir."
    )


if __name__ == "__main__":
    main()
