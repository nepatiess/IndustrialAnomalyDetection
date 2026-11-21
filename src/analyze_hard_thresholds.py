
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

SCORES_PATH = (
    ROOT / "results" / "validation"
    / "hard_synthetic_scores.csv"
)

RESULTS_DIR = ROOT / "results" / "validation"
FIGURES_DIR = ROOT / "results" / "visualizations"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FIXED_THRESHOLDS = {
    "baseline": 62.5270,
    "lighting": 64.2660,
}


def evaluate_threshold(labels, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    df = pd.read_csv(SCORES_PATH)

    required_columns = {
        "model", "label", "anomaly_score"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV dosyasinda gerekli kolonlar eksik."
        )

    summary_rows = []
    sweep_rows = []

    plt.figure(figsize=(9, 6))

    for model_name, fixed_threshold in FIXED_THRESHOLDS.items():
        subset = df[df["model"] == model_name]

        labels = subset["label"].to_numpy(dtype=int)
        scores = subset["anomaly_score"].to_numpy(dtype=float)

        if len(subset) != 360:
            raise ValueError(
                f"{model_name}: 360 ornek bekleniyordu."
            )

        precision, recall, thresholds = (
            precision_recall_curve(labels, scores)
        )

        ap = average_precision_score(labels, scores)

        # sklearn: precision ve recall dizileri,
        # thresholds dizisinden bir eleman uzundur.
        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / np.maximum(
                precision[:-1] + recall[:-1],
                1e-12,
            )
        )

        best_index = int(np.argmax(f1_values))
        best_threshold = float(thresholds[best_index])

        fixed_result = evaluate_threshold(
            labels, scores, fixed_threshold
        )

        best_result = evaluate_threshold(
            labels, scores, best_threshold
        )

        summary_rows.append({
            "model": model_name,
            "average_precision": ap,
            "fixed_threshold": fixed_threshold,
            "fixed_precision": fixed_result["precision"],
            "fixed_recall": fixed_result["recall"],
            "fixed_f1": fixed_result["f1"],
            "fixed_fp": fixed_result["fp"],
            "fixed_fn": fixed_result["fn"],
            "exploratory_best_threshold": best_threshold,
            "exploratory_best_precision": best_result["precision"],
            "exploratory_best_recall": best_result["recall"],
            "exploratory_best_f1": best_result["f1"],
            "exploratory_best_fp": best_result["fp"],
            "exploratory_best_fn": best_result["fn"],
        })

        # Tum benzersiz skor esiklerini degerlendir.
        for threshold in np.unique(scores):
            result = evaluate_threshold(
                labels, scores, threshold
            )

            sweep_rows.append({
                "model": model_name,
                **result,
            })

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP={ap:.4f})",
        )

        plt.scatter(
            fixed_result["recall"],
            fixed_result["precision"],
            s=80,
            marker="o",
        )

        print(f"\n--- {model_name.upper()} ---")
        print(f"Average Precision: {ap:.4f}")

        print("\nSabit esik:")
        print(f"Threshold: {fixed_threshold:.4f}")
        print(f"Precision: {fixed_result['precision']:.4f}")
        print(f"Recall: {fixed_result['recall']:.4f}")
        print(f"F1: {fixed_result['f1']:.4f}")
        print(
            f"FP: {fixed_result['fp']} | "
            f"FN: {fixed_result['fn']}"
        )

        print("\nKesifsel en iyi F1 esigi:")
        print(f"Threshold: {best_threshold:.4f}")
        print(f"Precision: {best_result['precision']:.4f}")
        print(f"Recall: {best_result['recall']:.4f}")
        print(f"F1: {best_result['f1']:.4f}")
        print(
            f"FP: {best_result['fp']} | "
            f"FN: {best_result['fn']}"
        )

    plt.title(
        "Hard Synthetic Validation - Precision Recall"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    figure_path = (
        FIGURES_DIR / "hard_precision_recall.png"
    )

    plt.savefig(figure_path, dpi=150)
    plt.show()

    pd.DataFrame(summary_rows).to_csv(
        RESULTS_DIR / "hard_threshold_summary.csv",
        index=False,
    )

    pd.DataFrame(sweep_rows).to_csv(
        RESULTS_DIR / "hard_threshold_sweep.csv",
        index=False,
    )

    print("\n--- ANALIZ TAMAMLANDI ---")
    print(f"Grafik: {figure_path}")
    print(
        "CSV: results/validation/hard_threshold_summary.csv"
    )
    print(
        "CSV: results/validation/hard_threshold_sweep.csv"
    )


if __name__ == "__main__":
    main()
