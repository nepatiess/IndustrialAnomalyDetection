
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

TEST_DIR = RESULTS / "test"

CALIBRATION_DIR = RESULTS / "calibration"

OUTPUT_DIR = RESULTS / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

THRESHOLDS_PATH = (
    CALIBRATION_DIR
    / "calibrated_thresholds.csv"
)

TEST_FILES = {
    "candle": [
        "real_visa_scores.csv",
        "candle_padim_scores.csv",
    ],
    "capsules": [
        "capsules_test_scores.csv",
        "capsules_padim_scores.csv",
    ],
    "pcb1": [
        "pcb1_test_scores.csv",
        "pcb1_padim_scores.csv",
    ],
}

MODELS = [
    "baseline",
    "lighting",
    "padim",
]

EXPECTED_COUNTS = {
    "candle": (100, 100),
    "capsules": (60, 100),
    "pcb1": (100, 100),
}


def load_scores(category):

    frames = []

    for filename in TEST_FILES[category]:

        path = TEST_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        df["category"] = category

        frames.append(df)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def evaluate_model(
    category,
    model_name,
    scores_df,
    thresholds_df,
):

    data = scores_df[
        scores_df["model"] == model_name
    ].copy()

    if data.empty:
        raise RuntimeError(
            f"Test skorlari bulunamadi: "
            f"{category}/{model_name}"
        )

    if data["filename"].duplicated().any():
        raise RuntimeError(
            "Tekrarlanan test goruntusu bulundu."
        )

    threshold_row = thresholds_df[
        (thresholds_df["category"] == category)
        & (thresholds_df["model"] == model_name)
    ]

    if len(threshold_row) != 1:
        raise RuntimeError(
            f"Esik bulunamadi veya tekrarlanmis: "
            f"{category}/{model_name}"
        )

    threshold = float(
        threshold_row["threshold"].iloc[0]
    )

    labels = data["label"].to_numpy()

    scores = data[
        "anomaly_score"
    ].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Gecersiz test skoru bulundu."
        )

    if not np.isfinite(threshold):
        raise RuntimeError(
            "Gecersiz esik degeri."
        )

    normal_count = int(
        np.sum(labels == 0)
    )

    anomaly_count = int(
        np.sum(labels == 1)
    )

    if (
        (normal_count, anomaly_count)
        != EXPECTED_COUNTS[category]
        or len(labels) != normal_count + anomaly_count
    ):
        raise RuntimeError(
            f"Beklenmeyen test ornek sayisi: "
            f"{category}/{model_name}"
        )

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
    )

    fpr = (
        fp / (fp + tn)
    )

    result = {
        "category": category,
        "model": model_name,
        "threshold": threshold,
        "sample_count": len(labels),
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "precision": precision_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy_score(
            labels, predictions
        ),
        "false_positive_rate": fpr,
        "image_auroc": roc_auc_score(
            labels, scores
        ),
        "average_precision": average_precision_score(
            labels, scores
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    data["threshold"] = threshold

    data["prediction"] = predictions

    data["correct"] = (
        labels == predictions
    )

    data["result"] = np.select(
        [
            (labels == 0) & (predictions == 0),
            (labels == 0) & (predictions == 1),
            (labels == 1) & (predictions == 0),
            (labels == 1) & (predictions == 1),
        ],
        [
            "TN",
            "FP",
            "FN",
            "TP",
        ],
        default="unknown",
    )

    print(
        f"\n--- {category.upper()} / "
        f"{model_name.upper()} ---"
    )

    print(f"Esik: {threshold:.4f}")

    print(
        f"Accuracy: "
        f"{result['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{result['precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{result['recall']:.4f}"
    )

    print(
        f"F1-score: "
        f"{result['f1_score']:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{result['balanced_accuracy']:.4f}"
    )

    print(
        f"Specificity: "
        f"{specificity:.4f}"
    )

    print(
        f"FPR: {fpr:.4f}"
    )

    print(
        f"TN={tn}, FP={fp}, "
        f"FN={fn}, TP={tp}"
    )

    return result, data


def main():

    thresholds_df = pd.read_csv(
        THRESHOLDS_PATH
    )

    summary_rows = []
    detail_frames = []

    for category in TEST_FILES:

        scores_df = load_scores(
            category
        )

        for model_name in MODELS:

            summary, details = evaluate_model(
                category,
                model_name,
                scores_df,
                thresholds_df,
            )

            summary_rows.append(summary)

            detail_frames.append(details)

    summary_df = pd.DataFrame(
        summary_rows
    )

    details_df = pd.concat(
        detail_frames,
        ignore_index=True,
    )

    summary_path = (
        OUTPUT_DIR
        / "calibrated_test_summary.csv"
    )

    details_path = (
        OUTPUT_DIR
        / "calibrated_test_predictions.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    details_df.to_csv(
        details_path,
        index=False,
    )

    print(
        "\n--- TUM MODEL SONUCLARI ---"
    )

    print(
        summary_df[
            [
                "category",
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "balanced_accuracy",
                "false_positive_rate",
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nOzet: {summary_path}")
    print(f"Tahminler: {details_path}")

    print(
        f"Toplam tahmin: {len(details_df)}"
    )

    print(
        "\nDegerlendirme tamamlandi."
    )


if __name__ == "__main__":
    main()
