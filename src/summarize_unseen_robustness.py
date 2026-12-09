
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "unseen_robustness"

CATEGORIES = ["candle", "capsules", "pcb1"]
MODELS = ["baseline", "lighting", "padim"]

CONDITIONS = [
    "brightness_05",
    "brightness_15",
    "contrast_06",
    "contrast_14",
    "strong_shifted_shadow",
    "combined_dark_contrast",
    "combined_bright_shadow",
]

EXPECTED_COUNTS = {
    "candle": 200,
    "capsules": 160,
    "pcb1": 200,
}

METRICS = [
    "image_auroc",
    "pixel_auroc",
    "average_precision",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "balanced_accuracy",
    "fpr",
]


def main():

    summaries = []
    details = []
    audit = []

    thresholds = pd.read_csv(
        ROOT / "results" / "calibration"
        / "calibrated_thresholds.csv"
    ).set_index(["category", "model"])["threshold"]

    for category in CATEGORIES:

        summary = pd.read_csv(
            OUTPUT_DIR
            / f"{category}_robustness_summary.csv"
        )

        scores = pd.read_csv(
            OUTPUT_DIR
            / f"{category}_robustness_scores.csv"
        )

        expected_count = EXPECTED_COUNTS[category]

        reference = scores[
            (scores["model"] == "baseline")
            & (scores["condition"] == "brightness_05")
        ]

        reference_pairs = set(
            zip(
                reference["filename"],
                reference["label"],
            )
        )

        assert len(reference_pairs) == expected_count
        assert len(summary) == 21
        assert len(scores) == expected_count * 21

        assert not summary.duplicated(
            ["category", "model", "condition"]
        ).any()

        assert not scores.duplicated(
            ["category", "model", "condition", "filename"]
        ).any()

        assert np.isfinite(
            summary[METRICS].to_numpy()
        ).all()

        for model in MODELS:

            for condition in CONDITIONS:

                subset = scores[
                    (scores["model"] == model)
                    & (scores["condition"] == condition)
                ]

                pairs = set(
                    zip(
                        subset["filename"],
                        subset["label"],
                    )
                )

                assert len(subset) == expected_count
                assert pairs == reference_pairs

                expected_threshold = thresholds.loc[
                    (category, model)
                ]

                assert np.allclose(
                    subset["threshold"],
                    expected_threshold,
                    rtol=0,
                    atol=1e-10,
                )

                expected_predictions = (
                    subset["anomaly_score"]
                    >= expected_threshold
                ).astype(int)

                assert (
                    expected_predictions
                    == subset["prediction"]
                ).all()

        summaries.append(summary)
        details.append(scores)

        audit.append({
            "category": category,
            "experiment_count": len(summary),
            "prediction_count": len(scores),
            "same_images_and_labels": True,
            "fixed_thresholds": True,
            "no_duplicate_predictions": True,
            "passed": True,
        })

        print(f"{category}: PASS")

    all_summary = pd.concat(
        summaries, ignore_index=True
    )

    all_scores = pd.concat(
        details, ignore_index=True
    )

    assert len(all_summary) == 63
    assert len(all_scores) == 11760

    all_summary.to_csv(
        OUTPUT_DIR / "all_robustness_summary.csv",
        index=False,
    )

    all_scores.to_csv(
        OUTPUT_DIR / "all_robustness_scores.csv",
        index=False,
    )

    category_means = (
        all_summary
        .groupby(["category", "model"])[METRICS]
        .mean()
        .reset_index()
    )

    category_means.to_csv(
        OUTPUT_DIR / "category_mean_metrics.csv",
        index=False,
    )

    transformed = all_summary[
        all_summary["condition"] != "original"
    ]

    transformed_means = (
        transformed
        .groupby(["category", "model"])[METRICS]
        .mean()
        .reset_index()
    )

    transformed_means.to_csv(
        OUTPUT_DIR / "transformed_mean_metrics.csv",
        index=False,
    )

    overall = (
        all_summary
        .groupby("model")[METRICS]
        .mean()
        .reset_index()
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_mean_metrics.csv",
        index=False,
    )

    baseline = all_summary[
        all_summary["model"] == "baseline"
    ]

    lighting = all_summary[
        all_summary["model"] == "lighting"
    ]

    comparison = baseline.merge(
        lighting,
        on=["category", "condition"],
        suffixes=("_baseline", "_lighting"),
        validate="one_to_one",
    )

    delta = comparison[
        ["category", "condition"]
    ].copy()

    for metric in METRICS:

        delta[f"{metric}_baseline"] = (
            comparison[f"{metric}_baseline"]
        )

        delta[f"{metric}_lighting"] = (
            comparison[f"{metric}_lighting"]
        )

        delta[f"{metric}_delta"] = (
            comparison[f"{metric}_lighting"]
            - comparison[f"{metric}_baseline"]
        )

    delta.to_csv(
        OUTPUT_DIR / "lighting_vs_baseline.csv",
        index=False,
    )

    with (
        OUTPUT_DIR / "unseen_robustness_verification.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(audit, file, indent=4)

    print("\n--- KATEGORI ORTALAMALARI ---")

    print(
        category_means.round(4).to_string(
            index=False
        )
    )

    print("\n--- SADECE DONUSTURULMUS GORUNTULER ---")

    print(
        transformed_means.round(4).to_string(
            index=False
        )
    )

    print("\n--- GENEL MODEL ORTALAMALARI ---")

    print(
        overall.round(4).to_string(
            index=False
        )
    )

    print("\nToplam deney:", len(all_summary))
    print("Toplam tahmin:", len(all_scores))
    print("Dogrulama: BASARILI")
    print("Sonuclar:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

