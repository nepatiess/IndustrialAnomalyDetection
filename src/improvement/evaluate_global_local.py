
import json

import numpy as np
import pandas as pd

from evaluate_feature_layers import (
    ROOT,
    METRICS,
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


BASE = ROOT / "results/improvement_experiment"

SOURCE = BASE / "dinov2/evaluation"

DEST = BASE / "global_local"

CATEGORIES = ("candle", "capsules", "pcb1")

ALPHAS = np.linspace(0, 1, 11)

KEYS = [
    "model_id",
    "category",
    "configuration",
    "checkpoint_sha256",
    "group",
    "source_image",
    "image",
    "label",
    "kind",
    "severity",
]


def normalize(scores, calibration):

    mean = float(np.mean(calibration))

    std = float(np.std(calibration))

    assert np.isfinite(mean)
    assert np.isfinite(std)
    assert std > 1e-12

    normalized = (scores - mean) / std

    assert np.isfinite(normalized).all()

    return normalized, mean, std


def calculate_metrics(df):

    cal = df[df.group == "calibration"]
    check = df[df.group == "normal_check"]
    pilot = df[df.group == "pilot"]

    normal = pilot[pilot.label == 0]
    anomaly = pilot[pilot.label == 1]

    assert len(normal) == 4
    assert len(anomaly) == 36

    threshold = float(
        np.quantile(
            cal.score,
            0.95,
            method="higher",
        )
    )

    pred = (pilot.score > threshold).astype(int)

    y = pilot.label

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    normal_scores = normal.set_index(
        "source_image"
    ).score

    paired = anomaly.source_image.map(
        normal_scores
    ).to_numpy()

    anomaly_scores = anomaly.score.to_numpy()

    assert np.isfinite(paired).all()

    return {
        "threshold": threshold,
        "comparison": ">",
        "calibration_count": len(cal),
        "normal_check_count": len(check),

        "calibration_fpr": float(
            (cal.score > threshold).mean()
        ),

        "normal_check_fpr": float(
            (check.score > threshold).mean()
        ),

        "pilot_auroc": roc_auc_score(
            pilot.label,
            pilot.score,
        ),

        "pilot_ap": average_precision_score(
            pilot.label,
            pilot.score,
        ),

        "pilot_recall": tp / (tp + fn),

        "pilot_precision": (
            tp / (tp + fp)
            if tp + fp else 0.0
        ),

        "pilot_f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),

        "pilot_fpr": fp / len(normal),

        "paired_increase": float(
            (anomaly_scores > paired).mean()
        ),

        "paired_crossing": float(
            (
                (paired <= threshold)
                & (anomaly_scores > threshold)
            ).mean()
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_category(category, local, global_df):

    local = local[
        local.category == category
    ].copy()

    global_df = global_df[
        global_df.category == category
    ].copy()

    assert local.method.nunique() == 22

    assert global_df.method.nunique() == 1

    assert not global_df.duplicated(KEYS).any()

    global_df = global_df[
        KEYS + ["score"]
    ].rename(
        columns={"score": "global_score"}
    )

    summaries = []
    predictions = []

    for method, group in local.groupby("method"):

        merged = group.merge(
            global_df,
            on=KEYS,
            how="inner",
            validate="one_to_one",
        )

        assert len(merged) == len(group)
        assert len(merged) == len(global_df)

        cal = merged[
            merged.group == "calibration"
        ]

        local_z, local_mean, local_std = normalize(
            merged.score.to_numpy(),
            cal.score.to_numpy(),
        )

        global_z, global_mean, global_std = normalize(
            merged.global_score.to_numpy(),
            cal.global_score.to_numpy(),
        )

        for alpha in ALPHAS:

            alpha = round(float(alpha), 1)

            combined = (
                (1 - alpha) * local_z
                + alpha * global_z
            )

            df = merged[KEYS].copy()

            df["local_method"] = method
            df["alpha"] = alpha

            df["local_score"] = (
                merged.score.to_numpy()
            )

            df["global_score"] = (
                merged.global_score.to_numpy()
            )

            df["local_z"] = local_z
            df["global_z"] = global_z
            df["score"] = combined

            metrics = calculate_metrics(df)

            summaries.append({
                "category": category,
                "local_method": method,
                "alpha": alpha,
                "local_weight": 1 - alpha,
                "global_weight": alpha,
                "local_mean": local_mean,
                "local_std": local_std,
                "global_mean": global_mean,
                "global_std": global_std,
                **metrics,
            })

            df["threshold"] = metrics["threshold"]

            df["prediction"] = (
                df.score > metrics["threshold"]
            ).astype(int)

            predictions.append(df)

    print(f"{category}: PASS")

    return summaries, predictions


def verify_local_reference(result):

    reference = pd.read_csv(
        SOURCE / "dinov2_summary.csv"
    )

    local_only = result[
        result.alpha == 0
    ].copy()

    local_only = local_only.rename(
        columns={"local_method": "method"}
    )

    comparison = local_only.merge(
        reference,
        on=["category", "method"],
        suffixes=("_new", "_reference"),
        validate="one_to_one",
    )

    assert len(comparison) == 66

    for metric in METRICS:

        np.testing.assert_allclose(
            comparison[f"{metric}_new"],
            comparison[f"{metric}_reference"],
            rtol=1e-7,
            atol=1e-7,
            err_msg=f"Local reference mismatch: {metric}",
        )

    print("LOCAL REFERENCE VERIFICATION: PASS")


def verify_global_reference(result):

    global_only = result[
        result.alpha == 1
    ]

    for category in CATEGORIES:

        group = global_only[
            global_only.category == category
        ]

        assert len(group) == 22

        for metric in METRICS:

            values = group[metric].to_numpy()

            np.testing.assert_allclose(
                values,
                np.full(len(values), values[0]),
                rtol=1e-7,
                atol=1e-7,
            )

    print("GLOBAL SCORE CONSISTENCY: PASS")


def main():

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    local = pd.read_csv(
        SOURCE / "dinov2_predictions.csv"
    )

    global_df = pd.read_csv(
        SOURCE / "global_scores.csv"
    )

    assert len(local) == 7700
    assert len(global_df) == 350

    assert set(local.category) == set(CATEGORIES)
    assert set(global_df.category) == set(CATEGORIES)

    assert np.isfinite(local.score).all()
    assert np.isfinite(global_df.score).all()

    all_summaries = []
    all_predictions = []

    for category in CATEGORIES:

        summaries, predictions = evaluate_category(
            category,
            local,
            global_df,
        )

        all_summaries.extend(summaries)
        all_predictions.extend(predictions)

    result = pd.DataFrame(all_summaries)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    assert len(result) == 726
    assert len(predictions) == 84700

    verify_local_reference(result)
    verify_global_reference(result)

    result.to_csv(
        DEST / "global_local_summary.csv",
        index=False,
    )

    predictions.to_csv(
        DEST / "global_local_predictions.csv",
        index=False,
    )

    # Alpha=1 produces identical global scores
    # regardless of the local method.
    unique = result[
        (result.alpha < 1)
        | (result.local_method == "original")
    ].copy()

    assert len(unique) == 663

    global_only = unique[
        unique.alpha == 1
    ].copy()

    global_only.to_csv(
        DEST / "global_only_results.csv",
        index=False,
    )

    eligible = unique[
        (unique.normal_check_fpr <= 0.10)
        & (unique.pilot_fpr == 0)
    ].copy()

    eligible.to_csv(
        DEST / "eligible_methods.csv",
        index=False,
    )

    best = (
        eligible.sort_values(
            [
                "category",
                "pilot_recall",
                "pilot_auroc",
                "normal_check_fpr",
            ],
            ascending=[
                True, False, False, True
            ],
        )
        .groupby("category")
        .head(10)
    )

    best.to_csv(
        DEST / "best_global_local_methods.csv",
        index=False,
    )

    best_fusion = (
        eligible[
            (eligible.alpha > 0)
            & (eligible.alpha < 1)
        ]
        .sort_values(
            [
                "category",
                "pilot_recall",
                "pilot_auroc",
                "normal_check_fpr",
            ],
            ascending=[
                True, False, False, True
            ],
        )
        .groupby("category")
        .head(10)
    )

    best_fusion.to_csv(
        DEST / "best_fusion_methods.csv",
        index=False,
    )

    best_auroc = (
        unique.sort_values(
            ["category", "pilot_auroc"],
            ascending=[True, False],
        )
        .groupby("category")
        .head(10)
    )

    best_auroc.to_csv(
        DEST / "best_auroc_methods.csv",
        index=False,
    )

    columns = [
        "category",
        "local_method",
        "alpha",
        "pilot_auroc",
        "pilot_recall",
        "pilot_precision",
        "pilot_f1",
        "pilot_fpr",
        "normal_check_fpr",
        "paired_crossing",
    ]

    print("\nGLOBAL ONLY RESULTS")

    print(
        global_only[columns].to_string(
            index=False
        )
    )

    print("\nBEST METHODS BY AUROC")

    print(
        best_auroc[columns].to_string(
            index=False
        )
    )

    print("\nBEST ELIGIBLE METHODS")

    print(
        best[columns].to_string(
            index=False
        )
    )

    print("\nBEST ELIGIBLE FUSION METHODS")

    print(
        best_fusion[columns].to_string(
            index=False
        )
    )

    audit = {
        "categories": list(CATEGORIES),
        "local_methods": 22,
        "alpha_values": [
            round(float(a), 1)
            for a in ALPHAS
        ],
        "normalization": "z_score",
        "normalization_source": "calibration",
        "calibration_quantile": 0.95,
        "quantile_method": "higher",
        "threshold_comparison": ">",
        "maximum_normal_check_fpr": 0.10,
        "maximum_pilot_fpr": 0.0,
        "summaries": len(result),
        "unique_configurations": len(unique),
        "predictions": len(predictions),
        "eligible_methods": len(eligible),
        "local_reference_verification": "PASS",
        "global_score_consistency": "PASS",
        "official_test_used": False,
        "new_training": False,
        "new_inference": False,
        "exploratory": True,
    }

    (
        DEST / "evaluation_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nGLOBAL LOCAL EVALUATION: PASS")
    print(f"Summaries: {len(result)}")
    print(f"Unique configurations: {len(unique)}")
    print(f"Predictions: {len(predictions)}")
    print(f"Eligible methods: {len(eligible)}")
    print(f"Output: {DEST}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
