
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/controlled_experiment"

FOLDER = OUT / "recall_analysis"
FOLDER.mkdir(parents=True, exist_ok=True)

FILES = [
    OUT / "test/controlled_test_predictions.csv",
    OUT / "pcb1_exploratory/test/pcb1_extra_test_predictions.csv",
    OUT / "regional_exploratory/test/regional_test_predictions.csv",
]

CATEGORIES = ["candle", "capsules", "pcb1"]


def calculate_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0
    fpr = fp / (fp + tn)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():

    frames = []

    for path in FILES:
        if not path.is_file():
            raise FileNotFoundError(path)

        frame = pd.read_csv(
            path, float_precision="round_trip"
        )

        frames.append(frame)
        print(f"{path.name}: {len(frame)} rows")

    data = pd.concat(frames, ignore_index=True)

    assert data["model_id"].nunique() == 31
    assert len(data) == 5800
    assert not data.duplicated(
        ["model_id", "filename"]
    ).any()

    assert np.isfinite(data["anomaly_score"]).all()
    assert np.isfinite(data["threshold"]).all()

    summaries = []
    sensitivity = []

    for model_id, group in data.groupby("model_id"):

        category = group["category"].iloc[0]
        model = group["model"].iloc[0]
        seed = int(group["seed"].iloc[0])

        y = group["label"].to_numpy()
        scores = group["anomaly_score"].to_numpy()

        assert group["threshold"].nunique() == 1
        assert set(y) == {0, 1}

        threshold = float(group["threshold"].iloc[0])

        normal = scores[y == 0]
        anomaly = scores[y == 1]

        expected_normal = 60 if category == "capsules" else 100
        assert len(normal) == expected_normal
        assert len(anomaly) == 100

        current = calculate_metrics(
            y, scores, threshold
        )

        assert np.array_equal(
            (scores >= threshold).astype(int),
            group["prediction"].to_numpy()
        )

        fpr_curve, tpr_curve, thresholds = roc_curve(
            y, scores, drop_intermediate=False
        )

        finite = np.isfinite(thresholds)

        valid10 = finite & (fpr_curve <= 0.10)
        valid05 = finite & (fpr_curve <= 0.05)

        recall_at_fpr10 = (
            float(tpr_curve[valid10].max())
            if valid10.any() else 0.0
        )

        recall_at_fpr05 = (
            float(tpr_curve[valid05].max())
            if valid05.any() else 0.0
        )

        summaries.append({
            "model_id": model_id,
            "category": category,
            "model": model,
            "seed": seed,
            "image_auroc": roc_auc_score(y, scores),
            "average_precision": average_precision_score(
                y, scores
            ),
            "normal_mean": normal.mean(),
            "normal_std": normal.std(ddof=1),
            "normal_p95": np.percentile(normal, 95),
            "anomaly_mean": anomaly.mean(),
            "anomaly_std": anomaly.std(ddof=1),
            "anomaly_p20": np.percentile(anomaly, 20),
            "diagnostic_recall_at_fpr05": recall_at_fpr05,
            "diagnostic_recall_at_fpr10": recall_at_fpr10,
            **current,
        })

        # Diagnostic only: official test scores.
        # These thresholds must not be deployed.

        for ratio in np.linspace(0.90, 1.05, 61):

            metrics = calculate_metrics(
                y, scores, threshold * ratio
            )

            sensitivity.append({
                "model_id": model_id,
                "category": category,
                "model": model,
                "seed": seed,
                "threshold_ratio": ratio,
                **metrics,
            })

        print(
            f"{model_id}: "
            f"Recall={current['recall']:.3f} | "
            f"FPR={current['fpr']:.3f} | "
            f"Recall@FPR10={recall_at_fpr10:.3f}",
            flush=True
        )

    summary = pd.DataFrame(summaries)
    sensitivity = pd.DataFrame(sensitivity)

    assert len(summary) == 31
    assert len(sensitivity) == 31 * 61

    summary.to_csv(
        FOLDER / "recall_summary.csv",
        index=False
    )

    sensitivity.to_csv(
        FOLDER / "threshold_sensitivity.csv",
        index=False
    )

    for category in CATEGORIES:

        subset = data[
            (data["category"] == category)
            & (data["seed"] == 42)
        ]

        groups = list(subset.groupby("model_id"))

        # 1. Score distributions

        fig, axes = plt.subplots(
            len(groups), 1,
            figsize=(10, 3 * len(groups)),
            squeeze=False
        )

        for ax, (model_id, group) in zip(
            axes.ravel(), groups
        ):
            normal = group.loc[
                group.label == 0, "anomaly_score"
            ]

            anomaly = group.loc[
                group.label == 1, "anomaly_score"
            ]

            threshold = group.threshold.iloc[0]

            bins = np.histogram_bin_edges(
                group.anomaly_score, bins=25
            )

            ax.hist(
                normal, bins=bins,
                alpha=0.6, label="Normal"
            )

            ax.hist(
                anomaly, bins=bins,
                alpha=0.6, label="Anomaly"
            )

            ax.axvline(
                threshold,
                color="red",
                linestyle="--",
                label="Calibrated threshold"
            )

            ax.set_title(model_id)
            ax.set_xlabel("Anomaly score")
            ax.set_ylabel("Count")
            ax.legend()

        fig.tight_layout()

        fig.savefig(
            FOLDER / f"{category}_score_distribution.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        # 2. ROC and Precision-Recall curves

        fig, axes = plt.subplots(
            1, 2, figsize=(15, 6)
        )

        for model_id, group in groups:

            y = group.label.to_numpy()
            scores = group.anomaly_score.to_numpy()
            name = group.model.iloc[0]

            fpr, tpr, _ = roc_curve(y, scores)

            precision, recall, _ = precision_recall_curve(
                y, scores
            )

            auc = roc_auc_score(y, scores)
            ap = average_precision_score(y, scores)

            axes[0].plot(
                fpr, tpr,
                label=f"{name}: {auc:.3f}"
            )

            axes[1].plot(
                recall, precision,
                label=f"{name}: {ap:.3f}"
            )

        axes[0].plot(
            [0, 1], [0, 1],
            "--", color="gray"
        )

        axes[0].axvline(
            0.10, color="red", linestyle=":"
        )

        axes[0].set_title("ROC")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("Recall")

        axes[1].set_title("Precision-Recall")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")

        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)

        fig.suptitle(f"{category} - seed 42")
        fig.tight_layout()

        fig.savefig(
            FOLDER / f"{category}_roc_pr.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        # 3. Threshold sensitivity

        fig, axes = plt.subplots(
            1, 3, figsize=(18, 5)
        )

        s = sensitivity[
            (sensitivity.category == category)
            & (sensitivity.seed == 42)
        ]

        for model_id, group in s.groupby("model_id"):

            for ax, metric in zip(
                axes, ["recall", "fpr", "f1"]
            ):
                ax.plot(
                    group.threshold_ratio * 100,
                    group[metric] * 100,
                    label=group.model.iloc[0]
                )

                ax.set_title(metric.upper())
                ax.set_xlabel(
                    "Calibrated threshold (%)"
                )
                ax.set_ylabel("Percent")
                ax.axvline(
                    100,
                    color="gray",
                    linestyle="--"
                )
                ax.grid(alpha=0.2)

        for ax in axes:
            ax.legend(fontsize=7)

        fig.suptitle(
            f"{category} - test diagnostic only"
        )

        fig.tight_layout()

        fig.savefig(
            FOLDER / f"{category}_threshold_sensitivity.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    columns = [
        "model_id",
        "image_auroc",
        "recall",
        "precision",
        "fpr",
        "f1",
        "diagnostic_recall_at_fpr05",
        "diagnostic_recall_at_fpr10",
    ]

    print("\nRECALL ANALYSIS SUMMARY\n")

    print(
        summary[columns].round(4).to_string(index=False)
    )

    print(
        "\nRECALL ANALYSIS: PASS - "
        "31 models, 5800 predictions, "
        "1891 threshold comparisons, 9 figures"
    )

    print(FOLDER)


if __name__ == "__main__":
    main()
