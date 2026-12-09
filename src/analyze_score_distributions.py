
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

VALIDATION_PATH = (
    ROOT / "results/calibration/validation_scores.csv"
)

TEST_PATH = (
    ROOT / "results/evaluation/calibrated_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results/analysis/score_distributions"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["candle", "capsules", "pcb1"]
MODELS = ["baseline", "lighting", "padim"]

CATEGORY_NAMES = {
    "candle": "Mum",
    "capsules": "Kapsül",
    "pcb1": "PCB1",
}

MODEL_NAMES = {
    "baseline": "PatchCore Temel",
    "lighting": "PatchCore Aydınlatmalı",
    "padim": "PaDiM",
}


def main():

    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    records = []

    fig_all, axes = plt.subplots(
        3, 3, figsize=(19, 14)
    )

    for i, category in enumerate(CATEGORIES):

        for j, model in enumerate(MODELS):

            val = validation[
                (validation["category"] == category)
                & (validation["model"] == model)
            ]

            data = test[
                (test["category"] == category)
                & (test["model"] == model)
            ]

            normal = data.loc[
                data["label"] == 0, "anomaly_score"
            ].to_numpy()

            anomaly = data.loc[
                data["label"] == 1, "anomaly_score"
            ].to_numpy()

            val_scores = val[
                "anomaly_score"
            ].to_numpy()

            threshold = float(
                data["threshold"].iloc[0]
            )

            all_scores = np.concatenate([
                normal,
                anomaly,
                val_scores,
            ])

            bins = np.linspace(
                all_scores.min(),
                all_scores.max(),
                30,
            )

            auroc = roc_auc_score(
                data["label"],
                data["anomaly_score"],
            )

            recall = np.mean(
                anomaly >= threshold
            )

            fpr = np.mean(
                normal >= threshold
            )

            def draw(ax):

                ax.hist(
                    normal,
                    bins=bins,
                    density=True,
                    alpha=0.45,
                    color="#4472C4",
                    label="Normal test",
                )

                ax.hist(
                    anomaly,
                    bins=bins,
                    density=True,
                    alpha=0.45,
                    color="#E74C3C",
                    label="Anomalili test",
                )

                ax.hist(
                    val_scores,
                    bins=bins,
                    density=True,
                    histtype="step",
                    linewidth=2,
                    color="#27AE60",
                    label="Normal doğrulama",
                )

                ax.axvline(
                    threshold,
                    color="black",
                    linestyle="--",
                    linewidth=2,
                    label=f"Eşik: {threshold:.2f}",
                )

                ax.set_title(
                    f"{CATEGORY_NAMES[category]} - "
                    f"{MODEL_NAMES[model]}\n"
                    f"AUROC: {auroc:.4f} | "
                    f"Recall: %{recall * 100:.1f}"
                )

                ax.set_xlabel("Anomali skoru")
                ax.set_ylabel("Yoğunluk")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.2)

            # Genel karşılaştırma grafiği
            draw(axes[i, j])

            # Her model için ayrı grafik
            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            draw(ax)

            fig.tight_layout()

            path = (
                OUTPUT_DIR
                / f"{category}_{model}_distribution.png"
            )

            fig.savefig(
                path,
                dpi=180,
                bbox_inches="tight",
            )

            plt.close(fig)

            records.append({
                "category": category,
                "model": model,
                "threshold": threshold,
                "validation_mean": val_scores.mean(),
                "normal_mean": normal.mean(),
                "normal_std": normal.std(),
                "normal_median": np.median(normal),
                "anomaly_mean": anomaly.mean(),
                "anomaly_std": anomaly.std(),
                "anomaly_median": np.median(anomaly),
                "mean_difference": (
                    anomaly.mean() - normal.mean()
                ),
                "image_auroc": auroc,
                "recall": recall,
                "test_fpr": fpr,
            })

            print(
                f"{category} / {model}: "
                f"Grafik olusturuldu."
            )

    fig_all.suptitle(
        "Anomali Skor Dağılımlarının Karşılaştırılması",
        fontsize=21,
        fontweight="bold",
    )

    fig_all.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig_all.savefig(
        OUTPUT_DIR / "all_score_distributions.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig_all)

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_DIR / "score_distribution_summary.csv",
        index=False,
    )

    print("\n--- SKOR DAGILIMI SONUCLARI ---")

    print(
        summary[[
            "category",
            "model",
            "threshold",
            "normal_mean",
            "anomaly_mean",
            "mean_difference",
            "image_auroc",
            "recall",
            "test_fpr",
        ]].round(4).to_string(index=False)
    )

    print(f"\nSonuclar: {OUTPUT_DIR}")
    print("Analiz tamamlandi.")


if __name__ == "__main__":
    main()
