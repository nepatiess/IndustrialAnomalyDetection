
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


ROOT = Path(__file__).resolve().parents[1]

SUMMARY_PATH = (
    ROOT
    / "results"
    / "evaluation"
    / "calibrated_test_summary.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "visualizations"
    / "final"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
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

COLORS = {
    "baseline": "#4472C4",
    "lighting": "#ED7D31",
    "padim": "#70AD47",
}


def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Grafik: {path}")


def generate_confusion_matrices(df):

    fig, axes = plt.subplots(
        3, 3,
        figsize=(15, 13),
    )

    for i, category in enumerate(CATEGORIES):

        for j, model in enumerate(MODELS):

            row = df[
                (df["category"] == category)
                & (df["model"] == model)
            ].iloc[0]

            matrix = np.array([
                [int(row["tn"]), int(row["fp"])],
                [int(row["fn"]), int(row["tp"])],
            ])

            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=[
                    "Normal",
                    "Anomali",
                ],
            )

            display.plot(
                ax=axes[i, j],
                cmap="Blues",
                colorbar=False,
                values_format="d",
                im_kw={
                    "vmin": 0,
                    "vmax": 100,
                },
            )

            axes[i, j].set_title(
                f"{CATEGORY_NAMES[category]}\n"
                f"{MODEL_NAMES[model]}"
            )

            axes[i, j].set_xlabel(
                "Tahmin Edilen"
            )

            axes[i, j].set_ylabel(
                "Gerçek Sınıf"
            )

    fig.suptitle(
        "Kalibre Edilmiş Eşiklerle "
        "Karmaşıklık Matrisleri",
        fontsize=19,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    save_figure(
        fig,
        "calibrated_confusion_matrices.png",
    )


def generate_metric_chart(
    df,
    metric,
    title,
    filename,
):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(len(CATEGORIES))

    width = 0.24

    for i, model in enumerate(MODELS):

        values = []

        for category in CATEGORIES:

            row = df[
                (df["category"] == category)
                & (df["model"] == model)
            ].iloc[0]

            values.append(
                float(row[metric])
            )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=MODEL_NAMES[model],
            color=COLORS[model],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
            fontsize=10,
        )

    ax.set_title(
        title,
        fontsize=17,
        fontweight="bold",
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        CATEGORY_NAMES[c]
        for c in CATEGORIES
    ])

    ax.set_ylabel("Metrik Değeri")

    ax.set_ylim(0, 1.15)

    ax.legend(
        loc="upper center",
        ncol=3,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(fig, filename)


def main():

    df = pd.read_csv(SUMMARY_PATH)

    if len(df) != 9:
        raise RuntimeError(
            "Dokuz modelin sonucu bekleniyor."
        )

    generate_confusion_matrices(df)

    metrics = [
        (
            "accuracy",
            "Doğruluk Karşılaştırması",
            "calibrated_accuracy.png",
        ),
        (
            "precision",
            "Kesinlik Karşılaştırması",
            "calibrated_precision.png",
        ),
        (
            "recall",
            "Duyarlılık Karşılaştırması",
            "calibrated_recall.png",
        ),
        (
            "f1_score",
            "F1-Score Karşılaştırması",
            "calibrated_f1_score.png",
        ),
        (
            "balanced_accuracy",
            "Dengeli Doğruluk Karşılaştırması",
            "calibrated_balanced_accuracy.png",
        ),
        (
            "false_positive_rate",
            "Yanlış Pozitif Oranı Karşılaştırması",
            "calibrated_fpr.png",
        ),
    ]

    for metric, title, filename in metrics:

        generate_metric_chart(
            df,
            metric,
            title,
            filename,
        )

    print(
        "\nTum siniflandirma grafikleri "
        "olusturuldu."
    )


if __name__ == "__main__":
    main()
