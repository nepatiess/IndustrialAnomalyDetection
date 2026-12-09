
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "unseen_robustness"

OUTPUT_DIR = (
    ROOT / "results" / "visualizations"
    / "unseen_robustness"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CATEGORIES = ["candle", "capsules", "pcb1"]

MODELS = ["baseline", "lighting", "padim"]

MODEL_LABELS = {
    "baseline": "PatchCore Baseline",
    "lighting": "PatchCore Lighting",
    "padim": "PaDiM",
}

COLORS = {
    "baseline": "#4472C4",
    "lighting": "#2E8B57",
    "padim": "#ED9B40",
}

CONDITIONS = [
    "brightness_05",
    "brightness_15",
    "contrast_06",
    "contrast_14",
    "strong_shifted_shadow",
    "combined_dark_contrast",
    "combined_bright_shadow",
]

CONDITION_LABELS = [
    "Brightness\n0.5",
    "Brightness\n1.5",
    "Contrast\n0.6",
    "Contrast\n1.4",
    "Strong Shifted\nShadow",
    "Dark +\nContrast",
    "Bright +\nShadow",
]

METRIC_LABELS = {
    "image_auroc": "Image AUROC",
    "pixel_auroc": "Pixel AUROC",
    "average_precision": "Average Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
    "balanced_accuracy": "Balanced Accuracy",
    "fpr": "False Positive Rate",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Kaydedildi: {path.name}")


def plot_conditions(df, metric):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(21, 6),
        sharey=True,
    )

    x = np.arange(len(CONDITIONS))
    width = 0.24

    for ax, category in zip(
        axes, CATEGORIES
    ):

        subset = df[
            df["category"] == category
        ]

        for index, model in enumerate(MODELS):

            values = (
                subset[
                    subset["model"] == model
                ]
                .set_index("condition")
                .reindex(CONDITIONS)[metric]
                .to_numpy()
            )

            ax.bar(
                x + (index - 1) * width,
                values,
                width,
                color=COLORS[model],
                label=MODEL_LABELS[model],
            )

        ax.set_title(category.upper())

        ax.set_xticks(x)
        ax.set_xticklabels(
            CONDITION_LABELS,
            fontsize=8,
        )

        ax.set_ylim(0, 1.05)

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

    axes[0].set_ylabel(
        METRIC_LABELS[metric]
    )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        f"{METRIC_LABELS[metric]} "
        "Under Unseen Lighting Conditions",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.09, 1, 0.92]
    )

    save_figure(
        fig,
        f"unseen_robustness_{metric}.png",
    )


def plot_overall(df):

    metrics = [
        "image_auroc",
        "pixel_auroc",
        "average_precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "fpr",
    ]

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    x = np.arange(len(metrics))
    width = 0.24

    indexed = df.set_index("model")

    for index, model in enumerate(MODELS):

        values = indexed.loc[
            model, metrics
        ].to_numpy(dtype=float)

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            color=COLORS[model],
            label=MODEL_LABELS[model],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            fontsize=8,
            padding=3,
            rotation=90,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            METRIC_LABELS[m]
            for m in metrics
        ],
        rotation=20,
        ha="right",
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("Metric Value")

    ax.set_title(
        "Overall Model Performance - Unseen Lighting\n"
        "Macro Average Across Categories "
        "and Lighting Conditions",
        fontweight="bold",
    )

    ax.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        "unseen_robustness_overall_comparison.png",
    )


def plot_deltas(df):

    metrics = [
        "image_auroc",
        "pixel_auroc",
        "fpr",
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 6),
    )

    for ax, metric in zip(
        axes, metrics
    ):

        pivot = (
            df.pivot(
                index="category",
                columns="condition",
                values=f"{metric}_delta",
            )
            .reindex(
                index=CATEGORIES,
                columns=CONDITIONS,
            )
        )

        values = (
            pivot.to_numpy() * 100
        )

        limit = max(
            abs(values).max(),
            0.01,
        )

        cmap = (
            "RdYlGn_r"
            if metric == "fpr"
            else "RdYlGn"
        )

        image = ax.imshow(
            values,
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )

        for row in range(values.shape[0]):

            for col in range(values.shape[1]):

                value = values[row, col]

                ax.text(
                    col,
                    row,
                    f"{value:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                )

        ax.set_xticks(
            np.arange(len(CONDITIONS))
        )

        ax.set_xticklabels(
            CONDITION_LABELS,
            rotation=45,
            ha="right",
            fontsize=8,
        )

        ax.set_yticks(
            np.arange(len(CATEGORIES))
        )

        ax.set_yticklabels(
            [c.upper() for c in CATEGORIES]
        )

        ax.set_title(
            METRIC_LABELS[metric]
        )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

    fig.suptitle(
        "Lighting vs. Baseline "
        "(Percentage Point Difference)",
        fontweight="bold",
        fontsize=15,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "unseen_robustness_delta_heatmap.png",
    )


def plot_shadow_comparison(df):

    subset = df[
        df["condition"] == "strong_shifted_shadow"
    ]

    metrics = [
        "image_auroc",
        "pixel_auroc",
        "fpr",
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5),
    )

    x = np.arange(len(CATEGORIES))
    width = 0.24

    for ax, metric in zip(
        axes, metrics
    ):

        for index, model in enumerate(MODELS):

            values = (
                subset[
                    subset["model"] == model
                ]
                .set_index("category")
                .reindex(CATEGORIES)[metric]
                .to_numpy()
            )

            bars = ax.bar(
                x + (index - 1) * width,
                values,
                width,
                color=COLORS[model],
                label=MODEL_LABELS[model],
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                fontsize=8,
                padding=3,
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            [c.upper() for c in CATEGORIES]
        )

        ax.set_ylim(0, 1.12)

        ax.set_title(
            METRIC_LABELS[metric]
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        "Strong Shifted Shadow Robustness Comparison",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.1, 1, 0.92]
    )

    save_figure(
        fig,
        "unseen_robustness_strong_shadow.png",
    )


def main():

    summary = pd.read_csv(
        RESULTS_DIR
        / "all_robustness_summary.csv"
    )

    overall = pd.read_csv(
        RESULTS_DIR
        / "overall_mean_metrics.csv"
    )

    deltas = pd.read_csv(
        RESULTS_DIR
        / "lighting_vs_baseline.csv"
    )

    assert len(summary) == 63

    for metric in [
        "image_auroc",
        "pixel_auroc",
        "recall",
        "f1_score",
        "fpr",
    ]:

        plot_conditions(
            summary,
            metric,
        )

    plot_overall(overall)

    plot_deltas(deltas)

    plot_shadow_comparison(summary)

    print("\nTum grafikler olusturuldu.")
    print(f"Klasor: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

