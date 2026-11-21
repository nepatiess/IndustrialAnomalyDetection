
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VALIDATION_DIR = ROOT / "results" / "validation"
TEST_DIR = ROOT / "results" / "test"
OUTPUT_DIR = ROOT / "results" / "visualizations" / "final"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(filename):
    path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Kaydedildi: {path}")


def plot_ablation():
    path = (
        VALIDATION_DIR
        / "ablation_validation_summary.csv"
    )

    df = pd.read_csv(path)

    print("Ablation sutunlari:", list(df.columns))

    model_col = "model"
    auroc_col = "image_auroc"

    names = [
        "baseline",
        "brightness",
        "contrast",
        "shadow",
        "lighting",
    ]

    values = []

    for name in names:
        row = df[
            df[model_col].astype(str).str.lower() == name
        ]

        if row.empty:
            raise ValueError(
                f"Ablation sonucu bulunamadi: {name}"
            )

        values.append(
            float(row.iloc[0][auroc_col])
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [name.title() for name in names],
        values,
    )

    ax.set_title(
        "Hard Synthetic Validation - Ablation Study"
    )
    ax.set_ylabel("Image AUROC")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.2)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
        )

    save_figure("ablation_image_auroc.png")


def plot_lighting_robustness():
    path = (
        VALIDATION_DIR
        / "lighting_robustness_results.csv"
    )

    df = pd.read_csv(path)

    conditions = [
        "original",
        "brightness_07",
        "brightness_13",
        "contrast_08",
        "contrast_12",
        "local_shadow",
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    for model in ["Baseline", "Lighting"]:
        subset = df[
            df["model"].str.lower() == model.lower()
        ]

        values = []

        for condition in conditions:
            row = subset[
                subset["condition"] == condition
            ]

            if row.empty:
                raise ValueError(
                    f"Sonuc bulunamadi: "
                    f"{model} / {condition}"
                )

            values.append(
                float(row.iloc[0]["image_auroc"])
            )

        ax.plot(
            conditions,
            values,
            marker="o",
            linewidth=2,
            label=model,
        )

    ax.set_title(
        "Lighting Robustness - Easy Synthetic Validation"
    )
    ax.set_ylabel("Image AUROC")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.2)
    ax.legend()

    save_figure("lighting_robustness.png")


def plot_real_test():
    # Bu degerler ilk resmi test calismasindan
    # elde edilen, degistirilmeyen sonuclardir.
    metrics = {
        "Image AUROC": [0.8543, 0.8389],
        "Pixel AUROC": [0.9685, 0.9754],
        "Average Precision": [0.8729, 0.8500],
        "Recall": [0.1200, 0.0700],
    }

    labels = list(metrics.keys())
    baseline = [metrics[k][0] for k in labels]
    lighting = [metrics[k][1] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    bars1 = ax.bar(
        x - width / 2,
        baseline,
        width,
        label="Baseline",
    )

    bars2 = ax.bar(
        x + width / 2,
        lighting,
        width,
        label="Lighting",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Real VisA Candle Test Results")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    for bars in [bars1, bars2]:
        for bar in bars:
            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.4f}",
                ha="center",
                fontsize=9,
            )

    save_figure("real_test_comparison.png")


def plot_hard_synthetic():
    path = (
        VALIDATION_DIR
        / "hard_synthetic_summary.csv"
    )

    df = pd.read_csv(path)

    print("Hard synthetic sutunlari:", list(df.columns))

    metrics = [
        "image_auroc",
        "pixel_auroc",
    ]

    names = ["baseline", "lighting"]

    values = {}

    for name in names:
        row = df[
            df["model"].astype(str).str.lower() == name
        ]

        if row.empty:
            raise ValueError(
                f"Model bulunamadi: {name}"
            )

        values[name] = [
            float(row.iloc[0][metric])
            for metric in metrics
        ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    for index, name in enumerate(names):
        positions = (
            x + (index - 0.5) * width
        )

        bars = ax.bar(
            positions,
            values[name],
            width,
            label=name.title(),
        )

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.4f}",
                ha="center",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Image AUROC", "Pixel AUROC"]
    )

    ax.set_ylim(0, 1.1)
    ax.set_title(
        "Hard Synthetic Validation Comparison"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure("hard_synthetic_comparison.png")


def main():
    print("\n--- FINAL FIGURES ---\n")

    plot_ablation()
    plot_lighting_robustness()
    plot_real_test()
    plot_hard_synthetic()

    print("\nTum grafikler olusturuldu.")


if __name__ == "__main__":
    main()
