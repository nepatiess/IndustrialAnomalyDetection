
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

CATEGORY = "capsules"

OUTPUT_DIR = (
    ROOT / "results/visualizations/extra_models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "baseline",
    "lighting",
    "padim",
    "bank8192",
    "resolution384",
    "resolution384_patch256",
]

NAMES = {
    "baseline": "Baseline",
    "lighting": "Lighting",
    "padim": "PaDiM",
    "bank8192": "Bank8192",
    "resolution384": "Resolution384",
    "resolution384_patch256": "384 + Patch256",
}

COLORS = [
    "#4477AA",
    "#228833",
    "#AA3377",
    "#EE7733",
    "#66CCEE",
    "#CCBB44",
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_results():

    main = pd.read_csv(
        ROOT / "results/evaluation/calibrated_test_summary.csv"
    )

    main = main[main["category"] == CATEGORY].rename(columns={"false_positive_rate": "fpr"})

    extra = pd.read_csv(
        ROOT / "results/calibration/extra_models/extra_test_summary.csv"
    )

    classification = pd.concat(
        [main, extra], ignore_index=True
    )

    test_frames = []

    for path in sorted(
        (ROOT / "results/test").glob(
            "capsules*summary.csv"
        )
    ):
        frame = pd.read_csv(path)

        test_frames.append(
            frame[[
                "model",
                "image_auroc",
                "pixel_auroc",
                "average_precision",
            ]]
        )

    test = pd.concat(
        test_frames, ignore_index=True
    )

    test = test[test["model"].isin(MODELS)]

    assert test["model"].is_unique
    assert set(test["model"]) == set(MODELS)

    benchmark = pd.read_csv(
        ROOT / "results/benchmark/extra_models/"
        "capsules_benchmark_summary.csv"
    )

    classification = classification[[
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "fpr",
    ]]

    df = test.merge(
        classification,
        on="model",
        validate="one_to_one",
    )

    df = df.merge(
        benchmark,
        on="model",
        validate="one_to_one",
    )

    df = df.set_index("model").loc[MODELS]

    assert len(df) == 6
    assert df["fpr"].notna().all()
    assert df["fpr"].between(0, 1).all()
    assert df["mean_inference_ms"].gt(0).all()

    df["display_name"] = [
        NAMES[model] for model in df.index
    ]

    df["training_time_seconds"] = np.nan
    df["training_peak_gpu_memory"] = np.nan

    for model in MODELS:

        if model == "padim":
            continue

        path = (
            ROOT / "results/models/patchcore"
            / CATEGORY
            / f"{model}_training_metrics.json"
        )

        if path.is_file():
            with path.open(
                encoding="utf-8-sig"
            ) as file:
                metrics = json.load(file)

            df.loc[
                model, "training_time_seconds"
            ] = metrics["training_time_seconds"]

            df.loc[
                model, "training_peak_gpu_memory"
            ] = metrics["peak_gpu_memory_mb"]

    df.to_csv(
        OUTPUT_DIR / "capsules_all_models_comparison.csv"
    )

    return df


def save(fig, filename):
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Olusturuldu: {filename}")


def bar_chart(
    df, column, title, ylabel,
    filename, percentage=False
):

    values = df[column].to_numpy()

    if percentage:
        values = values * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        df["display_name"],
        values,
        color=COLORS,
        width=0.65,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
        fontsize=10,
    )

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)

    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    if percentage:
        ax.set_ylim(0, 110)
    else:
        ax.set_ylim(0, max(values) * 1.18)

    save(fig, filename)


def grouped_performance(df):

    fig, ax = plt.subplots(figsize=(13, 7))

    x = np.arange(len(df))
    width = 0.24

    metrics = [
        ("image_auroc", "Image AUROC", "#4477AA"),
        ("pixel_auroc", "Pixel AUROC", "#228833"),
        ("average_precision", "AP", "#EE7733"),
    ]

    for index, (column, label, color) in enumerate(metrics):

        bars = ax.bar(
            x + (index - 1) * width,
            df[column] * 100,
            width,
            label=label,
            color=color,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x, df["display_name"], rotation=20)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "Capsules - Detection and Localization",
        fontweight="bold",
    )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save(fig, "detection_localization_comparison.png")


def classification_comparison(df):

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(df))
    width = 0.19

    metrics = [
        ("precision", "Precision", "#4477AA"),
        ("recall", "Recall", "#228833"),
        ("f1_score", "F1-score", "#EE7733"),
        ("balanced_accuracy", "Balanced Accuracy", "#AA3377"),
    ]

    for i, (column, label, color) in enumerate(metrics):

        bars = ax.bar(
            x + (i - 1.5) * width,
            df[column] * 100,
            width,
            color=color,
            label=label,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x, df["display_name"], rotation=20)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "Capsules - Calibrated Classification",
        fontweight="bold",
    )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save(fig, "classification_comparison.png")


def performance_cost_tradeoff(df):

    fig, ax = plt.subplots(figsize=(11, 7))

    offsets = {
        "baseline": (8, -15),
        "lighting": (8, -15),
        "padim": (8, 8),
        "bank8192": (8, -15),
        "resolution384": (-100, -20),
        "resolution384_patch256": (8, 12),
    }

    for i, (model, row) in enumerate(df.iterrows()):

        x = row["mean_inference_ms"]
        y = row["image_auroc"] * 100

        ax.scatter(
            x,
            y,
            s=130,
            color=COLORS[i],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )

        ax.annotate(
            NAMES[model],
            (x, y),
            xytext=offsets[model],
            textcoords="offset points",
            fontsize=10,
        )

    ax.set_xlabel("Mean inference time (ms)")
    ax.set_ylabel("Image AUROC (%)")

    ax.set_title(
        "Capsules - Performance vs Inference Cost",
        fontweight="bold",
    )

    ax.set_xlim(0, 19)
    ax.set_ylim(59, 76)
    ax.grid(alpha=0.25)

    save(fig, "performance_cost_tradeoff.png")


def inference_distribution():

    raw = pd.read_csv(
        ROOT / "results/benchmark/extra_models/"
        "capsules_benchmark_raw_times.csv"
    )

    assert len(raw) == 600

    values = [
        raw.loc[
            raw["model"] == model,
            "inference_ms"
        ].to_numpy()
        for model in MODELS
    ]

    assert all(len(v) == 100 for v in values)

    fig, ax = plt.subplots(figsize=(12, 7))

    boxes = ax.boxplot(
        values,
        tick_labels=[NAMES[m] for m in MODELS],
        patch_artist=True,
        showmeans=True,
    )

    for patch, color in zip(boxes["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_ylabel("Inference time (ms)")
    ax.tick_params(axis="x", rotation=20)

    ax.set_title(
        "Capsules - Inference Time Distribution",
        fontweight="bold",
    )

    ax.grid(axis="y", alpha=0.2)

    save(fig, "inference_time_distribution.png")


def main():

    df = load_results()

    grouped_performance(df)
    classification_comparison(df)

    bar_chart(
        df,
        "fpr",
        "Capsules - False Positive Rate",
        "FPR (%)",
        "false_positive_rate.png",
        percentage=True,
    )

    bar_chart(
        df,
        "mean_inference_ms",
        "Capsules - Mean Inference Time",
        "Inference time (ms)",
        "inference_time_comparison.png",
    )

    bar_chart(
        df,
        "peak_gpu_memory_mib",
        "Capsules - Peak GPU Memory",
        "GPU memory (MiB)",
        "gpu_memory_comparison.png",
    )

    bar_chart(
        df,
        "checkpoint_size_mib",
        "Capsules - Checkpoint Size",
        "Checkpoint size (MiB)",
        "checkpoint_size_comparison.png",
    )

    bar_chart(
        df,
        "fps",
        "Capsules - Inference Throughput",
        "FPS",
        "fps_comparison.png",
    )

    performance_cost_tradeoff(df)
    inference_distribution()

    print("\n--- GRAFIKLER TAMAMLANDI ---")
    print(f"Model sayisi: {len(df)}")
    print("Grafik sayisi: 9")
    print(f"Sonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()



