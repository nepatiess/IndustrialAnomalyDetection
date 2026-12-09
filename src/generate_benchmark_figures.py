
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "results" / "benchmark"
    / "benchmark_summary.csv"
)

OUTPUT = (
    ROOT / "results" / "visualizations" / "final"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

categories = ["candle", "capsules", "pcb1"]
models = ["baseline", "lighting", "padim"]

labels = {
    "baseline": "PatchCore Baseline",
    "lighting": "PatchCore Lighting",
    "padim": "PaDiM",
}

colors = {
    "baseline": "#4472C4",
    "lighting": "#ED7D31",
    "padim": "#70AD47",
}


def create_chart(metric, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(categories))
    width = 0.25

    for i, model in enumerate(models):
        values = [
            df.loc[
                (df["category"] == category)
                & (df["model"] == model),
                metric,
            ].iloc[0]
            for category in categories
        ]

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=labels[model],
            color=colors[model],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4,
            fontsize=9,
        )

    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [category.capitalize() for category in categories]
    )

    ax.set_ylim(0, df[metric].max() * 1.25)

    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", ncol=3)

    fig.tight_layout()

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Grafik: {path}")


create_chart(
    "mean_inference_ms",
    "Inference Time Comparison",
    "Mean inference time (ms/image)",
    "benchmark_inference_time.png",
)

create_chart(
    "fps",
    "Inference Throughput Comparison",
    "Images per second",
    "benchmark_fps.png",
)

create_chart(
    "peak_gpu_memory_mib",
    "Peak GPU Memory Comparison",
    "GPU memory (MiB)",
    "benchmark_gpu_memory.png",
)

create_chart(
    "total_tensor_size_mib",
    "Model Tensor Size Comparison",
    "Parameters + Buffers (MiB)",
    "benchmark_model_size.png",
)

print("\nTum benchmark grafikleri olusturuldu.")
