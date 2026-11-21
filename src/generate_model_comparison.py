
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "visualizations" / "final"
OUTPUT.mkdir(parents=True, exist_ok=True)

data = [
    ["Candle", "PatchCore Baseline", 0.8543, 0.9685, 0.8729],
    ["Candle", "PatchCore Lighting", 0.8389, 0.9754, 0.8500],
    ["Candle", "PaDiM", 0.8644, 0.9803, 0.8306],
    ["Capsules", "PatchCore Baseline", 0.7000, 0.9615, 0.8332],
    ["Capsules", "PatchCore Lighting", 0.6268, 0.9459, 0.7776],
    ["Capsules", "PaDiM", 0.6282, 0.9153, 0.7595],
    ["PCB1", "PatchCore Baseline", 0.8422, 0.9789, 0.8266],
    ["PCB1", "PatchCore Lighting", 0.7968, 0.9798, 0.8039],
    ["PCB1", "PaDiM", 0.8159, 0.9854, 0.7806],
]

df = pd.DataFrame(
    data,
    columns=[
        "Category",
        "Model",
        "Image AUROC",
        "Pixel AUROC",
        "Average Precision",
    ],
)

df.to_csv(
    OUTPUT / "all_models_comparison.csv",
    index=False,
)

categories = ["Candle", "Capsules", "PCB1"]
models = [
    "PatchCore Baseline",
    "PatchCore Lighting",
    "PaDiM",
]

metrics = [
    "Image AUROC",
    "Pixel AUROC",
    "Average Precision",
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5),
)

x = np.arange(len(categories))
width = 0.25

for ax, metric in zip(axes, metrics):
    for index, model in enumerate(models):
        values = [
            df.loc[
                (df["Category"] == category)
                & (df["Model"] == model),
                metric,
            ].iloc[0]
            for category in categories
        ]

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=model,
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8,
        )

    ax.set_title(metric)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.2)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    bbox_to_anchor=(0.5, 1.03),
)

fig.suptitle(
    "VisA Real Test - Model Comparison",
    y=1.12,
    fontsize=15,
)

fig.tight_layout()

path = OUTPUT / "all_models_comparison.png"

fig.savefig(
    path,
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

print("Karsilastirma tamamlandi.")
print(f"Grafik: {path}")
print(f"Tablo: {OUTPUT / 'all_models_comparison.csv'}")
