
from pathlib import Path
import csv
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.transforms import v2
from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

VISA_ROOT = ROOT / "datasets" / "VisA"

SPLITS_PATH = (
    ROOT / "configs/splits/visa_splits_seed42.csv"
)

SCORES_PATH = (
    ROOT / "results/test/real_visa_scores.csv"
)

MODEL_DIR = (
    ROOT / "results/models/patchcore/candle"
)

OUTPUT_DIR = (
    ROOT / "results/visualizations/real_failure_cases"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": {
        "file": "baseline_memory_bank.pt",
        "threshold": 62.5270,
    },
    "lighting": {
        "file": "lighting_memory_bank.pt",
        "threshold": 64.2660,
    },
}

TRANSFORM = v2.Compose([
    v2.Resize((256, 256)),
    v2.ToImage(),
    v2.ToDtype(
        torch.float32, scale=True
    ),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_models():
    loaded = {}

    for name, config in MODELS.items():
        model = Patchcore(
            backbone="wide_resnet50_2",
            layers=["layer2", "layer3"],
            pre_trained=True,
            num_neighbors=9,
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        ).to(DEVICE)

        checkpoint = torch.load(
            MODEL_DIR / config["file"],
            map_location="cpu",
            weights_only=True,
        )

        model.model.memory_bank = (
            checkpoint["memory_bank"].to(DEVICE)
        )

        model.eval()
        loaded[name] = model

    return loaded


def load_test_metadata():
    with SPLITS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    return {
        row["image"]: row
        for row in rows
        if row["object"] == "candle"
        and row["split"] == "test"
        and row["label"] == "anomaly"
    }


def select_cases():
    scores = pd.read_csv(SCORES_PATH)

    scores = scores[
        scores["label"] == 1
    ].copy()

    pivot = scores.pivot(
        index="filename",
        columns="model",
        values="anomaly_score",
    )

    pivot = pivot.dropna(
        subset=["baseline", "lighting"]
    ).copy()

    pivot["baseline_detected"] = (
        pivot["baseline"]
        >= MODELS["baseline"]["threshold"]
    )

    pivot["lighting_detected"] = (
        pivot["lighting"]
        >= MODELS["lighting"]["threshold"]
    )

    both_missed = pivot[
        ~pivot["baseline_detected"]
        & ~pivot["lighting_detected"]
    ]

    baseline_only = pivot[
        pivot["baseline_detected"]
        & ~pivot["lighting_detected"]
    ]

    lighting_only = pivot[
        ~pivot["baseline_detected"]
        & pivot["lighting_detected"]
    ]

    both_detected = pivot[
        pivot["baseline_detected"]
        & pivot["lighting_detected"]
    ]

    # Her gruptan en fazla belirtilen sayida
    # ornek seciyoruz.
    groups = [
        ("both_missed", both_missed, 10),
        ("baseline_only", baseline_only, 5),
        ("lighting_only", lighting_only, 3),
        ("both_detected", both_detected, 2),
    ]

    selected = []
    used = set()

    for group_name, frame, limit in groups:
        # En dusuk normalize edilmis skorlar:
        # esige gore en zor ornekleri one alir.
        frame = frame.copy()

        frame["relative_score"] = (
            frame["baseline"]
            / MODELS["baseline"]["threshold"]
            + frame["lighting"]
            / MODELS["lighting"]["threshold"]
        )

        frame = frame.sort_values(
            ["relative_score"],
            ascending=True,
        )

        for filename, row in frame.head(limit).iterrows():
            if filename in used:
                continue

            selected.append({
                "filename": filename,
                "group": group_name,
                "baseline_score": float(row["baseline"]),
                "lighting_score": float(row["lighting"]),
                "baseline_detected": bool(
                    row["baseline_detected"]
                ),
                "lighting_detected": bool(
                    row["lighting_detected"]
                ),
            })

            used.add(filename)

    # Gruplardan yeterli ornek gelmezse
    # kalanlari kacirilanlardan tamamla.
    if len(selected) < 20:
        remaining = pivot.loc[
            ~pivot.index.isin(used)
        ].copy()

        remaining["relative_score"] = (
            remaining["baseline"]
            / MODELS["baseline"]["threshold"]
            + remaining["lighting"]
            / MODELS["lighting"]["threshold"]
        )

        remaining = remaining.sort_values(
            "relative_score"
        )

        for filename, row in remaining.iterrows():
            if len(selected) >= 20:
                break

            selected.append({
                "filename": filename,
                "group": "additional",
                "baseline_score": float(row["baseline"]),
                "lighting_score": float(row["lighting"]),
                "baseline_detected": bool(
                    row["baseline_detected"]
                ),
                "lighting_detected": bool(
                    row["lighting_detected"]
                ),
            })

    return selected


def predict_map(model, image):
    tensor = TRANSFORM(
        image
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model.model(tensor)

    return (
        output.anomaly_map
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )


def load_mask(mask_path):
    with Image.open(mask_path) as source:
        mask = source.convert("L")

        mask = mask.resize(
            (256, 256),
            Image.Resampling.NEAREST,
        )

    return np.asarray(mask) > 0


def create_visualization(
    case,
    metadata,
    models,
    index,
):
    row = metadata[case["filename"]]

    image_path = VISA_ROOT / row["image"]
    mask_path = VISA_ROOT / row["mask"]

    with Image.open(image_path) as source:
        image = source.convert("RGB").resize(
            (256, 256)
        )

    mask = load_mask(mask_path)

    baseline_map = predict_map(
        models["baseline"], image
    )

    lighting_map = predict_map(
        models["lighting"], image
    )

    # Iki model icin ayni renk skalasi.
    lower = min(
        float(baseline_map.min()),
        float(lighting_map.min()),
    )

    upper = max(
        float(baseline_map.max()),
        float(lighting_map.max()),
    )

    fig, axes = plt.subplots(
        1, 4, figsize=(16, 4.5)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original")

    axes[1].imshow(
        mask, cmap="gray",
        vmin=0, vmax=1,
    )
    axes[1].set_title("Ground Truth")

    axes[2].imshow(
        image, alpha=0.5
    )
    axes[2].imshow(
        baseline_map,
        cmap="jet",
        alpha=0.5,
        vmin=lower,
        vmax=upper,
    )
    axes[2].set_title(
        f"Baseline\nScore: "
        f"{case['baseline_score']:.2f}"
    )

    axes[3].imshow(
        image, alpha=0.5
    )
    axes[3].imshow(
        lighting_map,
        cmap="jet",
        alpha=0.5,
        vmin=lower,
        vmax=upper,
    )
    axes[3].set_title(
        f"Lighting\nScore: "
        f"{case['lighting_score']:.2f}"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Case {index:02d} | {case['group']}",
        fontsize=13,
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / f"case_{index:02d}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main():
    print(f"Cihaz: {DEVICE}")

    metadata = load_test_metadata()
    selected = select_cases()

    print(f"Secilen ornek: {len(selected)}")

    models = load_models()

    records = []

    for index, case in enumerate(
        selected, start=1
    ):
        if case["filename"] not in metadata:
            raise RuntimeError(
                f"Test metadata bulunamadi: "
                f"{case['filename']}"
            )

        output_path = create_visualization(
            case,
            metadata,
            models,
            index,
        )

        records.append({
            **case,
            "visualization": str(output_path),
        })

        print(
            f"[{index:02d}/{len(selected)}] "
            f"{case['group']} -> "
            f"{output_path.name}"
        )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "selected_cases.csv",
        index=False,
    )

    print("\n--- HATA ANALIZI TAMAMLANDI ---")
    print(f"Gorseller: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
