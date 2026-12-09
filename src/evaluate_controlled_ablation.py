
from pathlib import Path
import csv
import gc

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision.transforms import v2, InterpolationMode
from anomalib.models import Patchcore

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(__file__).resolve().parents[1]

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

SPLITS_PATH = (
    ROOT / "configs/splits/visa_splits_seed42.csv"
)

VISA_ROOT = ROOT / "datasets/VisA"

HARD_ROOT = (
    ROOT / "datasets/synthetic_validation/candle_hard_controlled"
)

MODEL_DIR = (
    ROOT / "results/controlled_experiment/models/candle"
)

RESULTS_DIR = ROOT / "results/controlled_experiment/validation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": "baseline_memory_bank.pt",
    "brightness": "brightness_memory_bank.pt",
    "contrast": "contrast_memory_bank.pt",
    "shadow": "shadow_memory_bank.pt",
    "lighting": "lighting_memory_bank.pt",
}

DEFECT_TYPES = [
    "low_contrast_spot",
    "thin_scratch",
    "color_shift",
]

TRANSFORM = v2.Compose([
    v2.Resize((256, 256), interpolation=InterpolationMode.BILINEAR, antialias=True),
    v2.ToImage(),
    v2.ToDtype(
        torch.float32,
        scale=True,
    ),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(checkpoint_path):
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
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.model.memory_bank = (
        checkpoint["memory_bank"].to(DEVICE)
    )

    model.eval()
    return model


def load_samples():
    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    normal_rows = sorted(
        [
            row for row in rows
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ],
        key=lambda row: row["image"],
    )

    with (
        HARD_ROOT / "manifest.csv"
    ).open(
        "r", encoding="utf-8", newline=""
    ) as file:
        manifest = list(csv.DictReader(file))

    if len(normal_rows) != 180:
        raise RuntimeError(
            "180 normal validation goruntusu bekleniyor."
        )

    if len(manifest) != 180:
        raise RuntimeError(
            "180 sentetik kusur bekleniyor."
        )

    normal_sources = {
        row["image"] for row in normal_rows
    }

    synthetic_sources = {
        row["source_image"] for row in manifest
    }

    if normal_sources != synthetic_sources:
        raise RuntimeError(
            "Normal ve sentetik kaynaklar eslesmiyor."
        )

    samples = []

    for row in normal_rows:
        samples.append({
            "filename": row["image"],
            "path": VISA_ROOT / row["image"],
            "mask_path": None,
            "label": 0,
            "defect_type": "normal",
        })

    for row in manifest:
        filename = row["filename"]

        samples.append({
            "filename": filename,
            "path": HARD_ROOT / "images" / filename,
            "mask_path": HARD_ROOT / "masks" / filename,
            "label": 1,
            "defect_type": row["defect_type"],
        })

    for sample in samples:
        if not sample["path"].exists():
            raise FileNotFoundError(sample["path"])

        mask_path = sample["mask_path"]

        if mask_path and not mask_path.exists():
            raise FileNotFoundError(mask_path)

    return samples


def predict(model, image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model.model(tensor)

    score = float(output.pred_score.item())

    anomaly_map = (
        output.anomaly_map
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    return score, anomaly_map


def load_mask(mask_path, shape):
    if mask_path is None:
        return np.zeros(shape, dtype=np.uint8)

    with Image.open(mask_path) as source:
        mask = source.convert("L")

        mask = mask.resize(
            (shape[1], shape[0]),
            resample=Image.Resampling.NEAREST,
        )

    return (
        np.asarray(mask) > 0
    ).astype(np.uint8)


def calculate_image_metrics(rows):
    labels = np.array(
        [row["label"] for row in rows],
        dtype=np.int32,
    )

    scores = np.array(
        [row["anomaly_score"] for row in rows],
        dtype=np.float64,
    )

    return {
        "image_auroc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(
            labels, scores
        ),
    }


def main():
    print(f"Cihaz: {DEVICE}")

    samples = load_samples()

    summary_rows = []
    detail_rows = []

    for model_name, checkpoint_name in MODELS.items():
        print(f"\n--- {model_name.upper()} ---")

        model = load_model(
            MODEL_DIR / checkpoint_name
        )

        model_rows = []

        pixel_labels = []
        pixel_scores = []

        for index, sample in enumerate(
            samples, start=1
        ):
            score, anomaly_map = predict(
                model, sample["path"]
            )

            mask = load_mask(
                sample["mask_path"],
                anomaly_map.shape,
            )

            pixel_labels.append(
                mask.ravel()
            )

            pixel_scores.append(
                anomaly_map.ravel()
            )

            row = {
                "model": model_name,
                "filename": sample["filename"],
                "label": sample["label"],
                "defect_type": sample["defect_type"],
                "anomaly_score": score,
            }

            model_rows.append(row)
            detail_rows.append(row)

            if index % 60 == 0:
                print(
                    f"Islenen: {index}/{len(samples)}"
                )

        overall = calculate_image_metrics(
            model_rows
        )

        # Piksel verilerini tek boyutlu dizilerde
        # birlestirerek AUROC hesapliyoruz.
        all_pixel_labels = np.concatenate(
            pixel_labels
        )

        all_pixel_scores = np.concatenate(
            pixel_scores
        )

        pixel_auroc = roc_auc_score(
            all_pixel_labels,
            all_pixel_scores,
        )

        summary_rows.append({
            "model": model_name,
            "defect_type": "all",
            "sample_count": len(model_rows),
            **overall,
            "pixel_auroc": pixel_auroc,
        })

        print(
            f"Image AUROC: "
            f"{overall['image_auroc']:.4f}"
        )

        print(
            f"Average Precision: "
            f"{overall['average_precision']:.4f}"
        )

        print(
            f"Pixel AUROC: {pixel_auroc:.4f}"
        )

        for defect_type in DEFECT_TYPES:
            subset = [
                row for row in model_rows
                if row["defect_type"] in (
                    "normal", defect_type
                )
            ]

            metrics = calculate_image_metrics(
                subset
            )

            summary_rows.append({
                "model": model_name,
                "defect_type": defect_type,
                "sample_count": len(subset),
                **metrics,
                "pixel_auroc": "",
            })

            print(
                f"{defect_type}: "
                f"AUROC={metrics['image_auroc']:.4f}, "
                f"AP={metrics['average_precision']:.4f}"
            )

        del model
        del pixel_labels, pixel_scores
        del all_pixel_labels, all_pixel_scores

        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    summary_path = (
        RESULTS_DIR / "ablation_validation_summary.csv"
    )

    scores_path = (
        RESULTS_DIR / "ablation_validation_scores.csv"
    )

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
    )

    pd.DataFrame(detail_rows).to_csv(
        scores_path,
        index=False,
    )

    print("\n--- ABLATION DOGRULAMASI TAMAMLANDI ---")
    print(f"Ozet: {summary_path}")
    print(f"Skorlar: {scores_path}")


if __name__ == "__main__":
    main()

