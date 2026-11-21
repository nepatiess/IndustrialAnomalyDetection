
from pathlib import Path
import csv

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision.transforms import v2
from anomalib.models import Patchcore

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

SPLITS_PATH = (
    ROOT / "configs" / "splits"
    / "visa_splits_seed42.csv"
)

VISA_ROOT = ROOT / "datasets" / "VisA"

RESULTS_DIR = ROOT / "results" / "test"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": {
        "path": ROOT / (
            "results/models/patchcore/candle/"
            "baseline_memory_bank.pt"
        ),
        "threshold": 62.5270,
    },
    "lighting": {
        "path": ROOT / (
            "results/models/patchcore/candle/"
            "lighting_memory_bank.pt"
        ),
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


def load_test_samples():
    with SPLITS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    test_rows = [
        row for row in rows
        if row["object"] == "candle"
        and row["split"] == "test"
    ]

    test_rows = sorted(
        test_rows,
        key=lambda row: (
            row["label"],
            row["image"],
        ),
    )

    normal_count = sum(
        row["label"] == "normal"
        for row in test_rows
    )

    anomaly_count = sum(
        row["label"] == "anomaly"
        for row in test_rows
    )

    print(f"Normal test: {normal_count}")
    print(f"Anomaly test: {anomaly_count}")

    if normal_count != 100 or anomaly_count != 100:
        raise RuntimeError(
            "100 normal ve 100 anomalili "
            "test goruntusu bekleniyor."
        )

    samples = []

    for row in test_rows:
        is_anomaly = row["label"] == "anomaly"

        image_path = VISA_ROOT / row["image"]

        mask_path = None

        if is_anomaly:
            if not row["mask"]:
                raise RuntimeError(
                    f"Maske eksik: {row['image']}"
                )

            mask_path = VISA_ROOT / row["mask"]

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if mask_path and not mask_path.exists():
            raise FileNotFoundError(mask_path)

        samples.append({
            "filename": row["image"],
            "image_path": image_path,
            "mask_path": mask_path,
            "label": int(is_anomaly),
        })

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
        return np.zeros(
            shape, dtype=np.uint8
        )

    with Image.open(mask_path) as source:
        mask = source.convert("L")

        mask = mask.resize(
            (shape[1], shape[0]),
            resample=Image.Resampling.NEAREST,
        )

    return (
        np.asarray(mask) > 0
    ).astype(np.uint8)


def evaluate_metrics(labels, scores, threshold):
    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "image_auroc": roc_auc_score(
            labels, scores
        ),
        "average_precision": average_precision_score(
            labels, scores
        ),
        "precision": precision_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    print(f"Cihaz: {DEVICE}")

    samples = load_test_samples()

    summary_rows = []
    detail_rows = []

    for model_name, config in MODELS.items():
        print(f"\n--- {model_name.upper()} ---")

        model = load_model(config["path"])
        threshold = config["threshold"]

        labels = []
        scores = []

        pixel_labels = []
        pixel_scores = []

        for index, sample in enumerate(
            samples, start=1
        ):
            score, anomaly_map = predict(
                model,
                sample["image_path"],
            )

            mask = load_mask(
                sample["mask_path"],
                anomaly_map.shape,
            )

            labels.append(sample["label"])
            scores.append(score)

            pixel_labels.append(
                mask.ravel()
            )

            pixel_scores.append(
                anomaly_map.ravel()
            )

            detail_rows.append({
                "model": model_name,
                "filename": sample["filename"],
                "label": sample["label"],
                "anomaly_score": score,
                "threshold": threshold,
                "predicted_label": int(
                    score >= threshold
                ),
            })

            if index % 50 == 0:
                print(
                    f"Islenen: {index}/{len(samples)}"
                )

        labels = np.array(labels)
        scores = np.array(scores)

        metrics = evaluate_metrics(
            labels,
            scores,
            threshold,
        )

        pixel_auroc = roc_auc_score(
            np.concatenate(pixel_labels),
            np.concatenate(pixel_scores),
        )

        summary_rows.append({
            "model": model_name,
            "sample_count": len(samples),
            "threshold": threshold,
            **metrics,
            "pixel_auroc": pixel_auroc,
        })

        print(
            f"Image AUROC: "
            f"{metrics['image_auroc']:.4f}"
        )

        print(
            f"Pixel AUROC: "
            f"{pixel_auroc:.4f}"
        )

        print(
            f"Average Precision: "
            f"{metrics['average_precision']:.4f}"
        )

        print(
            f"Recall: {metrics['recall']:.4f}"
        )

        print(
            f"F1: {metrics['f1']:.4f}"
        )

        print(
            f"FP: {metrics['fp']} | "
            f"FN: {metrics['fn']}"
        )

        del model

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summary_rows).to_csv(
        RESULTS_DIR / "real_visa_summary.csv",
        index=False,
    )

    pd.DataFrame(detail_rows).to_csv(
        RESULTS_DIR / "real_visa_scores.csv",
        index=False,
    )

    print("\n--- TEST TAMAMLANDI ---")
    print(
        "Sonuclar: results/test/"
    )


if __name__ == "__main__":
    main()
