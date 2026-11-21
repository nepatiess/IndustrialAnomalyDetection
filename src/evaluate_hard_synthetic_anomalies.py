
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from torchvision.transforms import v2
from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SPLITS_PATH = ROOT / "configs/splits/visa_splits_seed42.csv"
VISA_ROOT = ROOT / "datasets/VisA"

HARD_ROOT = (
    ROOT / "datasets/synthetic_validation/candle_hard"
)

RESULTS_DIR = ROOT / "results/validation"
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
    v2.ToDtype(torch.float32, scale=True),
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
        (
            row for row in rows
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ),
        key=lambda row: row["image"],
    )

    manifest_path = HARD_ROOT / "manifest.csv"

    with manifest_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        manifest = list(csv.DictReader(file))

    if len(normal_rows) != 180 or len(manifest) != 180:
        raise RuntimeError(
            "180 normal ve 180 sentetik ornek bekleniyor."
        )

    normal_sources = {
        row["image"] for row in normal_rows
    }

    synthetic_sources = {
        row["source_image"] for row in manifest
    }

    if normal_sources != synthetic_sources:
        raise RuntimeError(
            "Sentetik ornekler normal validation "
            "goruntuleriyle eslesmiyor."
        )

    samples = []

    for row in normal_rows:
        samples.append({
            "filename": Path(row["image"]).name,
            "path": VISA_ROOT / row["image"],
            "mask_path": None,
            "label": 0,
            "defect_type": "normal",
        })

    for row in manifest:
        samples.append({
            "filename": row["filename"],
            "path": HARD_ROOT / "images" / row["filename"],
            "mask_path": HARD_ROOT / "masks" / row["filename"],
            "label": 1,
            "defect_type": row["defect_type"],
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
        return np.zeros(shape, dtype=np.uint8)

    with Image.open(mask_path) as source:
        mask = source.convert("L")
        mask = mask.resize(
            (shape[1], shape[0]),
            resample=Image.Resampling.NEAREST,
        )

    return (np.asarray(mask) > 0).astype(np.uint8)


def calculate_metrics(rows, threshold):
    labels = np.array(
        [row["label"] for row in rows],
        dtype=np.int32,
    )

    scores = np.array(
        [row["anomaly_score"] for row in rows],
        dtype=np.float64,
    )

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "image_auroc": roc_auc_score(labels, scores),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    print(f"Cihaz: {DEVICE}")

    samples = load_samples()
    summary = []
    detailed = []

    for model_name, config in MODELS.items():
        print(f"\n--- {model_name.upper()} ---")

        model = load_model(config["path"])
        threshold = config["threshold"]

        model_rows = []
        pixel_labels = []
        pixel_scores = []

        for index, sample in enumerate(samples, start=1):
            score, anomaly_map = predict(
                model, sample["path"]
            )

            mask = load_mask(
                sample["mask_path"],
                anomaly_map.shape,
            )

            # Her goruntu ayni boyutta oldugu icin
            # piksel verilerini birlikte topluyoruz.
            pixel_labels.append(mask.ravel())
            pixel_scores.append(anomaly_map.ravel())

            row = {
                "model": model_name,
                "filename": sample["filename"],
                "label": sample["label"],
                "defect_type": sample["defect_type"],
                "anomaly_score": score,
                "threshold": threshold,
                "predicted_label": int(score >= threshold),
            }

            model_rows.append(row)
            detailed.append(row)

            if index % 60 == 0:
                print(
                    f"Islenen: {index}/{len(samples)}"
                )

        metrics = calculate_metrics(
            model_rows, threshold
        )

        pixel_auroc = roc_auc_score(
            np.concatenate(pixel_labels),
            np.concatenate(pixel_scores),
        )

        summary.append({
            "model": model_name,
            "defect_type": "all",
            "sample_count": len(model_rows),
            "threshold": threshold,
            **metrics,
            "pixel_auroc": pixel_auroc,
        })

        print(
            f"Image AUROC: {metrics['image_auroc']:.4f}"
        )
        print(f"Pixel AUROC: {pixel_auroc:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print(
            f"FP: {metrics['fp']} | FN: {metrics['fn']}"
        )

        for defect_type in [
            "low_contrast_spot",
            "thin_scratch",
            "color_shift",
        ]:
            subset = [
                row for row in model_rows
                if row["defect_type"] in (
                    "normal", defect_type
                )
            ]

            type_metrics = calculate_metrics(
                subset, threshold
            )

            summary.append({
                "model": model_name,
                "defect_type": defect_type,
                "sample_count": len(subset),
                "threshold": threshold,
                **type_metrics,
                "pixel_auroc": "",
            })

            print(
                f"{defect_type}: "
                f"AUROC={type_metrics['image_auroc']:.4f}, "
                f"Recall={type_metrics['recall']:.4f}, "
                f"FN={type_metrics['fn']}"
            )

        del model

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    save_csv(
        RESULTS_DIR / "hard_synthetic_summary.csv",
        summary,
    )

    save_csv(
        RESULTS_DIR / "hard_synthetic_scores.csv",
        detailed,
    )

    print("\n--- TAMAMLANDI ---")
    print(
        "Sonuclar results/validation/ "
        "klasorune kaydedildi."
    )


if __name__ == "__main__":
    main()
