
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from sklearn.metrics import roc_auc_score

from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "results" / "models"
    / "patchcore" / "candle"
    / "baseline_memory_bank.pt"
)

DATA_ROOT = (
    ROOT / "datasets"
    / "synthetic_validation" / "candle"
)

OUTPUT_DIR = ROOT / "results" / "validation"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 256


def main():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = Patchcore(
        backbone=checkpoint["backbone"],
        layers=checkpoint["layers"],
        pre_trained=True,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE)

    model.model.memory_bank = checkpoint["memory_bank"].to(DEVICE)
    model.eval()

    transform = v2.Compose([
        v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    image_paths = sorted(
        (DATA_ROOT / "images").glob("synthetic_*.png")
    )

    if len(image_paths) != 180:
        raise RuntimeError(
            f"180 goruntu bekleniyordu, {len(image_paths)} bulundu."
        )

    all_labels = []
    all_scores = []
    results = []

    print(f"Cihaz: {DEVICE}")
    print(f"Goruntu sayisi: {len(image_paths)}")

    with torch.inference_mode():
        for index, image_path in enumerate(image_paths, start=1):
            mask_path = DATA_ROOT / "masks" / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            with Image.open(image_path) as image:
                tensor = transform(
                    image.convert("RGB")
                ).unsqueeze(0).to(DEVICE)

            prediction = model.model(tensor)

            anomaly_map = (
                prediction.anomaly_map
                .squeeze()
                .detach()
                .cpu()
                .numpy()
            )

            with Image.open(mask_path) as mask_image:
                mask = np.asarray(
                    mask_image.convert("L").resize(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        Image.Resampling.NEAREST,
                    )
                ) > 0

            if anomaly_map.shape != mask.shape:
                raise RuntimeError(
                    f"Boyut uyusmazligi: "
                    f"{anomaly_map.shape} / {mask.shape}"
                )

            if not np.isfinite(anomaly_map).all():
                raise RuntimeError(
                    f"Gecersiz skor: {image_path.name}"
                )

            all_labels.append(mask.ravel())
            all_scores.append(anomaly_map.ravel())

            # Her goruntunun kendi piksel AUROC degeri.
            image_auc = roc_auc_score(
                mask.ravel().astype(np.uint8),
                anomaly_map.ravel(),
            )

            results.append((image_path.name, image_auc))

            if index % 30 == 0:
                print(f"Islenen: {index}/{len(image_paths)}")

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)

    pixel_auroc = roc_auc_score(
        labels.astype(np.uint8),
        scores,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "candle_pixel_auroc.csv"

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image", "pixel_auroc"])
        writer.writerows(results)

    print("\n--- PIXEL AUROC SONUCLARI ---")
    print(f"Goruntu sayisi: {len(image_paths)}")
    print(f"Toplam piksel: {len(labels)}")
    print(f"Pixel AUROC: {pixel_auroc:.4f}")
    print(f"Sonuclar kaydedildi: {output_path}")


if __name__ == "__main__":
    main()
