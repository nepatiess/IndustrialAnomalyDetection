
from pathlib import Path
import csv

import torch
from PIL import Image
from torchvision.transforms import v2

from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

SPLITS_PATH = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"
DATASET_ROOT = ROOT / "datasets" / "VisA"

MODEL_PATH = (
    ROOT
    / "results"
    / "models"
    / "patchcore"
    / "candle"
    / "baseline_memory_bank.pt"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_validation_image():
    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = csv.DictReader(file)

        for row in rows:
            if (
                row["object"] == "candle"
                and row["split"] == "val"
                and row["label"] == "normal"
            ):
                return DATASET_ROOT / row["image"]

    raise RuntimeError("Normal dogrulama goruntusu bulunamadi.")



def main():
    import statistics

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

    model.eval()
    model.model.memory_bank = checkpoint["memory_bank"].to(DEVICE)

    transform = v2.Compose([
        v2.Resize((256, 256)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    with SPLITS_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        paths = [
            DATASET_ROOT / row["image"]
            for row in csv.DictReader(file)
            if row["object"] == "candle"
            and row["split"] == "val"
            and row["label"] == "normal"
        ]

    scores = []

    with torch.inference_mode():
        for index, path in enumerate(paths, start=1):
            with Image.open(path) as image:
                tensor = transform(
                    image.convert("RGB")
                ).unsqueeze(0).to(DEVICE)

            prediction = model.model(tensor)
            score = prediction.pred_score.item()

            scores.append((path.name, score))

            if index % 30 == 0:
                print(f"Islenen: {index}/{len(paths)}")

    values = [score for _, score in scores]

    print("\n--- NORMAL DOGRULAMA SONUCLARI ---")
    print(f"Goruntu sayisi: {len(values)}")
    print(f"Ortalama skor: {statistics.mean(values):.4f}")
    print(f"Minimum skor: {min(values):.4f}")
    print(f"Maksimum skor: {max(values):.4f}")
    print(f"Medyan skor: {statistics.median(values):.4f}")

    output_dir = ROOT / "results" / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "candle_normal_scores.csv"

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image", "anomaly_score"])
        writer.writerows(scores)

    print(f"Skorlar kaydedildi: {output_path}")


if __name__ == "__main__":
    main()