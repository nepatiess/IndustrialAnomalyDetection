
from pathlib import Path
import csv
import statistics

import torch
from PIL import Image
from torchvision.transforms import v2
from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "results" / "models"
    / "patchcore" / "candle"
    / "baseline_memory_bank.pt"
)

IMAGE_DIR = (
    ROOT / "datasets"
    / "synthetic_validation"
    / "candle" / "images"
)

OUTPUT_DIR = ROOT / "results" / "validation"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
        v2.Resize((256, 256)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    paths = sorted(IMAGE_DIR.glob("synthetic_*.png"))

    if len(paths) != 180:
        raise RuntimeError(
            f"180 sentetik goruntu bekleniyordu, {len(paths)} bulundu."
        )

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

    print("\n--- SENTETIK KUSURLU SONUCLARI ---")
    print(f"Goruntu sayisi: {len(values)}")
    print(f"Ortalama skor: {statistics.mean(values):.4f}")
    print(f"Minimum skor: {min(values):.4f}")
    print(f"Maksimum skor: {max(values):.4f}")
    print(f"Medyan skor: {statistics.median(values):.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "candle_synthetic_scores.csv"

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image", "anomaly_score"])
        writer.writerows(scores)

    print(f"Skorlar kaydedildi: {output_path}")


if __name__ == "__main__":
    main()
