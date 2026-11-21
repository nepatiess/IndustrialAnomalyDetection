
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from anomalib.models import Padim


ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_SIZE = 256
BATCH_SIZE = 8
SEED = 42

TRANSFORM = v2.Compose([
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class NormalImageDataset(Dataset):
    def __init__(self, directory):
        self.paths = sorted(directory.glob("*.JPG"))

        if not self.paths:
            raise RuntimeError(
                f"Goruntu bulunamadi: {directory}"
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")

        return TRANSFORM(image)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=["candle", "capsules", "pcb1"],
        required=True,
    )

    args = parser.parse_args()
    category = args.category

    torch.manual_seed(SEED)

    train_dir = (
        ROOT / "datasets" / "prepared"
        / category / "train" / "good"
    )

    output_dir = (
        ROOT / "results" / "models"
        / "padim" / category
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = NormalImageDataset(train_dir)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = Padim(
        backbone="resnet18",
        layers=["layer1", "layer2", "layer3"],
        pre_trained=True,
        n_features=100,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE)

    model.eval()

    print(f"Kategori: {category}")
    print(f"Cihaz: {DEVICE}")
    print(f"Egitim goruntusu: {len(dataset)}")

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # PaDiM'in alt modeli, egitim modunda
    # goruntulerden ozellik toplar.
    model.model.train()

    with torch.no_grad():
        for index, batch in enumerate(loader, start=1):
            images = batch.to(DEVICE)

            model.model(images)

            processed = min(
                index * BATCH_SIZE,
                len(dataset),
            )

            if index % 10 == 0 or processed == len(dataset):
                print(
                    f"Islenen: {processed}/{len(dataset)}"
                )

    print("Istatistiksel model hesaplaniyor...")

    model.model.fit()
    model.model.eval()

    duration = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
        if DEVICE == "cuda"
        else 0.0
    )

    checkpoint_path = (
        output_dir / "padim_model.pt"
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "category": category,
            "backbone": "resnet18",
            "layers": ["layer1", "layer2", "layer3"],
            "n_features": 100,
            "image_size": IMAGE_SIZE,
        },
        checkpoint_path,
    )

    metrics = {
        "category": category,
        "model": "PaDiM",
        "training_images": len(dataset),
        "training_seconds": duration,
        "peak_gpu_memory_mb": peak_memory,
        "n_features": 100,
        "image_size": IMAGE_SIZE,
    }

    metrics_path = (
        output_dir / "training_metrics.json"
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    print("\n--- PADIM EGITIM SONUCLARI ---")
    print(f"Sure: {duration:.2f} saniye")
    print(f"Peak GPU bellek: {peak_memory:.2f} MB")
    print(f"Model: {checkpoint_path}")
    print(f"Metrikler: {metrics_path}")


if __name__ == "__main__":
    main()
