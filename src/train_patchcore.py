
from pathlib import Path
import json
import random
import time
import argparse

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--category",
    type=str,
    choices=["candle", "capsules", "pcb1"],
    default="candle"
)

args = parser.parse_args()

CATEGORY = args.category

TRAIN_DIR = (
    ROOT / "datasets" / "prepared" / CATEGORY / "train" / "good"
)

OUTPUT_DIR = (
    ROOT / "results" / "models" / "patchcore" / CATEGORY
)

IMAGE_SIZE = 256
BATCH_SIZE = 1
MEMORY_BANK_SIZE = 2048
PATCHES_PER_IMAGE = 64
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class NormalImageDataset(Dataset):
    def __init__(self, directory):
        self.paths = sorted(directory.glob("*.JPG"))

        self.transform = v2.Compose([
            v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            return self.transform(image)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = NormalImageDataset(TRAIN_DIR)

    if len(dataset) == 0:
        raise RuntimeError(
            f"Egitim goruntusu bulunamadi: {TRAIN_DIR}"
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE)

    model.eval()

    print(f"Cihaz: {DEVICE}")
    print(f"Egitim goruntusu: {len(dataset)}")
    print(f"Memory bank hedefi: {MEMORY_BANK_SIZE}")

    start_time = time.perf_counter()
    candidate_embeddings = []

    print("Ozellik cikarimi basliyor...")

    with torch.inference_mode():
        for index, images in enumerate(loader, start=1):
            images = images.to(DEVICE)

            features = model.model.feature_extractor(images)
            embedding = model.model.generate_embedding(features)

            # [B, C, H, W] -> [Toplam Patch, C]
            embedding = embedding.permute(0, 2, 3, 1)
            embedding = embedding.reshape(-1, embedding.shape[-1])

            # Her goruntuden rastgele aday patch sec.
            count = min(PATCHES_PER_IMAGE, embedding.shape[0])

            indices = torch.randperm(
                embedding.shape[0],
                device=embedding.device,
            )[:count]

            selected = embedding[indices].cpu()
            candidate_embeddings.append(selected)

            if index % 50 == 0 or index == len(dataset):
                print(f"Islenen: {index}/{len(dataset)}")

    candidates = torch.cat(candidate_embeddings, dim=0)

    print(f"Aday patch sayisi: {len(candidates)}")
    print("Coreset secimi basliyor...")

    # Anomalib'in coreset secimi GPU'da calisabilir.
    candidates = candidates.to(DEVICE)

    model.model.embedding_store = [candidates]

    sampling_ratio = MEMORY_BANK_SIZE / len(candidates)

    model.model.subsample_embedding(
        sampling_ratio=sampling_ratio
    )

    memory_bank = model.model.memory_bank.detach().cpu()

    elapsed_seconds = time.perf_counter() - start_time

    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if DEVICE == "cuda"
        else 0
    )

    model_path = OUTPUT_DIR / "baseline_memory_bank.pt"

    torch.save(
        {
            "memory_bank": memory_bank,
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "image_size": IMAGE_SIZE,
            "training_images": len(dataset),
            "memory_bank_size": len(memory_bank),
            "seed": SEED,
        },
        model_path,
    )

    metrics = {
        "experiment": "E1_PatchCore_Baseline",
        "category": CATEGORY,
        "training_images": len(dataset),
        "candidate_patches": len(candidates),
        "memory_bank_size": len(memory_bank),
        "training_time_seconds": round(elapsed_seconds, 2),
        "peak_gpu_memory_mb": round(peak_gpu_memory_mb, 2),
        "device": DEVICE,
    }

    metrics_path = OUTPUT_DIR / "baseline_training_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n--- DENEY SONUCLARI ---")
    print(f"Memory bank: {tuple(memory_bank.shape)}")
    print(f"Sure: {elapsed_seconds:.2f} saniye")
    print(f"Peak GPU bellek: {peak_gpu_memory_mb:.2f} MB")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metrikler kaydedildi: {metrics_path}")


if __name__ == "__main__":
    main()
