
from pathlib import Path
import json
import random
import time
import argparse

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, DataLoader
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

ORIGINAL_PATCHES = 32
AUGMENTED_PATCHES = 32

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRANSFORM_NAMES = [
    "brightness_07",
    "brightness_13",
    "contrast_08",
    "contrast_12",
    "local_shadow",
]


def add_shadow(image):
    pixels = np.asarray(image).astype(np.float32)

    height, width = pixels.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]

    center_x = width * 0.75
    center_y = height * 0.5

    sigma_x = width * 0.25
    sigma_y = height * 0.4

    distance = (
        ((xx - center_x) / sigma_x) ** 2
        + ((yy - center_y) / sigma_y) ** 2
    )

    shadow = np.exp(-0.5 * distance)
    factor = 1.0 - 0.4 * shadow

    result = pixels * factor[..., None]

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )


def apply_lighting(image, transform_name):
    if transform_name == "brightness_07":
        return ImageEnhance.Brightness(image).enhance(0.7)

    if transform_name == "brightness_13":
        return ImageEnhance.Brightness(image).enhance(1.3)

    if transform_name == "contrast_08":
        return ImageEnhance.Contrast(image).enhance(0.8)

    if transform_name == "contrast_12":
        return ImageEnhance.Contrast(image).enhance(1.2)

    if transform_name == "local_shadow":
        return add_shadow(image)

    raise ValueError(f"Bilinmeyen donusum: {transform_name}")


class LightingImageDataset(Dataset):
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
        with Image.open(self.paths[index]) as source:
            original = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

        transform_name = TRANSFORM_NAMES[
            index % len(TRANSFORM_NAMES)
        ]

        augmented = apply_lighting(
            original, transform_name
        )

        return (
            self.transform(original),
            self.transform(augmented),
        )


def extract_patches(model, image):
    features = model.model.feature_extractor(image)

    embedding = model.model.generate_embedding(features)

    embedding = embedding.permute(0, 2, 3, 1)
    embedding = embedding.reshape(
        -1, embedding.shape[-1]
    )

    return embedding


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = LightingImageDataset(TRAIN_DIR)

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
    print("Orijinal patch/goruntu:", ORIGINAL_PATCHES)
    print("Donusturulmus patch/goruntu:", AUGMENTED_PATCHES)

    start_time = time.perf_counter()
    candidate_embeddings = []

    print("Ozellik cikarimi basliyor...")

    with torch.inference_mode():
        for index, (original, augmented) in enumerate(
            loader, start=1
        ):
            original = original.to(DEVICE)
            augmented = augmented.to(DEVICE)

            original_embeddings = extract_patches(
                model, original
            )

            augmented_embeddings = extract_patches(
                model, augmented
            )

            original_indices = torch.randperm(
                original_embeddings.shape[0],
                device=DEVICE,
            )[:ORIGINAL_PATCHES]

            augmented_indices = torch.randperm(
                augmented_embeddings.shape[0],
                device=DEVICE,
            )[:AUGMENTED_PATCHES]

            selected_original = (
                original_embeddings[original_indices].cpu()
            )

            selected_augmented = (
                augmented_embeddings[augmented_indices].cpu()
            )

            candidate_embeddings.append(
                torch.cat(
                    [selected_original, selected_augmented],
                    dim=0,
                )
            )

            if index % 50 == 0 or index == len(dataset):
                print(f"Islenen: {index}/{len(dataset)}")

    candidates = torch.cat(
        candidate_embeddings, dim=0
    )

    expected_candidates = len(dataset) * (
        ORIGINAL_PATCHES + AUGMENTED_PATCHES
    )

    if len(candidates) != expected_candidates:
        raise RuntimeError(
            "Aday patch sayisi beklenen degerden farkli."
        )

    print(f"Aday patch sayisi: {len(candidates)}")
    print("Coreset secimi basliyor...")

    candidates = candidates.to(DEVICE)

    model.model.embedding_store = [candidates]

    sampling_ratio = (
        MEMORY_BANK_SIZE / len(candidates)
    )

    model.model.subsample_embedding(
        sampling_ratio=sampling_ratio
    )

    memory_bank = (
        model.model.memory_bank.detach().cpu()
    )

    if len(memory_bank) != MEMORY_BANK_SIZE:
        raise RuntimeError(
            f"Memory bank boyutu: {len(memory_bank)}"
        )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
        if DEVICE == "cuda"
        else 0
    )

    model_path = (
        OUTPUT_DIR / "lighting_memory_bank.pt"
    )

    torch.save(
        {
            "memory_bank": memory_bank,
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "image_size": IMAGE_SIZE,
            "training_images": len(dataset),
            "memory_bank_size": len(memory_bank),
            "seed": SEED,
            "original_patches_per_image": ORIGINAL_PATCHES,
            "augmented_patches_per_image": AUGMENTED_PATCHES,
            "lighting_transforms": TRANSFORM_NAMES,
        },
        model_path,
    )

    metrics = {
        "experiment": "E2_PatchCore_Lighting",
        "category": CATEGORY,
        "training_images": len(dataset),
        "candidate_patches": len(candidates),
        "memory_bank_size": len(memory_bank),
        "original_patches_per_image": ORIGINAL_PATCHES,
        "augmented_patches_per_image": AUGMENTED_PATCHES,
        "lighting_transforms": TRANSFORM_NAMES,
        "training_time_seconds": round(
            elapsed_seconds, 2
        ),
        "peak_gpu_memory_mb": round(
            peak_gpu_memory_mb, 2
        ),
        "device": DEVICE,
    }

    metrics_path = (
        OUTPUT_DIR / "lighting_training_metrics.json"
    )

    with metrics_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n--- AYDINLATMA DENEY SONUCLARI ---")
    print(f"Memory bank: {tuple(memory_bank.shape)}")
    print(f"Aday patch: {len(candidates)}")
    print(f"Sure: {elapsed_seconds:.2f} saniye")
    print(f"Peak GPU bellek: {peak_gpu_memory_mb:.2f} MB")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metrikler kaydedildi: {metrics_path}")


if __name__ == "__main__":
    main()
