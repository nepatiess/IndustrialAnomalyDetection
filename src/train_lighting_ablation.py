
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
import torch

from PIL import Image, ImageEnhance
from torchvision.transforms import v2
from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]

SPLITS_PATH = (
    ROOT / "configs/splits/visa_splits_seed42.csv"
)

VISA_ROOT = ROOT / "datasets/VisA"

OUTPUT_DIR = (
    ROOT / "results/models/patchcore/candle"
)

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

SEED = 42
IMAGE_SIZE = 256
PATCHES_PER_VERSION = 32
MEMORY_BANK_SIZE = 2048

MODES = [
    "brightness",
    "contrast",
    "shadow",
]

TRANSFORM = v2.Compose([
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_shadow(image):
    pixels = np.asarray(image).astype(np.float32)

    height, width = pixels.shape[:2]

    yy, xx = np.mgrid[0:height, 0:width]

    cx = width * 0.75
    cy = height * 0.5

    sx = width * 0.25
    sy = height * 0.4

    distance = (
        ((xx - cx) / sx) ** 2
        + ((yy - cy) / sy) ** 2
    )

    shadow = np.exp(-0.5 * distance)

    factor = 1 - 0.4 * shadow

    modified = np.clip(
        pixels * factor[..., None],
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(modified)


def apply_augmentation(image, mode, index):
    if mode == "brightness":
        factor = [0.7, 1.3][index % 2]

        return ImageEnhance.Brightness(
            image
        ).enhance(factor)

    if mode == "contrast":
        factor = [0.8, 1.2][index % 2]

        return ImageEnhance.Contrast(
            image
        ).enhance(factor)

    if mode == "shadow":
        return add_shadow(image)

    raise ValueError(mode)


def load_training_images():
    with SPLITS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    paths = sorted(
        [
            VISA_ROOT / row["image"]
            for row in rows
            if row["object"] == "candle"
            and row["split"] == "train"
            and row["label"] == "normal"
        ]
    )

    if len(paths) != 720:
        raise RuntimeError(
            f"720 egitim goruntusu bekleniyor: {len(paths)}"
        )

    return paths


def create_model():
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

    model.eval()
    return model


def extract_patches(model, image, generator):
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        features = model.model.feature_extractor(tensor)

        embedding = model.model.generate_embedding(
            features
        )

    patches = embedding.permute(
        0, 2, 3, 1
    ).reshape(-1, embedding.shape[1])

    indices = torch.randperm(
        patches.shape[0],
        generator=generator,
    )[:PATCHES_PER_VERSION].to(DEVICE)

    return patches[indices].cpu()


def train_mode(mode, paths):
    print(f"\n--- {mode.upper()} ---")

    set_seed(SEED)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    model = create_model()

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    candidates = []

    for index, path in enumerate(paths):
        with Image.open(path) as source:
            original = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

        augmented = apply_augmentation(
            original, mode, index
        )

        original_patches = extract_patches(
            model, original, generator
        )

        augmented_patches = extract_patches(
            model, augmented, generator
        )

        candidates.append(original_patches)
        candidates.append(augmented_patches)

        if (index + 1) % 120 == 0:
            print(
                f"Islenen: {index + 1}/{len(paths)}"
            )

    candidate_tensor = torch.cat(
        candidates, dim=0
    )

    candidate_count = candidate_tensor.shape[0]

    sampling_ratio = (
        MEMORY_BANK_SIZE / candidate_count
    )

    model.model.embedding_store = [
        candidate_tensor.to(DEVICE)
    ]

    model.model.subsample_embedding(
        sampling_ratio=sampling_ratio
    )

    memory_bank = (
        model.model.memory_bank.detach().cpu()
    )

    elapsed = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
        if DEVICE == "cuda"
        else 0
    )

    checkpoint_path = (
        OUTPUT_DIR / f"{mode}_memory_bank.pt"
    )

    torch.save(
        {"memory_bank": memory_bank},
        checkpoint_path,
    )

    metrics = {
        "model": f"patchcore_{mode}",
        "category": "candle",
        "seed": SEED,
        "train_images": len(paths),
        "candidate_patches": candidate_count,
        "memory_bank_size": memory_bank.shape[0],
        "embedding_dimension": memory_bank.shape[1],
        "training_seconds": round(elapsed, 2),
        "peak_gpu_memory_mb": round(
            peak_memory, 2
        ),
        "augmentation": mode,
    }

    metrics_path = (
        OUTPUT_DIR / f"{mode}_training_metrics.json"
    )

    with metrics_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)

    print(f"Candidate patches: {candidate_count}")
    print(f"Memory bank: {tuple(memory_bank.shape)}")
    print(f"Sure: {elapsed:.2f} saniye")
    print(f"GPU bellek: {peak_memory:.2f} MB")
    print(f"Kaydedildi: {checkpoint_path}")

    del model

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return metrics


def main():
    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print(f"Cihaz: {DEVICE}")

    paths = load_training_images()

    all_metrics = []

    for mode in MODES:
        metrics = train_mode(mode, paths)
        all_metrics.append(metrics)

    summary_path = (
        OUTPUT_DIR / "ablation_training_summary.csv"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_metrics[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_metrics)

    print("\n--- ABLATION EGITIMI TAMAMLANDI ---")
    print(f"Ozet: {summary_path}")


if __name__ == "__main__":
    main()
