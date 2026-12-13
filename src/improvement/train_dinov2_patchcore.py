
import sys
import argparse
import csv
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import timm

from PIL import Image
from torchvision import transforms
from anomalib.models.components import KCenterGreedy

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from controlled_common import ROOT, DEVICE

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"

SEED = 42
SIZE = 252
DIMENSION = 384
GRID_SIZE = 18
BANK_SIZE = 2048
PATCHES_PER_IMAGE = 64

CATEGORIES = {
    "candle": 720,
    "capsules": 433,
    "pcb1": 723,
}

DEST = (
    ROOT
    / "results/improvement_experiment"
    / "dinov2/models"
)

REFERENCE = (
    ROOT
    / "results/improvement_experiment"
    / "feature_pooling/models"
)


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def sha256(path):

    with path.open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def training_images(category):

    split_path = (
        ROOT
        / "configs/splits/visa_splits_seed42.csv"
    )

    with split_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        rows = sorted(
            row["image"]
            for row in csv.DictReader(f)
            if row["object"] == category
            and row["split"] == "train"
            and row["label"] == "normal"
        )

    assert len(rows) == CATEGORIES[category]
    assert len(set(rows)) == len(rows)

    return rows


def create_backbone():

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        img_size=SIZE,
        num_classes=0,
    ).to(DEVICE).eval()

    model.requires_grad_(False)

    assert model.embed_dim == DIMENSION
    assert model.num_prefix_tokens == 1

    assert tuple(
        model.patch_embed.grid_size
    ) == (GRID_SIZE, GRID_SIZE)

    data_config = (
        timm.data.resolve_model_data_config(model)
    )

    transform = transforms.Compose([
        transforms.Resize(
            (SIZE, SIZE),
            interpolation=(
                transforms.InterpolationMode.BICUBIC
            ),
            antialias=True,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=data_config["mean"],
            std=data_config["std"],
        ),
    ])

    return model, transform, data_config


def extract_features(model, tensor):

    tokens = model.forward_features(tensor)

    assert tuple(tokens.shape) == (
        1, 325, DIMENSION
    )

    cls_token = tokens[:, 0, :]

    patches = tokens[
        :, model.num_prefix_tokens:, :
    ].squeeze(0)

    assert patches.shape == (324, DIMENSION)
    assert cls_token.shape == (1, DIMENSION)

    assert torch.isfinite(patches).all()
    assert torch.isfinite(cls_token).all()

    return patches, cls_token


def train(category):

    reset_seed()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    rows = training_images(category)

    manifest_hash = hashlib.sha256(
        "\n".join(rows).encode()
    ).hexdigest()

    reference_path = (
        REFERENCE
        / category
        / "baseline_pooled_memory_bank.pt"
    )

    reference = torch.load(
        reference_path,
        map_location="cpu",
        weights_only=True,
    )

    assert manifest_hash == (
        reference["training_manifest_sha256"]
    )

    del reference

    model, transform, data_config = (
        create_backbone()
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    candidates = []
    global_features = []

    patch_digest = hashlib.sha256()

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Backbone: {MODEL_NAME}")
    print(f"Training images: {len(rows)}")
    print(f"Device: {DEVICE}")
    print("Training manifest: MATCH")

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        for i, relative_path in enumerate(rows, 1):

            path = (
                ROOT
                / "datasets/VisA"
                / relative_path
            )

            with Image.open(path) as image:

                tensor = (
                    transform(image.convert("RGB"))
                    .unsqueeze(0)
                    .to(DEVICE)
                )

            patches, cls_token = extract_features(
                model, tensor
            )

            indices = torch.randperm(
                len(patches),
                generator=generator,
            )[:PATCHES_PER_IMAGE]

            patch_digest.update(
                indices.numpy().tobytes()
            )

            selected = patches[
                indices.to(DEVICE)
            ]

            candidates.append(
                selected.cpu()
            )

            global_features.append(
                cls_token.cpu()
            )

            if i % 100 == 0 or i == len(rows):

                print(
                    f"{category}: {i}/{len(rows)}",
                    flush=True,
                )

    pool = torch.cat(candidates).to(DEVICE)

    global_bank = torch.cat(
        global_features
    ).contiguous()

    del candidates, global_features

    assert pool.shape == (
        len(rows) * PATCHES_PER_IMAGE,
        DIMENSION,
    )

    assert global_bank.shape == (
        len(rows),
        DIMENSION,
    )

    assert torch.isfinite(pool).all()
    assert torch.isfinite(global_bank).all()

    reset_seed()

    print("\nCreating coreset...")

    with torch.no_grad():

        sampler = KCenterGreedy(
            embedding=pool,
            sampling_ratio=BANK_SIZE / len(pool),
        )

        bank = (
            sampler.sample_coreset()
            .detach()
            .cpu()
            .contiguous()
        )

    assert bank.shape == (
        BANK_SIZE,
        DIMENSION,
    )

    assert torch.isfinite(bank).all()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
        if torch.cuda.is_available()
        else None
    )

    # Nearest-neighbor inference smoke test.
    with torch.inference_mode():

        distances = torch.cdist(
            patches.unsqueeze(0),
            bank.to(DEVICE).unsqueeze(0),
        )

        patch_scores = (
            distances.min(dim=-1).values
        )

        assert patch_scores.shape == (1, 324)
        assert torch.isfinite(patch_scores).all()

        anomaly_map = patch_scores.reshape(
            1, 1, GRID_SIZE, GRID_SIZE
        )

        assert anomaly_map.shape == (
            1, 1, 18, 18
        )

    metrics = {
        "category": category,
        "model": "dinov2_patchcore",
        "backbone": MODEL_NAME,
        "seed": SEED,
        "image_size": SIZE,
        "patch_size": 14,
        "patch_grid": GRID_SIZE,
        "embedding_dimension": DIMENSION,
        "training_images": len(rows),
        "candidate_patches": len(pool),
        "memory_bank_size": len(bank),
        "global_memory_bank_size": len(global_bank),
        "patches_per_image": PATCHES_PER_IMAGE,
        "feature_pooling": False,
        "feature_normalization": "none",
        "distance_metric": "euclidean",
        "interpolation": "bicubic",
        "mean": list(data_config["mean"]),
        "std": list(data_config["std"]),
        "training_manifest_sha256": manifest_hash,
        "patch_indices_sha256": (
            patch_digest.hexdigest()
        ),
        "training_time_seconds": round(
            training_time, 4
        ),
        "peak_gpu_memory_mib": peak_memory,
        "batch_size": 1,
        "torch_version": str(torch.__version__),
        "timm_version": str(timm.__version__),
        "inference_smoke_test": "PASS",
    }

    folder = DEST / category

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        folder / "dinov2_memory_bank.pt"
    )

    torch.save(
        {
            "memory_bank": bank,
            "global_memory_bank": global_bank,
            **metrics,
        },
        checkpoint_path,
    )

    metrics["checkpoint_sha256"] = sha256(
        checkpoint_path
    )

    metrics["checkpoint_size_mib"] = (
        checkpoint_path.stat().st_size
        / 1024**2
    )

    (
        folder / "training_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))

    print(
        f"\nDINOV2 TRAINING: PASS - {category}"
    )

    del model, pool, sampler
    del bank, global_bank
    del tensor, patches, cls_token
    del distances, patch_scores, anomaly_map

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=list(CATEGORIES) + ["all"],
        required=True,
    )

    args = parser.parse_args()

    categories = (
        list(CATEGORIES)
        if args.category == "all"
        else [args.category]
    )

    results = [
        train(category)
        for category in categories
    ]

    summary_path = (
        DEST / f"summary_{args.category}.csv"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nALL DINOV2 TRAINING RUNS: PASS")
    print(f"Models: {len(results)}")
    print(f"Summary: {summary_path}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
