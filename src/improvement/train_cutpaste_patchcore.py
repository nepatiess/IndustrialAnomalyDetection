
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)

from anomalib.models.components import KCenterGreedy

from train_cutpaste import TRANSFORM


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/VisA"

SPLIT = ROOT / "configs/splits/visa_splits_seed42.csv"

BASE = ROOT / "results/improvement_experiment/cutpaste"

DEST = BASE / "patchcore/models"

SEED = 42
SIZE = 256
BANK_SIZE = 2048
PATCHES_PER_IMAGE = 64
DIMENSION = 384
GRID_SIZE = 32

DEVICE = torch.device("cuda")

CATEGORIES = {
    "candle": 720,
    "capsules": 433,
    "pcb1": 723,
}

CONFIGURATIONS = (
    "imagenet_control",
    "cutpaste_v1",
    "cutpaste_v2",
)


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def training_images(category):

    df = pd.read_csv(SPLIT)

    rows = df[
        (df.object == category)
        & (df.split == "train")
        & (df.label == "normal")
    ].sort_values("image")

    images = rows.image.tolist()

    assert len(images) == CATEGORIES[category]

    assert len(images) == len(set(images))

    for relative_path in images:

        assert (
            DATASET / relative_path
        ).is_file()

    return images


def create_backbone(category, configuration):

    reset_seed()

    if configuration == "imagenet_control":

        model = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        source_hash = None

        source_epochs = 0

    else:

        folder = (
            "training"
            if configuration == "cutpaste_v1"
            else "training_v2"
        )

        checkpoint_path = (
            BASE
            / folder
            / category
            / "cutpaste_resnet18.pt"
        )

        audit_path = (
            checkpoint_path.parent
            / "training_audit.json"
        )

        audit = json.loads(
            audit_path.read_text(
                encoding="utf-8"
            )
        )

        source_hash = sha256(checkpoint_path)

        assert audit["status"] == "PASS"

        assert audit["category"] == category

        assert audit["training_only"] is True

        assert audit["official_test_used"] is False

        assert (
            audit["checkpoint_sha256"]
            == source_hash
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["epochs"] == 5

        assert (
            checkpoint["config"]["category"]
            == category
        )

        assert checkpoint["config"]["seed"] == SEED

        assert (
            checkpoint["config"]["backbone"]
            == "resnet18"
        )

        assert (
            checkpoint["config"]["image_size"]
            == SIZE
        )

        assert checkpoint["class_names"] == [
            "normal",
            "cutpaste",
            "scar",
        ]

        source_epochs = checkpoint["epochs"]

        model = resnet18(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            3,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        del checkpoint

    model.fc = nn.Identity()

    model = model.to(DEVICE).eval()

    model.requires_grad_(False)

    return model, source_hash, source_epochs


def preprocess(image_path):

    with Image.open(image_path) as im:

        image = im.convert("RGB").resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )

    return TRANSFORM(image).unsqueeze(0).to(
        DEVICE
    )


@torch.inference_mode()
def extract_features(model, tensor):

    x = model.conv1(tensor)

    x = model.bn1(x)

    x = model.relu(x)

    x = model.maxpool(x)

    x = model.layer1(x)

    layer2 = model.layer2(x)

    layer3 = model.layer3(layer2)

    assert layer2.shape == (
        1, 128, 32, 32
    )

    assert layer3.shape == (
        1, 256, 16, 16
    )

    layer2 = F.avg_pool2d(
        layer2,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    layer3 = F.avg_pool2d(
        layer3,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    layer3 = F.interpolate(
        layer3,
        size=layer2.shape[-2:],
        mode="nearest",
    )

    embedding = torch.cat(
        [layer2, layer3],
        dim=1,
    )

    patches = embedding.permute(
        0, 2, 3, 1
    ).reshape(
        -1, DIMENSION
    )

    assert patches.shape == (
        GRID_SIZE ** 2,
        DIMENSION,
    )

    assert torch.isfinite(patches).all()

    return patches


def train(category, configuration):

    reset_seed()

    images = training_images(category)

    folder = DEST / category / configuration

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        folder / "memory_bank.pt"
    )

    if output_path.exists():

        raise FileExistsError(
            f"Existing model preserved: {output_path}"
        )

    manifest_hash = hashlib.sha256(
        "\n".join(images).encode("utf-8")
    ).hexdigest()

    split_hash = sha256(SPLIT)

    model, source_hash, source_epochs = (
        create_backbone(
            category,
            configuration,
        )
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    patch_digest = hashlib.sha256()

    candidates = []

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Configuration: {configuration}")
    print(f"Training images: {len(images)}")
    print("=" * 60)

    with torch.inference_mode():

        for index, relative_path in enumerate(
            images, 1
        ):

            tensor = preprocess(
                DATASET / relative_path
            )

            patches = extract_features(
                model,
                tensor,
            )

            indices = torch.randperm(
                GRID_SIZE ** 2,
                generator=generator,
            )[:PATCHES_PER_IMAGE]

            patch_digest.update(
                indices.numpy().tobytes()
            )

            selected = patches[
                indices.to(DEVICE)
            ].cpu()

            candidates.append(selected)

            if (
                index % 100 == 0
                or index == len(images)
            ):

                print(
                    f"Images: {index}/{len(images)}",
                    flush=True,
                )

    pool = torch.cat(
        candidates,
        dim=0,
    ).to(DEVICE)

    del candidates

    assert pool.shape == (
        len(images) * PATCHES_PER_IMAGE,
        DIMENSION,
    )

    candidate_count = len(pool)

    print(
        f"Candidate patches: {candidate_count}"
    )

    print("Creating memory bank...")

    reset_seed()

    coreset = KCenterGreedy(
        embedding=pool,
        sampling_ratio=(
            BANK_SIZE / candidate_count
        ),
    )

    bank = coreset.sample_coreset()

    bank = bank.detach().cpu().contiguous()

    assert bank.shape == (
        BANK_SIZE,
        DIMENSION,
    )

    assert torch.isfinite(bank).all()

    del coreset
    del pool

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - started
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    # Verify that the resulting bank
    # supports anomaly-map generation.

    with torch.inference_mode():

        sample = preprocess(
            DATASET / images[0]
        )

        patches = extract_features(
            model,
            sample,
        )

        distances = torch.cdist(
            patches,
            bank.to(DEVICE),
        )

        scores = distances.min(
            dim=1
        ).values

        anomaly_map = scores.reshape(
            GRID_SIZE,
            GRID_SIZE,
        )

        assert torch.isfinite(
            anomaly_map
        ).all()

        assert anomaly_map.shape == (
            GRID_SIZE,
            GRID_SIZE,
        )

    metrics = {
        "category": category,
        "configuration": configuration,
        "backbone": "resnet18",
        "layers": ["layer2", "layer3"],
        "seed": SEED,
        "image_size": SIZE,
        "interpolation": "bilinear",
        "grid_size": GRID_SIZE,
        "embedding_dimension": DIMENSION,
        "feature_pooling": True,
        "feature_pooler": "AvgPool2d(3,1,1)",
        "feature_upsampling": "nearest",
        "distance": "euclidean",
        "batch_size": 1,
        "training_images": len(images),
        "patches_per_image": PATCHES_PER_IMAGE,
        "candidate_patches": candidate_count,
        "memory_bank_size": BANK_SIZE,
        "source_training_epochs": source_epochs,
        "source_checkpoint_sha256": source_hash,
        "training_manifest_sha256": manifest_hash,
        "split_sha256": split_hash,
        "patch_indices_sha256": (
            patch_digest.hexdigest()
        ),
        "training_time_seconds": elapsed,
        "peak_gpu_memory_mib": peak_memory,
        "training_only": True,
        "official_test_used": False,
        "smoke_test": "PASS",
        "status": "PASS",
    }

    temporary = output_path.with_suffix(
        ".tmp"
    )

    torch.save(
        {
            "memory_bank": bank,
            **metrics,
        },
        temporary,
    )

    temporary.replace(output_path)

    metrics["checkpoint_sha256"] = sha256(
        output_path
    )

    metrics["checkpoint_size_mib"] = (
        output_path.stat().st_size
        / 1024**2
    )

    (
        folder / "training_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))

    print("PATCHCORE TRAINING: PASS")

    del model
    del bank

    gc.collect()

    torch.cuda.empty_cache()

    return metrics


def verify_comparison(results):

    df = pd.DataFrame(results)

    for category, group in df.groupby(
        "category"
    ):

        assert (
            group.training_manifest_sha256.nunique()
            == 1
        )

        assert (
            group.patch_indices_sha256.nunique()
            == 1
        )

        assert (
            group.memory_bank_size.nunique()
            == 1
        )

        assert (
            group.embedding_dimension.nunique()
            == 1
        )

        print(
            f"{category}: COMPARISON INTEGRITY PASS"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=["all", *CATEGORIES],
        default="all",
    )

    parser.add_argument(
        "--configuration",
        choices=["all", *CONFIGURATIONS],
        default="all",
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()

    torch.set_num_threads(2)

    torch.set_num_interop_threads(1)

    categories = (
        list(CATEGORIES)
        if args.category == "all"
        else [args.category]
    )

    configurations = (
        list(CONFIGURATIONS)
        if args.configuration == "all"
        else [args.configuration]
    )

    results = []

    for category in categories:

        for configuration in configurations:

            if (
                configuration == "cutpaste_v1"
                and category != "capsules"
            ):

                continue

            metrics = train(
                category,
                configuration,
            )

            results.append(metrics)

    assert results

    verify_comparison(results)

    pd.DataFrame(results).to_csv(
        DEST / (
            f"summary_{args.category}_"
            f"{args.configuration}.csv"
        ),
        index=False,
    )

    print("\nALL REQUESTED MODELS: PASS")


if __name__ == "__main__":
    main()
