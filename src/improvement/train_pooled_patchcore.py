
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
from PIL import Image
from anomalib.models import Patchcore

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from train_controlled_patchcore import (
    ROOT,
    DEVICE,
    SEED,
    SIZE,
    BANK,
    CATEGORIES,
    RESIZE,
    TRANSFORM,
)

DEST = (
    ROOT
    / "results/improvement_experiment"
    / "feature_pooling/models"
)

LAYERS = ["layer2", "layer3"]


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if DEVICE == "cuda":

        torch.cuda.manual_seed_all(SEED)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def train(category):

    reset_seed()

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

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

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=LAYERS,
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE).eval()

    print(f"\nCategory: {category}")
    print(f"Device: {DEVICE}")
    print(f"Feature pooler: {model.model.feature_pooler}")
    print(f"Layers: {LAYERS}")

    candidates = []
    digest = hashlib.sha256()

    start = time.perf_counter()

    with torch.inference_mode():

        for i, relative_path in enumerate(rows):

            path = (
                ROOT
                / "datasets/VisA"
                / relative_path
            )

            with Image.open(path) as source:

                image = RESIZE(
                    source.convert("RGB")
                )

            tensor = (
                TRANSFORM(image)
                .unsqueeze(0)
                .to(DEVICE)
            )

            features = (
                model.model.feature_extractor(tensor)
            )

            # Match the original inference pipeline.
            features = {
                layer: model.model.feature_pooler(feature)
                for layer, feature in features.items()
            }

            embedding = (
                model.model.generate_embedding(features)
            )

            embedding = (
                embedding
                .permute(0, 2, 3, 1)
                .reshape(-1, embedding.shape[1])
            )

            assert embedding.shape == (1024, 1536)

            indices = torch.randperm(
                embedding.shape[0],
                generator=generator,
            )[:64]

            digest.update(
                indices.numpy().tobytes()
            )

            selected = embedding[
                indices.to(DEVICE)
            ]

            candidates.append(
                selected.cpu()
            )

            if (
                (i + 1) % 100 == 0
                or i + 1 == len(rows)
            ):

                print(
                    f"{category}/pooled: "
                    f"{i + 1}/{len(rows)}",
                    flush=True,
                )

    pool = torch.cat(candidates).to(DEVICE)

    assert pool.shape == (
        len(rows) * 64,
        1536,
    )

    del candidates

    # Preserve the original coreset RNG protocol.
    reset_seed()

    model.model.embedding_store = [pool]

    model.model.subsample_embedding(
        sampling_ratio=BANK / len(pool)
    )

    bank = (
        model.model.memory_bank
        .detach()
        .cpu()
    )

    assert bank.shape == (BANK, 1536)
    assert torch.isfinite(bank).all()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    metrics = {
        "category": category,
        "model": "baseline_pooled",
        "seed": SEED,
        "image_size": SIZE,
        "interpolation": "bilinear",
        "batch_size": 1,
        "training_images": len(rows),
        "candidate_patches": len(pool),
        "memory_bank_size": len(bank),
        "embedding_dimension": bank.shape[1],
        "original_patches_per_image": 64,
        "augmented_patches_per_image": 0,
        "feature_pooling": True,
        "feature_pooler": str(
            model.model.feature_pooler
        ),
        "patch_indices_sha256": digest.hexdigest(),
        "training_manifest_sha256": hashlib.sha256(
            "\n".join(rows).encode()
        ).hexdigest(),
        "training_time_seconds": round(
            time.perf_counter() - start, 4
        ),
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
            if DEVICE == "cuda"
            else None
        ),
    }

    # Verify that the training images and sampled
    # patch positions match the original baseline.
    reference_path = (
        ROOT
        / "results/controlled_experiment/models"
        / category
        / "baseline_memory_bank.pt"
    )

    reference = torch.load(
        reference_path,
        map_location="cpu",
        weights_only=True,
    )

    for key in (
        "training_manifest_sha256",
        "patch_indices_sha256",
    ):

        assert metrics[key] == reference[key], (
            f"Reference mismatch: {key}"
        )

    print("\nTraining manifest: MATCH")
    print("Patch sampling indices: MATCH")

    reference_bank = reference["memory_bank"]

    assert reference_bank.shape == bank.shape

    metrics["bank_exactly_equal_to_reference"] = (
        torch.equal(reference_bank, bank)
    )

    folder = DEST / category
    folder.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        folder / "baseline_pooled_memory_bank.pt"
    )

    torch.save(
        {
            "memory_bank": bank,
            "backbone": "wide_resnet50_2",
            "layers": LAYERS,
            **metrics,
        },
        checkpoint_path,
    )

    (
        folder / "training_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))
    print(f"\nPOOLED TRAINING: PASS - {category}")
    print(f"Checkpoint: {checkpoint_path}")

    del model, pool, bank, reference

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":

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

    for category in categories:
        train(category)

    print("\nALL REQUESTED TRAINING RUNS: PASS")
