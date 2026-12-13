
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
    / "feature_layers/models"
)

REFERENCE = (
    ROOT
    / "results/improvement_experiment"
    / "feature_pooling/models"
)

CONFIGS = {
    "L1": (["layer1"], 256, 64),
    "L12": (["layer1", "layer2"], 768, 64),
    "L123": (
        ["layer1", "layer2", "layer3"],
        1792,
        64,
    ),
    "L2": (["layer2"], 512, 32),
    "L3": (["layer3"], 1024, 16),
}

PATCHES_PER_IMAGE = 64


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if DEVICE == "cuda":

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


def train(category, name):

    layers, dimension, grid_size = CONFIGS[name]

    folder = DEST / category / name
    folder.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        folder / "memory_bank.pt"
    )

    metrics_path = (
        folder / "training_metrics.json"
    )

    if checkpoint_path.exists() and metrics_path.exists():

        saved = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        metrics = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        assert saved["category"] == category
        assert saved["layers"] == layers
        assert saved["seed"] == SEED
        assert saved["feature_pooling"] is True
        assert saved["memory_bank"].shape == (
            BANK, dimension
        )
        assert torch.isfinite(
            saved["memory_bank"]
        ).all()

        assert metrics["checkpoint_sha256"] == (
            sha256(checkpoint_path)
        )

        print(
            f"{category}/{name}: "
            "ALREADY COMPLETED"
        )

        return metrics

    reset_seed()

    if DEVICE == "cuda":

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

    assert reference["feature_pooling"] is True

    assert manifest_hash == (
        reference["training_manifest_sha256"]
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=layers,
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    ).to(DEVICE).eval()

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Configuration: {name}")
    print(f"Layers: {layers}")
    print(f"Embedding dimension: {dimension}")
    print(f"Patch grid: {grid_size}x{grid_size}")
    print(f"Device: {DEVICE}")
    print("Training manifest: MATCH")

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
                model.model.feature_extractor(
                    tensor
                )
            )

            features = {
                layer: model.model.feature_pooler(
                    feature
                )
                for layer, feature in features.items()
            }

            embedding = (
                model.model.generate_embedding(
                    features
                )
            )

            assert tuple(embedding.shape) == (
                1,
                dimension,
                grid_size,
                grid_size,
            )

            embedding = (
                embedding
                .permute(0, 2, 3, 1)
                .reshape(-1, dimension)
            )

            indices = torch.randperm(
                embedding.shape[0],
                generator=generator,
            )[:PATCHES_PER_IMAGE]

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
                    f"{category}/{name}: "
                    f"{i + 1}/{len(rows)}",
                    flush=True,
                )

    pool = torch.cat(candidates).to(DEVICE)

    del candidates

    assert pool.shape == (
        len(rows) * PATCHES_PER_IMAGE,
        dimension,
    )

    assert torch.isfinite(pool).all()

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

    assert bank.shape == (BANK, dimension)
    assert torch.isfinite(bank).all()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    patch_hash = digest.hexdigest()

    # L2 and L23 have the same spatial grid.
    if name == "L2":

        assert patch_hash == (
            reference["patch_indices_sha256"]
        )

        print("L23 patch indices: MATCH")

    metrics = {
        "category": category,
        "model": f"baseline_pooled_{name}",
        "configuration": name,
        "backbone": "wide_resnet50_2",
        "layers": layers,
        "seed": SEED,
        "image_size": SIZE,
        "interpolation": "bilinear",
        "batch_size": 1,
        "num_neighbors": 9,
        "training_images": len(rows),
        "candidate_patches": len(pool),
        "memory_bank_size": len(bank),
        "embedding_dimension": dimension,
        "patch_grid": grid_size,
        "patches_per_image": PATCHES_PER_IMAGE,
        "original_patches_per_image": 64,
        "augmented_patches_per_image": 0,
        "feature_pooling": True,
        "feature_pooler": str(
            model.model.feature_pooler
        ),
        "patch_indices_sha256": patch_hash,
        "training_manifest_sha256": manifest_hash,
        "reference_checkpoint_sha256": sha256(
            reference_path
        ),
        "training_time_seconds": round(
            time.perf_counter() - start,
            4,
        ),
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
            if DEVICE == "cuda"
            else None
        ),
    }

    # Verify that the saved model supports inference.
    model.model.memory_bank = bank.to(DEVICE)

    with torch.inference_mode():

        output = model.model(tensor)

        assert output.pred_score.numel() == 1
        assert torch.isfinite(
            output.pred_score
        ).all()

        assert torch.isfinite(
            output.anomaly_map
        ).all()

        assert tuple(
            output.anomaly_map.shape[-2:]
        ) == (SIZE, SIZE)

    torch.save(
        {
            "memory_bank": bank,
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

    metrics["inference_smoke_test"] = "PASS"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))

    print(
        f"\nFEATURE LAYER TRAINING: PASS "
        f"- {category}/{name}"
    )

    del model, pool, bank, reference
    del features, embedding, tensor, output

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

    parser.add_argument(
        "--config",
        choices=list(CONFIGS) + ["all"],
        required=True,
    )

    args = parser.parse_args()

    categories = (
        list(CATEGORIES)
        if args.category == "all"
        else [args.category]
    )

    configurations = (
        list(CONFIGS)
        if args.config == "all"
        else [args.config]
    )

    results = []

    for category in categories:

        for name in configurations:

            metrics = train(category, name)

            results.append(metrics)

    summary_path = (
        DEST
        / f"summary_{args.category}_{args.config}.csv"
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

    print("\n" + "=" * 60)
    print("ALL FEATURE LAYER TRAINING RUNS: PASS")
    print(f"Completed models: {len(results)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
