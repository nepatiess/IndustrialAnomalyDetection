
import argparse
import csv
import gc
import hashlib
import json
import time
from collections import Counter

import pandas as pd
import torch
from PIL import Image
from anomalib.models import Patchcore

from train_pooled_patchcore import (
    ROOT,
    DEVICE,
    SEED,
    SIZE,
    BANK,
    CATEGORIES,
    RESIZE,
    TRANSFORM,
    LAYERS,
    reset_seed,
)

from train_controlled_patchcore import (
    augment,
    LIGHTING,
)


BASE = ROOT / "results/improvement_experiment"

DEST = BASE / "pooled_lighting/models"

REFERENCE = BASE / "feature_pooling/models"

OLD_MODELS = (
    ROOT / "results/controlled_experiment/models"
)


def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def embed(model, image):

    tensor = (
        TRANSFORM(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    features = model.model.feature_extractor(
        tensor
    )

    # Match the inference feature pipeline.
    features = {
        layer: model.model.feature_pooler(feature)
        for layer, feature in features.items()
    }

    embedding = model.model.generate_embedding(
        features
    )

    embedding = (
        embedding
        .permute(0, 2, 3, 1)
        .reshape(-1, embedding.shape[1])
    )

    assert embedding.shape == (1024, 1536)
    assert torch.isfinite(embedding).all()

    return embedding


def load_training_images(category):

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


def verify_references(category, metrics, bank):

    references = {
        "original_baseline": (
            OLD_MODELS
            / category
            / "baseline_memory_bank.pt"
        ),
        "original_lighting": (
            OLD_MODELS
            / category
            / "lighting_memory_bank.pt"
        ),
        "pooled_baseline": (
            REFERENCE
            / category
            / "baseline_pooled_memory_bank.pt"
        ),
    }

    audit = {}

    for name, path in references.items():

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["category"] == category
        assert checkpoint["seed"] == SEED
        assert checkpoint["image_size"] == SIZE
        assert checkpoint["layers"] == LAYERS

        for key in (
            "training_manifest_sha256",
            "patch_indices_sha256",
        ):

            assert metrics[key] == checkpoint[key], (
                f"{name}: {key} mismatch"
            )

        reference_bank = checkpoint["memory_bank"]

        assert reference_bank.shape == bank.shape

        if name == "pooled_baseline":

            assert checkpoint["feature_pooling"] is True

            assert (
                checkpoint["feature_pooler"]
                == metrics["feature_pooler"]
            )

        audit[name] = {
            "training_manifest": "MATCH",
            "patch_sampling_indices": "MATCH",
            "memory_bank_shape": "MATCH",
            "checkpoint_sha256": sha256(path),
            "bank_exactly_equal": torch.equal(
                reference_bank, bank
            ),
        }

        print(
            f"{name}: "
            "manifest, patch indices and shape MATCH"
        )

        del checkpoint, reference_bank

    return audit


def train(category):

    reset_seed()

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    rows = load_training_images(category)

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

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Device: {DEVICE}")
    print(f"Training images: {len(rows)}")
    print(f"Feature pooler: {model.model.feature_pooler}")
    print("=" * 60)

    candidates = []
    digest = hashlib.sha256()
    augmentation_counts = Counter()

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

            original = embed(model, image)

            indices = torch.randperm(
                original.shape[0],
                generator=generator,
            )[:64]

            digest.update(
                indices.numpy().tobytes()
            )

            idx = indices.to(DEVICE)

            # Preserve the original lighting protocol.
            modified_image = augment(
                image,
                "lighting",
                i,
            )

            augmentation_name = (
                LIGHTING[i % len(LIGHTING)]
            )

            augmentation_counts[
                augmentation_name
            ] += 1

            modified = embed(
                model,
                modified_image,
            )

            assert modified.shape == original.shape

            selected = torch.cat([
                original[idx[:32]],
                modified[idx[32:]],
            ])

            assert selected.shape == (64, 1536)

            candidates.append(
                selected.cpu()
            )

            if (
                (i + 1) % 100 == 0
                or i + 1 == len(rows)
            ):

                print(
                    f"{category}/pooled_lighting: "
                    f"{i + 1}/{len(rows)}",
                    flush=True,
                )

    pool = torch.cat(candidates).to(DEVICE)

    assert pool.shape == (
        len(rows) * 64,
        1536,
    )

    del candidates

    print("\nCreating coreset...")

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
        "model": "lighting_pooled",
        "backbone": "wide_resnet50_2",
        "layers": LAYERS,
        "seed": SEED,
        "image_size": SIZE,
        "interpolation": "bilinear",
        "batch_size": 1,
        "num_neighbors": 9,
        "training_images": len(rows),
        "candidate_patches": len(pool),
        "memory_bank_size": len(bank),
        "embedding_dimension": bank.shape[1],
        "patch_grid": 32,
        "patches_per_image": 64,
        "original_patches_per_image": 32,
        "augmented_patches_per_image": 32,
        "original_candidate_patches": len(rows) * 32,
        "augmented_candidate_patches": len(rows) * 32,
        "feature_pooling": True,
        "feature_pooler": str(
            model.model.feature_pooler
        ),
        "augmentation_counts": dict(
            augmentation_counts
        ),
        "patch_indices_sha256": digest.hexdigest(),
        "training_manifest_sha256": hashlib.sha256(
            "\n".join(rows).encode()
        ).hexdigest(),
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
        "device": DEVICE,
    }

    assert sum(
        augmentation_counts.values()
    ) == len(rows)

    assert (
        metrics["original_candidate_patches"]
        + metrics["augmented_candidate_patches"]
        == len(pool)
    )

    metrics["reference_audit"] = verify_references(
        category,
        metrics,
        bank,
    )

    # Inference smoke test using a training image.
    with Image.open(
        ROOT / "datasets/VisA" / rows[0]
    ) as source:

        image = RESIZE(
            source.convert("RGB")
        )

    tensor = (
        TRANSFORM(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():

        output = model.model(tensor)

        assert torch.isfinite(
            output.pred_score
        ).all()

        assert torch.isfinite(
            output.anomaly_map
        ).all()

        assert output.anomaly_map.shape[-2:] == (
            SIZE,
            SIZE,
        )

    metrics["inference_smoke_test"] = "PASS"

    folder = DEST / category

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        folder / "lighting_pooled_memory_bank.pt"
    )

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

    (
        folder / "training_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))

    print(
        f"\nPOOLED LIGHTING TRAINING: PASS - {category}"
    )

    print(f"Checkpoint: {checkpoint_path}")

    del model, pool, bank
    del original, modified, selected
    del tensor, output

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

    results = []

    for category in categories:

        results.append(
            train(category)
        )

    summary_path = (
        DEST / f"summary_{args.category}.csv"
    )

    pd.DataFrame(results).to_csv(
        summary_path,
        index=False,
    )

    print("\nALL POOLED LIGHTING TRAINING RUNS: PASS")
    print(f"Models: {len(results)}")
    print(f"Summary: {summary_path}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
