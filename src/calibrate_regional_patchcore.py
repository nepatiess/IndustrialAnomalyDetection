
import hashlib
import json
import csv

import numpy as np
import pandas as pd
import torch

from controlled_common import (
    ROOT,
    OUT,
    ModelConfig,
    get_model_configs,
    load_model,
    load_validation_samples,
    predict
)

BASE = OUT / "regional_exploratory"

CHECKPOINT = (
    BASE / "models/pcb1/regional_memory_bank.pt"
)

METRICS = (
    BASE / "models/pcb1/regional_training_metrics.json"
)

DEST = BASE / "calibration"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metrics = json.loads(
        METRICS.read_text(encoding="utf-8")
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    assert sha256(CHECKPOINT) == metrics["checkpoint_sha256"]

    expected = {
        "category": "pcb1",
        "model": "regional",
        "seed": 42,
        "image_size": 256,
        "interpolation": "bilinear",
        "training_images": 723,
        "candidate_patches": 46272,
        "memory_bank_size": 2048,
        "embedding_dimension": 1536,
        "original_patches_per_image": 64,
        "augmented_patches_per_image": 0,
        "selection": "roi_filtered_full_grid_permutation",
        "roi_coverage_threshold": 0.25
    }

    for key, value in expected.items():
        assert checkpoint[key] == value, key
        assert metrics[key] == value, key

    assert checkpoint["roi_code_sha256"] == sha256(
        ROOT / "src/inspect_regional_patches.py"
    )

    bank = checkpoint["memory_bank"]

    assert bank.shape == (2048, 1536)
    assert torch.isfinite(bank).all()

    baseline = next(
        c for c in get_model_configs()
        if c.category == "pcb1"
        and c.model == "baseline"
        and c.seed == 42
    )

    baseline_checkpoint = torch.load(
        baseline.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    with (
        ROOT / "configs/splits/visa_splits_seed42.csv"
    ).open(encoding="utf-8-sig", newline="") as f:
        train_rows = sorted(
            r["image"]
            for r in csv.DictReader(f)
            if r["object"] == "pcb1"
            and r["split"] == "train"
            and r["label"] == "normal"
        )

    assert len(train_rows) == len(set(train_rows)) == 723

    manifest_hash = hashlib.sha256(
        "\n".join(train_rows).encode()
    ).hexdigest()

    assert checkpoint["training_manifest_sha256"] == manifest_hash
    assert baseline_checkpoint["training_manifest_sha256"] == manifest_hash

    assert checkpoint["patch_indices_sha256"] != (
        baseline_checkpoint["patch_indices_sha256"]
    )

    assert not torch.equal(
        bank,
        baseline_checkpoint["memory_bank"]
    )

    print("CHECKPOINT INTEGRITY: PASS")

    config = ModelConfig(
        category="pcb1",
        model="regional",
        seed=42,
        image_size=256,
        checkpoint=CHECKPOINT,
        bank_size=2048
    )

    model = load_model(config)

    samples = load_validation_samples("pcb1")

    assert len(samples) == 181
    assert all(s["label"] == 0 for s in samples)

    assert not (
        set(train_rows)
        & {s["filename"] for s in samples}
    )

    records = []

    for i, sample in enumerate(samples):
        score, amap = predict(
            model,
            sample["image_path"],
            config.image_size
        )

        records.append({
            "model_id": config.model_id,
            "category": config.category,
            "model": config.model,
            "seed": config.seed,
            "image": sample["filename"],
            "label": 0,
            "anomaly_score": score
        })

        if (i + 1) % 50 == 0 or i + 1 == len(samples):
            print(
                f"Validation: {i + 1}/{len(samples)}",
                flush=True
            )

    df = pd.DataFrame(records)

    scores = df["anomaly_score"].to_numpy()

    assert np.isfinite(scores).all()

    threshold = float(
        np.percentile(scores, 95, method="linear")
    )

    df["threshold"] = threshold

    df["prediction"] = (
        df["anomaly_score"] >= threshold
    ).astype(int)

    fp = int(df["prediction"].sum())

    summary = {
        "model_id": config.model_id,
        "category": config.category,
        "model": config.model,
        "seed": config.seed,
        "image_size": config.image_size,
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "method": "normal_validation_percentile",
        "percentile": 95,
        "validation_count": len(scores),
        "threshold": threshold,
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std()),
        "median_score": float(np.median(scores)),
        "validation_false_positives": fp,
        "validation_fpr": fp / len(scores)
    }

    DEST.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        DEST / "validation_scores.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        DEST / "calibrated_thresholds.csv",
        index=False
    )

    print(json.dumps(summary, indent=2))

    print(
        "REGIONAL CALIBRATION: PASS"
        " - 1 model, 181 normal validation images"
    )


if __name__ == "__main__":
    main()
