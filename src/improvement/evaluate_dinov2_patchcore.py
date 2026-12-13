
import gc
import json
import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image

from train_dinov2_patchcore import (
    ROOT,
    DEVICE,
    MODEL_NAME,
    SIZE,
    DIMENSION,
    GRID_SIZE,
    BANK_SIZE,
    CATEGORIES,
    create_backbone,
    extract_features,
    training_images,
)

from evaluate_feature_layers import (
    OUT,
    SIGMAS,
    calculate_scores,
    prepare_samples,
    summarize,
    AnomalyMapGenerator,
)


BASE = ROOT / "results/improvement_experiment"

MODELS = BASE / "dinov2/models"
DEST = BASE / "dinov2/evaluation"

REFERENCE = (
    BASE
    / "feature_layers/evaluation"
    / "feature_layer_summary.csv"
)

NUM_NEIGHBORS = 9


def sha256(path):

    with path.open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def load_checkpoint(category):

    folder = MODELS / category

    path = folder / "dinov2_memory_bank.pt"

    metrics = json.loads(
        (folder / "training_metrics.json")
        .read_text(encoding="utf-8")
    )

    digest = sha256(path)

    assert digest == metrics["checkpoint_sha256"]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["category"] == category
    assert checkpoint["backbone"] == MODEL_NAME
    assert checkpoint["seed"] == 42
    assert checkpoint["image_size"] == SIZE
    assert checkpoint["patch_grid"] == GRID_SIZE
    assert checkpoint["feature_pooling"] is False

    assert (
        checkpoint["feature_normalization"]
        == "none"
    )

    assert (
        checkpoint["distance_metric"]
        == "euclidean"
    )

    manifest_hash = hashlib.sha256(
        "\n".join(
            training_images(category)
        ).encode()
    ).hexdigest()

    reference_path = (
        BASE
        / "feature_pooling/models"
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

    # Check whether manifest metadata exists
    # in the saved DINOv2 checkpoint.
    if "training_manifest_sha256" in checkpoint:

        assert manifest_hash == (
            checkpoint["training_manifest_sha256"]
        )

    else:

        print(
            "WARNING: Training manifest hash "
            "is missing from the checkpoint."
        )

    bank = checkpoint["memory_bank"]

    global_bank = checkpoint["global_memory_bank"]

    assert bank.shape == (
        BANK_SIZE,
        DIMENSION,
    )

    assert global_bank.shape == (
        CATEGORIES[category],
        DIMENSION,
    )

    assert torch.isfinite(bank).all()
    assert torch.isfinite(global_bank).all()

    return (
        bank.to(DEVICE),
        global_bank.to(DEVICE),
        digest,
        checkpoint,
    )


def local_anomaly_scores(patches, bank):

    distances = torch.cdist(
        patches,
        bank,
    )

    patch_scores, locations = distances.min(
        dim=1
    )

    max_index = patch_scores.argmax()

    max_score = patch_scores[max_index]

    max_feature = patches[max_index]

    nearest_index = locations[max_index]

    nearest_feature = bank[nearest_index]

    support_distances = torch.cdist(
        nearest_feature.unsqueeze(0),
        bank,
    ).squeeze(0)

    support_indices = torch.topk(
        support_distances,
        k=NUM_NEIGHBORS,
        largest=False,
    ).indices

    # Keep the nearest memory feature first.
    support_indices = torch.cat([
        nearest_index.reshape(1),
        support_indices[
            support_indices != nearest_index
        ][:NUM_NEIGHBORS - 1],
    ])

    assert len(support_indices) == NUM_NEIGHBORS

    support_features = bank[support_indices]

    support_scores = torch.cdist(
        max_feature.unsqueeze(0),
        support_features,
    ).squeeze(0)

    weight = (
        1.0
        - torch.softmax(
            support_scores,
            dim=0,
        )[0]
    )

    weighted_score = (
        weight * max_score
    )

    raw_map = patch_scores.reshape(
        1,
        1,
        GRID_SIZE,
        GRID_SIZE,
    )

    assert torch.isfinite(raw_map).all()
    assert torch.isfinite(weighted_score)

    assert weighted_score >= 0
    assert weighted_score <= max_score + 1e-5

    return weighted_score.item(), raw_map


def evaluate_category(
    category,
    model,
    transform,
    data_config,
    samples,
    generators,
):

    (
        bank,
        global_bank,
        checkpoint_hash,
        checkpoint,
    ) = load_checkpoint(category)

    assert list(data_config["mean"]) == (
        checkpoint["mean"]
    )

    assert list(data_config["std"]) == (
        checkpoint["std"]
    )

    model_id = (
        f"{category}/dinov2_patchcore/seed42"
    )

    records = []
    global_records = []

    print("\n" + "=" * 60)
    print(model_id)
    print("=" * 60)

    for i, sample in enumerate(samples, 1):

        with Image.open(sample["path"]) as image:

            tensor = (
                transform(image.convert("RGB"))
                .unsqueeze(0)
                .to(DEVICE)
            )

        with torch.inference_mode():

            patches, cls_token = extract_features(
                model,
                tensor,
            )

            weighted_score, raw = (
                local_anomaly_scores(
                    patches,
                    bank,
                )
            )

            assert raw.shape == (
                1, 1, 18, 18
            )

            maps = {}

            # Common output size for comparison
            # with previous CNN experiments.
            output_size = (256, 256)

            for sigma in SIGMAS:

                if sigma == 0:

                    amap = F.interpolate(
                        raw,
                        size=output_size,
                        mode="nearest",
                    )

                else:

                    amap = generators[sigma](
                        raw,
                        output_size,
                    )

                maps[sigma] = (
                    amap.squeeze()
                    .cpu()
                    .numpy()
                )

            raw_np = (
                raw.squeeze()
                .cpu()
                .numpy()
            )

            scores = calculate_scores(
                weighted_score,
                raw_np,
                maps,
            )

            # Store global scores for the
            # next experiment without using
            # them for local model selection.
            global_distance = torch.cdist(
                cls_token,
                global_bank,
            ).min().item()

        assert len(scores) == 22

        common = {
            "model_id": model_id,
            "category": category,
            "configuration": "DINOv2",
            "checkpoint_sha256": checkpoint_hash,
            "group": sample["group"],
            "source_image": sample["source_image"],
            "image": (
                sample["path"]
                .relative_to(ROOT)
                .as_posix()
            ),
            "label": sample["label"],
            "kind": sample["kind"],
            "severity": sample["severity"],
        }

        for method, score in scores.items():

            assert np.isfinite(score)

            records.append({
                **common,
                "method": method,
                "score": float(score),
            })

        assert np.isfinite(global_distance)

        global_records.append({
            **common,
            "method": "cls_euclidean",
            "score": global_distance,
        })

        if i % 25 == 0 or i == len(samples):

            print(
                f"{i}/{len(samples)}",
                flush=True,
            )

    summaries = summarize(records)

    del bank, global_bank, checkpoint
    del tensor, patches, cls_token, raw, amap

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(model_id, "PASS")

    return records, summaries, global_records


def compare_reference(result):

    reference = pd.read_csv(REFERENCE)

    reference = reference[
        reference.configuration == "L23"
    ].copy()

    metrics = [
        "pilot_auroc",
        "pilot_ap",
        "pilot_recall",
        "pilot_precision",
        "pilot_f1",
        "pilot_fpr",
        "normal_check_fpr",
        "paired_increase",
        "paired_crossing",
    ]

    comparison = result.merge(
        reference[
            ["category", "method", *metrics]
        ],
        on=["category", "method"],
        suffixes=("_dinov2", "_L23"),
        validate="one_to_one",
    )

    assert len(comparison) == 66

    for metric in metrics:

        comparison[f"{metric}_delta"] = (
            comparison[f"{metric}_dinov2"]
            - comparison[f"{metric}_L23"]
        )

    comparison.to_csv(
        DEST / "dinov2_vs_L23.csv",
        index=False,
    )

    return comparison


def main():

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = pd.read_csv(
        OUT / "surface_severity_pilot/manifest.csv"
    )

    assert len(manifest) == 108

    partitions = json.loads(
        (
            OUT / "adaptive_scoring/partitions.json"
        ).read_text(encoding="utf-8")
    )

    model, transform, data_config = (
        create_backbone()
    )

    generators = {
        sigma: AnomalyMapGenerator(
            sigma=sigma
        ).to(DEVICE).eval()
        for sigma in SIGMAS
        if sigma > 0
    }

    all_records = []
    all_summaries = []
    all_global = []

    for category in CATEGORIES:

        samples = prepare_samples(
            category,
            manifest,
            partitions,
        )

        records, summaries, global_records = (
            evaluate_category(
                category,
                model,
                transform,
                data_config,
                samples,
                generators,
            )
        )

        all_records.extend(records)
        all_summaries.extend(summaries)
        all_global.extend(global_records)

    predictions = pd.DataFrame(all_records)
    result = pd.DataFrame(all_summaries)
    global_scores = pd.DataFrame(all_global)

    assert len(result) == 66
    assert len(predictions) == 7700
    assert len(global_scores) == 350

    assert not result.duplicated(
        ["model_id", "method"]
    ).any()

    predictions.to_csv(
        DEST / "dinov2_predictions.csv",
        index=False,
    )

    result.to_csv(
        DEST / "dinov2_summary.csv",
        index=False,
    )

    global_scores.to_csv(
        DEST / "global_scores.csv",
        index=False,
    )

    comparison = compare_reference(result)

    original = comparison[
        comparison.method == "original"
    ].copy()

    original.to_csv(
        DEST / "original_score_comparison.csv",
        index=False,
    )

    eligible = result[
        (result.normal_check_fpr <= 0.10)
        & (result.pilot_fpr == 0)
    ].copy()

    eligible.to_csv(
        DEST / "eligible_methods.csv",
        index=False,
    )

    best = (
        eligible.sort_values(
            [
                "category",
                "pilot_recall",
                "pilot_auroc",
                "normal_check_fpr",
            ],
            ascending=[
                True,
                False,
                False,
                True,
            ],
        )
        .groupby("category")
        .head(10)
    )

    best.to_csv(
        DEST / "best_dinov2_methods.csv",
        index=False,
    )

    best_auroc = (
        result.sort_values(
            ["category", "pilot_auroc"],
            ascending=[True, False],
        )
        .groupby("category")
        .head(10)
    )

    best_auroc.to_csv(
        DEST / "best_auroc_methods.csv",
        index=False,
    )

    columns = [
        "category",
        "method",
        "pilot_auroc",
        "pilot_recall",
        "pilot_precision",
        "pilot_f1",
        "pilot_fpr",
        "normal_check_fpr",
        "paired_crossing",
    ]

    print("\nORIGINAL SCORING RESULTS")

    print(
        result[
            result.method == "original"
        ][columns].to_string(index=False)
    )

    print("\nTOP METHODS BY AUROC")

    print(
        best_auroc[columns].to_string(
            index=False
        )
    )

    print("\nBEST ELIGIBLE METHODS")

    print(
        best[columns].to_string(index=False)
    )

    audit = {
        "models": 3,
        "backbone": MODEL_NAME,
        "image_size": SIZE,
        "anomaly_map_output_size": 256,
        "patch_grid": GRID_SIZE,
        "methods_per_model": 22,
        "inferences": 350,
        "predictions": len(predictions),
        "summaries": len(result),
        "global_score_records": len(global_scores),
        "eligible_methods": len(eligible),
        "distance_metric": "euclidean",
        "num_neighbors": NUM_NEIGHBORS,
        "feature_normalization": "none",
        "feature_pooling": False,
        "calibration_quantile": 0.95,
        "quantile_method": "higher",
        "threshold_comparison": ">",
        "official_test_used": False,
        "global_scores_used_for_selection": False,
        "device": str(DEVICE),
        "checkpoints": {
            category: sha256(
                MODELS
                / category
                / "dinov2_memory_bank.pt"
            )
            for category in CATEGORIES
        },
    }

    (
        DEST / "evaluation_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nDINOV2 EVALUATION: PASS")
    print(f"Predictions: {len(predictions)}")
    print(f"Summaries: {len(result)}")
    print(f"Global scores: {len(global_scores)}")
    print(f"Eligible methods: {len(eligible)}")
    print(f"Output: {DEST}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
