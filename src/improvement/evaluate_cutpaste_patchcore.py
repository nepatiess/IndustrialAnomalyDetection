
import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train_cutpaste_patchcore import (
    ROOT,
    BASE,
    DEST as MODELS,
    SPLIT,
    DEVICE,
    SIZE,
    GRID_SIZE,
    DIMENSION,
    BANK_SIZE,
    CATEGORIES,
    CONFIGURATIONS,
    create_backbone,
    extract_features,
    preprocess,
    training_images,
    sha256,
)

from evaluate_feature_layers import (
    OUT,
    SIGMAS,
    calculate_scores,
    prepare_samples,
    summarize,
    AnomalyMapGenerator,
)


DEST = BASE / "patchcore/evaluation"

REFERENCE = (
    ROOT
    / "results/improvement_experiment"
    / "feature_layers/evaluation"
    / "feature_layer_summary.csv"
)

NUM_NEIGHBORS = 9

METRICS = [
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


def load_checkpoint(category, configuration):

    folder = MODELS / category / configuration

    checkpoint_path = folder / "memory_bank.pt"

    metrics_path = folder / "training_metrics.json"

    metrics = json.loads(
        metrics_path.read_text(encoding="utf-8")
    )

    checkpoint_hash = sha256(checkpoint_path)

    assert (
        metrics["checkpoint_sha256"]
        == checkpoint_hash
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["category"] == category

    assert (
        checkpoint["configuration"]
        == configuration
    )

    assert checkpoint["backbone"] == "resnet18"

    assert checkpoint["seed"] == 42

    assert checkpoint["image_size"] == SIZE

    assert checkpoint["grid_size"] == GRID_SIZE

    assert checkpoint["layers"] == [
        "layer2",
        "layer3",
    ]

    assert checkpoint["feature_pooling"] is True

    assert checkpoint["distance"] == "euclidean"

    assert checkpoint["training_only"] is True

    assert checkpoint["official_test_used"] is False

    assert checkpoint["smoke_test"] == "PASS"

    assert checkpoint["split_sha256"] == sha256(SPLIT)

    images = training_images(category)

    manifest_hash = hashlib.sha256(
        "\n".join(images).encode("utf-8")
    ).hexdigest()

    assert (
        checkpoint["training_manifest_sha256"]
        == manifest_hash
    )

    bank = checkpoint["memory_bank"]

    assert bank.shape == (
        BANK_SIZE,
        DIMENSION,
    )

    assert torch.isfinite(bank).all()

    model, source_hash, source_epochs = (
        create_backbone(
            category,
            configuration,
        )
    )

    assert (
        checkpoint["source_checkpoint_sha256"]
        == source_hash
    )

    assert (
        checkpoint["source_training_epochs"]
        == source_epochs
    )

    return (
        model,
        bank.to(DEVICE),
        checkpoint_hash,
    )


@torch.inference_mode()
def anomaly_scores(patches, bank):

    distances = torch.cdist(
        patches,
        bank,
    )

    patch_scores, locations = distances.min(
        dim=1
    )

    max_index = patch_scores.argmax()

    max_score = patch_scores[max_index]

    nearest_index = locations[max_index]

    query = patches[max_index:max_index + 1]

    nearest_feature = bank[
        nearest_index:nearest_index + 1
    ]

    support_distances = torch.cdist(
        nearest_feature,
        bank,
    ).squeeze(0)

    # Explicitly exclude the nearest feature
    # before selecting the remaining neighbors.

    support_distances[nearest_index] = float("inf")

    remaining_indices = torch.topk(
        support_distances,
        k=NUM_NEIGHBORS - 1,
        largest=False,
    ).indices

    support_indices = torch.cat([
        nearest_index.reshape(1),
        remaining_indices,
    ])

    support = bank[support_indices]

    support_scores = torch.cdist(
        query,
        support,
    ).squeeze(0)

    weight = (
        1.0
        - torch.softmax(
            support_scores,
            dim=0,
        )[0]
    )

    image_score = weight * max_score

    raw_map = patch_scores.reshape(
        1,
        1,
        GRID_SIZE,
        GRID_SIZE,
    )

    assert torch.isfinite(raw_map).all()

    assert torch.isfinite(image_score)

    return image_score, raw_map


@torch.inference_mode()
def evaluate_model(
    category,
    configuration,
    samples,
    generators,
):

    model, bank, checkpoint_hash = (
        load_checkpoint(
            category,
            configuration,
        )
    )

    model_id = (
        f"{category}/"
        f"resnet18_{configuration}/seed42"
    )

    records = []

    torch.cuda.synchronize()

    started = time.perf_counter()

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Configuration: {configuration}")
    print(f"Evaluation images: {len(samples)}")
    print("=" * 60)

    for index, sample in enumerate(
        samples,
        1,
    ):

        image_path = sample["path"]

        tensor = preprocess(image_path)

        patches = extract_features(
            model,
            tensor,
        )

        original_score, raw_map = anomaly_scores(
            patches,
            bank,
        )

        maps = {}

        for sigma in SIGMAS:

            if sigma == 0:

                maps[sigma] = F.interpolate(
                    raw_map,
                    size=(SIZE, SIZE),
                    mode="nearest",
                )

            else:

                maps[sigma] = generators[sigma](
                    raw_map,
                    image_size=(SIZE, SIZE),
                )
        
        raw_map_np = raw_map.detach().cpu().numpy().squeeze()

        maps_np = {
            sigma: anomaly_map.detach().cpu().numpy().squeeze()
            for sigma, anomaly_map in maps.items()
        }

        assert raw_map_np.shape == (GRID_SIZE, GRID_SIZE)

        for anomaly_map in maps_np.values():
            assert anomaly_map.shape == (SIZE, SIZE)

        scores = calculate_scores(
            float(original_score.item()),
            raw_map_np,
            maps_np,
        )

        assert len(scores) == 22

        for method, score in scores.items():

            score = float(score)

            assert np.isfinite(score)

            records.append({
                "model_id": model_id,
                "category": category,
                "configuration": configuration,
                "checkpoint_sha256": checkpoint_hash,
                "group": sample["group"],
                "source_image": sample["source_image"],
                "image": image_path.relative_to(
                    ROOT
                ).as_posix(),
                "label": sample["label"],
                "kind": sample["kind"],
                "severity": sample["severity"],
                "method": method,
                "score": score,
            })

        if (
            index % 25 == 0
            or index == len(samples)
        ):

            print(
                f"Images: {index}/{len(samples)}",
                flush=True,
            )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - started
    )

    summary = summarize(records)

    assert len(summary) == 22

    assert len(records) == (
        len(samples) * 22
    )

    print(f"Evaluation time: {elapsed:.2f}s")

    print("MODEL EVALUATION: PASS")

    del model
    del bank

    gc.collect()

    torch.cuda.empty_cache()

    return records, summary


def compare_control(results):

    control = results[
        results.configuration
        == "imagenet_control"
    ]

    trained = results[
        results.configuration
        != "imagenet_control"
    ]

    columns = [
        "category",
        "method",
        *METRICS,
    ]

    comparison = trained.merge(
        control[columns],
        on=["category", "method"],
        suffixes=("", "_control"),
        validate="many_to_one",
    )

    assert len(comparison) == 88

    for metric in METRICS:

        comparison[f"delta_{metric}"] = (
            comparison[metric]
            - comparison[f"{metric}_control"]
        )

    return comparison


def compare_v1_v2(results):

    capsules = results[
        results.category == "capsules"
    ]

    v1 = capsules[
        capsules.configuration
        == "cutpaste_v1"
    ]

    v2 = capsules[
        capsules.configuration
        == "cutpaste_v2"
    ]

    comparison = v2.merge(
        v1[["method", *METRICS]],
        on="method",
        suffixes=("_v2", "_v1"),
        validate="one_to_one",
    )

    assert len(comparison) == 22

    for metric in METRICS:

        comparison[f"delta_{metric}"] = (
            comparison[f"{metric}_v2"]
            - comparison[f"{metric}_v1"]
        )

    return comparison


def compare_previous(results):

    reference = pd.read_csv(REFERENCE)

    reference = reference[
        reference.configuration == "L23"
    ]

    assert len(reference) == 66

    comparison = results.merge(
        reference[
            ["category", "method", *METRICS]
        ],
        on=["category", "method"],
        suffixes=("", "_wrn50"),
        validate="many_to_one",
    )

    assert len(comparison) == 154

    for metric in METRICS:

        comparison[f"delta_{metric}"] = (
            comparison[metric]
            - comparison[f"{metric}_wrn50"]
        )

    return comparison


def main():

    assert torch.cuda.is_available()

    torch.set_num_threads(2)

    torch.set_num_interop_threads(1)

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
            OUT
            / "adaptive_scoring/partitions.json"
        ).read_text(encoding="utf-8")
    )

    generators = {
        sigma: AnomalyMapGenerator(
            sigma=sigma
        ).to(DEVICE).eval()
        for sigma in SIGMAS
        if sigma != 0
    }

    all_records = []
    all_summaries = []

    model_count = 0

    inference_count = 0

    for category in CATEGORIES:

        samples = prepare_samples(
            category,
            manifest,
            partitions,
        )

        for configuration in CONFIGURATIONS:

            if (
                configuration == "cutpaste_v1"
                and category != "capsules"
            ):

                continue

            records, summary = evaluate_model(
                category,
                configuration,
                samples,
                generators,
            )

            all_records.extend(records)

            all_summaries.extend(summary)

            model_count += 1

            inference_count += len(samples)

    predictions = pd.DataFrame(all_records)

    results = pd.DataFrame(all_summaries)

    assert model_count == 7

    assert inference_count == 793

    assert len(predictions) == 17446

    assert len(results) == 154

    assert not predictions.duplicated(
        [
            "model_id",
            "group",
            "image",
            "method",
        ]
    ).any()

    control_comparison = compare_control(
        results
    )

    v1_v2_comparison = compare_v1_v2(
        results
    )

    previous_comparison = compare_previous(
        results
    )

    eligible = results[
        (results.normal_check_fpr <= 0.10)
        & (results.pilot_fpr == 0)
    ].copy()

    eligible = eligible.sort_values(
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

    best_eligible = (
        eligible.groupby("category")
        .head(1)
    )

    best_auroc = (
        results.sort_values(
            [
                "category",
                "pilot_auroc",
                "pilot_recall",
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
        .head(1)
    )

    original_scores = results[
        results.method == "original"
    ]

    assert len(original_scores) == 7

    outputs = {
        "cutpaste_predictions.csv": predictions,
        "cutpaste_summary.csv": results,
        "cutpaste_vs_control.csv": control_comparison,
        "cutpaste_v1_vs_v2.csv": v1_v2_comparison,
        "cutpaste_vs_wrn50.csv": previous_comparison,
        "original_score_comparison.csv": original_scores,
        "eligible_methods.csv": eligible,
        "best_eligible_methods.csv": best_eligible,
        "best_auroc_methods.csv": best_auroc,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            DEST / filename,
            index=False,
        )

    display_columns = [
        "category",
        "configuration",
        "method",
        "pilot_auroc",
        "pilot_recall",
        "pilot_precision",
        "pilot_f1",
        "pilot_fpr",
        "normal_check_fpr",
        "paired_crossing",
    ]

    print("\nORIGINAL SCORE COMPARISON")

    print(
        original_scores[
            display_columns
        ].to_string(index=False)
    )

    print("\nBEST ELIGIBLE METHODS")

    print(
        best_eligible[
            display_columns
        ].to_string(index=False)
    )

    print("\nBEST AUROC METHODS")

    print(
        best_auroc[
            display_columns
        ].to_string(index=False)
    )

    print("\nELIGIBLE METHOD COUNTS")

    print(
        eligible.groupby(
            ["category", "configuration"]
        ).size().to_string()
    )

    audit = {
        "models": model_count,
        "inferences": inference_count,
        "prediction_records": len(predictions),
        "summary_records": len(results),
        "control_comparisons": len(control_comparison),
        "v1_v2_comparisons": len(v1_v2_comparison),
        "previous_comparisons": len(previous_comparison),
        "eligible_methods": len(eligible),
        "official_test_used": False,
        "validation_type": "reused_synthetic_pilot",
        "independent_validation": False,
        "status": "PASS",
    }

    (
        DEST / "evaluation_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nEVALUATION AUDIT")

    print(json.dumps(audit, indent=2))

    print("\nCUTPASTE EVALUATION: PASS")


if __name__ == "__main__":
    main()
