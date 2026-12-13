
import json

import numpy as np
import pandas as pd
import torch

from evaluate_feature_layers import (
    ROOT,
    OUT,
    DEVICE,
    SIGMAS,
    METRICS,
    AnomalyMapGenerator,
    prepare_samples,
    evaluate_model,
    sha256,
)


BASE = ROOT / "results/improvement_experiment"

MODELS = BASE / "pooled_lighting/models"

DEST = BASE / "pooled_lighting/evaluation"

POOLING = BASE / "feature_pooling"

CATEGORIES = ("candle", "capsules", "pcb1")


def verify_checkpoint(category):

    path = (
        MODELS
        / category
        / "lighting_pooled_memory_bank.pt"
    )

    metadata_path = (
        path.parent / "training_metrics.json"
    )

    assert path.is_file()
    assert metadata_path.is_file()

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    checkpoint_hash = sha256(path)

    assert (
        checkpoint_hash
        == metadata["checkpoint_sha256"]
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["category"] == category
    assert checkpoint["model"] == "lighting_pooled"
    assert checkpoint["backbone"] == "wide_resnet50_2"
    assert checkpoint["seed"] == 42
    assert checkpoint["image_size"] == 256
    assert checkpoint["feature_pooling"] is True

    assert checkpoint["layers"] == [
        "layer2",
        "layer3",
    ]

    assert checkpoint["original_patches_per_image"] == 32
    assert checkpoint["augmented_patches_per_image"] == 32

    assert checkpoint["num_neighbors"] == 9

    bank = checkpoint["memory_bank"]

    assert bank.shape == (2048, 1536)
    assert torch.isfinite(bank).all()

    # Verify the pooled baseline reference.
    reference_path = (
        POOLING
        / "models"
        / category
        / "baseline_pooled_memory_bank.pt"
    )

    reference_hash = sha256(reference_path)

    assert reference_hash == (
        checkpoint["reference_audit"]
        ["pooled_baseline"]
        ["checkpoint_sha256"]
    )

    reference = torch.load(
        reference_path,
        map_location="cpu",
        weights_only=True,
    )

    assert reference["feature_pooling"] is True

    for key in (
        "training_manifest_sha256",
        "patch_indices_sha256",
        "feature_pooler",
        "seed",
        "image_size",
        "layers",
    ):

        assert checkpoint[key] == reference[key], (
            f"{category}: reference mismatch: {key}"
        )

    assert (
        reference["memory_bank"].shape
        == bank.shape
    )

    assert not torch.equal(
        reference["memory_bank"],
        bank,
    )

    print(f"{category}: CHECKPOINT VERIFICATION PASS")

    del checkpoint, reference, bank

    return {
        "path": path,
        "sha256": checkpoint_hash,
        "baseline_sha256": reference_hash,
    }


def compare_models(lighting, baseline):

    merged = lighting.merge(
        baseline,
        on=["category", "method"],
        suffixes=("_lighting", "_baseline"),
        validate="one_to_one",
    )

    assert len(merged) == 66

    for metric in METRICS:

        merged[f"delta_{metric}"] = (
            merged[f"{metric}_lighting"]
            - merged[f"{metric}_baseline"]
        )

    return merged


def create_factorial_comparison(result, baseline):

    original = pd.read_csv(
        BASE
        / "blur_analysis"
        / "raw_scoring_summary.csv"
    )

    original = original[
        original.method == "original"
    ].copy()

    original_baseline = original[
        original.model_id.str.contains(
            "/baseline/seed42",
            regex=False,
        )
    ].copy()

    original_lighting = original[
        original.model_id.str.contains(
            "/lighting/seed42",
            regex=False,
        )
    ].copy()

    pooled_baseline = baseline[
        baseline.method == "original"
    ].copy()

    pooled_lighting = result[
        result.method == "original"
    ].copy()

    groups = {
        "original_baseline": original_baseline,
        "original_lighting": original_lighting,
        "pooled_baseline": pooled_baseline,
        "pooled_lighting": pooled_lighting,
    }

    frames = []

    for name, frame in groups.items():

        assert len(frame) == 3, (
            f"Unexpected reference count: {name}"
        )

        assert set(frame.category) == set(CATEGORIES)

        frame = frame.copy()

        frame["experiment_group"] = name

        frame["feature_pooling"] = (
            name.startswith("pooled")
        )

        frame["lighting_augmentation"] = (
            name.endswith("lighting")
        )

        frames.append(frame)

    factorial = pd.concat(
        frames,
        ignore_index=True,
    )

    assert len(factorial) == 12

    factorial.to_csv(
        DEST / "factorial_comparison.csv",
        index=False,
    )

    effects = []

    for category in CATEGORIES:

        subset = factorial[
            factorial.category == category
        ].set_index("experiment_group")

        for metric in METRICS:

            ob = float(
                subset.loc[
                    "original_baseline", metric
                ]
            )

            ol = float(
                subset.loc[
                    "original_lighting", metric
                ]
            )

            pb = float(
                subset.loc[
                    "pooled_baseline", metric
                ]
            )

            pl = float(
                subset.loc[
                    "pooled_lighting", metric
                ]
            )

            effects.append({
                "category": category,
                "metric": metric,

                "original_baseline": ob,
                "original_lighting": ol,
                "pooled_baseline": pb,
                "pooled_lighting": pl,

                "pooling_effect_baseline": pb - ob,

                "pooling_effect_lighting": pl - ol,

                "lighting_effect_without_pooling": (
                    ol - ob
                ),

                "lighting_effect_with_pooling": (
                    pl - pb
                ),

                "interaction_effect": (
                    (pl - pb) - (ol - ob)
                ),
            })

    effects = pd.DataFrame(effects)

    assert len(effects) == 27

    effects.to_csv(
        DEST / "factorial_effects.csv",
        index=False,
    )

    return factorial, effects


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

    generators = {
        sigma: AnomalyMapGenerator(
            sigma=sigma
        ).to(DEVICE).eval()

        for sigma in SIGMAS
        if sigma > 0
    }

    all_records = []
    all_summaries = []
    checkpoint_audit = {}

    for category in CATEGORIES:

        entry = verify_checkpoint(category)

        checkpoint_audit[category] = {
            "lighting_sha256": entry["sha256"],
            "baseline_sha256": entry["baseline_sha256"],
        }

        samples = prepare_samples(
            category,
            manifest,
            partitions,
        )

        # The existing evaluator loads the model
        # internally and returns both result lists.
        records, summaries = evaluate_model(
            category=category,
            config="L23",
            entry=entry,
            samples=samples,
            generators=generators,
        )

        model_id = (
            f"{category}/lighting_pooled/seed42"
        )

        # Correct the evaluator's baseline-specific
        # model identifier in both result lists.
        for record in records:

            record["model_id"] = model_id

        for summary in summaries:

            summary["model_id"] = model_id

        assert len(summaries) == 22

        assert len(records) == (
            len(samples) * 22
        )

        all_records.extend(records)
        all_summaries.extend(summaries)

        print(f"{model_id}: PASS")

    predictions = pd.DataFrame(all_records)

    result = pd.DataFrame(all_summaries)

    assert len(predictions) == 7700
    assert len(result) == 66

    assert np.isfinite(
        predictions.score
    ).all()

    assert not result.duplicated(
        ["model_id", "method"]
    ).any()

    predictions.to_csv(
        DEST / "pooled_lighting_predictions.csv",
        index=False,
    )

    result.to_csv(
        DEST / "pooled_lighting_summary.csv",
        index=False,
    )

    baseline = pd.read_csv(
        BASE
        / "feature_layers/evaluation"
        / "feature_layer_summary.csv"
    )

    baseline = baseline[
        baseline.configuration == "L23"
    ].copy()

    assert len(baseline) == 66

    # Verify that the evaluated baseline is
    # the same checkpoint used during training audit.
    for category in CATEGORIES:

        hashes = baseline.loc[
            baseline.category == category,
            "checkpoint_sha256",
        ].unique()

        assert len(hashes) == 1

        assert hashes[0] == (
            checkpoint_audit[category]
            ["baseline_sha256"]
        )

    print("\nBASELINE REFERENCE VERIFICATION: PASS")

    comparison = compare_models(
        result,
        baseline,
    )

    comparison.to_csv(
        DEST / "lighting_comparison.csv",
        index=False,
    )

    original = comparison[
        comparison.method == "original"
    ].copy()

    original.to_csv(
        DEST / "original_score_comparison.csv",
        index=False,
    )

    factorial, effects = (
        create_factorial_comparison(
            result,
            baseline,
        )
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
        DEST / "best_lighting_methods.csv",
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

    print("\nPOOLED LIGHTING ORIGINAL SCORES")

    print(
        result[
            result.method == "original"
        ][columns].to_string(index=False)
    )

    print("\nFOUR-GROUP FACTORIAL COMPARISON")

    print(
        factorial[[
            "category",
            "experiment_group",
            "pilot_auroc",
            "pilot_recall",
            "pilot_f1",
            "pilot_fpr",
            "normal_check_fpr",
        ]]
        .sort_values(
            ["category", "experiment_group"]
        )
        .to_string(index=False)
    )

    print("\nLIGHTING EFFECT AFTER POOLING")

    print(
        original[[
            "category",
            "pilot_auroc_baseline",
            "pilot_auroc_lighting",
            "delta_pilot_auroc",
            "pilot_recall_baseline",
            "pilot_recall_lighting",
            "delta_pilot_recall",
            "delta_pilot_f1",
            "delta_normal_check_fpr",
        ]].to_string(index=False)
    )

    print("\nBEST METHODS BY AUROC")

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
        "categories": list(CATEGORIES),
        "models": 3,
        "scoring_methods": 22,
        "inferences": 350,
        "predictions": len(predictions),
        "summaries": len(result),
        "comparisons": len(comparison),
        "factorial_results": len(factorial),
        "factorial_effects": len(effects),
        "eligible_methods": len(eligible),
        "feature_pooling": True,
        "seed": 42,
        "calibration_quantile": 0.95,
        "quantile_method": "higher",
        "threshold_comparison": ">",
        "maximum_normal_check_fpr": 0.10,
        "maximum_pilot_fpr": 0.0,
        "checkpoint_verification": "PASS",
        "baseline_reference_verification": "PASS",
        "checkpoints": checkpoint_audit,
        "official_test_used": False,
        "exploratory": True,
        "device": str(DEVICE),
    }

    (
        DEST / "evaluation_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nPOOLED LIGHTING EVALUATION: PASS")
    print(f"Predictions: {len(predictions)}")
    print(f"Summaries: {len(result)}")
    print(f"Comparisons: {len(comparison)}")
    print(f"Factorial results: {len(factorial)}")
    print(f"Factorial effects: {len(effects)}")
    print(f"Eligible methods: {len(eligible)}")
    print(f"Output: {DEST}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
