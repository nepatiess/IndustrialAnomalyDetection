
import gc
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from evaluate_raw_scoring import (
    ROOT,
    OUT,
    DEVICE,
    SIGMAS,
    calculate_scores,
    load_validation_samples,
    preprocess,
)

from anomalib.models.image import Patchcore
from anomalib.models.image.patchcore.anomaly_map import (
    AnomalyMapGenerator,
)


BASE = ROOT / "results/improvement_experiment"

DEST = BASE / "feature_layers"
MODELS = DEST / "models"
EVALUATION = DEST / "evaluation"

POOLING = BASE / "feature_pooling"

CATEGORIES = ("candle", "capsules", "pcb1")

CONFIGURATIONS = {
    "L1": (["layer1"], 256, 64),
    "L12": (["layer1", "layer2"], 768, 64),
    "L123": (
        ["layer1", "layer2", "layer3"],
        1792,
        64,
    ),
    "L2": (["layer2"], 512, 32),
    "L3": (["layer3"], 1024, 16),
    "L23": (["layer2", "layer3"], 1536, 32),
}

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


def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def discover_checkpoints():

    checkpoints = {}

    for category in CATEGORIES:

        summary = pd.read_csv(
            MODELS / f"summary_{category}_all.csv"
        )

        assert len(summary) == 5

        assert set(summary.configuration) == {
            "L1", "L12", "L123", "L2", "L3"
        }

        for row in summary.itertuples():

            checkpoints[
                (category, row.configuration)
            ] = {
                "sha256": row.checkpoint_sha256,
                "path": None,
            }

    # Checkpoint paths are resolved using the
    # hashes recorded during training.
    for path in MODELS.rglob("*.pt"):

        digest = sha256(path)

        for entry in checkpoints.values():

            if digest == entry["sha256"]:

                assert entry["path"] is None

                entry["path"] = path

    for key, entry in checkpoints.items():

        assert entry["path"] is not None, (
            f"Checkpoint not found: {key}"
        )

    pooling_audit = json.loads(
        (POOLING / "evaluation_audit.json")
        .read_text(encoding="utf-8")
    )

    for category in CATEGORIES:

        path = (
            POOLING
            / "models"
            / category
            / "baseline_pooled_memory_bank.pt"
        )

        assert path.is_file()

        digest = sha256(path)

        assert digest == (
            pooling_audit["checkpoints"][category]
        )

        checkpoints[(category, "L23")] = {
            "path": path,
            "sha256": digest,
        }

    assert len(checkpoints) == 18

    return checkpoints


def load_layer_model(category, config, entry):

    layers, dimension, grid = CONFIGURATIONS[config]

    path = entry["path"]

    assert sha256(path) == entry["sha256"]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["category"] == category
    assert checkpoint["seed"] == 42
    assert checkpoint["image_size"] == 256
    assert checkpoint["layers"] == layers
    assert checkpoint["feature_pooling"] is True

    if config != "L23":

        assert checkpoint["configuration"] == config

    bank = checkpoint["memory_bank"]

    assert bank.shape == (2048, dimension)
    assert torch.isfinite(bank).all()

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=layers,
        pre_trained=True,
        num_neighbors=9,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    model.model.memory_bank = bank

    model = model.to(DEVICE).eval()

    assert isinstance(
        model.model.feature_pooler,
        torch.nn.AvgPool2d,
    )

    assert str(model.model.feature_pooler) == (
        checkpoint["feature_pooler"]
    )

    return model


def prepare_samples(category, manifest, partitions):

    p = partitions[category]

    val = {
        s["filename"]: s["image_path"]
        for s in load_validation_samples(category)
    }

    subset = manifest[
        manifest.category == category
    ]

    assert len(subset) == 36
    assert len(p["pilot"]) == 4

    assert set(subset.source_image) == set(
        p["pilot"]
    )

    groups = [
        set(p["calibration"]),
        set(p["normal_check"]),
        set(p["pilot"]),
    ]

    for i in range(len(groups)):

        for j in range(i + 1, len(groups)):

            assert not groups[i] & groups[j]

    samples = []

    for group in (
        "calibration",
        "normal_check",
        "pilot",
    ):

        for name in p[group]:

            samples.append({
                "group": group,
                "source_image": name,
                "path": val[name],
                "label": 0,
                "kind": "normal",
                "severity": "normal",
            })

    for row in subset.itertuples():

        assert sha256(
            val[row.source_image]
        ) == row.source_sha256

        samples.append({
            "group": "pilot",
            "source_image": row.source_image,
            "path": ROOT / row.image,
            "label": 1,
            "kind": row.kind,
            "severity": row.severity,
        })

    assert all(
        sample["path"].is_file()
        for sample in samples
    )

    return samples


def summarize(records):

    df = pd.DataFrame(records)

    summaries = []

    for method, group in df.groupby("method"):

        cal = group[
            group.group == "calibration"
        ]

        check = group[
            group.group == "normal_check"
        ]

        pilot = group[
            group.group == "pilot"
        ]

        normal = pilot[pilot.label == 0]
        anomaly = pilot[pilot.label == 1]

        assert len(normal) == 4
        assert len(anomaly) == 36

        threshold = float(
            np.quantile(
                cal.score,
                0.95,
                method="higher",
            )
        )

        predictions = (
            pilot.score > threshold
        ).astype(int)

        y = pilot.label.to_numpy()

        tp = int(
            ((predictions == 1) & (y == 1)).sum()
        )

        fp = int(
            ((predictions == 1) & (y == 0)).sum()
        )

        fn = int(
            ((predictions == 0) & (y == 1)).sum()
        )

        tn = int(
            ((predictions == 0) & (y == 0)).sum()
        )

        normal_scores = normal.set_index(
            "source_image"
        ).score

        paired_scores = anomaly.source_image.map(
            normal_scores
        ).to_numpy()

        anomaly_scores = anomaly.score.to_numpy()

        assert np.isfinite(paired_scores).all()

        first = group.iloc[0]

        summaries.append({
            "model_id": first.model_id,
            "category": first.category,
            "configuration": first.configuration,
            "checkpoint_sha256": first.checkpoint_sha256,
            "method": method,
            "threshold": threshold,
            "comparison": ">",
            "calibration_count": len(cal),
            "normal_check_count": len(check),

            "calibration_fpr": float(
                (cal.score > threshold).mean()
            ),

            "normal_check_fpr": float(
                (check.score > threshold).mean()
            ),

            "pilot_auroc": roc_auc_score(
                pilot.label,
                pilot.score,
            ),

            "pilot_ap": average_precision_score(
                pilot.label,
                pilot.score,
            ),

            "pilot_recall": tp / (tp + fn),

            "pilot_fpr": fp / len(normal),

            "pilot_precision": (
                tp / (tp + fp)
                if tp + fp else 0.0
            ),

            "pilot_f1": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 0.0
            ),

            "paired_increase": float(
                (anomaly_scores > paired_scores)
                .mean()
            ),

            "paired_crossing": float(
                (
                    (paired_scores <= threshold)
                    & (anomaly_scores > threshold)
                ).mean()
            ),

            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    assert len(summaries) == 22

    return summaries


def evaluate_model(
    category,
    config,
    entry,
    samples,
    generators,
):

    model_id = (
        f"{category}/baseline_pooled_{config}/seed42"
    )

    print(f"\n{'=' * 60}")
    print(model_id)
    print("=" * 60)

    model = load_layer_model(
        category,
        config,
        entry,
    )

    expected_grid = CONFIGURATIONS[config][2]

    captured = {}

    def capture_raw(module, args):

        captured["raw"] = (
            args[0].detach().clone()
        )

    hook = (
        model.model.anomaly_map_generator
        .register_forward_pre_hook(capture_raw)
    )

    records = []

    try:

        for i, sample in enumerate(samples, 1):

            captured.clear()

            with Image.open(sample["path"]) as image:

                tensor = preprocess(image, 256)

            with torch.inference_mode():

                output = model.model(tensor)

                assert "raw" in captured

                raw = captured["raw"]

                assert tuple(raw.shape) == (
                    1,
                    1,
                    expected_grid,
                    expected_grid,
                )

                assert torch.isfinite(raw).all()

                size = tensor.shape[-2:]

                maps = {}

                for sigma in SIGMAS:

                    if sigma == 0:

                        amap = F.interpolate(
                            raw,
                            size=size,
                            mode="nearest",
                        )

                    else:

                        amap = generators[sigma](
                            raw,
                            size,
                        )

                    maps[sigma] = (
                        amap.squeeze()
                        .cpu()
                        .numpy()
                    )

                reference = (
                    output.anomaly_map
                    .squeeze()
                    .cpu()
                    .numpy()
                )

                np.testing.assert_allclose(
                    maps[4],
                    reference,
                    rtol=1e-5,
                    atol=1e-5,
                )

                original = float(
                    output.pred_score.item()
                )

                raw_np = (
                    raw.squeeze()
                    .cpu()
                    .numpy()
                )

                scores = calculate_scores(
                    original,
                    raw_np,
                    maps,
                )

            assert len(scores) == 22

            for method, score in scores.items():

                records.append({
                    "model_id": model_id,
                    "category": category,
                    "configuration": config,
                    "checkpoint_sha256": entry["sha256"],
                    "method": method,
                    "group": sample["group"],
                    "source_image": sample["source_image"],
                    "image": sample["path"]
                    .relative_to(ROOT).as_posix(),
                    "label": sample["label"],
                    "kind": sample["kind"],
                    "severity": sample["severity"],
                    "score": score,
                })

            if i % 25 == 0 or i == len(samples):

                print(
                    f"{i}/{len(samples)}",
                    flush=True,
                )

    finally:

        hook.remove()

    summaries = summarize(records)

    del model, captured, output, raw, tensor, amap

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    print(model_id, "PASS")

    return records, summaries


def verify_reference(result):

    old = pd.read_csv(
        POOLING
        / "evaluation"
        / "raw_scoring_summary.csv"
    )

    new = result[
        result.configuration == "L23"
    ]

    columns = [
        "category",
        "method",
        "threshold",
        *METRICS,
    ]

    comparison = old[columns].merge(
        new[columns],
        on=["category", "method"],
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )

    assert len(comparison) == 66

    for metric in ["threshold", *METRICS]:

        np.testing.assert_allclose(
            comparison[f"{metric}_old"],
            comparison[f"{metric}_new"],
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"L23 reference mismatch: {metric}",
        )

    comparison.to_csv(
        EVALUATION / "reference_verification.csv",
        index=False,
    )

    print("\nL23 REFERENCE VERIFICATION: PASS")


def compare_layers(result):

    reference = result[
        result.configuration == "L23"
    ][["category", "method", *METRICS]]

    alternatives = result[
        result.configuration != "L23"
    ]

    comparison = alternatives.merge(
        reference,
        on=["category", "method"],
        suffixes=("", "_L23"),
        validate="many_to_one",
    )

    assert len(comparison) == 330

    for metric in METRICS:

        comparison[f"{metric}_delta"] = (
            comparison[metric]
            - comparison[f"{metric}_L23"]
        )

    comparison.to_csv(
        EVALUATION / "layer_comparison.csv",
        index=False,
    )

    return comparison


def main():

    EVALUATION.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoints = discover_checkpoints()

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

    print(f"Device: {DEVICE}")
    print(f"Checkpoints: {len(checkpoints)}")

    for category in CATEGORIES:

        samples = prepare_samples(
            category,
            manifest,
            partitions,
        )

        for config in CONFIGURATIONS:

            records, summaries = evaluate_model(
                category,
                config,
                checkpoints[(category, config)],
                samples,
                generators,
            )

            all_records.extend(records)
            all_summaries.extend(summaries)

    predictions = pd.DataFrame(all_records)
    result = pd.DataFrame(all_summaries)

    assert len(result) == 396
    assert len(predictions) == 46200

    assert not result.duplicated(
        ["model_id", "method"]
    ).any()

    predictions.to_csv(
        EVALUATION / "feature_layer_predictions.csv",
        index=False,
    )

    result.to_csv(
        EVALUATION / "feature_layer_summary.csv",
        index=False,
    )

    verify_reference(result)

    compare_layers(result)

    columns = [
        "category",
        "configuration",
        "method",
        "pilot_auroc",
        "pilot_recall",
        "pilot_fpr",
        "normal_check_fpr",
        "paired_crossing",
    ]

    original = result[
        result.method == "original"
    ].copy()

    original.to_csv(
        EVALUATION / "original_score_comparison.csv",
        index=False,
    )

    print("\nORIGINAL SCORING RESULTS")

    print(
        original[columns].to_string(index=False)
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
        EVALUATION / "best_auroc_methods.csv",
        index=False,
    )

    print("\nTOP METHODS BY AUROC")

    print(
        best_auroc[columns].to_string(index=False)
    )

    eligible = result[
        (result.normal_check_fpr <= 0.10)
        & (result.pilot_fpr == 0)
    ].copy()

    eligible.to_csv(
        EVALUATION / "eligible_methods.csv",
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
        EVALUATION / "best_layer_methods.csv",
        index=False,
    )

    print("\nBEST METHODS WITH CONTROLLED FALSE ALARMS")

    print(
        best[columns].to_string(index=False)
    )

    print("\nBEST ELIGIBLE METHOD PER CONFIGURATION")

    per_config = (
        eligible.sort_values(
            [
                "pilot_recall",
                "pilot_auroc",
                "normal_check_fpr",
            ],
            ascending=[False, False, True],
        )
        .groupby(
            ["category", "configuration"]
        )
        .head(1)
        .sort_values(
            ["category", "configuration"]
        )
    )

    per_config.to_csv(
        EVALUATION / "best_per_configuration.csv",
        index=False,
    )

    print(
        per_config[columns].to_string(index=False)
    )

    audit = {
        "models": 18,
        "new_models": 15,
        "reference_models": 3,
        "methods_per_model": 22,
        "inferences": 2100,
        "predictions": len(predictions),
        "summaries": len(result),
        "reference_verification": "PASS",
        "official_test_used": False,
        "calibration_quantile": 0.95,
        "quantile_method": "higher",
        "threshold_comparison": ">",
        "maximum_normal_check_fpr": 0.10,
        "maximum_pilot_fpr": 0.0,
        "device": str(DEVICE),
        "checkpoints": {
            f"{category}/{config}": entry["sha256"]
            for (category, config), entry
            in checkpoints.items()
        },
    }

    (
        EVALUATION / "evaluation_audit.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nFEATURE LAYER EVALUATION: PASS")
    print(f"Models: {len(checkpoints)}")
    print(f"Predictions: {len(predictions)}")
    print(f"Summaries: {len(result)}")
    print(f"Eligible methods: {len(eligible)}")
    print(f"Output: {EVALUATION}")
    print("No official test images were used.")


if __name__ == "__main__":

    main()
