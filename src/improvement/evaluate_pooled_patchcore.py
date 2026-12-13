
import json
from dataclasses import replace

import pandas as pd
import torch

import evaluate_raw_scoring as evaluation

from controlled_common import (
    ROOT,
    DEVICE,
    get_model_configs,
    load_model,
)

DEST = (
    ROOT
    / "results/improvement_experiment"
    / "feature_pooling"
)

MODELS = DEST / "models"

OLD_RESULTS = (
    ROOT
    / "results/improvement_experiment"
    / "blur_analysis"
    / "raw_scoring_summary.csv"
)

NEW_RESULTS = DEST / "evaluation"

CATEGORIES = ("candle", "capsules", "pcb1")


def pooled_configs():

    references = [
        config
        for config in get_model_configs()
        if config.seed == 42
        and config.model == "baseline"
    ]

    assert len(references) == 3

    configs = []

    for reference in references:

        checkpoint = (
            MODELS
            / reference.category
            / "baseline_pooled_memory_bank.pt"
        )

        assert checkpoint.is_file()

        configs.append(
            replace(
                reference,
                checkpoint=checkpoint,
            )
        )

    return configs


def load_pooled_model(config):

    reference = next(
        c for c in get_model_configs()
        if c.category == config.category
        and c.model == "baseline"
        and c.seed == 42
    )

    model = load_model(reference)

    checkpoint = torch.load(
        config.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["category"] == config.category
    assert checkpoint["model"] == "baseline_pooled"
    assert checkpoint["feature_pooling"] is True
    assert checkpoint["seed"] == 42
    assert checkpoint["image_size"] == 256
    assert checkpoint["layers"] == ["layer2", "layer3"]

    bank = checkpoint["memory_bank"]

    assert bank.shape == (2048, 1536)
    assert torch.isfinite(bank).all()

    model.model.memory_bank = bank.to(DEVICE)

    assert str(model.model.feature_pooler) == (
        checkpoint["feature_pooler"]
    )

    return model.eval()


def main():

    NEW_RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    configs = pooled_configs()

    # Use the previous evaluator without modifying
    # its original source file.
    source_path = (
        ROOT
        / "src/improvement"
        / "evaluate_raw_scoring.py"
    )

    source = source_path.read_text(
        encoding="utf-8-sig"
    )

    replacements = {
        "assert len(configs) == 6":
            "assert len(configs) == 3",

        "assert len(result) == 6 * 22":
            "assert len(result) == 3 * 22",

        '''assert checkpoint_hash == calibration.loc[
            config.model_id, "checkpoint_sha256"
        ]''':
            '''assert config.checkpoint.is_file()''',
    }

    for old, new in replacements.items():

        assert source.count(old) == 1, (
            f"Unexpected evaluator source: {old}"
        )

        source = source.replace(old, new)

    namespace = {
        "__name__": "pooled_evaluation",
        "__file__": str(source_path),
    }

    exec(
        compile(
            source,
            str(source_path),
            "exec",
        ),
        namespace,
    )

    namespace["DEST"] = NEW_RESULTS
    namespace["get_model_configs"] = lambda: configs
    namespace["load_model"] = load_pooled_model

    namespace["main"]()

    new = pd.read_csv(
        NEW_RESULTS / "raw_scoring_summary.csv"
    )

    old = pd.read_csv(OLD_RESULTS)

    old = old[
        old.model_id.str.contains(
            "/baseline/",
            regex=False,
        )
    ].copy()

    assert len(new) == 66
    assert len(old) == 66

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

    columns = [
        "category",
        "method",
        *metrics,
    ]

    comparison = old[columns].merge(
        new[columns],
        on=["category", "method"],
        suffixes=("_old", "_pooled"),
        validate="one_to_one",
    )

    assert len(comparison) == 66

    for metric in metrics:

        comparison[f"{metric}_delta"] = (
            comparison[f"{metric}_pooled"]
            - comparison[f"{metric}_old"]
        )

    comparison.to_csv(
        DEST / "pooling_comparison.csv",
        index=False,
    )

    original = comparison[
        comparison.method == "original"
    ].copy()

    original.to_csv(
        DEST / "original_score_comparison.csv",
        index=False,
    )

    print("\nORIGINAL VS POOLED")

    print(
        original[
            [
                "category",
                "pilot_auroc_old",
                "pilot_auroc_pooled",
                "pilot_recall_old",
                "pilot_recall_pooled",
                "normal_check_fpr_old",
                "normal_check_fpr_pooled",
                "paired_crossing_pooled",
            ]
        ].to_string(index=False)
    )

    eligible = new[
        (new.normal_check_fpr <= 0.10)
        & (new.pilot_fpr == 0)
    ]

    best = (
        eligible.sort_values(
            [
                "category",
                "pilot_recall",
                "pilot_auroc",
            ],
            ascending=[True, False, False],
        )
        .groupby("category")
        .head(5)
    )

    best.to_csv(
        DEST / "best_pooled_methods.csv",
        index=False,
    )

    print("\nBEST POOLED METHODS")

    print(
        best[
            [
                "category",
                "method",
                "pilot_auroc",
                "pilot_recall",
                "normal_check_fpr",
                "paired_crossing",
            ]
        ].to_string(index=False)
    )

    # Label the new models explicitly in saved results.
    for filename in (
        "raw_scoring_summary.csv",
        "raw_scoring_predictions.csv",
    ):

        path = NEW_RESULTS / filename
        df = pd.read_csv(path)

        df["model_id"] = df["model_id"].str.replace(
            "/baseline/",
            "/baseline_pooled/",
            regex=False,
        )

        df.to_csv(path, index=False)

    audit = {
        "categories": list(CATEGORIES),
        "models": len(configs),
        "methods_per_model": 22,
        "comparisons": len(comparison),
        "feature_pooling": True,
        "official_test_used": False,
        "checkpoints": {
            c.category: evaluation.sha256(c.checkpoint)
            for c in configs
        },
    }

    (DEST / "evaluation_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nPOOLING EVALUATION: PASS")
    print(f"Comparisons: {len(comparison)}")
    print(f"Results: {DEST}")


if __name__ == "__main__":
    main()
