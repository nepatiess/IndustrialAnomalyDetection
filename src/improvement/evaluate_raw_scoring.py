
import sys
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

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from controlled_common import (
    ROOT,
    OUT,
    DEVICE,
    VISA_ROOT,
    get_model_configs,
    load_model,
    load_validation_samples,
    preprocess,
)

from anomalib.models.image.patchcore.anomaly_map import (
    AnomalyMapGenerator,
)

DEST = ROOT / "results/improvement_experiment/blur_analysis"

SIGMAS = (0, 1, 2, 4, 8)
FRACTIONS = (0.005, 0.01, 0.05, 0.10)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def top_score(values, fraction):
    values = values.ravel()

    k = max(
        1,
        int(np.ceil(values.size * fraction))
    )

    return float(
        np.partition(
            values, values.size - k
        )[-k:].mean()
    )


def calculate_scores(original, raw, maps):

    scores = {
        "original": original,
        "raw_max": float(raw.max()),
        "raw_mean": float(raw.mean()),
    }

    for fraction in FRACTIONS:
        name = f"raw_top_{fraction * 100:g}pct"

        scores[name] = top_score(
            raw, fraction
        )

    for sigma, amap in maps.items():

        prefix = f"blur_{sigma}"

        scores[f"{prefix}_max"] = float(
            amap.max()
        )

        scores[f"{prefix}_top_1pct"] = (
            top_score(amap, 0.01)
        )

        scores[f"{prefix}_top_5pct"] = (
            top_score(amap, 0.05)
        )

    assert all(
        np.isfinite(value)
        for value in scores.values()
    )

    return scores


def main():

    DEST.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        OUT / "surface_severity_pilot/manifest.csv"
    )

    assert len(manifest) == 108

    partitions = json.loads(
        (
            OUT / "adaptive_scoring/partitions.json"
        ).read_text(encoding="utf-8")
    )

    calibration = pd.read_csv(
        OUT / "calibration/calibrated_thresholds.csv"
    ).set_index("model_id", verify_integrity=True)

    configs = [
        c for c in get_model_configs()
        if c.seed == 42
        and c.model in ("baseline", "lighting")
    ]

    assert len(configs) == 6

    generators = {
        sigma: AnomalyMapGenerator(
            sigma=sigma
        ).to(DEVICE).eval()
        for sigma in SIGMAS
        if sigma > 0
    }

    all_records = []
    summaries = []

    for config in configs:

        print(f"\n{'=' * 60}")
        print(config.model_id)
        print("=" * 60)

        checkpoint_hash = sha256(
            config.checkpoint
        )

        assert checkpoint_hash == calibration.loc[
            config.model_id, "checkpoint_sha256"
        ]

        model = load_model(config)

        captured = {}

        def capture_raw(module, args):
            captured["raw"] = args[0].detach().clone()

        hook = (
            model.model.anomaly_map_generator
            .register_forward_pre_hook(capture_raw)
        )

        def infer(path):

            captured.clear()

            with Image.open(path) as image:
                tensor = preprocess(
                    image, config.image_size
                )

            with torch.inference_mode():

                output = model.model(tensor)

                assert "raw" in captured

                raw = captured["raw"]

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
                            raw, size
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

                # Sigma 4 must reproduce the
                # original PatchCore anomaly map.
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

            return calculate_scores(
                original, raw_np, maps
            )

        p = partitions[config.category]

        val = {
            s["filename"]: s["image_path"]
            for s in load_validation_samples(
                config.category
            )
        }

        subset = manifest[
            manifest.category == config.category
        ]

        assert len(subset) == 36
        assert len(p["pilot"]) == 4

        assert set(subset.source_image) == set(
            p["pilot"]
        )

        assert not (
            set(p["calibration"])
            & set(p["normal_check"])
        )

        assert not (
            set(p["pilot"])
            & set(p["calibration"])
        )

        assert not (
            set(p["pilot"])
            & set(p["normal_check"])
        )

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

        records = []

        try:

            for i, sample in enumerate(samples, 1):

                scores = infer(sample["path"])

                for method, score in scores.items():

                    records.append({
                        "model_id": config.model_id,
                        "category": config.category,
                        "checkpoint_sha256": checkpoint_hash,
                        "method": method,
                        "group": sample["group"],
                        "source_image": sample["source_image"],
                        "image": sample["path"].relative_to(
                            ROOT
                        ).as_posix(),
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

        df = pd.DataFrame(records)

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

            normal_scores = normal.set_index(
                "source_image"
            ).score

            paired_scores = anomaly.source_image.map(
                normal_scores
            ).to_numpy()

            summaries.append({
                "model_id": config.model_id,
                "category": config.category,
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
                    (
                        anomaly.score.to_numpy()
                        > paired_scores
                    ).mean()
                ),
                "paired_crossing": float(
                    (
                        (paired_scores <= threshold)
                        & (
                            anomaly.score.to_numpy()
                            > threshold
                        )
                    ).mean()
                ),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })

        all_records.extend(records)

        del model, captured, df

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(config.model_id, "PASS")

    result = pd.DataFrame(summaries)

    # 7 raw/original methods + 15 map methods.
    assert len(result) == 6 * 22

    assert not result.duplicated(
        ["model_id", "method"]
    ).any()

    pd.DataFrame(all_records).to_csv(
        DEST / "raw_scoring_predictions.csv",
        index=False,
    )

    result.to_csv(
        DEST / "raw_scoring_summary.csv",
        index=False,
    )

    columns = [
        "model_id",
        "method",
        "pilot_auroc",
        "pilot_recall",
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

    print("\nTOP METHODS BY PILOT AUROC")

    best = (
        result.sort_values(
            ["model_id", "pilot_auroc"],
            ascending=[True, False],
        )
        .groupby("model_id")
        .head(5)
    )

    print(
        best[columns].to_string(index=False)
    )

    eligible = result[
        (result.normal_check_fpr <= 0.10)
        & (result.pilot_fpr == 0)
    ]

    print("\nMETHODS WITH CONTROLLED FALSE ALARMS")

    print(
        eligible.sort_values(
            ["model_id", "pilot_recall"],
            ascending=[True, False],
        )
        .groupby("model_id")
        .head(5)[columns]
        .to_string(index=False)
    )

    print("\nRAW SCORING: PASS")
    print(f"Device: {DEVICE}")
    print(f"Models: {len(configs)}")
    print("Methods per model: 22")
    print(f"Summaries: {len(result)}")
    print(f"Output: {DEST}")
    print("No official test images were used.")


if __name__ == "__main__":
    main()
