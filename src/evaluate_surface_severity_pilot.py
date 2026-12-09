
import gc
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from controlled_common import (
    ROOT,
    OUT,
    get_model_configs,
    get_pcb1_extra_configs,
    load_model,
    predict,
    load_mask,
)

PILOT = OUT / "surface_severity_pilot"
DEST = OUT / "surface_severity_evaluation"

SEVERITIES = ("mild", "medium", "strong")
KINDS = ("scratch", "spot", "color_shift")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(PILOT / "manifest.csv")
    splits = pd.read_csv(
        ROOT / "configs/splits/visa_splits_seed42.csv"
    )

    assert len(manifest) == 108
    assert not manifest.duplicated(
        ["category", "source_image", "kind", "severity"]
    ).any()

    configs = (
        get_model_configs()
        + get_pcb1_extra_configs()
    )

    calibration = pd.concat([
        pd.read_csv(
            OUT / "calibration/calibrated_thresholds.csv"
        ),
        pd.read_csv(
            OUT / "pcb1_exploratory/calibration/calibrated_thresholds.csv"
        ),
    ], ignore_index=True).set_index(
        "model_id", verify_integrity=True
    )

    assert len(configs) == 30

    # Kaynak ve veri ayrımı doğrulaması
    for row in manifest.itertuples():
        source = ROOT / "datasets/VisA" / row.source_image

        assert sha256(source) == row.source_sha256
        assert (ROOT / row.image).is_file()
        assert (ROOT / row.mask).is_file()

        match = splits[
            (splits.object == row.category)
            & (splits.image == row.source_image)
        ]

        assert len(match) == 1
        assert match.iloc[0]["split"] == "val"
        assert match.iloc[0]["label"] == "normal"

    for _, group in manifest.groupby(
        ["category", "source_image", "kind"]
    ):
        assert set(group.severity) == set(SEVERITIES)
        assert group.placement_sha256.nunique() == 1

    predictions = []
    summaries = []

    for config in configs:
        print(f"\nEvaluating {config.model_id}", flush=True)

        cal = calibration.loc[config.model_id]
        threshold = float(cal.threshold)

        assert np.isfinite(threshold)
        assert sha256(config.checkpoint) == cal.checkpoint_sha256

        model = load_model(config)

        subset = manifest[
            manifest.category == config.category
        ]

        assert len(subset) == 36
        assert subset.source_image.nunique() == 4

        samples = []

        for source in sorted(subset.source_image.unique()):
            samples.append({
                "source_image": source,
                "image": ROOT / "datasets/VisA" / source,
                "mask": None,
                "kind": "normal",
                "severity": "normal",
                "label": 0,
            })

        for row in subset.itertuples():
            samples.append({
                "source_image": row.source_image,
                "image": ROOT / row.image,
                "mask": ROOT / row.mask,
                "kind": row.kind,
                "severity": row.severity,
                "label": 1,
            })

        normal_scores = {}
        model_rows = []
        pixel_data = []

        for sample in samples:
            score, anomaly_map = predict(
                model,
                sample["image"],
                config.image_size,
            )

            anomaly_map = torch.nn.functional.interpolate(
                torch.from_numpy(anomaly_map)
                .float()[None, None],
                size=(256, 256),
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()

            mask = load_mask(
                sample["mask"], (256, 256)
            ).astype(np.uint8)

            assert np.isfinite(score)
            assert np.isfinite(anomaly_map).all()

            if sample["label"] == 1:
                assert mask.any()

            source = sample["source_image"]

            if sample["label"] == 0:
                normal_scores[source] = score

            record = {
                "model_id": config.model_id,
                "category": config.category,
                "model": config.model,
                "seed": config.seed,
                "image_size": config.image_size,
                "source_image": source,
                "image": str(
                    sample["image"].relative_to(ROOT)
                ),
                "kind": sample["kind"],
                "severity": sample["severity"],
                "label": sample["label"],
                "anomaly_score": score,
                "threshold": threshold,
                "prediction": int(score >= threshold),
                "score_delta": score - normal_scores[source],
            }

            model_rows.append(record)
            pixel_data.append((
                sample["kind"],
                sample["severity"],
                mask.ravel(),
                anomaly_map.ravel(),
            ))

        predictions.extend(model_rows)
        df = pd.DataFrame(model_rows)

        for kind in ("all", *KINDS):
            for severity in ("all", *SEVERITIES):
                normal = df.label == 0

                selected = df.label == 1

                if kind != "all":
                    selected &= df.kind == kind

                if severity != "all":
                    selected &= df.severity == severity

                group = df[normal | selected]
                positive = group[group.label == 1]
                negative = group[group.label == 0]

                pixels = [
                    (mask, scores)
                    for k, s, mask, scores in pixel_data
                    if k == "normal" or (
                        (kind == "all" or k == kind)
                        and (
                            severity == "all"
                            or s == severity
                        )
                    )
                ]

                pixel_labels = np.concatenate(
                    [p[0] for p in pixels]
                )

                pixel_scores = np.concatenate(
                    [p[1] for p in pixels]
                )

                summaries.append({
                    "model_id": config.model_id,
                    "category": config.category,
                    "model": config.model,
                    "seed": config.seed,
                    "kind": kind,
                    "severity": severity,
                    "normal_count": len(negative),
                    "anomaly_count": len(positive),
                    "image_auroc": roc_auc_score(
                        group.label,
                        group.anomaly_score,
                    ),
                    "pixel_auroc": roc_auc_score(
                        pixel_labels,
                        pixel_scores,
                    ),
                    "recall": positive.prediction.mean(),
                    "fpr": negative.prediction.mean(),
                    "mean_anomaly_score":
                        positive.anomaly_score.mean(),
                    "mean_score_delta":
                        positive.score_delta.mean(),
                })

        print(
            f"{config.model_id}: PASS - 40 predictions",
            flush=True,
        )

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    prediction_df = pd.DataFrame(predictions)
    summary_df = pd.DataFrame(summaries)

    assert len(prediction_df) == 1200
    assert len(summary_df) == 480

    prediction_df.to_csv(
        DEST / "severity_predictions.csv", index=False
    )

    summary_df.to_csv(
        DEST / "severity_summary.csv", index=False
    )

    print("\nOVERALL RESULTS")
    print(summary_df[
        (summary_df.kind == "all")
        & (summary_df.severity == "all")
    ][[
        "model_id",
        "image_auroc",
        "pixel_auroc",
        "recall",
        "fpr",
        "mean_score_delta",
    ]].to_string(index=False))

    print(
        "\nSEVERITY EVALUATION: PASS - "
        "30 models, 1200 predictions, 480 summaries"
    )


if __name__ == "__main__":
    main()
