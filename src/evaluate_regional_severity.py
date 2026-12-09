
import hashlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from controlled_common import (
    ROOT,
    OUT,
    VISA_ROOT,
    ModelConfig,
    load_model,
    load_validation_samples,
    predict,
    load_mask
)

BASE = OUT / "regional_exploratory"
PILOT = OUT / "surface_severity_pilot"
DEST = BASE / "surface_severity_evaluation"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cal = pd.read_csv(
        BASE / "calibration/calibrated_thresholds.csv"
    )

    assert len(cal) == 1

    row = cal.iloc[0]

    checkpoint = ROOT / row.checkpoint

    assert sha256(checkpoint) == row.checkpoint_sha256

    threshold = float(row.threshold)

    config = ModelConfig(
        "pcb1", "regional", 42, 256, checkpoint
    )

    assert row.model_id == config.model_id

    manifest = pd.read_csv(PILOT / "manifest.csv")

    manifest = manifest[
        manifest.category == "pcb1"
    ].copy()

    assert len(manifest) == 36
    assert manifest.source_image.nunique() == 4

    assert not manifest.duplicated(
        ["source_image", "kind", "severity"]
    ).any()

    valid = {
        s["filename"]
        for s in load_validation_samples("pcb1")
    }

    assert set(manifest.source_image) <= valid

    for _, group in manifest.groupby(
        ["source_image", "kind"]
    ):
        assert set(group.severity) == {
            "mild", "medium", "strong"
        }

        assert group.placement_sha256.nunique() == 1

    model = load_model(config)

    records = []
    diagnostics = []
    pixel_scores = []
    pixel_labels = []

    def add_prediction(
        source, image, kind, severity,
        label, score, amap, mask, original_score
    ):
        resized = torch.nn.functional.interpolate(
            torch.from_numpy(amap)[None, None].float(),
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )[0, 0].numpy()

        target = load_mask(mask, (256, 256))

        if label:
            assert target.any()

        pixel_scores.append(resized.ravel())
        pixel_labels.append(target.ravel())

        records.append({
            "model_id": config.model_id,
            "category": "pcb1",
            "model": "regional",
            "seed": 42,
            "image_size": 256,
            "source_image": source,
            "image": image,
            "kind": kind,
            "severity": severity,
            "label": label,
            "anomaly_score": score,
            "threshold": threshold,
            "prediction": int(score >= threshold),
            "score_delta": score - original_score
        })

    for source, group in manifest.groupby("source_image"):
        path = VISA_ROOT / source

        assert set(group.source_sha256) == {
            sha256(path)
        }

        original_score, original_map = predict(
            model, path, 256
        )

        add_prediction(
            source, source, "normal", "normal",
            0, original_score, original_map,
            None, original_score
        )

        for r in group.itertuples():
            score, amap = predict(
                model, ROOT / r.image, 256
            )

            assert amap.shape == original_map.shape

            add_prediction(
                source, r.image, r.kind, r.severity,
                1, score, amap,
                ROOT / r.mask, original_score
            )

            with Image.open(ROOT / r.mask) as im:
                mask = np.asarray(
                    im.convert("L").resize(
                        (amap.shape[1], amap.shape[0]),
                        Image.Resampling.BOX
                    )
                ) > 0

            assert mask.any() and (~mask).any()

            delta = amap - original_map

            diagnostics.append({
                "model_id": config.model_id,
                "source_image": source,
                "kind": r.kind,
                "severity": r.severity,
                "local_mean_delta": float(
                    delta[mask].mean()
                ),
                "local_max_delta": float(
                    delta[mask].max()
                ),
                "outside_mean_delta": float(
                    delta[~mask].mean()
                ),
                "global_score_delta": (
                    score - original_score
                ),
                "inside_minus_outside_max": float(
                    amap[mask].max() - amap[~mask].max()
                ),
                "peak_inside": int(
                    mask.flat[amap.argmax()]
                ),
                "original_peak_inside": int(
                    mask.flat[original_map.argmax()]
                ),
                "normal_to_anomaly": int(
                    original_score < threshold <= score
                )
            })

        print(f"{source}: PASS", flush=True)

    df = pd.DataFrame(records)
    diag = pd.DataFrame(diagnostics)

    assert len(df) == 40
    assert len(diag) == 36
    assert df.label.sum() == 36

    normal = df[df.label == 0]
    anomaly = df[df.label == 1]

    summaries = []

    for kind in ["all", "scratch", "spot", "color_shift"]:
        for severity in ["all", "mild", "medium", "strong"]:
            subset = anomaly.copy()

            if kind != "all":
                subset = subset[subset.kind == kind]

            if severity != "all":
                subset = subset[
                    subset.severity == severity
                ]

            combined = pd.concat([normal, subset])
            indices = combined.index.to_list()

            summaries.append({
                "model_id": config.model_id,
                "category": "pcb1",
                "model": "regional",
                "seed": 42,
                "kind": kind,
                "severity": severity,
                "normal_count": len(normal),
                "anomaly_count": len(subset),
                "image_auroc": roc_auc_score(
                    combined.label,
                    combined.anomaly_score
                ),
                "pixel_auroc": roc_auc_score(
                    np.concatenate([
                        pixel_labels[i] for i in indices
                    ]),
                    np.concatenate([
                        pixel_scores[i] for i in indices
                    ])
                ),
                "recall": subset.prediction.mean(),
                "fpr": normal.prediction.mean(),
                "mean_anomaly_score": (
                    subset.anomaly_score.mean()
                ),
                "mean_score_delta": (
                    subset.score_delta.mean()
                )
            })

    summary = pd.DataFrame(summaries)

    assert len(summary) == 16

    metrics = [
        "local_mean_delta",
        "local_max_delta",
        "outside_mean_delta",
        "global_score_delta",
        "inside_minus_outside_max",
        "peak_inside",
        "original_peak_inside",
        "normal_to_anomaly"
    ]

    diag_summary = diag.groupby(
        ["kind", "severity"],
        as_index=False
    )[metrics].mean()

    overall = diag[metrics].mean().to_frame().T

    overall.insert(0, "model_id", config.model_id)

    DEST.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        DEST / "severity_predictions.csv", index=False
    )

    summary.to_csv(
        DEST / "severity_summary.csv", index=False
    )

    diag.to_csv(
        DEST / "map_diagnostics.csv", index=False
    )

    diag_summary.to_csv(
        DEST / "map_diagnostics_summary.csv", index=False
    )

    overall.to_csv(
        DEST / "map_diagnostics_overall.csv", index=False
    )

    print("\nOVERALL SEVERITY RESULTS")

    print(
        summary[
            (summary.kind == "all")
            & (summary.severity == "all")
        ].to_string(index=False)
    )

    print("\nMAP DIAGNOSTICS")
    print(overall.to_string(index=False))

    print("\nSEVERITY RESPONSE")
    print(
        diag.groupby("severity")[metrics]
        .mean().to_string()
    )

    print(
        "\nREGIONAL SEVERITY EVALUATION: PASS"
        " - 40 predictions, 36 paired comparisons,"
        " 16 grouped summaries"
    )


if __name__ == "__main__":
    main()
