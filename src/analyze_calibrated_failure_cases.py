
import gc
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image

from evaluate_multicategory_test import (
    ROOT,
    DEVICE,
    load_model,
    load_test_samples,
    predict,
    load_mask,
)

from evaluate_padim_test import load_padim


CATEGORIES = ["candle", "capsules", "pcb1"]
MODELS = ["baseline", "lighting", "padim"]

MODEL_NAMES = {
    "baseline": "PatchCore Baseline",
    "lighting": "PatchCore Lighting",
    "padim": "PaDiM",
}

SCORES_PATH = (
    ROOT / "results/evaluation/calibrated_test_predictions.csv"
)

THRESHOLDS_PATH = (
    ROOT / "results/calibration/calibrated_thresholds.csv"
)

OUTPUT_DIR = (
    ROOT / "results/visualizations/calibrated_failure_cases"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_verified_scores():
    scores = pd.read_csv(SCORES_PATH)
    thresholds = pd.read_csv(THRESHOLDS_PATH)

    assert len(scores) == 1680
    assert len(thresholds) == 9

    assert not scores.duplicated(
        ["category", "model", "filename"]
    ).any()

    assert not thresholds.duplicated(
        ["category", "model"]
    ).any()

    scores = scores[
        [
            "category",
            "model",
            "filename",
            "label",
            "anomaly_score",
            "prediction",
        ]
    ].copy()

    scores = scores.rename(
        columns={"prediction": "saved_prediction"}
    )

    scores = scores.merge(
        thresholds[["category", "model", "threshold"]],
        on=["category", "model"],
        how="left",
        validate="many_to_one",
    )

    assert np.isfinite(scores["threshold"]).all()
    assert np.isfinite(scores["anomaly_score"]).all()
    assert (scores["threshold"] > 0).all()
    assert scores["label"].isin([0, 1]).all()

    scores["prediction"] = (
        scores["anomaly_score"] >= scores["threshold"]
    ).astype(int)

    assert (
        scores["prediction"] == scores["saved_prediction"]
    ).all()

    scores["correct"] = (
        scores["prediction"] == scores["label"]
    )

    scores["result"] = np.select(
        [
            (scores["label"] == 0)
            & (scores["prediction"] == 0),

            (scores["label"] == 0)
            & (scores["prediction"] == 1),

            (scores["label"] == 1)
            & (scores["prediction"] == 0),

            (scores["label"] == 1)
            & (scores["prediction"] == 1),
        ],
        ["TN", "FP", "FN", "TP"],
        default="unknown",
    )

    print("Skor ve esik kontrolu: PASS")

    return scores


def select_cases(scores, category):
    data = scores[scores["category"] == category]

    samples = load_test_samples(category)

    expected = {
        s["filename"]: int(s["label"])
        for s in samples
    }

    for model_name in MODELS:
        subset = data[data["model"] == model_name]

        actual = dict(
            zip(subset["filename"], subset["label"])
        )

        assert actual == expected, (
            f"Test listesi uyusmuyor: {category}/{model_name}"
        )

    candidates = []

    for filename, group in data.groupby("filename"):
        assert len(group) == 3
        assert set(group["model"]) == set(MODELS)
        assert group["label"].nunique() == 1

        label = int(group["label"].iloc[0])

        errors = group[~group["correct"]]

        if errors.empty:
            continue

        margin = np.abs(
            errors["anomaly_score"] - errors["threshold"]
        ) / errors["threshold"]

        candidates.append({
            "category": category,
            "filename": filename,
            "label": label,
            "failure_type": "FN" if label == 1 else "FP",
            "error_count": len(errors),
            "severity": float(margin.max()),
            "failed_models": ",".join(errors["model"]),
        })

    candidates = pd.DataFrame(candidates)

    selected = []

    for failure_type in ["FN", "FP"]:
        subset = candidates[
            candidates["failure_type"] == failure_type
        ].sort_values(
            ["error_count", "severity", "filename"],
            ascending=[False, False, True],
        )

        assert len(subset) >= 4

        selected.extend(
            subset.head(4).to_dict("records")
        )

    assert len(selected) == 8

    return selected


def get_model(category, model_name):
    if model_name == "padim":
        return load_padim(category)

    checkpoint = (
        ROOT
        / "results/models/patchcore"
        / category
        / f"{model_name}_memory_bank.pt"
    )

    return load_model(checkpoint)


def map_statistics(anomaly_map, mask):
    anomaly_map = np.asarray(
        anomaly_map, dtype=np.float32
    )

    assert np.isfinite(anomaly_map).all()

    mask = np.asarray(mask, dtype=bool)

    max_position = np.unravel_index(
        np.argmax(anomaly_map),
        anomaly_map.shape,
    )

    result = {
        "map_max": float(anomaly_map.max()),
        "map_mean": float(anomaly_map.mean()),
        "defect_area_ratio": float(mask.mean()),
        "peak_inside_defect": None,
        "inside_defect_mean": None,
        "outside_defect_mean": None,
    }

    if mask.any():
        result["peak_inside_defect"] = bool(
            mask[max_position]
        )

        result["inside_defect_mean"] = float(
            anomaly_map[mask].mean()
        )

    if (~mask).any():
        result["outside_defect_mean"] = float(
            anomaly_map[~mask].mean()
        )

    return result


def automatic_observation(label, result, stats):
    if result == "FN":
        if stats["peak_inside_defect"] is False:
            return (
                "Highest map response is outside the defect; "
                "image score is below threshold."
            )

        if stats["peak_inside_defect"] is True:
            return (
                "Highest map response is inside the defect, "
                "but image score is below threshold."
            )

        return "Defect image score is below threshold."

    if result == "FP":
        return (
            "Normal image score exceeds threshold; "
            "visual inspection is required to identify the cause."
        )

    return "Correct classification."


def create_visualization(case, sample, maps, index):
    with Image.open(sample["image_path"]) as source:
        image = np.asarray(
            source.convert("RGB").resize(
                (256, 256),
                Image.Resampling.BILINEAR,
            )
        )

    mask = load_mask(
        sample["mask_path"],
        (256, 256),
    )

    fig, axes = plt.subplots(
        1, 5, figsize=(20, 5)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original")

    axes[1].imshow(
        mask, cmap="gray", vmin=0, vmax=1
    )
    axes[1].set_title("Ground Truth")

    patchcore_min = min(
        maps["baseline"]["map"].min(),
        maps["lighting"]["map"].min(),
    )

    patchcore_max = max(
        maps["baseline"]["map"].max(),
        maps["lighting"]["map"].max(),
    )

    for ax, model_name in zip(axes[2:], MODELS):
        info = maps[model_name]
        anomaly_map = info["map"]

        if model_name == "padim":
            lower = float(anomaly_map.min())
            upper = float(anomaly_map.max())
        else:
            lower = float(patchcore_min)
            upper = float(patchcore_max)

        if upper <= lower:
            upper = lower + 1e-8

        ax.imshow(image)

        heatmap = ax.imshow(
            anomaly_map,
            cmap="jet",
            alpha=0.55,
            vmin=lower,
            vmax=upper,
            extent=(0, 256, 256, 0),
        )

        ax.set_title(
            f"{MODEL_NAMES[model_name]}\n"
            f"Score: {info['score']:.3f}\n"
            f"Threshold: {info['threshold']:.3f}\n"
            f"Result: {info['result']}",
            color=(
                "darkgreen"
                if info["result"] in ["TP", "TN"]
                else "darkred"
            ),
        )

        fig.colorbar(
            heatmap, ax=ax,
            fraction=0.046,
            pad=0.04,
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Case {index:02d} | "
        f"{case['category'].upper()} | "
        f"{case['failure_type']} | "
        f"Failed models: {case['failed_models']}",
        fontsize=14,
    )

    fig.text(
        0.5, 0.02,
        "PatchCore maps share a color scale. "
        "PaDiM uses its own score scale.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.92])

    output_path = (
        OUTPUT_DIR / f"case_{index:02d}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main():
    print(f"Cihaz: {DEVICE}")

    scores = load_verified_scores()

    case_records = []
    detail_records = []

    index = 0

    for category in CATEGORIES:
        print(f"\n--- {category.upper()} ---")

        selected = select_cases(scores, category)

        metadata = {
            s["filename"]: s
            for s in load_test_samples(category)
        }

        case_maps = {
            case["filename"]: {}
            for case in selected
        }

        for model_name in MODELS:
            print(f"Model yukleniyor: {model_name}")

            model = get_model(category, model_name)

            for case in selected:
                filename = case["filename"]
                sample = metadata[filename]

                row = scores[
                    (scores["category"] == category)
                    & (scores["model"] == model_name)
                    & (scores["filename"] == filename)
                ].iloc[0]

                score, anomaly_map = predict(
                    model,
                    sample["image_path"],
                )

                anomaly_map = np.asarray(
                    anomaly_map,
                    dtype=np.float32,
                ).squeeze()

                threshold = float(row["threshold"])

                assert np.isclose(
                    score,
                    float(row["anomaly_score"]),
                    rtol=1e-4,
                    atol=1e-3,
                ), f"Skor uyusmazligi: {filename}"

                prediction = int(score >= threshold)

                assert prediction == int(row["prediction"])

                mask = load_mask(
                    sample["mask_path"],
                    anomaly_map.shape,
                )

                stats = map_statistics(
                    anomaly_map, mask
                )

                result = row["result"]

                case_maps[filename][model_name] = {
                    "map": anomaly_map,
                    "score": float(score),
                    "threshold": threshold,
                    "prediction": prediction,
                    "result": result,
                    **stats,
                }

            del model
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for case in selected:
            index += 1

            filename = case["filename"]
            sample = metadata[filename]
            maps = case_maps[filename]

            assert any(
                info["result"] in ["FP", "FN"]
                for info in maps.values()
            )

            output_path = create_visualization(
                case,
                sample,
                maps,
                index,
            )

            case_records.append({
                "case_id": index,
                **case,
                "visualization": (
                    output_path.relative_to(ROOT).as_posix()
                ),
                "manual_observation": "",
                "possible_cause": "",
                "proposed_solution": "",
            })

            for model_name, info in maps.items():
                record = {
                    k: v for k, v in info.items()
                    if k != "map"
                }

                detail_records.append({
                    "case_id": index,
                    "category": category,
                    "filename": filename,
                    "label": case["label"],
                    "model": model_name,
                    **record,
                    "automatic_observation": (
                        automatic_observation(
                            case["label"],
                            info["result"],
                            info,
                        )
                    ),
                })

            print(
                f"[{index:02d}/24] "
                f"{category} | "
                f"{case['failure_type']} | "
                f"{case['failed_models']}"
            )

    cases = pd.DataFrame(case_records)
    details = pd.DataFrame(detail_records)

    assert len(cases) == 24
    assert len(details) == 72

    assert not cases.duplicated(
        ["category", "filename"]
    ).any()

    assert (
        cases.groupby(
            ["category", "failure_type"]
        ).size() == 4
    ).all()

    cases.to_csv(
        OUTPUT_DIR / "selected_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    details.to_csv(
        OUTPUT_DIR / "model_failure_details.csv",
        index=False,
        encoding="utf-8-sig",
    )

    verification = {
        "unique_images": len(cases),
        "model_predictions": len(details),
        "false_negative_cases": int(
            (cases["failure_type"] == "FN").sum()
        ),
        "false_positive_cases": int(
            (cases["failure_type"] == "FP").sum()
        ),
        "actual_failed_predictions": int(
            details["result"].isin(["FN", "FP"]).sum()
        ),
        "fixed_calibrated_thresholds": True,
        "official_test_manifest_match": True,
        "prediction_recheck_passed": True,
        "manual_analysis_completed": False,
        "passed": True,
    }

    with (
        OUTPUT_DIR / "failure_verification.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            verification,
            file,
            indent=4,
        )

    print("\n--- HATA ANALIZI OZETI ---")

    print(
        cases.groupby(
            ["category", "failure_type"]
        ).size().to_string()
    )

    print("\nModel bazinda sonuclar:")

    print(
        pd.crosstab(
            details["model"],
            details["result"],
        ).to_string()
    )

    print("\nToplam benzersiz goruntu: 24")
    print("Toplam model tahmini: 72")
    print("Dogrulama: BASARILI")
    print(f"Sonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
