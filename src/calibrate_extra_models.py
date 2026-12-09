
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

import evaluate_patchcore_bank8192 as eval256
import evaluate_patchcore_resolution384 as eval384


ROOT = Path(__file__).resolve().parents[1]
CATEGORY = "capsules"
PERCENTILE = 95

VISA_ROOT = ROOT / "datasets/VisA"
SPLITS_PATH = ROOT / "configs/splits/visa_splits_seed42.csv"

MODEL_DIR = ROOT / "results/models/patchcore" / CATEGORY
TEST_DIR = ROOT / "results/test"
OUTPUT_DIR = ROOT / "results/calibration/extra_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "bank8192": eval256,
    "resolution384": eval384,
    "resolution384_patch256": eval384,
}


def main():
    splits = pd.read_csv(SPLITS_PATH)

    validation = splits[
        (splits["object"] == CATEGORY)
        & (splits["split"].isin(["val", "validation"]))
        & (splits["label"] == "normal")
    ].sort_values("image")

    test_manifest = splits[
        (splits["object"] == CATEGORY)
        & (splits["split"] == "test")
    ]

    assert len(validation) == 109
    assert len(test_manifest) == 160
    assert validation["image"].is_unique
    assert test_manifest["image"].is_unique

    assert set(validation["image"]).isdisjoint(
        test_manifest["image"]
    )

    threshold_rows = []
    validation_rows = []
    prediction_rows = []
    summary_rows = []

    print(f"Cihaz: {eval256.DEVICE}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test_manifest)}")

    for model_name, evaluator in MODELS.items():
        print(f"\n--- {model_name.upper()} ---")

        checkpoint = (
            MODEL_DIR / f"{model_name}_memory_bank.pt"
        )

        model = evaluator.load_model(checkpoint)

        validation_scores = []

        for index, row in enumerate(
            validation.itertuples(), start=1
        ):
            score, _ = evaluator.predict(
                model, VISA_ROOT / row.image
            )

            validation_scores.append(score)

            validation_rows.append({
                "category": CATEGORY,
                "model": model_name,
                "filename": row.image,
                "anomaly_score": score,
            })

            if index % 25 == 0 or index == len(validation):
                print(f"Validation: {index}/{len(validation)}")

        validation_scores = np.asarray(
            validation_scores, dtype=np.float64
        )

        assert np.isfinite(validation_scores).all()

        threshold = float(
            np.percentile(validation_scores, PERCENTILE)
        )

        validation_fpr = float(
            np.mean(validation_scores >= threshold)
        )

        threshold_rows.append({
            "category": CATEGORY,
            "model": model_name,
            "percentile": PERCENTILE,
            "validation_count": len(validation_scores),
            "threshold": threshold,
            "validation_fpr": validation_fpr,
        })

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Esik belirlendikten sonra test skorlari okunur.
        test_path = (
            TEST_DIR
            / f"{CATEGORY}_{model_name}_test_scores.csv"
        )

        test = pd.read_csv(test_path)

        assert len(test) == 160
        assert test["filename"].is_unique
        assert set(test["filename"]) == set(
            test_manifest["image"]
        )

        expected_labels = test_manifest.set_index(
            "image"
        )["label"].map({
            "normal": 0,
            "anomaly": 1,
        })

        labels = test["label"].to_numpy(dtype=int)
        scores = test["anomaly_score"].to_numpy(dtype=float)

        assert np.array_equal(
            labels,
            test["filename"].map(expected_labels).to_numpy(),
        )

        assert np.isfinite(scores).all()

        predictions = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).ravel()

        summary = {
            "category": CATEGORY,
            "model": model_name,
            "threshold": threshold,
            "sample_count": len(test),
            "image_auroc": roc_auc_score(labels, scores),
            "average_precision": average_precision_score(
                labels, scores
            ),
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(
                labels, predictions, zero_division=0
            ),
            "recall": recall_score(
                labels, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                labels, predictions, zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                labels, predictions
            ),
            "fpr": fp / (fp + tn),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

        summary_rows.append(summary)

        for filename, label, score, prediction in zip(
            test["filename"], labels, scores, predictions
        ):
            prediction_rows.append({
                "category": CATEGORY,
                "model": model_name,
                "filename": filename,
                "label": label,
                "anomaly_score": score,
                "threshold": threshold,
                "prediction": prediction,
                "correct": int(label == prediction),
            })

        print(f"Threshold: {threshold:.6f}")
        print(f"Validation FPR: {validation_fpr:.4f}")
        print(f"Image AUROC: {summary['image_auroc']:.4f}")
        print(f"Accuracy: {summary['accuracy']:.4f}")
        print(f"Precision: {summary['precision']:.4f}")
        print(f"Recall: {summary['recall']:.4f}")
        print(f"F1-score: {summary['f1_score']:.4f}")
        print(
            f"Balanced Accuracy: "
            f"{summary['balanced_accuracy']:.4f}"
        )
        print(f"Test FPR: {summary['fpr']:.4f}")
        print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

    outputs = {
        "extra_thresholds.csv": threshold_rows,
        "extra_validation_scores.csv": validation_rows,
        "extra_test_predictions.csv": prediction_rows,
        "extra_test_summary.csv": summary_rows,
    }

    for filename, rows in outputs.items():
        pd.DataFrame(rows).to_csv(
            OUTPUT_DIR / filename, index=False
        )

    print("\n--- KALIBRASYON TAMAMLANDI ---")
    print(f"Validation skoru: {len(validation_rows)}")
    print(f"Test tahmini: {len(prediction_rows)}")
    print(f"Sonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
