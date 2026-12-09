
from pathlib import Path
from collections import Counter
import csv
import json

ROOT = Path(__file__).resolve().parents[1]

VISA_ROOT = ROOT / "datasets" / "VisA"

OFFICIAL_PATH = VISA_ROOT / "split_csv" / "1cls.csv"

CUSTOM_PATH = (
    ROOT / "configs" / "splits"
    / "visa_splits_seed42.csv"
)

OUTPUT_DIR = ROOT / "results" / "audit"

CATEGORIES = ["candle", "capsules", "pcb1"]


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def row_key(row):
    return (
        row["object"],
        row["label"],
        row["image"],
        row["mask"],
    )


def main():
    official = read_csv(OFFICIAL_PATH)
    custom = read_csv(CUSTOM_PATH)

    report = []

    for category in CATEGORIES:

        print(f"\n--- {category.upper()} ---")

        original_rows = [
            r for r in official
            if r["object"] == category
        ]

        current_rows = [
            r for r in custom
            if r["object"] == category
        ]

        official_test = Counter(
            row_key(r)
            for r in original_rows
            if r["split"] == "test"
        )

        custom_test = Counter(
            row_key(r)
            for r in current_rows
            if r["split"] == "test"
        )

        official_train = Counter(
            row_key(r)
            for r in original_rows
            if r["split"] == "train"
        )

        custom_train_val = Counter(
            row_key(r)
            for r in current_rows
            if r["split"] in ["train", "val"]
        )

        train_rows = [
            r for r in current_rows
            if r["split"] == "train"
        ]

        val_rows = [
            r for r in current_rows
            if r["split"] == "val"
        ]

        test_rows = [
            r for r in current_rows
            if r["split"] == "test"
        ]

        train = {r["image"] for r in train_rows}
        val = {r["image"] for r in val_rows}
        test = {r["image"] for r in test_rows}

        prepared_dir = (
            ROOT / "datasets" / "prepared"
            / category / "train" / "good"
        )

        prepared_files = {
            p.name for p in prepared_dir.glob("*.JPG")
        }

        expected_files = {
            Path(r["image"]).name for r in train_rows
        }

        checks = {
            "official_test_preserved":
                official_test == custom_test,

            "official_train_preserved":
                official_train == custom_train_val,

            "train_val_disjoint":
                train.isdisjoint(val),

            "train_test_disjoint":
                train.isdisjoint(test),

            "val_test_disjoint":
                val.isdisjoint(test),

            "train_val_normal_only":
                all(
                    r["label"] == "normal"
                    for r in train_rows + val_rows
                ),

            "no_duplicate_images":
                len(current_rows) == len(
                    {r["image"] for r in current_rows}
                ),

            "all_images_exist":
                all(
                    (VISA_ROOT / r["image"]).is_file()
                    for r in current_rows
                ),

            "all_anomaly_masks_exist":
                all(
                    bool(r["mask"])
                    and (VISA_ROOT / r["mask"]).is_file()
                    for r in test_rows
                    if r["label"] == "anomaly"
                ),

            "prepared_train_matches_manifest":
                prepared_files == expected_files
                and len(prepared_files) == len(train_rows),

            "valid_split_names":
                all(
                    r["split"] in ["train", "val", "test"]
                    for r in current_rows
                ),
        }

        for name, passed in checks.items():
            status = "PASS" if passed else "FAIL"
            print(f"{name}: {status}")

        report.append({
            "category": category,
            "train_count": len(train_rows),
            "validation_count": len(val_rows),
            "test_count": len(test_rows),
            "checks": checks,
            "passed": all(checks.values()),
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "split_verification.json"

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    success = all(r["passed"] for r in report)

    print("\n--- GENEL SONUC ---")
    print("BASARILI" if success else "HATALI")
    print(f"Rapor: {output_path}")

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
