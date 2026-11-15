
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]

SCORE_DIR = (
    ROOT / "results" / "validation"
    / "lighting_scores" / "lighting"
)

THRESHOLD = 64.2660

CONDITIONS = [
    "brightness_07",
    "contrast_08",
    "contrast_12",
]


def main():
    for condition in CONDITIONS:
        path = SCORE_DIR / f"{condition}.csv"

        with path.open(
            "r", encoding="utf-8", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        # Kayit sirasi:
        # ilk 180 normal, sonraki 180 sentetik kusurlu.
        failures = []

        for index, row in enumerate(rows):
            label = int(row["label"])
            score = float(row["anomaly_score"])

            if label == 1 and score < THRESHOLD:
                synthetic_index = index - 180 + 1

                failures.append({
                    "image": (
                        f"synthetic_{synthetic_index:04d}.png"
                    ),
                    "score": score,
                })

        print(f"\n--- {condition} ---")

        if not failures:
            print("Kacirilan kusur yok.")

        for failure in failures:
            print(
                f"{failure['image']} | "
                f"Skor: {failure['score']:.4f}"
            )


if __name__ == "__main__":
    main()
