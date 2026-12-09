from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "VisA"
SPLITS = ROOT / "configs" / "splits" / "visa_splits_seed42.csv"

OUT = ROOT / "results" / "controlled_experiment" / "score_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SPLITS)

CATEGORIES = ["candle", "capsules", "pcb1"]

for category in CATEGORIES:

    rows = df[
        (df["object"] == category)
        & (df["split"] == "val")
        & (df["label"] == "normal")
    ].sample(12, random_state=42)

    sheet = Image.new("RGB", (1024, 828), "white")
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(rows["image"]):

        with Image.open(DATASET / path) as source:
            image = source.convert("RGB").resize(
                (256, 256),
                Image.Resampling.BILINEAR
            )

        x = (i % 4) * 256
        y = (i // 4) * 276

        sheet.paste(image, (x, y))

        draw.text(
            (x + 5, y + 258),
            Path(path).name,
            fill="black"
        )

    output_path = OUT / f"{category}_normal_samples.png"

    sheet.save(output_path)

    print(f"{category}: PASS - 12 images")
    print(output_path)

print("NORMAL SAMPLES: PASS - 36 images")