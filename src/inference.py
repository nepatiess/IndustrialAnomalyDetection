
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from controlled_common import (
    DEVICE,
    OUT,
    get_model_configs,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(
        description="Endüstriyel görüntülerde anomali tespiti"
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Analiz edilecek görüntünün yolu",
    )

    parser.add_argument(
        "--category",
        choices=["candle", "capsules", "pcb1"],
        required=True,
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "lighting", "padim"],
        default="lighting",
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[42, 123, 2026],
        default=42,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo/inference_result.png"),
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Görüntü bulunamadı: {args.image}")

    configs = get_model_configs()

    config = next(
        (
            c for c in configs
            if c.category == args.category
            and c.model == args.model
            and c.seed == args.seed
        ),
        None,
    )

    if config is None:
        parser.error("Seçilen model konfigürasyonu mevcut değil.")

    if not config.checkpoint.is_file():
        raise FileNotFoundError(config.checkpoint)

    # Önceden belirlenen kalibrasyon eşiğini yükle.
    calibration = pd.read_csv(
        OUT / "calibration/calibrated_thresholds.csv",
        float_precision="round_trip",
    ).set_index("model_id", verify_integrity=True)

    row = calibration.loc[config.model_id]
    threshold = float(row["threshold"])

    # Ağırlıkların kalibrasyon kaydıyla eşleştiğini doğrula.
    with config.checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()

    if digest != row["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 doğrulaması başarısız.")

    if int(row["image_size"]) != config.image_size:
        raise ValueError("Görüntü boyutu eşleşmiyor.")

    if not np.isfinite(threshold):
        raise ValueError("Geçersiz karar eşiği.")

    # Hazır modeli yükle ve tek görüntü üzerinde tahmin yap.
    model = load_model(config)

    score, anomaly_map = predict(
        model,
        args.image,
        config.image_size,
    )

    decision = "ANOMALILI" if score >= threshold else "NORMAL"

    print("\n--- ANOMALI TESPIT SONUCU ---")
    print(f"Model ID       : {config.model_id}")
    print(f"Cihaz          : {DEVICE}")
    print(f"Goruntu        : {args.image.name}")
    print(f"Anomali skoru  : {score:.6f}")
    print(f"Karar esigi    : {threshold:.6f}")
    print(f"Karar          : {decision}")
    print("Checkpoint SHA : PASS")

    # Orijinal görüntü ve anomali haritasını kaydet.
    with Image.open(args.image) as source:
        image = source.convert("RGB").resize(
            (anomaly_map.shape[1], anomaly_map.shape[0]),
            Image.Resampling.BILINEAR,
        )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].imshow(image)
    axes[0].set_title("Orijinal Görüntü")

    heatmap = axes[1].imshow(anomaly_map, cmap="jet")
    axes[1].set_title("Anomali Isı Haritası")

    fig.colorbar(
        heatmap,
        ax=axes[1],
        fraction=0.046,
    )

    axes[2].imshow(image)
    axes[2].imshow(anomaly_map, cmap="jet", alpha=0.45)
    axes[2].set_title("Anomali Haritası Bindirmesi")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{config.model_id} | {decision}\n"
        f"Skor: {score:.4f} | Eşik: {threshold:.4f}"
    )

    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Sonuc dosyasi  : {args.output}")
    print("INFERENCE: PASS")


if __name__ == "__main__":
    main()
