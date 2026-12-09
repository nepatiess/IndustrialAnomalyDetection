
import gc

import pandas as pd
import torch

import benchmark_models as bm
import evaluate_patchcore_resolution384 as eval384


CATEGORY = "capsules"

OUTPUT_DIR = (
    bm.ROOT / "results" / "benchmark" / "extra_models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": 256,
    "lighting": 256,
    "padim": 256,
    "bank8192": 256,
    "resolution384": 384,
    "resolution384_patch256": 384,
}

TRANSFORM_256 = bm.TRANSFORM
TRANSFORM_384 = eval384.TRANSFORM


def main():
    if bm.DEVICE != "cuda":
        raise RuntimeError("CUDA gerekli.")

    print(f"Cihaz: {bm.DEVICE}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Kategori: {CATEGORY}")
    print(f"Warm-up: {bm.WARMUP}")
    print(f"Tekrar: {bm.REPEATS}")
    print(f"Batch size: {bm.BATCH_SIZE}")

    summary_rows = []
    detail_rows = []

    for model_name, image_size in MODELS.items():

        bm.TRANSFORM = (
            TRANSFORM_256
            if image_size == 256
            else TRANSFORM_384
        )

        inputs = bm.prepare_inputs(CATEGORY)

        assert len(inputs) == 10

        for tensor in inputs:
            assert tuple(tensor.shape) == (
                1, 3, image_size, image_size
            )

        print(f"\nCozunurluk: {image_size}x{image_size}")

        row, details = bm.benchmark(
            CATEGORY,
            model_name,
            inputs,
        )

        # Mevcut benchmark fonksiyonundaki sabit
        # cozunurluk bilgisini gercek degerle degistir.
        row["image_size"] = f"{image_size}x{image_size}"

        for detail in details:
            detail["image_size"] = row["image_size"]

        summary_rows.append(row)
        detail_rows.extend(details)

        del inputs
        gc.collect()
        torch.cuda.empty_cache()

    bm.TRANSFORM = TRANSFORM_256

    summary = pd.DataFrame(summary_rows)
    details = pd.DataFrame(detail_rows)

    assert len(summary) == 6
    assert summary["model"].is_unique
    assert len(details) == 600

    assert (
        details.groupby("model").size() == bm.REPEATS
    ).all()

    assert (
        summary["mean_inference_ms"] > 0
    ).all()

    assert (
        summary["peak_gpu_memory_mib"] > 0
    ).all()

    summary.to_csv(
        OUTPUT_DIR / "capsules_benchmark_summary.csv",
        index=False,
    )

    details.to_csv(
        OUTPUT_DIR / "capsules_benchmark_raw_times.csv",
        index=False,
    )

    columns = [
        "model",
        "image_size",
        "checkpoint_size_mib",
        "total_tensor_size_mib",
        "mean_inference_ms",
        "std_inference_ms",
        "p95_inference_ms",
        "fps",
        "peak_gpu_memory_mib",
    ]

    print("\n--- NIHAI BENCHMARK SONUCLARI ---")

    print(
        summary[columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nModel sayisi: {len(summary)}")
    print(f"Olcum sayisi: {len(details)}")
    print("Dogrulama: BASARILI")
    print(f"Sonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
