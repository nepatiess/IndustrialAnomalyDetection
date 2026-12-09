
import gc
import time
import platform

import numpy as np
import pandas as pd
import torch

from PIL import Image

from evaluate_multicategory_test import (
    ROOT,
    DEVICE,
    TRANSFORM,
    load_model,
    load_test_samples,
)

from evaluate_padim_test import load_padim


CATEGORIES = ["candle", "capsules", "pcb1"]
MODELS = ["baseline", "lighting", "padim"]

WARMUP = 20
REPEATS = 100
BATCH_SIZE = 1
MIB = 1024 ** 2

OUTPUT_DIR = ROOT / "results" / "benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def get_model_sizes(model):
    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    return (
        parameter_bytes / MIB,
        buffer_bytes / MIB,
    )


def get_model(category, model_name):
    if model_name == "padim":
        path = (
            ROOT / "results" / "models"
            / "padim" / category
            / "padim_model.pt"
        )

        model = load_padim(category)

    else:
        path = (
            ROOT / "results" / "models"
            / "patchcore" / category
            / f"{model_name}_memory_bank.pt"
        )

        model = load_model(path)

    model.eval()

    return model, path


def prepare_inputs(category):
    samples = load_test_samples(category)

    normal = [
        sample for sample in samples
        if sample["label"] == 0
    ][:5]

    anomaly = [
        sample for sample in samples
        if sample["label"] == 1
    ][:5]

    tensors = []

    for sample in normal + anomaly:
        with Image.open(sample["image_path"]) as source:
            image = source.convert("RGB")

        tensor = (
            TRANSFORM(image)
            .unsqueeze(0)
            .to(DEVICE)
        )

        tensors.append(tensor)

    return tensors


def benchmark(category, model_name, inputs):
    print(f"\n--- {category.upper()} / {model_name.upper()} ---")

    gc.collect()

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    model, checkpoint_path = get_model(
        category, model_name
    )

    parameter_mb, buffer_mb = get_model_sizes(model)

    checkpoint_mb = (
        checkpoint_path.stat().st_size / MIB
    )

    times = []

    with torch.inference_mode():

        print("Warm-up basliyor...")

        for i in range(WARMUP):
            output = model.model(
                inputs[i % len(inputs)]
            )
            del output

        synchronize()

        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()

            initial_memory = (
                torch.cuda.memory_allocated() / MIB
            )
        else:
            initial_memory = None

        print("Inference olcumu basliyor...")

        for i in range(REPEATS):
            tensor = inputs[i % len(inputs)]

            synchronize()

            start = time.perf_counter()

            output = model.model(tensor)

            synchronize()

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed_ms)

            del output

        if DEVICE == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated() / MIB
            )

            extra_memory = (
                peak_memory - initial_memory
            )
        else:
            peak_memory = None
            extra_memory = None

    times = np.asarray(times)

    mean_ms = float(np.mean(times))

    row = {
        "category": category,
        "model": model_name,
        "device": DEVICE,
        "gpu": (
            torch.cuda.get_device_name(0)
            if DEVICE == "cuda"
            else "CPU"
        ),
        "os": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "batch_size": BATCH_SIZE,
        "image_size": "256x256",
        "benchmark_images": len(inputs),
        "warmup": WARMUP,
        "repeats": REPEATS,
        "checkpoint_size_mib": checkpoint_mb,
        "parameter_size_mib": parameter_mb,
        "buffer_size_mib": buffer_mb,
        "total_tensor_size_mib": (
            parameter_mb + buffer_mb
        ),
        "mean_inference_ms": mean_ms,
        "std_inference_ms": float(
            np.std(times, ddof=1)
        ),
        "median_inference_ms": float(
            np.median(times)
        ),
        "p95_inference_ms": float(
            np.percentile(times, 95)
        ),
        "min_inference_ms": float(np.min(times)),
        "max_inference_ms": float(np.max(times)),
        "fps": 1000 / mean_ms,
        "initial_gpu_memory_mib": initial_memory,
        "peak_gpu_memory_mib": peak_memory,
        "extra_gpu_memory_mib": extra_memory,
    }

    print(f"Checkpoint: {checkpoint_mb:.2f} MiB")
    print(f"Parametreler: {parameter_mb:.2f} MiB")
    print(f"Buffer: {buffer_mb:.2f} MiB")
    print(f"Ortalama inference: {mean_ms:.3f} ms")
    print(f"P95: {row['p95_inference_ms']:.3f} ms")
    print(f"FPS: {row['fps']:.2f}")

    if peak_memory is not None:
        print(f"Peak GPU: {peak_memory:.2f} MiB")
        print(f"Ek GPU bellek: {extra_memory:.2f} MiB")

    detail_rows = [
        {
            "category": category,
            "model": model_name,
            "iteration": i + 1,
            "inference_ms": value,
        }
        for i, value in enumerate(times)
    ]

    del model
    gc.collect()

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return row, detail_rows


def main():
    if DEVICE != "cuda":
        raise RuntimeError(
            "Adil karsilastirma icin CUDA gerekli."
        )

    print(f"Cihaz: {DEVICE}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Warm-up: {WARMUP}")
    print(f"Tekrar: {REPEATS}")
    print(f"Batch size: {BATCH_SIZE}")

    summary_rows = []
    all_details = []

    for category in CATEGORIES:
        inputs = prepare_inputs(category)

        for model_name in MODELS:
            row, details = benchmark(
                category,
                model_name,
                inputs,
            )

            summary_rows.append(row)
            all_details.extend(details)

            pd.DataFrame(summary_rows).to_csv(
                OUTPUT_DIR / "benchmark_summary.csv",
                index=False,
            )

            pd.DataFrame(all_details).to_csv(
                OUTPUT_DIR / "benchmark_raw_times.csv",
                index=False,
            )

        del inputs

    df = pd.DataFrame(summary_rows)

    columns = [
        "category",
        "model",
        "checkpoint_size_mib",
        "total_tensor_size_mib",
        "mean_inference_ms",
        "p95_inference_ms",
        "fps",
        "peak_gpu_memory_mib",
    ]

    print("\n--- NIHAI BENCHMARK SONUCLARI ---")

    print(
        df[columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nSonuclar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
