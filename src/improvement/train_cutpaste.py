
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

from preview_roi_cutpaste import roi_cutpaste


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/VisA"

BASE = ROOT / "results/improvement_experiment/cutpaste"

ROI = BASE / "roi/all"

DEST = BASE / "training"

SEED = 42
SIZE = 256
BATCH_SIZE = 8
LEARNING_RATE = 0.0001

DEVICE = torch.device("cuda")

CATEGORIES = {
    "candle": 720,
    "capsules": 433,
    "pcb1": 723,
}

CLASS_NAMES = [
    "normal",
    "cutpaste",
    "scar",
]

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def reset_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def atomic_save(data, path):

    temporary = path.with_suffix(".tmp")

    torch.save(data, temporary)

    temporary.replace(path)


class CutPasteDataset(Dataset):

    def __init__(self, category):

        self.category = category
        self.epoch = 0

        manifest_path = (
            ROI / f"roi_manifest_{category}.csv"
        )

        self.manifest_hash = sha256(manifest_path)

        self.rows = pd.read_csv(
            manifest_path
        ).sort_values("source_image").reset_index(
            drop=True
        )

        assert len(self.rows) == CATEGORIES[category]

        assert self.rows.source_image.is_unique
        assert self.rows.roi_path.is_unique
        assert (self.rows.category == category).all()
        assert (self.rows.split == "train").all()
        assert (self.rows.status == "PASS").all()

        split = pd.read_csv(
            ROOT / "configs/splits/visa_splits_seed42.csv"
        )

        expected = split[
            (split.object == category)
            & (split.split == "train")
            & (split.label == "normal")
        ]

        assert set(self.rows.source_image) == set(
            expected.image
        )

        self.verify_files()

    def verify_files(self):

        print("\nVerifying training files...")

        for row in self.rows.itertuples():

            source = DATASET / row.source_image
            roi_path = ROOT / row.roi_path

            assert source.is_file()
            assert roi_path.is_file()

            assert sha256(source) == row.source_sha256
            assert sha256(roi_path) == row.roi_sha256

            with np.load(
                roi_path,
                allow_pickle=False,
            ) as data:

                masks = data["masks"]

                assert masks.ndim == 3
                assert masks.shape[1:] == (SIZE, SIZE)
                assert len(masks) > 0
                assert masks.any()

        print("DATA INTEGRITY: PASS")

    def set_epoch(self, epoch):

        self.epoch = epoch

    def __len__(self):

        return len(self.rows) * 3

    def __getitem__(self, index):

        image_index = index // 3
        label = index % 3

        row = self.rows.iloc[image_index]

        source = DATASET / row.source_image

        with Image.open(source) as im:

            image = im.convert("RGB").resize(
                (SIZE, SIZE),
                Image.Resampling.BILINEAR,
            )

        if label != 0:

            with np.load(
                ROOT / row.roi_path,
                allow_pickle=False,
            ) as data:

                masks = data["masks"].astype(bool)

            rng = random.Random(
                SEED
                + self.epoch * 1_000_000
                + index
            )

            kind = CLASS_NAMES[label]

            try:

                image, _, metadata = roi_cutpaste(
                    image,
                    masks,
                    self.category,
                    kind,
                    rng,
                )

            except RuntimeError as error:

                raise RuntimeError(
                    f"Synthetic generation failed: "
                    f"{row.source_image} / {kind}"
                ) from error

            assert metadata[
                "outside_roi_changed_pixels"
            ] == 0

            assert metadata[
                "outside_mask_changed_pixels"
            ] == 0

        return TRANSFORM(image), label


def create_model():

    model = resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        3,
    )

    return model.to(DEVICE)


def train(category, epochs, resume, sleep_ms):

    reset_seed(SEED)

    folder = DEST / category

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = folder / "last_checkpoint.pt"

    if checkpoint_path.exists() and not resume:

        raise RuntimeError(
            "Checkpoint already exists. "
            "Use --resume to continue."
        )

    if resume and not checkpoint_path.exists():

        raise FileNotFoundError(checkpoint_path)

    dataset = CutPasteDataset(category)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda")

    start_epoch = 1
    history = []

    config = {
        "category": category,
        "seed": SEED,
        "image_size": SIZE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "backbone": "resnet18",
        "manifest_sha256": dataset.manifest_hash,
        "augmentation_sha256": sha256(
            Path(__file__).with_name(
                "preview_roi_cutpaste.py"
            )
        ),
    }

    if resume:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True,
        )

        assert checkpoint["config"] == config

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        history = checkpoint["history"]

        del checkpoint

        print(
            f"RESUME: epoch {start_epoch}"
        )

    if start_epoch > epochs:

        print("Requested epochs already completed.")
        return

    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Normal images: {len(dataset.rows)}")
    print(f"Samples per epoch: {len(dataset)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    try:

        for epoch in range(start_epoch, epochs + 1):

            reset_seed(SEED + epoch)

            dataset.set_epoch(epoch)

            generator = torch.Generator()

            generator.manual_seed(
                SEED + epoch
            )

            loader = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                pin_memory=True,
                generator=generator,
            )

            model.train()

            running_loss = 0.0
            correct = 0
            total = 0

            class_total = [0, 0, 0]
            class_correct = [0, 0, 0]

            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()

            started = time.perf_counter()

            for step, (images, labels) in enumerate(
                loader, 1
            ):

                images = images.to(
                    DEVICE,
                    non_blocking=True,
                )

                labels = labels.to(
                    DEVICE,
                    non_blocking=True,
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    logits = model(images)

                    loss = criterion(
                        logits,
                        labels,
                    )

                if not torch.isfinite(loss).item():

                    raise RuntimeError(
                        "Non-finite training loss"
                    )

                scaler.scale(loss).backward()

                scaler.step(optimizer)

                scaler.update()

                predictions = logits.argmax(dim=1)

                running_loss += (
                    loss.item() * labels.size(0)
                )

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

                for class_id in range(3):

                    selected = labels == class_id

                    class_total[class_id] += (
                        selected.sum().item()
                    )

                    class_correct[class_id] += (
                        (
                            (predictions == labels)
                            & selected
                        ).sum().item()
                    )

                if sleep_ms > 0:

                    torch.cuda.synchronize()

                    time.sleep(sleep_ms / 1000)

                if step % 20 == 0 or step == len(loader):

                    elapsed = (
                        time.perf_counter() - started
                    )

                    eta = (
                        elapsed / step
                        * (len(loader) - step)
                    )

                    print(
                        f"Epoch {epoch}/{epochs} | "
                        f"Batch {step}/{len(loader)} | "
                        f"Loss {running_loss / total:.4f} | "
                        f"Acc {100 * correct / total:.2f}% | "
                        f"ETA {eta:.0f}s",
                        flush=True,
                    )

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - started
            )

            assert total == len(dataset)

            assert class_total == [
                len(dataset.rows)
            ] * 3

            metrics = {
                "epoch": epoch,
                "loss": running_loss / total,
                "accuracy": correct / total,
                "normal_accuracy": (
                    class_correct[0] / class_total[0]
                ),
                "cutpaste_accuracy": (
                    class_correct[1] / class_total[1]
                ),
                "scar_accuracy": (
                    class_correct[2] / class_total[2]
                ),
                "epoch_seconds": elapsed,
                "peak_gpu_memory_mib": (
                    torch.cuda.max_memory_allocated()
                    / 1024**2
                ),
                "training_samples": total,
            }

            history.append(metrics)

            checkpoint = {
                "epoch": epoch,
                "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
            }

            atomic_save(
                checkpoint,
                checkpoint_path,
            )

            pd.DataFrame(history).to_csv(
                folder / "training_history.csv",
                index=False,
            )

            print("\nEPOCH COMPLETE")

            print(
                json.dumps(metrics, indent=2)
            )

            print("CHECKPOINT SAVED\n")

    except KeyboardInterrupt:

        print(
            "\nTraining stopped. "
            "Completed epochs are preserved."
        )

        print(
            "Use --resume to continue from "
            "the last completed epoch."
        )

        return

    atomic_save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epochs": epochs,
            "class_names": CLASS_NAMES,
        },
        folder / "cutpaste_resnet18.pt",
    )

    audit = {
        "category": category,
        "epochs_completed": epochs,
        "training_images": len(dataset.rows),
        "samples_per_epoch": len(dataset),
        "training_only": True,
        "official_test_used": False,
        "amp": True,
        "cpu_threads": torch.get_num_threads(),
        "sleep_ms": sleep_ms,
        "checkpoint_sha256": sha256(
            folder / "cutpaste_resnet18.pt"
        ),
        "status": "PASS",
    }

    (folder / "training_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nCUTPASTE TRAINING COMPLETE")
    print(json.dumps(audit, indent=2))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=list(CATEGORIES),
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--sleep-ms",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    assert args.epochs >= 1
    assert args.sleep_ms >= 0
    assert torch.cuda.is_available()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    cv2.setNumThreads(1)

    train(
        args.category,
        args.epochs,
        args.resume,
        args.sleep_ms,
    )


if __name__ == "__main__":
    main()
