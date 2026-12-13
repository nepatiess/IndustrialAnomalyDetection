
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator,
)

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from inspect_synthetic_regions_v2 import regions

DATASET = ROOT / "datasets/VisA"

SPLIT = ROOT / "configs/splits/visa_splits_seed42.csv"

BASE = ROOT / "results/improvement_experiment/cutpaste"

SAM_WEIGHTS = ROOT / "weights/sam/sam_vit_b_01ec64.pth"

CATEGORIES = {
    "candle": 720,
    "capsules": 433,
    "pcb1": 723,
}

SEED = 42
SIZE = 256


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def create_sam():

    assert SAM_WEIGHTS.is_file()
    assert torch.cuda.is_available()

    model = sam_model_registry["vit_b"](
        checkpoint=str(SAM_WEIGHTS)
    ).cuda().eval()

    return SamAutomaticMaskGenerator(
        model,
        points_per_side=32,
        points_per_batch=8,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.85,
        crop_n_layers=0,
        min_mask_region_area=0,
    )


def safe_interior(mask):

    distance = cv2.distanceTransform(
        mask.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )

    threshold = max(
        3.0,
        0.20 * float(distance.max()),
    )

    return distance >= threshold


def color_regions(rgb, category):

    mask, _, note = regions(
        rgb, category
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8)
        )
    )

    masks = []

    for j in range(1, count):

        if stats[j, cv2.CC_STAT_AREA] < 30:
            continue

        component = labels == j

        safe = safe_interior(component)

        if safe.any():
            masks.append(safe)

    return masks, note


def capsule_regions(rgb, generator):

    h, w = rgb.shape[:2]

    r, g, b = (
        rgb.astype(np.int16)
        .transpose(2, 0, 1)
    )

    green = (
        (g > r + 12)
        & (g > b + 20)
        & (g > 65)
    )

    hsv = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2HSV
    )

    vivid = (
        green
        & (hsv[:, :, 1] >= 65)
        & (hsv[:, :, 2] >= 95)
    )

    with torch.inference_mode():

        proposals = generator.generate(rgb)

    candidates = []

    for proposal in proposals:

        mask = proposal["segmentation"]

        area = int(mask.sum())

        if not area:
            continue

        fraction = area / (h * w)

        if not 0.005 <= fraction <= 0.028:
            continue

        green_ratio = float(green[mask].mean())
        vivid_ratio = float(vivid[mask].mean())

        if green_ratio < 0.45 or vivid_ratio < 0.35:
            continue

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            continue

        contour = max(
            contours,
            key=cv2.contourArea,
        )

        _, (a, b), _ = cv2.minAreaRect(
            contour
        )

        aspect = max(a, b) / max(min(a, b), 1)

        fill = area / max(a * b, 1)

        solidity = (
            cv2.contourArea(contour)
            / max(
                cv2.contourArea(
                    cv2.convexHull(contour)
                ),
                1,
            )
        )

        if not 1.5 <= aspect <= 4.5:
            continue

        if not 0.60 <= fill <= 1.10:
            continue

        if solidity < 0.80:
            continue

        ys, xs = np.where(mask)

        center = np.array([
            xs.mean(),
            ys.mean(),
        ])

        score = (
            proposal["predicted_iou"]
            * proposal["stability_score"]
            * (0.5 + 0.5 * vivid_ratio)
        )

        candidates.append({
            "mask": mask,
            "area": area,
            "center": center,
            "score": score,
            "vivid_ratio": vivid_ratio,
        })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    kept = []

    # Remove overlapping proposals.
    for item in candidates:

        duplicate = False

        for other in kept:

            intersection = np.count_nonzero(
                item["mask"] & other["mask"]
            )

            minimum = min(
                item["area"],
                other["area"],
            )

            union = (
                item["area"]
                + other["area"]
                - intersection
            )

            iou = intersection / union
            overlap = intersection / minimum

            distance = np.linalg.norm(
                item["center"] - other["center"]
            )

            if (
                iou > 0.30
                or overlap > 0.40
                or (
                    overlap > 0.15
                    and distance < 0.35 * np.sqrt(minimum)
                )
            ):

                duplicate = True
                break

        if not duplicate:
            kept.append(item)

    # Preserve the previous conservative
    # adjacent-shadow rejection rule.
    geometry = []

    for item in kept:

        ys, xs = np.where(item["mask"])

        points = np.column_stack(
            (xs, ys)
        ).astype(np.float32)

        _, axes = cv2.PCACompute(
            points,
            mean=None,
        )

        u = axes[0]

        v = np.array([
            -u[1], u[0]
        ])

        geometry.append((
            u,
            float(np.ptp(points @ u)),
            float(np.ptp(points @ v)),
            float(np.median(
                hsv[:, :, 2][item["mask"]]
            )),
            item["vivid_ratio"],
        ))

    rejected = set()

    for j, item in enumerate(kept):

        u, length, width, brightness, vividness = (
            geometry[j]
        )

        for k, other in enumerate(kept):

            if j == k:
                continue

            qu, ql, qw, qb, qv = geometry[k]

            delta = (
                item["center"] - other["center"]
            )

            along = abs(float(delta @ qu))

            across = abs(float(
                delta @ np.array([-qu[1], qu[0]])
            ))

            if (
                abs(float(u @ qu)) >= 0.94
                and along <= 0.30 * ql
                and 0.20 * qw <= across <= 1.05 * qw
                and 0.65 <= length / max(ql, 1) <= 1.35
                and brightness <= 0.78 * qb
                and vividness <= qv - 0.12
            ):

                rejected.add(j)
                break

    masks = []

    for j, item in enumerate(kept):

        if j in rejected:
            continue

        safe = (
            safe_interior(item["mask"])
            & vivid
        )

        if safe.any():
            masks.append(safe)

    note = (
        f"proposals={len(proposals)}, "
        f"kept={len(kept)}, "
        f"shadow_rejected={len(rejected)}"
    )

    return masks, note


def resize_masks(masks):

    resized = []

    for mask in masks:

        small = cv2.resize(
            mask.astype(np.uint8),
            (SIZE, SIZE),
            interpolation=cv2.INTER_NEAREST,
        )

        # Additional safety margin at
        # the actual training resolution.
        small = cv2.erode(
            small,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        small = small.astype(bool)

        if small.sum() >= 20:
            resized.append(small)

    if not resized:

        return np.empty(
            (0, SIZE, SIZE),
            dtype=bool,
        )

    return np.stack(resized)


def save_preview(image, masks, path):

    rgb = np.asarray(
        image.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )
    ).copy()

    union = masks.any(axis=0)

    overlay = rgb.copy()

    overlay[union] = (
        rgb[union] * 0.50
        + np.array([255, 40, 40]) * 0.50
    ).astype(np.uint8)

    mask_rgb = np.repeat(
        (union.astype(np.uint8) * 255)[:, :, None],
        3,
        axis=2,
    )

    sheet = np.concatenate(
        [rgb, mask_rgb, overlay],
        axis=1,
    )

    Image.fromarray(sheet).save(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["preview", "all"],
        default="preview",
    )

    parser.add_argument(
        "--category",
        choices=list(CATEGORIES) + ["all"],
        default="all",
    )

    args = parser.parse_args()

    dest = BASE / "roi" / args.mode

    dest.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(SPLIT)

    categories = (
        list(CATEGORIES)
        if args.category == "all"
        else [args.category]
    )

    generator = None

    records = []

    for category in categories:

        rows = df[
            (df.object == category)
            & (df.split == "train")
            & (df.label == "normal")
        ].sort_values("image")

        assert len(rows) == CATEGORIES[category]
        assert rows.image.is_unique

        if args.mode == "preview":

            rows = rows.sample(
                8,
                random_state=SEED,
            ).sort_values("image")

        folder = dest / category

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        if category == "capsules":

            generator = create_sam()

        for i, row in enumerate(
            rows.itertuples(), 1
        ):

            source = DATASET / row.image

            with Image.open(source) as im:

                image = im.convert("RGB")

            rgb = np.asarray(image)

            if category == "capsules":

                masks, note = capsule_regions(
                    rgb,
                    generator,
                )

            else:

                masks, note = color_regions(
                    rgb,
                    category,
                )

            masks = resize_masks(masks)

            union = masks.any(axis=0)

            stem = Path(row.image).stem

            mask_path = (
                folder / f"{stem}_roi.npz"
            )

            np.savez_compressed(
                mask_path,
                masks=masks,
            )

            status = (
                "PASS" if len(masks) else "FAIL"
            )

            if args.mode == "preview":

                save_preview(
                    image,
                    masks,
                    folder / f"{stem}_preview.png",
                )

            records.append({
                "category": category,
                "split": "train",
                "source_image": row.image,
                "source_sha256": sha256(source),
                "roi_path": mask_path.relative_to(
                    ROOT
                ).as_posix(),
                "roi_sha256": sha256(mask_path),
                "region_count": len(masks),
                "roi_pixels": int(union.sum()),
                "roi_coverage": float(union.mean()),
                "status": status,
                "note": note,
            })

            print(
                f"{category}: {i}/{len(rows)} "
                f"{stem} | regions={len(masks)} "
                f"| coverage={union.mean():.4f} "
                f"| {status}",
                flush=True,
            )

        if generator is not None:

            del generator
            generator = None

            torch.cuda.empty_cache()

    manifest = pd.DataFrame(records)

    manifest.to_csv(
        dest / f"roi_manifest_{args.category}.csv",
        index=False,
    )

    passed = int(
        (manifest.status == "PASS").sum()
    )

    failed = len(manifest) - passed

    audit = {
        "mode": args.mode,
        "categories": categories,
        "image_size": SIZE,
        "processed_images": len(manifest),
        "passed_images": passed,
        "failed_images": failed,
        "training_only": True,
        "official_test_used": False,
        "model_training_performed": False,
    }

    (
        dest / f"roi_audit_{args.category}.json"
    ).write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nROI PREPARATION COMPLETE")

    print(
        manifest.groupby("category")[
            ["region_count", "roi_coverage"]
        ].agg(["min", "mean", "max"])
        .to_string()
    )

    print(json.dumps(audit, indent=2))
    print(f"Output: {dest}")


if __name__ == "__main__":
    main()
