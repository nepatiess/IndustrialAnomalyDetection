
# Industrial Anomaly Detection Under Lighting Variations

Industrial anomaly detection using PatchCore and the VisA dataset, with a focus on robustness under lighting changes.

## Project Overview

This project investigates whether introducing lighting diversity into normal training images improves industrial anomaly detection.

## Dataset

VisA (Visual Anomaly Dataset)

Selected categories:
- Candle
- Capsules
- PCB1

The dataset is not included in this repository.

## Methods

- PatchCore baseline
- Lighting-augmented PatchCore
- PaDiM (planned)

Feature extractor:
- WideResNet50-2
- Layers: layer2 and layer3

The current PatchCore implementation uses random candidate patch sampling followed by KCenterGreedy selection.

## Experiments

- Normal and synthetic anomaly validation
- Image-level AUROC
- Pixel-level AUROC
- Lighting robustness evaluation
- Fixed-threshold evaluation

## Current Results

Candle category, synthetic validation:

| Metric | Baseline | Lighting PatchCore |
|---|---|---|
| Image AUROC | 1.0000 | 1.0000 |
| Memory Bank Size | 2048 | 2048 |
| Candidate Patches | 46080 | 46080 |

Baseline Pixel AUROC: 0.9989

These results are from synthetic validation data, not the official VisA test set.

## Technology

- Python
- PyTorch
- Anomalib
- Torchvision
- Scikit-learn

## Status

Work in progress.
