# Industrial Anomaly Detection Under Lighting Variations

Industrial anomaly detection using PatchCore and PaDiM on the VisA dataset, with a focus on evaluating the effects of lighting augmentation on anomaly detection performance.

## Project Overview

This project investigates whether introducing lighting diversity into normal training images improves industrial anomaly detection.

The study compares a standard PatchCore model, a lighting-augmented PatchCore model, and PaDiM across three industrial object categories.

The evaluation includes image-level anomaly detection, pixel-level anomaly localization, synthetic lighting experiments, and real VisA test images.

## Dataset

**Dataset:** VisA (Visual Anomaly Dataset)

**Selected categories:**
- Candle
- Capsules
- PCB1

A fixed train/validation/test split was used with random seed 42.

| Category | Train (Normal) | Validation (Normal) | Test (Normal) | Test (Anomaly) |
|---|---:|---:|---:|---:|
| Candle | 720 | 180 | 100 | 100 |
| Capsules | 433 | 109 | 60 | 100 |
| PCB1 | 723 | 181 | 100 | 100 |

The dataset is not included in this repository.

## Methods

### 1. PatchCore Baseline

- Backbone: WideResNet50-2
- Feature layers: layer2, layer3
- Input resolution: 256 × 256
- Candidate patch sampling
- KCenterGreedy coreset selection
- Memory bank size: 2048

### 2. Lighting-Augmented PatchCore

The lighting-augmented model uses the same PatchCore architecture while introducing lighting variations during training.

The objective is to investigate whether lighting diversity improves anomaly detection performance.

### 3. PaDiM

PaDiM is included as an alternative anomaly detection method.

- Backbone: ResNet18
- Feature layers: layer1, layer2, layer3
- Selected features: 100
- Input resolution: 256 × 256

PaDiM models were trained separately for all three categories.

## Experiments

The project includes:

- PatchCore baseline training
- Lighting-augmented PatchCore training
- PaDiM training
- Brightness, contrast, and shadow ablation experiments
- Synthetic anomaly validation
- Lighting robustness evaluation
- Fixed-threshold evaluation
- Real VisA test evaluation
- Anomaly localization analysis
- Visualization of 20 selected detection cases

## Real VisA Test Results

### Image-Level AUROC

| Category | PatchCore Baseline | PatchCore Lighting | PaDiM |
|---|---:|---:|---:|
| Candle | 0.8543 | 0.8389 | **0.8644** |
| Capsules | **0.7000** | 0.6268 | 0.6282 |
| PCB1 | **0.8422** | 0.7968 | 0.8159 |

### Pixel-Level AUROC

| Category | PatchCore Baseline | PatchCore Lighting | PaDiM |
|---|---:|---:|---:|
| Candle | 0.9685 | 0.9754 | **0.9803** |
| Capsules | **0.9615** | 0.9459 | 0.9153 |
| PCB1 | 0.9789 | 0.9798 | **0.9854** |

### Average Precision (Image-Level)

| Category | PatchCore Baseline | PatchCore Lighting | PaDiM |
|---|---:|---:|---:|
| Candle | **0.8729** | 0.8500 | 0.8306 |
| Capsules | **0.8332** | 0.7776 | 0.7595 |
| PCB1 | **0.8266** | 0.8039 | 0.7806 |

## Key Findings

- Lighting augmentation did not improve image-level AUROC on the original VisA test images in any of the three categories.
- PaDiM achieved the highest image-level AUROC for Candle.
- PatchCore Baseline achieved the highest image-level AUROC for Capsules and PCB1.
- PaDiM achieved the highest pixel-level AUROC for Candle and PCB1.
- The results indicate that the effectiveness of lighting augmentation depends on the evaluation conditions and performance metric.

These findings are specific to the evaluated configurations and dataset splits.

## Visualizations

The repository includes final experimental figures in `results/visualizations/final/`.

### Model Comparison

![Model Comparison](results/visualizations/final/all_models_comparison.png)

### Lighting Robustness

![Lighting Robustness](results/visualizations/final/lighting_robustness.png)

### Ablation Study

![Ablation Study](results/visualizations/final/ablation_image_auroc.png)

## Project Structure

```text
IndustrialAnomalyDetection/
├── configs/
│   └── splits/
├── datasets/                  # Excluded from Git
├── src/
│   ├── train_patchcore.py
│   ├── train_lighting_patchcore.py
│   ├── train_lighting_ablation.py
│   ├── train_padim.py
│   ├── evaluate_multicategory_test.py
│   ├── evaluate_padim_test.py
│   ├── evaluate_real_visa_test.py
│   ├── generate_final_figures.py
│   └── generate_model_comparison.py
├── results/
│   ├── models/                # Metrics only; weights excluded
│   ├── validation/
│   ├── test/
│   └── visualizations/
│       └── final/
├── README.md
└── .gitignore
```

## Technology Stack

- Python 3.12
- PyTorch
- Torchvision
- Anomalib
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- CUDA

## Reproducibility

The project uses random seed 42 and a predefined dataset split.

The original VisA dataset must be downloaded separately and placed under `datasets/VisA/`.

Example training commands:

```bash
python src/train_patchcore.py --category candle
python src/train_lighting_patchcore.py --category candle
python src/train_padim.py --category candle
```

Example evaluation commands:

```bash
python src/evaluate_multicategory_test.py --category capsules
python src/evaluate_padim_test.py --category capsules
```

Model weights and the original dataset are excluded from Git due to their size.

## Project Status

Experimental implementation and evaluation completed.