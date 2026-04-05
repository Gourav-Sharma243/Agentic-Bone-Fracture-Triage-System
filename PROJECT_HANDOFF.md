# Project Handoff Summary

## What this project is

This is a CMPT 419 project for binary bone-fracture classification from X-ray images. The current codebase focuses on training and evaluating two image classifiers:

1. A custom CNN trained from scratch.
2. A pretrained ResNet-18 adapted to grayscale X-ray images and fine-tuned on the dataset.

The project is organized around two checkpoints:

- Checkpoint 1: dataset setup, baseline CNN, ResNet-18 transfer learning, evaluation, and report artifacts.
- Checkpoint 2: threshold tuning for the ResNet-18 classifier so fracture sensitivity can be controlled.

## Dataset

The dataset is a bone fracture classification dataset with three splits:

- `train`
- `val`
- `test`

Class labels are ordered as:

- `not fractured`
- `fractured`

Supported image types in the data loader are:

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`

The loader converts images to grayscale, so the models operate on 1-channel input.

Current dataset counts recorded in the report:

- Train: 4,606 fractured, 4,640 not fractured
- Validation: 337 fractured, 492 not fractured
- Test: 238 fractured, 268 not fractured

## Repo layout

- `src/amazing/`
  - `data.py`: dataset discovery, dataset class, mean/std computation, dataloader construction
  - `augmentations.py`: training and evaluation transforms
  - `model.py`: scratch CNN baseline
  - `resnet_model.py`: grayscale ResNet-18 adaptation and freeze/unfreeze helpers
  - `__init__.py`: package exports
- `src/checkpoint_1/`
  - `task1.py`: download and inspect dataset from Kaggle
  - `task2.py`: smoke-test the dataloaders
  - `task3.py`: train/evaluate the custom CNN baseline
  - `task4.py`: train/evaluate the ResNet-18 transfer-learning model
  - `task5.py`: final evaluation and comparison report for checkpoint 1
- `src/checkpoint_2/`
  - `task2.py`: threshold tuning for the ResNet-18 model
  - `task4.py`: empty right now
  - `task5.py`: empty right now
- `checkpoints/`
  - `cnn_best.pt`
  - `resnet18_best.pt`
- `results/`
  - report text files and generated plots/metrics

## Core code behavior

### Data pipeline

`src/amazing/data.py` is the most important support module.

Key behaviors:

- Automatically finds the dataset root under `data/` by looking for `train`, `val`, and `test` directories.
- Keeps class order stable, preferring `not fractured` first and `fractured` second.
- Uses a custom `BoneFractureDataset` that skips unreadable images rather than crashing immediately.
- Computes training mean and standard deviation from the training split and uses those values for normalization.
- Returns train/validation/test dataloaders plus `class_to_idx`, `mean`, and `std`.

Transforms:

- Training: resize, random rotation, horizontal flip, brightness/contrast jitter, tensor conversion, normalization.
- Evaluation: resize, tensor conversion, normalization.

### CNN baseline

`src/amazing/model.py` defines `FractureCNN`.

It is a 4-block grayscale CNN with:

- Conv2d -> BatchNorm -> ReLU -> MaxPool repeated four times
- Adaptive average pooling to 4x4
- Fully connected head with dropout
- Final output dimension of 2 classes

This model is the from-scratch baseline used in checkpoint 1.

### ResNet-18 model

`src/amazing/resnet_model.py` defines `FractureResNet18`.

Important implementation details:

- Starts from `torchvision.models.resnet18` with pretrained weights.
- Replaces the first convolution to accept 1-channel grayscale input.
- Initializes the new conv1 weights by averaging the original RGB weights across channels.
- Replaces the final fully connected layer for binary classification.
- Supports freezing the backbone for head training and unfreezing later for full fine-tuning.

## Training and evaluation flow

### Checkpoint 1

`task3.py` trains the scratch CNN.

Training setup:

- Epochs: 8
- Batch size: 32
- Optimizer: Adam
- Learning rate: 1e-3
- Weight decay: 1e-4
- Scheduler: ReduceLROnPlateau
- Image size: 224x224
- Seed: 42

It saves the best checkpoint to `checkpoints/cnn_best.pt` and writes training curves to `results/train_curves_ckpt1.png`.

`task4.py` trains the ResNet-18 model in two phases:

- Phase 1: train only the new classification head with the backbone frozen.
- Phase 2: unfreeze the backbone and fine-tune the full model.

Training setup:

- Phase 1 epochs: 5
- Phase 2 epochs: 5
- Batch size: 32
- Head learning rate: 1e-3
- Fine-tune learning rate: 1e-4
- Weight decay: 1e-4
- Scheduler: ReduceLROnPlateau
- Image size: 224x224
- Seed: 42

It saves the best checkpoint to `checkpoints/resnet18_best.pt` and writes comparison plots to `results/train_curves_ckpt1.png` and `results/confusion_matrix_ckpt1.png`.

### Checkpoint 1 final evaluation

`task5.py` loads both best checkpoints and compares them on the test split.

It produces:

- Test-set confusion matrices for both models
- ROC curve comparison
- Final text report with accuracy, AUC, precision/recall/F1, and confusion matrices

## Current results

From `results/final_metrics_report.txt`:

### CNN baseline

- Accuracy: 0.9012
- AUC-ROC: 0.9592
- Confusion matrix:

```text
[[247  21]
 [ 29 209]]
```

### ResNet-18 fine-tune

- Accuracy: 0.9862
- AUC-ROC: 0.9994
- Confusion matrix:

```text
[[268   0]
 [  7 231]]
```

Conclusion from checkpoint 1:

- ResNet-18 is clearly the better model.
- It has higher accuracy, much higher AUC, and fewer false negatives.
- The project moved forward using ResNet-18 as the main model.

## Threshold tuning

`src/checkpoint_2/task2.py` tunes the decision threshold on the validation set for the ResNet-18 model.

Goal:

- Reach at least 95% sensitivity for the fracture class.

Current saved threshold in `results/optimal_threshold.json`:

- Optimal threshold: 0.7494622468948364
- Sensitivity: 0.9603658536585366
- Specificity: 0.9979674796747967
- Target sensitivity: 0.95
- Youden threshold: 0.3279077708721161
- Youden sensitivity: 0.9878048780487805
- Youden specificity: 0.9878048780487805
- AUC-ROC: 0.9989279694626214

It also writes threshold-analysis plots and confusion matrices for validation and test evaluation at both the default threshold and the tuned threshold.

## Generated artifacts already present

The `results/` folder currently contains:

- `Checkpoint_1.md`
- `final_metrics_report.txt`
- `optimal_threshold.json`
- `dataset_preview.png`
- `train_curves_ckpt1.png`
- `confusion_matrix_ckpt1.png`
- `cnn_confusion_matrix_ckpt1.png`
- `resnet_confusion_matrix_ckpt1.png`
- `roc_curves_comparison.png`
- `threshold_analysis.png`
- `cm_val_optimal_threshold.png`
- `cm_test_default_threshold.png`
- `cm_test_optimal_threshold.png`

## Important implementation notes

- The README is still a template and does not yet describe the actual project in full.
- `src/checkpoint_2/task4.py` and `src/checkpoint_2/task5.py` are currently empty.
- The project assumes the dataset is available under `data/` in the expected train/val/test structure.
- Kaggle credentials are used in `task1.py` for dataset download if the dataset needs to be recreated.
- The code uses `matplotlib` in non-interactive `Agg` mode so plots can be saved in headless environments.

## If someone is picking this up next

The most useful files to read first are:

- `src/amazing/data.py`
- `src/amazing/model.py`
- `src/amazing/resnet_model.py`
- `src/checkpoint_1/task3.py`
- `src/checkpoint_1/task4.py`
- `src/checkpoint_1/task5.py`
- `src/checkpoint_2/task2.py`

The main open question is how checkpoint 2 should continue beyond threshold tuning, since the later checkpoint files are empty.