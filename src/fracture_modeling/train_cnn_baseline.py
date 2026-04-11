"""Train the scratch CNN baseline on the bone-fracture dataset."""

import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fracture_data import get_dataloaders
from fracture_modeling import FractureCNN

EPOCHS = 8
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5
IMAGE_SIZE = (224, 224)
SEED = 42
CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
PLOT_PATH = RESULTS_DIR / "train_curves_ckpt1.png"


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_curves(history, save_path):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history["train_loss"]) + 1)

    ax_loss.plot(epochs_range, history["train_loss"], label="Train Loss", linewidth=2)
    ax_loss.plot(epochs_range, history["val_loss"], label="Val Loss", linewidth=2)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Training & Validation Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_acc.plot(epochs_range, history["train_acc"], label="Train Acc", linewidth=2)
    ax_acc.plot(epochs_range, history["val_acc"], label="Val Acc", linewidth=2)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Training & Validation Accuracy")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    fig.suptitle("CNN-from-Scratch — Checkpoint 1", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved training curves → {save_path}")


@torch.no_grad()
def evaluate_test_set(model, test_loader, class_to_idx, device, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "confusion_matrix_ckpt1.png"
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    print(f"\n{'='*65}")
    print("  Test-Set Evaluation (best checkpoint)")
    print(f"{'='*65}")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix — CNN Baseline", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = range(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight="bold")

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix → {save_path}")


def main():
    device = _get_device()
    print(f"Device: {device}")

    print("Loading data pipeline …")
    train_loader, val_loader, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
        seed=SEED,
        augment=True,
    )
    num_classes = len(class_to_idx)
    print(f"Classes: {class_to_idx}  (mean={mean:.4f}, std={std:.4f})")
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    model = FractureCNN(num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR,
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_loss = float("inf")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / "cnn_best.pt"

    print(f"\n{'='*65}")
    print(f"  Starting training — max {EPOCHS} epochs")
    print(f"{'='*65}\n")

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        epoch_t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - epoch_t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{EPOCHS}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={lr_now:.2e}  ({elapsed:.1f}s)"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "class_to_idx": class_to_idx,
                    "mean": mean,
                    "std": std,
                },
                best_ckpt,
            )
            print(f"  ↳ Saved best checkpoint (val_loss={val_loss:.4f})")

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time:.1f}s  |  Best val_loss={best_val_loss:.4f}")
    print(f"Best checkpoint saved → {best_ckpt}")

    plot_curves(history, PLOT_PATH)

    print("\nLoading best checkpoint for test-set evaluation…")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    evaluate_test_set(model, test_loader, class_to_idx, device)


if __name__ == "__main__":
    main()
