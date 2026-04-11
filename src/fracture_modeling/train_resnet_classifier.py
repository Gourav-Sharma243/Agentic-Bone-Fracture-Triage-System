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
from fracture_modeling import FractureResNet18

PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 5
BATCH_SIZE = 32
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
SCHEDULER_PATIENCE = 2
SCHEDULER_FACTOR = 0.5
IMAGE_SIZE = (224, 224)
SEED = 42
CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
PLOT_PATH = RESULTS_DIR / "train_curves_ckpt1.png"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix_ckpt1.png"
CNN_CKPT = CHECKPOINT_DIR / "cnn_best.pt"


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_num_workers():
    cpu_count = os.cpu_count() or 2
    if cpu_count <= 2:
        return 0
    return min(4, cpu_count // 2)


def _configure_runtime(device):
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    if device.type == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))


def _move_images(images, device):
    non_blocking = device.type == "cuda"
    if device.type == "cuda":
        return images.to(
            device,
            non_blocking=non_blocking,
            memory_format=torch.channels_last,
        )
    return images.to(device, non_blocking=non_blocking)


def _move_labels(labels, device):
    return labels.to(device, non_blocking=(device.type == "cuda"))


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = _move_images(images, device)
        labels = _move_labels(labels, device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = _move_images(images, device)
        labels = _move_labels(labels, device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total



def _load_cnn_history():

    if not CNN_CKPT.exists():
        return None
    ckpt = torch.load(CNN_CKPT, map_location="cpu", weights_only=False)
    if "history" in ckpt:
        return ckpt["history"]
    return None


def plot_combined_curves(resnet_history, save_path):

    cnn_hist = _load_cnn_history()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))


    ax = axes[0]
    epochs_r = range(1, len(resnet_history["train_loss"]) + 1)
    ax.plot(epochs_r, resnet_history["train_loss"], label="ResNet Train Loss", linewidth=2)
    ax.plot(epochs_r, resnet_history["val_loss"], label="ResNet Val Loss", linewidth=2, linestyle="--")
    if cnn_hist:
        epochs_c = range(1, len(cnn_hist["train_loss"]) + 1)
        ax.plot(epochs_c, cnn_hist["train_loss"], label="CNN Train Loss", linewidth=1.5, alpha=0.6)
        ax.plot(epochs_c, cnn_hist["val_loss"], label="CNN Val Loss", linewidth=1.5, alpha=0.6, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)


    ax = axes[1]
    ax.plot(epochs_r, resnet_history["train_acc"], label="ResNet Train Acc", linewidth=2)
    ax.plot(epochs_r, resnet_history["val_acc"], label="ResNet Val Acc", linewidth=2, linestyle="--")
    if cnn_hist:
        ax.plot(epochs_c, cnn_hist["train_acc"], label="CNN Train Acc", linewidth=1.5, alpha=0.6)
        ax.plot(epochs_c, cnn_hist["val_acc"], label="CNN Val Acc", linewidth=1.5, alpha=0.6, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training & Validation Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("CNN-from-Scratch vs ResNet-18 Fine-Tune — Checkpoint 1",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved training curves → {save_path}")



@torch.no_grad()
def evaluate_test_set(model, test_loader, class_to_idx, device,
                      save_path=None):
    if save_path is None:
        save_path = CONFUSION_MATRIX_PATH
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = _move_images(images, device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    print(f"\n{'='*65}")
    print("  Test-Set Evaluation — ResNet-18 (best checkpoint)")
    print(f"{'='*65}")
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, digits=4)
    print(report)

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix — ResNet-18 Fine-Tune",
                 fontsize=14, fontweight="bold")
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
    _configure_runtime(device)
    num_workers = _get_num_workers()
    print(f"Device: {device}")
    print(f"DataLoader workers: {num_workers}")


    print("Loading data pipeline …")
    train_loader, val_loader, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=num_workers,
        seed=SEED,
        augment=True,
    )
    num_classes = len(class_to_idx)
    print(f"Classes: {class_to_idx}  (mean={mean:.4f}, std={std:.4f})")
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")


    model = FractureResNet18(num_classes=num_classes, freeze_backbone=True).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total:,} total, {trainable:,} trainable (backbone frozen)")

    criterion = nn.CrossEntropyLoss()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / "resnet18_best.pt"

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    global_epoch = 0


    resume_phase2 = False
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        if ckpt.get("phase") == 1:
            print(f"\n  Found Phase 1 checkpoint (epoch {ckpt['epoch']}, "
                  f"val_loss={ckpt['val_loss']:.4f}, val_acc={ckpt['val_acc']:.4f})")
            print("  Skipping Phase 1 — loading weights and jumping to Phase 2.\n")
            model.load_state_dict(ckpt["model_state_dict"])
            best_val_loss = ckpt["val_loss"]
            global_epoch = ckpt["epoch"]
            resume_phase2 = True

    if not resume_phase2:

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR_HEAD, weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR,
        )

        print(f"\n{'='*65}")
        print(f"  Phase 1 — Train head only (backbone frozen) — {PHASE1_EPOCHS} epochs")
        print(f"{'='*65}\n")

        t0 = time.time()
        for epoch in range(1, PHASE1_EPOCHS + 1):
            global_epoch += 1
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
                f"Epoch {global_epoch:02d}  "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                f"lr={lr_now:.2e}  ({elapsed:.1f}s)"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": global_epoch,
                        "phase": 1,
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

        phase1_time = time.time() - t0
        print(f"\nPhase 1 complete in {phase1_time:.1f}s")


    model.unfreeze_backbone()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nUnfroze backbone — {trainable:,} trainable parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR,
    )

    print(f"\n{'='*65}")
    print(f"  Phase 2 — Fine-tune entire model — {PHASE2_EPOCHS} epochs")
    print(f"{'='*65}\n")

    t0 = time.time()
    for epoch in range(1, PHASE2_EPOCHS + 1):
        global_epoch += 1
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
            f"Epoch {global_epoch:02d}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={lr_now:.2e}  ({elapsed:.1f}s)"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": global_epoch,
                    "phase": 2,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "class_to_idx": class_to_idx,
                    "mean": mean,
                    "std": std,
                    "history": history,
                },
                best_ckpt,
            )
            print(f"  ↳ Saved best checkpoint (val_loss={val_loss:.4f})")

    phase2_time = time.time() - t0
    print(f"\nPhase 2 complete in {phase2_time:.1f}s")
    print(f"Best val_loss={best_val_loss:.4f}")


    plot_combined_curves(history, PLOT_PATH)


    print("\nLoading best checkpoint for test-set evaluation…")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    evaluate_test_set(model, test_loader, class_to_idx, device)


if __name__ == "__main__":
    main()
