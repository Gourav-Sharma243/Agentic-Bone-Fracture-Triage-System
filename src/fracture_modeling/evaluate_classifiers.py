"""Evaluate the trained classifiers and generate comparison artifacts."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fracture_data import get_dataloaders
from fracture_modeling import FractureCNN, FractureResNet18

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
SEED = 42

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")

CNN_CKPT = CHECKPOINT_DIR / "cnn_best.pt"
RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"

ROC_PLOT_PATH = RESULTS_DIR / "roc_curves_comparison.png"
REPORT_PATH = RESULTS_DIR / "final_metrics_report.txt"
CNN_CM_PATH = RESULTS_DIR / "cnn_confusion_matrix_ckpt1.png"
RESNET_CM_PATH = RESULTS_DIR / "resnet_confusion_matrix_ckpt1.png"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)

        probs = torch.softmax(outputs, dim=1)
        pred_labels = torch.argmax(probs, dim=1)

        # probability of the "fractured" class = class index 1
        fracture_probs = probs[:, 1]

        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(pred_labels.cpu().numpy().tolist())
        all_probs.extend(fracture_probs.cpu().numpy().tolist())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def plot_confusion_matrix(cm, class_names, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
                fontweight="bold",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_model(model_name, model, loader, class_names, device, cm_save_path):
    y_true, y_pred, y_prob = run_inference(model, loader, device)

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    plot_confusion_matrix(
        cm=cm,
        class_names=class_names,
        title=f"Confusion Matrix — {model_name}",
        save_path=cm_save_path,
    )

    fpr, tpr, _ = roc_curve(y_true, y_prob)

    return {
        "name": model_name,
        "accuracy": acc,
        "auc": auc,
        "report": report,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
    }


def load_cnn_checkpoint(device, num_classes):
    if not CNN_CKPT.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CNN_CKPT}")

    model = FractureCNN(num_classes=num_classes).to(device)
    ckpt = torch.load(CNN_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_resnet_checkpoint(device, num_classes):
    if not RESNET_CKPT.exists():
        raise FileNotFoundError(f"Missing checkpoint: {RESNET_CKPT}")

    model = FractureResNet18(num_classes=num_classes, freeze_backbone=False).to(device)
    ckpt = torch.load(RESNET_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def save_roc_plot(cnn_results, resnet_results):
    plt.figure(figsize=(7, 6))

    plt.plot(
        cnn_results["fpr"],
        cnn_results["tpr"],
        linewidth=2,
        label=f'CNN (AUC = {cnn_results["auc"]:.4f})',
    )
    plt.plot(
        resnet_results["fpr"],
        resnet_results["tpr"],
        linewidth=2,
        label=f'ResNet-18 (AUC = {resnet_results["auc"]:.4f})',
    )
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random baseline")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison — Checkpoint 1", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()


def save_report(cnn_results, resnet_results, class_names):
    report_text = []
    report_text.append("Checkpoint 1 — Final Evaluation Metrics")
    report_text.append("=" * 60)
    report_text.append(f"Classes: {class_names}")
    report_text.append("")

    for results in [cnn_results, resnet_results]:
        report_text.append(f"{results['name']}")
        report_text.append("-" * 60)
        report_text.append(f"Accuracy: {results['accuracy']:.4f}")
        report_text.append(f"AUC-ROC : {results['auc']:.4f}")
        report_text.append("")
        report_text.append("Classification Report:")
        report_text.append(results["report"])
        report_text.append("Confusion Matrix:")
        report_text.append(str(results["confusion_matrix"]))
        report_text.append("")

    if cnn_results["accuracy"] > resnet_results["accuracy"]:
        better_acc = "CNN"
    else:
        better_acc = "ResNet-18"

    if cnn_results["auc"] > resnet_results["auc"]:
        better_auc = "CNN"
    else:
        better_auc = "ResNet-18"

    report_text.append("Summary Comparison")
    report_text.append("-" * 60)
    report_text.append(f"Better accuracy: {better_acc}")
    report_text.append(f"Better AUC-ROC : {better_auc}")
    report_text.append("")

    REPORT_PATH.write_text("\n".join(report_text), encoding="utf-8")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    print("Loading dataloaders...")
    _, _, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
        seed=SEED,
        augment=True,
    )

    print(f"Class mapping: {class_to_idx}")
    print(f"Normalization mean={mean:.4f}, std={std:.4f}")

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    num_classes = len(class_names)

    print("Loading CNN checkpoint...")
    cnn_model = load_cnn_checkpoint(device, num_classes)

    print("Loading ResNet-18 checkpoint...")
    resnet_model = load_resnet_checkpoint(device, num_classes)

    print("Evaluating CNN...")
    cnn_results = evaluate_model(
        model_name="CNN Baseline",
        model=cnn_model,
        loader=test_loader,
        class_names=class_names,
        device=device,
        cm_save_path=CNN_CM_PATH,
    )

    print("Evaluating ResNet-18...")
    resnet_results = evaluate_model(
        model_name="ResNet-18 Fine-Tune",
        model=resnet_model,
        loader=test_loader,
        class_names=class_names,
        device=device,
        cm_save_path=RESNET_CM_PATH,
    )

    print("Saving ROC comparison plot...")
    save_roc_plot(cnn_results, resnet_results)

    print("Saving final metrics report...")
    save_report(cnn_results, resnet_results, class_names)

    print("\nDone.")
    print(f"Saved: {CNN_CM_PATH}")
    print(f"Saved: {RESNET_CM_PATH}")
    print(f"Saved: {ROC_PLOT_PATH}")
    print(f"Saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
