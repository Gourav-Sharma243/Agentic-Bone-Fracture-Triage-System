import json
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
from fracture_modeling import FractureResNet18

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
SEED = 42
TARGET_SENSITIVITY = 0.95          

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"

THRESHOLD_JSON = RESULTS_DIR / "optimal_threshold.json"
THRESHOLD_PLOT = RESULTS_DIR / "threshold_analysis.png"
CM_VAL_OPTIMAL = RESULTS_DIR / "cm_val_optimal_threshold.png"
CM_TEST_DEFAULT = RESULTS_DIR / "cm_test_default_threshold.png"
CM_TEST_OPTIMAL = RESULTS_DIR / "cm_test_optimal_threshold.png"


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_resnet_checkpoint(device, num_classes):
    if not RESNET_CKPT.exists():
        raise FileNotFoundError(
            f"Missing ResNet-18 checkpoint: {RESNET_CKPT}\n"
            "Run src/fracture_modeling/train_resnet_classifier.py first to train the model."
        )
    model = FractureResNet18(num_classes=num_classes, freeze_backbone=False).to(device)
    ckpt = torch.load(RESNET_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def collect_probabilities(model, loader, device):
    model.eval()
    all_labels = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        fracture_probs = probs[:, 1]

        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(fracture_probs.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


def find_optimal_threshold(y_true, y_prob, target_sens=TARGET_SENSITIVITY):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    j_scores = tpr - fpr
    best_j_idx = np.argmax(j_scores)
    youden_threshold = float(thresholds[best_j_idx])
    valid_mask = tpr >= target_sens
    if not np.any(valid_mask):
        print(f"  ⚠  Could not reach {target_sens:.0%} sensitivity; "
              f"using max-sensitivity threshold instead.")
        best_idx = np.argmax(tpr)
    else:
        valid_indices = np.where(valid_mask)[0]
        best_idx = valid_indices[np.argmin(fpr[valid_indices])]

    optimal_threshold = float(thresholds[best_idx])
    optimal_sensitivity = float(tpr[best_idx])
    optimal_specificity = float(1.0 - fpr[best_idx])

    return {
        "optimal_threshold": optimal_threshold,
        "sensitivity": optimal_sensitivity,
        "specificity": optimal_specificity,
        "target_sensitivity": target_sens,
        "youden_threshold": youden_threshold,
        "youden_sensitivity": float(tpr[best_j_idx]),
        "youden_specificity": float(1.0 - fpr[best_j_idx]),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }


def plot_threshold_analysis(info, save_path):
    fpr = info["fpr"]
    tpr = info["tpr"]
    thresholds = info["thresholds"]
    specificity = 1.0 - fpr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(fpr, tpr, linewidth=2.5, color="#2563eb",
             label=f'ROC (AUC = {info["auc"]:.4f})')
    ax1.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="grey",
             label="Random baseline")
    opt_fpr = 1.0 - info["specificity"]
    opt_tpr = info["sensitivity"]
    ax1.scatter([opt_fpr], [opt_tpr], s=120, zorder=5, color="#dc2626",
                edgecolors="black", linewidths=1.5,
                label=f'Optimal (τ={info["optimal_threshold"]:.3f})')

    youden_fpr = 1.0 - info["youden_specificity"]
    youden_tpr = info["youden_sensitivity"]
    ax1.scatter([youden_fpr], [youden_tpr], s=120, zorder=5, color="#16a34a",
                edgecolors="black", linewidths=1.5, marker="D",
                label=f'Youden (τ={info["youden_threshold"]:.3f})')

    ax1.set_xlabel("False Positive Rate", fontsize=12)
    ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax1.set_title("ROC Curve with Operating Points", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10, loc="lower right")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])

    plot_thresh = thresholds
    plot_sens = tpr
    plot_spec = specificity

    ax2.plot(plot_thresh, plot_sens, linewidth=2.5, color="#dc2626",
             label="Sensitivity (Recall)")
    ax2.plot(plot_thresh, plot_spec, linewidth=2.5, color="#2563eb",
             label="Specificity")

    ax2.axhline(y=info["target_sensitivity"], color="#dc2626", linestyle=":",
                linewidth=1.5, alpha=0.7,
                label=f'Target Sensitivity ({info["target_sensitivity"]:.0%})')
    ax2.axvline(x=info["optimal_threshold"], color="#f59e0b", linestyle="--",
                linewidth=2, alpha=0.8,
                label=f'Optimal τ = {info["optimal_threshold"]:.3f}')

    ax2.axvline(x=info["youden_threshold"], color="#16a34a", linestyle="--",
                linewidth=2, alpha=0.6,
                label=f'Youden τ = {info["youden_threshold"]:.3f}')

    ax2.set_xlabel("Decision Threshold", fontsize=12)
    ax2.set_ylabel("Rate", fontsize=12)
    ax2.set_title("Sensitivity vs Specificity at Various Thresholds",
                   fontsize=14, fontweight="bold")
    ax2.legend(fontsize=9, loc="center left")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.05])

    fig.suptitle("Threshold Tuning — Checkpoint 2", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved threshold analysis plot → {save_path}")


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
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight="bold")

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved confusion matrix → {save_path}")


def evaluate_at_threshold(y_true, y_prob, threshold, class_names, cm_save_path=None):
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*65}")
    print(f"  Metrics at threshold τ = {threshold:.4f}")
    print(f"{'='*65}")
    print(f"  Accuracy : {acc:.4f}")
    print(report)
    print("  Confusion Matrix:")
    print(f"  {cm}")

    if cm_save_path is not None:
        plot_confusion_matrix(cm, class_names,
                              f"Confusion Matrix — τ = {threshold:.3f}",
                              cm_save_path)

    return acc, cm


def main():
    device = _get_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print("Loading data pipeline …")
    _, val_loader, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
        seed=SEED,
        augment=False,     
    )
    num_classes = len(class_to_idx)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(num_classes)]
    print(f"Classes: {class_to_idx}  (mean={mean:.4f}, std={std:.4f})")

    print("Loading best ResNet-18 checkpoint …")
    model = load_resnet_checkpoint(device, num_classes)

    print("Running inference on validation set …")
    y_true_val, y_prob_val = collect_probabilities(model, val_loader, device)
    print(f"  Validation samples: {len(y_true_val)}  "
          f"(fractured={int(y_true_val.sum())}, "
          f"not-fractured={int((y_true_val == 0).sum())})")

    print(f"\nFinding optimal threshold for ≥ {TARGET_SENSITIVITY:.0%} sensitivity …")
    info = find_optimal_threshold(y_true_val, y_prob_val, TARGET_SENSITIVITY)

    print(f"\n  ▸ Optimal threshold  : {info['optimal_threshold']:.4f}")
    print(f"  ▸ Sensitivity (recall): {info['sensitivity']:.4f}")
    print(f"  ▸ Specificity         : {info['specificity']:.4f}")
    print(f"  ▸ AUC-ROC             : {info['auc']:.4f}")
    print(f"\n  ▸ Youden threshold    : {info['youden_threshold']:.4f}")
    print(f"  ▸ Youden sensitivity  : {info['youden_sensitivity']:.4f}")
    print(f"  ▸ Youden specificity  : {info['youden_specificity']:.4f}")

    evaluate_at_threshold(y_true_val, y_prob_val, info["optimal_threshold"], class_names,
                          cm_save_path=CM_VAL_OPTIMAL)

    print("\nRunning inference on test set for reference …")
    y_true_test, y_prob_test = collect_probabilities(model, test_loader, device)
    print(f"  Test samples: {len(y_true_test)}  "
          f"(fractured={int(y_true_test.sum())}, "
          f"not-fractured={int((y_true_test == 0).sum())})")

    print("\n  Test set : default threshold (0.5)")
    evaluate_at_threshold(y_true_test, y_prob_test, 0.5, class_names,
                          cm_save_path=CM_TEST_DEFAULT)

    print(f"\n  Test set : optimal threshold ({info['optimal_threshold']:.4f})")
    evaluate_at_threshold(y_true_test, y_prob_test, info["optimal_threshold"], class_names,
                          cm_save_path=CM_TEST_OPTIMAL)

    threshold_data = {
        "optimal_threshold": info["optimal_threshold"],
        "sensitivity": info["sensitivity"],
        "specificity": info["specificity"],
        "target_sensitivity": info["target_sensitivity"],
        "youden_threshold": info["youden_threshold"],
        "youden_sensitivity": info["youden_sensitivity"],
        "youden_specificity": info["youden_specificity"],
        "auc_roc": info["auc"],
    }
    THRESHOLD_JSON.write_text(json.dumps(threshold_data, indent=2), encoding="utf-8")
    print(f"\n  Saved optimal threshold → {THRESHOLD_JSON}")

    plot_threshold_analysis(info, THRESHOLD_PLOT)

    print("\n✓ Threshold tuning complete.")


if __name__ == "__main__":
    main()
