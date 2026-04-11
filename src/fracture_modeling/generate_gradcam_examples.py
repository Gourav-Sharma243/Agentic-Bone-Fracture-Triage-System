import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fracture_data import get_dataloaders
from fracture_modeling import FractureResNet18, GradCAM


BATCH_SIZE = 1
IMAGE_SIZE = (224, 224)
SEED = 42

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"
THRESHOLD_JSON = RESULTS_DIR / "optimal_threshold.json"
OUTPUT_PATH = RESULTS_DIR / "gradcam_examples.png"


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_threshold():
    if THRESHOLD_JSON.exists():
        data = json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))
        return float(data.get("optimal_threshold", 0.5))
    return 0.5


def _load_model(device, num_classes):
    if not RESNET_CKPT.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {RESNET_CKPT}. "
            "Run src/fracture_modeling/train_resnet_classifier.py first to train the ResNet-18 model."
        )

    model = FractureResNet18(num_classes=num_classes, freeze_backbone=False).to(device)
    ckpt = torch.load(RESNET_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _predict(model, image_tensor, threshold):
    logits = model(image_tensor)
    probs = torch.softmax(logits, dim=1)[0]
    fracture_prob = float(probs[1].item())
    pred_idx = 1 if fracture_prob >= threshold else 0
    return pred_idx, fracture_prob


def _collect_examples(model, dataset, threshold, device):
    buckets = {"TP": None, "FP": None, "FN": None}

    for idx, (image_path, label) in enumerate(dataset.samples):
        image_tensor, _ = dataset[idx]
        image_tensor = image_tensor.unsqueeze(0).to(device)

        pred_idx, fracture_prob = _predict(model, image_tensor, threshold)

        case = None
        if label == 1 and pred_idx == 1:
            case = "TP"
        elif label == 0 and pred_idx == 1:
            case = "FP"
        elif label == 1 and pred_idx == 0:
            case = "FN"

        if case and buckets[case] is None:
            buckets[case] = {
                "index": idx,
                "image_path": image_path,
                "true_label": label,
                "pred_label": pred_idx,
                "fracture_prob": fracture_prob,
            }

        if all(value is not None for value in buckets.values()):
            break

    return buckets


def _make_heatmap_panel(ax, image, title):
    ax.imshow(image)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")


def _render_examples(
    model,
    gradcam,
    examples,
    class_names,
    threshold,
    save_path,
    transform,
):
    rows = []
    for case_name in ("TP", "FP", "FN"):
        example = examples.get(case_name)
        if example is None:
            rows.append((case_name, None))
            continue

        image = Image.open(example["image_path"]).convert("L").resize(IMAGE_SIZE)
        original_np = np.array(image)

        tensor = transform(image).unsqueeze(0).to(next(model.parameters()).device)
        heatmap, _, _ = gradcam.generate_heatmap(tensor, target_class=1)
        overlay = gradcam.overlay_heatmap(original_np, heatmap, alpha=0.4)

        rows.append(
            (
                case_name,
                {
                    "original": original_np,
                    "heatmap": heatmap,
                    "overlay": overlay,
                    "meta": example,
                },
            )
        )

    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    fig.suptitle(
        f"Grad-CAM Examples — threshold {threshold:.3f}",
        fontsize=16,
        fontweight="bold",
    )

    for row_idx, (case_name, payload) in enumerate(rows):
        if payload is None:
            for col_idx in range(3):
                axes[row_idx, col_idx].axis("off")
            axes[row_idx, 1].text(
                0.5,
                0.5,
                f"No {case_name} example found",
                ha="center",
                va="center",
                fontsize=12,
            )
            continue

        meta = payload["meta"]
        truth = class_names[meta["true_label"]]
        pred = class_names[meta["pred_label"]]
        caption = (
            f"{case_name} | true={truth} | pred={pred}\n"
            f"fracture_prob={meta['fracture_prob']:.3f}"
        )

        axes[row_idx, 0].imshow(payload["original"], cmap="gray")
        axes[row_idx, 0].set_title(f"{case_name} Original", fontsize=12, fontweight="bold")
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].set_ylabel(caption, fontsize=10)

        axes[row_idx, 1].imshow(payload["heatmap"], cmap="jet", vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight="bold")
        axes[row_idx, 1].axis("off")

        _make_heatmap_panel(axes[row_idx, 2], payload["overlay"], "Overlay")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def transforms_from_stats(mean, std):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=(float(mean),), std=(float(std),)),
        ]
    )


def main():
    device = _get_device()
    threshold = _load_threshold()

    _, _, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
        seed=SEED,
        augment=False,
    )

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    model = _load_model(device, num_classes=len(class_names))
    gradcam = GradCAM(model)

    examples = _collect_examples(model, test_loader.dataset, threshold, device)
    found = [name for name, data in examples.items() if data is not None]
    print(f"Found example types: {found or ['none']}")

    if not found:
        raise RuntimeError("Could not find any TP/FP/FN examples to visualize.")

    transform = transforms_from_stats(mean, std)
    _render_examples(
        model,
        gradcam,
        examples,
        class_names,
        threshold,
        OUTPUT_PATH,
        transform,
    )
    print(f"Saved Grad-CAM examples -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
