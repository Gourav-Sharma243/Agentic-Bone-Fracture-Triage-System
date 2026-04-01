import os
import sys
import random
import shutil
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME")
KAGGLE_KEY = os.environ.get("KAGGLE_KEY")

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


if (not KAGGLE_USERNAME or not KAGGLE_KEY) and ENV_PATH.exists():
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key == "KAGGLE_USERNAME":
                    KAGGLE_USERNAME = value
                elif key == "KAGGLE_KEY":
                    KAGGLE_KEY = value


if KAGGLE_USERNAME and KAGGLE_KEY:
    os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    os.environ["KAGGLE_KEY"] = KAGGLE_KEY


def _extract_zip_long_paths(zip_path, dest_dir):
    dest_dir = os.path.abspath(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            normalized = member.filename.replace("/", os.sep)
            target = os.path.join(dest_dir, normalized)
            if sys.platform == "win32":
                target = "\\\\?\\" + os.path.normpath(target)
            if member.is_dir():
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def download_dataset():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    dataset = "bmadushanirodrigo/fracture-multi-region-x-ray-data"
    path = "data"

    if os.path.exists(path):
        print(f"Removing existing '{path}' directory...")
        shutil.rmtree(path, ignore_errors=True)

    os.makedirs(path, exist_ok=True)

    print(f"Downloading dataset '{dataset}' into '{path}'...")
    api.dataset_download_cli(dataset, unzip=False, path=path)
    zip_file = os.path.join(path, "fracture-multi-region-x-ray-data.zip")
    if not os.path.exists(zip_file):
        zips = list(Path(path).glob("*.zip"))
        if zips:
            zip_file = str(zips[0])
        else:
            print("Error: Could not find downloaded zip file.")
            return False

    print(f"Extracting {zip_file} (with long-path support)...")
    _extract_zip_long_paths(zip_file, path)

    os.remove(zip_file)
    print("Download and extraction complete.")
    return True


def sanity_checks_and_preview(base_dir="data"):
    if plt is None or mpimg is None:
        print("matplotlib is not installed. Skipping preview image generation.")
        print("To generate preview, install matplotlib: pip install matplotlib")
        return

    dataset_root = None
    for root, dirs, _files in os.walk(base_dir):
        if "train" in dirs and "val" in dirs and "test" in dirs:
            dataset_root = Path(root)
            break

    if not dataset_root:
        print(f"Could not find train/val/test splits in {base_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  Dataset Sanity Checks")
    print(f"  Root: {dataset_root}")
    print(f"{'='*60}")

    splits = ["train", "val", "test"]
    total_images = 0
    samples_for_preview = []

    for split in splits:
        split_path = dataset_root / split
        print(f"\n  Split: {split}")
        print(f"  {'-'*40}")

        if not split_path.exists():
            print(f"    WARNING: Split directory missing!")
            continue

        class_dirs = sorted([d.name for d in split_path.iterdir() if d.is_dir()])
        split_total = 0

        for cls in class_dirs:
            cls_path = split_path / cls
            images = (
                list(cls_path.glob("*.jpeg"))
                + list(cls_path.glob("*.jpg"))
                + list(cls_path.glob("*.png"))
                + list(cls_path.glob("*.bmp"))
            )
            count = len(images)
            split_total += count
            print(f"    {cls}: {count} images")

            if split == "train" and images:
                samples_for_preview.append(
                    (random.choice(images), f"{cls}")
                )

        total_images += split_total
        print(f"    {'─'*30}")
        print(f"    Subtotal: {split_total}")

    print(f"\n  Total images across all splits: {total_images}")
    print(f"{'='*60}\n")

    if samples_for_preview:
        n = len(samples_for_preview)
        print("Producing dataset_preview.png...")
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
        if n == 1:
            axes = [axes]

        for ax, (img_path, title) in zip(axes, samples_for_preview):
            try:
                img = mpimg.imread(str(img_path))
                ax.imshow(img, cmap="gray")
                ax.set_title(title, fontsize=14, fontweight="bold")
                ax.axis("off")
            except Exception as e:
                print(f"Failed to load image {img_path}: {e}")

        fig.suptitle(
            "Bone Fracture Multi-Region X-ray Dataset — Sample Preview",
            fontsize=16, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        preview_path = results_dir / "dataset_preview.png"
        plt.savefig(preview_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {preview_path.absolute()}")
    else:
        print("No images found to generate a preview.")


if __name__ == "__main__":
    success = download_dataset()
    if success:
        sanity_checks_and_preview("data")