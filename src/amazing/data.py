import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .augmentations import build_eval_transforms, build_train_transforms


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
PREFERRED_CLASS_ORDER = ["not fractured", "fractured"]

ImageFile.LOAD_TRUNCATED_IMAGES = True


def find_dataset_root(base_dir="data"):
    base_path = Path(base_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Base data directory not found: {base_path}")

    if all((base_path / split).exists() for split in SPLITS):
        return base_path

    for path in base_path.rglob("*"):
        if path.is_dir() and all((path / split).exists() for split in SPLITS):
            return path

    raise FileNotFoundError(
        f"Could not find dataset root with {SPLITS} under: {base_path}"
    )


def _resolve_class_order(class_names):
    class_set = set(class_names)
    if set(PREFERRED_CLASS_ORDER).issubset(class_set):
        remaining = sorted(class_set.difference(PREFERRED_CLASS_ORDER))
        return PREFERRED_CLASS_ORDER + remaining
    return sorted(class_names)


class BoneFractureDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None, class_to_idx=None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform

        if split not in SPLITS:
            raise ValueError(f"Unsupported split '{split}'. Expected one of {SPLITS}.")

        self.split_dir = self.root_dir / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        discovered_classes = [d.name for d in self.split_dir.iterdir() if d.is_dir()]
        if not discovered_classes:
            raise ValueError(f"No class directories found in: {self.split_dir}")

        if class_to_idx is None:
            ordered_classes = _resolve_class_order(discovered_classes)
            self.class_to_idx = {name: idx for idx, name in enumerate(ordered_classes)}
        else:
            self.class_to_idx = dict(class_to_idx)

        self.samples = []
        for class_name, label in self.class_to_idx.items():
            class_dir = self.split_dir / class_name
            if not class_dir.exists():
                continue
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    self.samples.append((image_path, label))

        if not self.samples:
            raise ValueError(
                f"No images found in {self.split_dir} with extensions {SUPPORTED_EXTENSIONS}."
            )

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        total = len(self.samples)
        for offset in range(total):
            image_path, label = self.samples[(idx + offset) % total]
            try:
                with Image.open(image_path) as image:
                    image = image.convert("L")
                    if self.transform is not None:
                        image_tensor = self.transform(image)
                    else:
                        image_tensor = self.to_tensor(image)
                return image_tensor, int(label)
            except (OSError, UnidentifiedImageError) as exc:
                warnings.warn(
                    f"Skipping unreadable image: {image_path} ({exc})",
                    RuntimeWarning,
                )

        raise RuntimeError(
            f"Failed to load any image from split '{self.split}'. All files appear unreadable."
        )


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_train_mean_std(
    root_dir,
    split="train",
    image_size=(224, 224),
    batch_size=64,
    num_workers=0,
    class_to_idx=None,
):
    dataset = BoneFractureDataset(
        root_dir=root_dir,
        split=split,
        class_to_idx=class_to_idx,
        transform=transforms.Compose([transforms.Resize(image_size), transforms.ToTensor()]),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    pixel_count = 0

    for images, _ in loader:
        pixel_sum += images.sum().item()
        pixel_sq_sum += (images**2).sum().item()
        pixel_count += images.numel()

    mean = pixel_sum / pixel_count
    variance = max(pixel_sq_sum / pixel_count - mean**2, 1e-12)
    std = math.sqrt(variance)
    return float(mean), float(std)


def get_dataloaders(
    root_dir=None,
    batch_size=32,
    image_size=(224, 224),
    num_workers=None,
    seed=42,
    augment=True,
):
    set_seed(seed)

    if num_workers is None:
        num_workers = 0

    if root_dir is None:
        root_dir = find_dataset_root("data")
    root_path = Path(root_dir)

    train_probe = BoneFractureDataset(root_dir=root_path, split="train")
    class_to_idx = train_probe.class_to_idx
    mean, std = compute_train_mean_std(
        root_dir=root_path,
        split="train",
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        class_to_idx=class_to_idx,
    )

    train_transform = (
        build_train_transforms(image_size=image_size, mean=mean, std=std)
        if augment
        else build_eval_transforms(image_size=image_size, mean=mean, std=std)
    )
    eval_transform = build_eval_transforms(image_size=image_size, mean=mean, std=std)

    train_dataset = BoneFractureDataset(
        root_dir=root_path,
        split="train",
        transform=train_transform,
        class_to_idx=class_to_idx,
    )
    val_dataset = BoneFractureDataset(
        root_dir=root_path,
        split="val",
        transform=eval_transform,
        class_to_idx=class_to_idx,
    )
    test_dataset = BoneFractureDataset(
        root_dir=root_path,
        split="test",
        transform=eval_transform,
        class_to_idx=class_to_idx,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common_loader_args = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_loader_args,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common_loader_args)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_loader_args)

    return train_loader, val_loader, test_loader, class_to_idx, mean, std
