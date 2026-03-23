from amazing import get_dataloaders


def main():
    train_loader, val_loader, test_loader, class_to_idx, mean, std = get_dataloaders(
        root_dir=None,
        batch_size=32,
        image_size=(224, 224),
        num_workers=0,
        seed=42,
        augment=True,
    )

    images, labels = next(iter(train_loader))
    print("Task 2 Data Pipeline Ready")
    print("train batch:", tuple(images.shape), tuple(labels.shape))
    print("class_to_idx:", class_to_idx)
    print("train mean/std:", round(mean, 6), round(std, 6))
    print("num batches:", len(train_loader), len(val_loader), len(test_loader))


if __name__ == "__main__":
    main()
