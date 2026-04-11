from torchvision import transforms

def build_train_transforms(image_size=(224, 224), mean=0.5, std=0.25):
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomRotation(degrees=10),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=(float(mean),), std=(float(std),)),
        ]
    )


def build_eval_transforms(image_size=(224, 224), mean=0.5, std=0.25):
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(float(mean),), std=(float(std),)),
        ]
    )
