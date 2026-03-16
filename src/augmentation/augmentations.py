import albumentations
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalize():
    return albumentations.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

# Augmentation pipeline for training and validation datasets during segmentation model training
def get_train_transforms(config):
    """Build augmentation pipeline from config."""
    transforms = []

    # Always resize first to ensure consistent dimensions
    size = config["augmentation"].get("image_size", 512)
    transforms.append(albumentations.Resize(height=size, width=size))

    if not config["augmentation"]["enabled"]:
        return albumentations.Compose([
            albumentations.Resize(height=size, width=size),
            _normalize(),
            ToTensorV2(),
        ])
    
    # Add augmentations based on config settings
    if config["augmentation"]["horizontal_flip"]:
        transforms.append(albumentations.HorizontalFlip(p=0.5))
    # Vertical flip is less common for clothing, but we can include it as an option
    if config["augmentation"]["vertical_flip"]:
        transforms.append(albumentations.VerticalFlip(p=0.5))

    # Shift, scale, and rotate are common geometric augmentations
    transforms.append(
        albumentations.Affine(
            scale=(1 - config["augmentation"]["scale_limit"], 1 + config["augmentation"]["scale_limit"]),
            rotate=(-config["augmentation"]["rotation_limit"], config["augmentation"]["rotation_limit"]),
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            p=0.5
        )
    )

    # Color jittering can help with lighting variations
    if config["augmentation"]["brightness_contrast"]:
        transforms.append(albumentations.RandomBrightnessContrast(p=0.3))

    crop_cfg = config["augmentation"].get("random_crop", {})

    # Random cropping can help the model learn to focus on different parts of the image
    if crop_cfg.get("enabled"):
        transforms.append(
            albumentations.RandomCrop(
                height=crop_cfg["height"],
                width=crop_cfg["width"],
                p=0.1
            )
        )

    transforms.append(_normalize())
    transforms.append(ToTensorV2())

    return albumentations.Compose(transforms)

def get_val_transforms():
    """No augmentation for validation, just convert to tensor."""
    return albumentations.Compose([_normalize(), ToTensorV2()])