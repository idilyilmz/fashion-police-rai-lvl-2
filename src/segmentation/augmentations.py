import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(config):
    """Build augmentation pipeline from config."""
    transforms = []

    if not config["augmentation"]["enabled"]:
        return A.Compose([ToTensorV2()])
    
    if config["augmentation"]["horizontal_flip"]:
        transforms.append(A.HorizontalFlip(p=0.5))

    if config["augmentation"]["vertical_flip"]:
        transforms.append(A.VerticalFlip(p=0.5))

    transforms.append(
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=config["augmentation"]["scale_limit"],
            rotate_limit=config["augmentation"]["rotation_lmit"],
            p=0.5
        )
    )

    if config["augmentation"]["brightness_contrast"]:
        transforms.append(A.RandomBrightnessContrast(p=0.3))

    crop_cfg = config["augmentation"].get("random_crop", {})

    if crop_cfg.get("enabled"):
        transforms.append(
            A.RandomCrop(
                height=crop_cfg["height"],
                width=crop_cfg["width"],
                p=0.1
            )
        )

    transforms.append(ToTensorV2())

    return A.Compose(transforms)

def get_val_transforms():
    """No augmentation for validation, just convert to tensor."""
    return A.Compose([ToTensorV2()])