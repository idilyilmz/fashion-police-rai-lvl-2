from src.segmentation.augmentations import get_train_transforms, get_val_transforms
from src.dataset import PeopleClothingDataset
from torch.utils.data import DataLoader
import yaml

def main():
    # load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # create datasets
    train_dataset = PeopleClothingDataset(
        raw_root="dataset/segmentation",
        split="train",
        transform=get_train_transforms(config),
    )

    val_dataset = PeopleClothingDataset(
        raw_root="dataset/segmentation",
        split="val",
        transform=get_val_transforms(), # no augmentation for validation
    )

    # create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")

if __name__ == "__main__":
    main()
