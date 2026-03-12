import yaml
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.segmentation.predictor import load_model
from api.predict import router

from src.augmentation.augmentations import get_train_transforms, get_val_transforms
from src.dataset import PeopleClothingDataset
from torch.utils.data import DataLoader

app = FastAPI()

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

@app.on_event("startup")
def startup():
    """Load model once when the server starts."""
    with open("src/segmentation/inference_config.yaml") as f:
        config = yaml.safe_load(f)
    load_model(config)

app.include_router(router)

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)