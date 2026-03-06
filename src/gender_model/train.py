from pathlib import Path
import sys

# zodat Python de src map kan vinden
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset_validator import validate_dataset


def train_model():
    print("\nTraining gestart...\n")

    # hier komt later jullie AI model code
    # bijvoorbeeld:
    # model.fit()

    print("Training voltooid")


def main():

    validate_dataset(
        dataset_path="data/gender_dataset",
        classes=["male_faces", "female_faces"]
    )

    train_model()


if __name__ == "__main__":
    main()