from pathlib import Path
import sys

# Ensure Python can locate the src directory
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset_validator import validate_dataset


def train_model():
    """
    Placeholder for the model training process.
    The actual machine learning model training code will be added here.
    """

    print("\n🚀 Training started...\n")

    # Future model training code will go here
    # Example:
    # model.fit(X_train, y_train)

    print("✅ Training completed")


def main():
    """
    Main pipeline for dataset validation and model training.
    """

    print("\nStarting ML pipeline...\n")

    # Step 1: Validate dataset before training
    validate_dataset(
        dataset_path="data/gender_dataset",
        classes=["male", "female"]
    )

    # Step 2: Train model
    train_model()


if __name__ == "__main__":
    main()