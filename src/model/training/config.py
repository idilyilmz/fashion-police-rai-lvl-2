import yaml


DEFAULT_SPLIT_RATIOS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15,
}

def load_config(path="params.yaml"):
    """Load training hyperparameters from a YAML config file."""
    # safe_load avoids executing arbitrary YAML tags.
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_split_ratios(config: dict) -> dict[str, float]:
    """Return split ratios from config with defaults and validation."""

    split_config = config.get("split_ratios", {}) or {}

    ratios = {
        "train": float(split_config.get("train", DEFAULT_SPLIT_RATIOS["train"])),
        "val": float(split_config.get("val", DEFAULT_SPLIT_RATIOS["val"])),
        "test": float(split_config.get("test", DEFAULT_SPLIT_RATIOS["test"])),
    }

    if any(value < 0.0 or value > 1.0 for value in ratios.values()):
        raise ValueError("Split ratios must be between 0.0 and 1.0")

    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1.0")

    return ratios