import yaml

def load_config(path="params.yaml"):
    """Load training hyperparameters from a YAML config file."""
    # safe_load avoids executing arbitrary YAML tags.
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config