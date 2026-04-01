import pytest

from src.model.training.config import get_split_ratios


def test_get_split_ratios_reads_values_from_config():
    config = {
        "split_ratios": {
            "train": 0.8,
            "val": 0.1,
            "test": 0.1,
        }
    }

    ratios = get_split_ratios(config)

    assert ratios == {"train": 0.8, "val": 0.1, "test": 0.1}


def test_get_split_ratios_falls_back_to_defaults():
    ratios = get_split_ratios({})

    assert ratios == {"train": 0.7, "val": 0.15, "test": 0.15}


def test_get_split_ratios_rejects_invalid_sum():
    config = {
        "split_ratios": {
            "train": 0.9,
            "val": 0.1,
            "test": 0.1,
        }
    }

    with pytest.raises(ValueError, match="sum to 1.0"):
        get_split_ratios(config)
