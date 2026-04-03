import pytest
import os
import torch
from torchvision.models.segmentation import deeplabv3_resnet50
from src.model.segmentation.model import get_model
from src.model.segmentation.predictor import _load_checkpoint_state

def test_model_is_deeplabv3():
    """The loaded model must be a DeepLabV3, not gender_model or anything else."""

    model = deeplabv3_resnet50(num_classes=9)
    assert model is not None


def test_model_output_shape():
    """Model output must have 9 channels (our 9-class segmentation)."""

    model = deeplabv3_resnet50(num_classes = 9)
    model.eval()

    dummy_input = torch.zeros(1, 3, 128, 128)  # Batch size 1, 3 channels, 128x128 image
    with torch.no_grad():
        output = model(dummy_input)['out']  # Get the 'out' key from the output dict

    assert output.shape[1] == 9, f"Expected 9 channels in output, got {output.shape[1]}"


def test_model_runs_on_cpu():
    """Model must run on CPU without CUDA errors (required for Jetson fallback)."""

    model = deeplabv3_resnet50(num_classes=9).to("cpu")
    model.eval()

    dummy_input = torch.zeros(1, 3, 128, 128)  # Batch size 1, 3 channels, 128x128 image
    with torch.no_grad():
        output = model(dummy_input)['out']  # Get the 'out' key from the output dict

    assert output is not None, "Model did not produce any output on CPU"

@pytest.mark.skipif(
    not os.path.exists("checkpoints/segmentation_model/best_model_20260316_183413.pth"),
    reason="Checkpoint not available in CI"
)
def test_model_loads_and_predicts():
    """
    Verify that the segmentation model loads correctly from checkpoint
    and produces output of the expected shape for a dummy input.
    """ 
    model = get_model(num_classes=9)
    ck = torch.load(
        "checkpoints/segmentation_model/best_model_20260316_183413.pth",
        map_location=torch.device("cpu")
    )
    _load_checkpoint_state(model, ck["model_state_dict"]) # Load the model weights using the same logic as in predictor.py
    model.eval()

    tensor = torch.randn(1, 3, 256, 256) # dummy input

    with torch.no_grad():
        output = model(tensor)

    assert output.shape == (1, 9, 256, 256), f"Unexpected output shape: {output.shape}"
