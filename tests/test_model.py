import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from PIL import Image
from src.model.segmentation.model import get_model
from src.model.segmentation.predictor import _load_checkpoint_state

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

    # dummy input
    tensor = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(tensor)

    assert output.shape == (1, 9, 256, 256), f"Unexpected output shape: {output.shape}"