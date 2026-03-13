import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from PIL import Image
from src.segmentation.model import get_model

def test_model_loads_and_predicts():
    """
    Verify that the segmentation model loads correctly from checkpoint
    and produces output of the expected shape for a dummy input.
    """ 
    model = get_model(num_classes=9)
    ck = torch.load(
        "checkpoints/segmentation/best_model.pth",
        map_location=torch.device("cpu")
    )
    state_dict = {"_model." + k: v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict(state_dict)
    model.eval()

    # dummy input
    tensor = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(tensor)

    assert output.shape == (1, 9, 256, 256), f"Unexpected output shape: {output.shape}"