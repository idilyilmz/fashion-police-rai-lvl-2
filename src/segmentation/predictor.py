import io
import torch
import numpy as np

from PIL import Image
from torchvision import transforms
from src.segmentation.model import get_model

# load model at startup
_model = None
_device = None


def _load_checkpoint_state(model, state_dict):
   """Load checkpoints saved either with or without the wrapper prefix."""

   candidates = [
      state_dict,
      {"_model." + key: value for key, value in state_dict.items()},
      {key.removeprefix("_model."): value for key, value in state_dict.items()},
   ]

   for candidate in candidates:
      try:
         model.load_state_dict(candidate)
         return
      except RuntimeError:
         continue

   model.load_state_dict(state_dict)

def pre_process(image_bytes, config):
   """Opens image from bytes, resizes, normalizes, returns tensor."""

   input_size = config["inference"]["input_size"]
   mean = config["inference"]["normalize_mean"]
   std = config["inference"]["normalize_std"]

   image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
   original = image.copy() # save before transforms

   transform = transforms.Compose([
    transforms.Resize(input_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
   ])

   return transform(image).unsqueeze(0), original  # add batch dimension and return original image
    

def load_model(config):
   """Reads checkpoint path from config, loads weights once at startup."""

   global _model, _device

   if _model is not None:
    return _model # already loaded

   checkpoint_path = config["inference"]["checkpoint"]
   num_classes = config["model"]["num_classes"] # from config

   _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   _model = get_model(num_classes=num_classes)

   ck = torch.load(checkpoint_path, map_location=_device)
   state_dict = ck["model_state_dict"] # checkpoint should have "model_state_dict" key with weights
   _load_checkpoint_state(_model, state_dict)

   _model.to(_device)
   _model.eval() # set to eval mode
   
   return _model

def predict(tensor):
  """Runs tensor through model, return class-index mask as numpy array."""

  global _device

  tensor = tensor.to(_device) # ensure tensor is on same device as model

  if _model is None:
   raise RuntimeError("Model not loaded. Call load_model(config) first.")

  with torch.no_grad():
   output = _model(tensor) # shape [1, num_classes, H, W]

  mask = output.argmax(dim=1).squeeze(0)
  
  return mask.cpu().numpy().astype(np.int8) # move to CPU, convert to numpy, ensure int8 type for compactness