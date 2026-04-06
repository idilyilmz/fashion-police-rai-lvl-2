import io
import torch
import numpy as np

from PIL import Image
from torchvision import transforms
from src.model.segmentation.model import get_model

# load model at startup
_model = None
_device = None


def _extract_logits(model_output):
   """Normalize segmentation model outputs to a logits tensor."""

   if isinstance(model_output, torch.Tensor):
      return model_output

   if isinstance(model_output, dict):
      if "out" in model_output:
         return model_output["out"]
      raise TypeError(
         f"Model output dict does not contain 'out' key. Keys: {list(model_output.keys())}"
      )

   if isinstance(model_output, (list, tuple)) and model_output:
      first = model_output[0]
      if isinstance(first, torch.Tensor):
         return first
      if isinstance(first, dict) and "out" in first:
         return first["out"]

   raise TypeError(f"Unsupported model output type: {type(model_output).__name__}")


def _load_checkpoint_state(model, state_dict):
   """Load checkpoints saved either with or without the wrapper prefix."""

   inner_model = getattr(model, "_model", None)
   errors = []

   def _try_load(target_model, candidate_state):
      try:
         target_model.load_state_dict(candidate_state, strict=True)
         return True
      except RuntimeError as exc:
         errors.append(str(exc))
         return False

   prefixed = {"_model." + key: value for key, value in state_dict.items()}
   unprefixed = {key.removeprefix("_model."): value for key, value in state_dict.items()}

   # Try exact match first.
   if _try_load(model, state_dict):
      return

   # If this wrapper contains the torchvision model, try loading straight into it.
   if inner_model is not None:
      if _try_load(inner_model, state_dict):
         return
      if _try_load(inner_model, unprefixed):
         return

   # Try adapting checkpoint key prefixes for wrapped model definitions.
   if _try_load(model, prefixed):
      return
   if _try_load(model, unprefixed):
      return

   # Last resort: partial load to survive small architecture/version drifts.
   if inner_model is not None:
      missing, unexpected = inner_model.load_state_dict(unprefixed, strict=False)
   else:
      missing, unexpected = model.load_state_dict(unprefixed, strict=False)

   if missing or unexpected:
      print(
         "Warning: checkpoint loaded with non-strict matching "
         f"(missing={len(missing)}, unexpected={len(unexpected)})."
      )

   if errors:
      print("Checkpoint strict-load attempts failed; continuing with non-strict load.")

def pre_process(image_bytes, config):
   """Opens image from bytes, resizes, normalizes, returns tensor."""

   input_size = tuple(config["inference"]["input_size"])  # Convert to tuple (H, W)
   mean = config["inference"]["normalize_mean"]
   std = config["inference"]["normalize_std"]

   image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
   original = image.copy() # save before transforms

   transform = transforms.Compose([
    transforms.Resize(input_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
   ])

   tensor = transform(image).unsqueeze(0)  # add batch dimension
   print(f"[DEBUG] Preprocessed tensor shape: {tensor.shape}, expected: [1, 3, {input_size[0]}, {input_size[1]}]")
   return tensor, original  # return batch tensor and original image
    

def load_model(config):
   """Reads checkpoint path from config, loads weights once at startup."""

   global _model, _device

   if _model is not None:
    return _model # already loaded

   checkpoint_path = config["inference"]["checkpoint"]
   # Resolve to absolute path from project root if relative
   from pathlib import Path
   cp = Path(checkpoint_path)
   if not cp.is_absolute():
      # predictor.py is at src/model/segmentation/predictor.py, so parents[3] is project root
      project_root = Path(__file__).resolve().parents[3]
      checkpoint_path = str(project_root / checkpoint_path)
   num_classes = config["model"]["num_classes"] # from config

   device_str = config.get("inference", {}).get("device", "cpu")
   _device = torch.device(device_str)

   _model = get_model(num_classes=num_classes)

   try:
      ck = torch.load(checkpoint_path, map_location="cpu")
      # Handle both formats: dict with "model_state_dict" key or direct state_dict
      if isinstance(ck, dict) and "model_state_dict" in ck:
         state_dict = ck["model_state_dict"]
      else:
         state_dict = ck  # Direct state_dict
      _load_checkpoint_state(_model, state_dict)
      _model.to(_device)
      
   except RuntimeError as exc:
      # Some GPUs (for example older compute capability cards) are unsupported by the installed torch CUDA build.
      if _device.type == "cuda" and "no kernel image is available for execution on the device" in str(exc):
         print("Warning: CUDA is unavailable for this GPU/PyTorch build. Falling back to CPU for inference.")
         _device = torch.device("cpu")
         print(f"Loading checkpoint from: {checkpoint_path}")
         ck = torch.load(checkpoint_path, map_location="cpu")
         if isinstance(ck, dict) and "model_state_dict" in ck:
            state_dict = ck["model_state_dict"]
         else:
            state_dict = ck  # Direct state_dict
         _load_checkpoint_state(_model, state_dict)
         _model.to(_device)
      else:
         raise

   _model.eval() # set to eval mode
   
   return _model

def predict(tensor):
  """Runs tensor through model, return class-index mask as numpy array."""

  global _device

  tensor = tensor.to(_device) # ensure tensor is on same device as model

  if _model is None:
   raise RuntimeError("Model not loaded. Call load_model(config) first.")

  with torch.no_grad():
    output = _extract_logits(_model(tensor)) # shape [1, num_classes, H, W]

  mask = output.argmax(dim=1).squeeze(0)
  
  return mask.cpu().numpy().astype(np.int8) # move to CPU, convert to numpy, ensure int8 type for compactness