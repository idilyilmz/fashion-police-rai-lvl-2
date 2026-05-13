import io
import torch
import numpy as np
from pathlib import Path

from PIL import Image
from torchvision import transforms
from src.model.segmentation.model import get_model

try:
   from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional runtime dependency
   YOLO = None

# load model at startup
_model = None
_device = None
_model_kind = None
_yolo_conf = 0.25
_yolo_iou = 0.45
_yolo_imgsz = 960


def _resolve_segmentation_model_path(configured_path: str) -> Path:
   """Resolve segmentation checkpoint and enforce best.pt only."""

   project_root = Path(__file__).resolve().parents[3]
   preferred = project_root / "checkpoints/segmentation_model/segmentation_model/yolo26l-seg/run 1 14 april/weights/best.pt"
   if preferred.exists():
      return preferred.resolve()

   configured = Path(configured_path)
   if not configured.is_absolute():
      configured = (project_root / configured).resolve()
   if configured.name.lower() not in ("best.pt", "best_model_20260316_183413.pth"):
      raise FileNotFoundError(
         f"Configured segmentation checkpoint must be best.pt or best_model_20260316_183413.pth, got: {configured.name}"
      )
   return configured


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
   try:
      image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
   except Image.UnidentifiedImageError:
      raise Image.UnidentifiedImageError("Invalid or corrupted image file")
   except Exception as e:
      raise ValueError(f"Failed to load image: {str(e)}")
   
   if image.size[0] == 0 or image.size[1] == 0:
      raise ValueError("Image has invalid dimensions (zero width or height)")
   
   original = image.copy() # save before transforms

   # YOLO models handle image preprocessing internally.
   if _model_kind == "yolo":
      return np.array(image), original

   input_size = tuple(config["inference"]["input_size"])  # Convert to tuple (H, W)
   mean = config["inference"]["normalize_mean"]
   std = config["inference"]["normalize_std"]

   try:
      transform = transforms.Compose([
       transforms.Resize(input_size),
       transforms.ToTensor(),
       transforms.Normalize(mean=mean, std=std),
      ])

      tensor = transform(image).unsqueeze(0)  # add batch dimension
      print(f"[DEBUG] Preprocessed tensor shape: {tensor.shape}, expected: [1, 3, {input_size[0]}, {input_size[1]}]")
      return tensor, original  # return batch tensor and original image
   except Exception as e:
      raise RuntimeError(f"Image preprocessing failed: {str(e)}")
    

def load_model(config):
   """Reads checkpoint path from config, loads weights once at startup."""

   global _model, _device, _model_kind, _yolo_conf, _yolo_iou, _yolo_imgsz

   if _model is not None:
    return _model # already loaded

   checkpoint_path = str(config["inference"]["checkpoint"])
   checkpoint = _resolve_segmentation_model_path(checkpoint_path)

   if not checkpoint.exists():
      raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

   # Ultralytics YOLO checkpoint path (.pt)
   if checkpoint.suffix.lower() == ".pt":
      if YOLO is None:
         raise ImportError(
            "YOLO segmentation checkpoint requires ultralytics. Install it with: pip install ultralytics"
         )
      _model = YOLO(str(checkpoint))
      _model_kind = "yolo"
      _device = str(config.get("inference", {}).get("device", "cpu"))
      _yolo_conf = float(config.get("inference", {}).get("yolo_conf", 0.25))
      _yolo_iou = float(config.get("inference", {}).get("yolo_iou", 0.45))
      _yolo_imgsz = int(config.get("inference", {}).get("yolo_imgsz", 960))
      return _model

   num_classes = config["model"]["num_classes"] # from config

   device_str = config.get("inference", {}).get("device", "cpu")
   _device = torch.device(device_str)
   _model_kind = "torch"

   _model = get_model(num_classes=num_classes)

   try:
      ck = torch.load(str(checkpoint), map_location="cpu")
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
         print(f"Loading checkpoint from: {checkpoint}")
         ck = torch.load(str(checkpoint), map_location="cpu")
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
  """Runs tensor through model, return class-index mask as numpy array and optionally plotted image if YOLO."""

  global _device, _model_kind

  if _model is None:
   raise RuntimeError("Model not loaded. Call load_model(config) first.")

  if _model_kind == "yolo":
   image_np = tensor
   if not isinstance(image_np, np.ndarray):
      raise TypeError("YOLO predictor expects a numpy array image from pre_process().")

   results = _model.predict(
      source=image_np,
      conf=_yolo_conf,
      iou=_yolo_iou,
      imgsz=_yolo_imgsz,
      device=_device,
      verbose=False,
   )

   h, w = image_np.shape[:2]
   semantic_mask = np.zeros((h, w), dtype=np.int8)
   
   if not results:
      return semantic_mask, None

   result = results[0]
   import cv2
   rendered_bgr = result.plot(conf=True, labels=True)
   annotated_image = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)

   if result.masks is None or result.boxes is None:
      return semantic_mask, annotated_image

   result = results[0]
   if result.masks is None or result.boxes is None:
      return semantic_mask

   masks_data = result.masks.data.detach().cpu().numpy()
   classes = result.boxes.cls.detach().cpu().numpy().astype(int)

   for instance_mask, class_id in zip(masks_data, classes):
      if instance_mask.shape != (h, w):
         resized = Image.fromarray((instance_mask > 0.5).astype(np.uint8) * 255)
         instance_mask = np.array(resized.resize((w, h), resample=Image.NEAREST), dtype=np.uint8) > 0
      else:
         instance_mask = instance_mask > 0.5

      # Convert YOLO class ids (0..7) to visualization ids (1..8) with 0 as background.
      semantic_class = int(class_id) + 1
      if semantic_class < 1 or semantic_class > 8:
         semantic_class = 8
      semantic_mask[instance_mask] = semantic_class

   return semantic_mask, annotated_image

  tensor = tensor.to(_device) # ensure tensor is on same device as model

  with torch.no_grad():
    output = _extract_logits(_model(tensor)) # shape [1, num_classes, H, W]

  mask = output.argmax(dim=1).squeeze(0)
  
  return mask.cpu().numpy().astype(np.int8), None # move to CPU, convert to numpy, ensure int8 type for compactness