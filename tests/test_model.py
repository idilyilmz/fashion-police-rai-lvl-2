import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from PIL import Image
from src.training.model import get_model

# load model
model = get_model(num_classes=2)
model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
model.eval()

image = Image.open("augmentation_check.png").convert("RGB") # load a test image

# normalize output
transform = T.Compose([T.Resize((224, 224)),T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

tensor = transform(image).unsqueeze(0)

# run inference
with torch.no_grad():
    output = model(tensor)

# visualize output
mask = torch.argmax(output.squeeze(0), dim=0)
mask_image = TF.to_pil_image(mask.byte())
mask_image.save("predicted_mask.png")
mask_image.show()
print("Predicted mask saved as predicted_mask.png")

print("Output shape:", output.shape)
