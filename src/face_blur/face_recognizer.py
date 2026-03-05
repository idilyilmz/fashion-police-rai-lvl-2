import argparse
from pathlib import Path
from tkinter import Tk, filedialog

import face_recognition
from PIL import Image, ImageDraw

def select_image_path() -> Path:
	parser = argparse.ArgumentParser(description="Draw face landmarks on an image")
	parser.add_argument("--image", type=str, help="Path to input image")
	args = parser.parse_args()

	if args.image:
		return Path(args.image).expanduser().resolve()

	root = Tk()
	root.withdraw()
	selected_file = filedialog.askopenfilename(
		title="Select an image",
		filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")],
	)
	root.destroy()

	if not selected_file:
		raise SystemExit("No image selected.")

	return Path(selected_file).resolve()


image_path = select_image_path()
image = face_recognition.load_image_file(str(image_path))
face_landmarks_list = face_recognition.face_landmarks(image)

pil_image = Image.fromarray(image)
draw = ImageDraw.Draw(pil_image)

for face_landmarks in face_landmarks_list:
    for feature_points in face_landmarks.values():
        if len(feature_points) > 1:
            draw.line(feature_points, width=3, fill=(255, 0, 0))

output_image_path = Path(__file__).resolve().parents[2] / "face_recognition_test_images"
output_path = output_image_path / f"{image_path.stem}_landmarks.png"
pil_image.save(output_path)

print(f"Detected faces: {len(face_landmarks_list)}")
print(f"Saved output: {output_path}")