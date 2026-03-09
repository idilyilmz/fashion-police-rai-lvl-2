from pathlib import Path
from tkinter import Tk, filedialog
from PIL import Image, ImageDraw

import face_recognition
from face_recognizer import detect_face_area_and_landmarks

def select_image() -> tuple[Path, object]:
	root = Tk()
	root.withdraw()
	selected_file = filedialog.askopenfilename(
		title="Select an image",
		filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")],
	)
	root.destroy()

	if not selected_file:
		raise SystemExit("No image selected.")

	image_path = Path(selected_file).resolve()
	np_image = face_recognition.load_image_file(str(image_path))
	return image_path, np_image

def blur_face():
	image_path, np_image = select_image()
	face_landmarks, face_areas = detect_face_area_and_landmarks(np_image)
	image = Image.fromarray(np_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		image_censor.rectangle([(left, top), (right, bottom)], fill="black")

	output_image_path = Path(__file__).resolve().parents[2] / "face_blur_test_images"
	output_path = output_image_path / f"{image_path.stem}_blurred.png"
	image.save(output_path)


if __name__ == "__main__":
	blur_face()