from pathlib import Path
from PIL import Image, ImageDraw

from face_recognizer import detect_face_area_and_landmarks

def blur_face(file_path: Path, np_image):
	face_landmarks, face_areas = detect_face_area_and_landmarks(np_image)
	image = Image.fromarray(np_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		image_censor.rectangle([(left, top), (right, bottom)], fill="black")

	output_image_path = Path(__file__).resolve().parents[2] / "face_blur_test_images"
	output_path = output_image_path / f"{file_path.stem}_blurred.png"
	image.save(output_path)