from pathlib import Path

import face_recognition
from PIL import Image, ImageDraw

image_path = Path(__file__).resolve().parents[2] / "img" / "face_recognition_test.png"
image = face_recognition.load_image_file(str(image_path))
face_landmarks_list = face_recognition.face_landmarks(image)

pil_image = Image.fromarray(image)
draw = ImageDraw.Draw(pil_image)

for face_landmarks in face_landmarks_list:
	for feature_points in face_landmarks.values():
		if len(feature_points) > 1:
			draw.line(feature_points, width=3, fill=(255, 0, 0))

output_path = Path(__file__).resolve().parents[2] / "img" / "face_landmarks_output.png"
pil_image.save(output_path)