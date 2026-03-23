from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image, ImageDraw

FACE_DETECTION_THRESHOLD = 0.3
FACE_VERIFICATION_THRESHOLD = 0.65


def detect_faces(image):
	image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
	return get_face_analyzer().get(image)


@lru_cache(maxsize=1)
def get_face_analyzer() -> FaceAnalysis:
	face_analyzer = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
	face_analyzer.prepare(ctx_id=0)
	return face_analyzer


def get_landmarks(face) -> dict:
	if getattr(face, "kps", None) is None:
		return {"keypoints": []}

	keypoints = [tuple(point.astype(int)) for point in face.kps]
	return {"keypoints": keypoints}

def face_area_from_locations(image, face_locations: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
	image_height, image_width = image.shape[:2]
	face_areas = []

	for top, right, bottom, left in face_locations:
		top = max(0, top)
		left = max(0, left)
		right = min(image_width, right)
		bottom = min(image_height, bottom)
		face_areas.append((left, top, right, bottom))

	return face_areas

def detect_face_area_and_landmarks(
	image,
	min_confidence: float = FACE_DETECTION_THRESHOLD,
) -> tuple[list[dict], list[tuple[int, int, int, int]], list[float]]:
	detected_faces = detect_faces(image)

	face_locations = []
	face_scores = []

	for face in detected_faces:
		if face.det_score < min_confidence:
			continue
		x1, y1, x2, y2 = face.bbox.astype(int)
		face_locations.append((y1, x2, y2, x1))
		face_scores.append(float(face.det_score))


	face_landmarks_list = [get_landmarks(face) for face in detected_faces]
	face_areas = face_area_from_locations(image, face_locations)

	return face_landmarks_list, face_areas, face_scores

def verify_no_faces_recognized(image) -> bool:
	detected_faces = detect_faces(image)
	return not any(face.det_score >= FACE_VERIFICATION_THRESHOLD for face in detected_faces)


def save_face_boxes_image(image: np.ndarray, face_areas: list[tuple[int, int, int, int]], output_path: Path) -> None:
	boxed_image = Image.fromarray(image.copy())
	draw = ImageDraw.Draw(boxed_image)

	for left, top, right, bottom in face_areas:
		draw.rectangle([(left, top), (right, bottom)], outline="red", width=3)

	boxed_image.save(output_path)


def test_verify_no_faces_recognized(folder_path: Path | None = None) -> dict[str, tuple[bool, list[float]]]:
	if folder_path is None:
		folder_path = Path(__file__).resolve().parents[3] / "face_blur_test_images"

	image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
	results: dict[str, tuple[bool, list[float]]] = {}

	for image_path in sorted(folder_path.iterdir()):
		if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
			continue
		if image_path.stem.endswith("_detected_boxes"):
			continue

		image = np.array(Image.open(image_path).convert("RGB"))
		_, face_areas, face_scores = detect_face_area_and_landmarks(
			image,
			min_confidence=FACE_VERIFICATION_THRESHOLD,
		)
		has_no_faces = len(face_areas) == 0
		results[image_path.name] = (has_no_faces, face_scores)

		if not has_no_faces:
			boxed_output_path = image_path.with_name(f"{image_path.stem}_detected_boxes{image_path.suffix}")
			save_face_boxes_image(image, face_areas, boxed_output_path)

	return results


if __name__ == "__main__":
	verification_results = test_verify_no_faces_recognized()
	for image_name, (has_no_faces, scores) in verification_results.items():
		status = "PASS" if has_no_faces else "FAIL"
		if scores:
			scores_str = ", ".join(f"{s:.3f}" for s in scores)
			print(f"{status}: {image_name} (confidence: {scores_str})")
		else:
			print(f"{status}: {image_name}")