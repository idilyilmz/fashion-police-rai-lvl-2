from functools import lru_cache

import cv2
from insightface.app import FaceAnalysis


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

def detect_face_area_and_landmarks(image) -> tuple[list[dict], list[tuple[int, int, int, int]]]:
	detected_faces = detect_faces(image)
	face_locations = []
	for face in detected_faces:
		x1, y1, x2, y2 = face.bbox.astype(int)
		face_locations.append((y1, x2, y2, x1))

	face_landmarks_list = [get_landmarks(face) for face in detected_faces]
	face_areas = face_area_from_locations(image, face_locations)

	return face_landmarks_list, face_areas