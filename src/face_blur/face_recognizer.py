import face_recognition

def select_entire_face_areas(image) -> list[tuple[int, int, int, int]]:
	face_locations = face_recognition.face_locations(image)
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
	face_landmarks_list = face_recognition.face_landmarks(image)
	face_areas = select_entire_face_areas(image)

	return face_landmarks_list, face_areas