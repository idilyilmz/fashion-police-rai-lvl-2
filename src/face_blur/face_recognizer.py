import face_recognition

HOG_UPSAMPLE_DEFAULT = 1
HOG_UPSAMPLE_FALLBACK = 2
CNN_UPSAMPLE_FALLBACK = 1


def detect_face_locations(image) -> list[tuple[int, int, int, int]]:
	face_locations = face_recognition.face_locations(
		image,
		number_of_times_to_upsample=HOG_UPSAMPLE_DEFAULT,
		model="hog",
	)
	if face_locations:
		return face_locations

	face_locations = face_recognition.face_locations(
		image,
		number_of_times_to_upsample=HOG_UPSAMPLE_FALLBACK,
		model="hog",
	)
	if face_locations:
		return face_locations

	return face_recognition.face_locations(
		image,
		number_of_times_to_upsample=CNN_UPSAMPLE_FALLBACK,
		model="cnn",
	)

def face_areas_from_locations(image, face_locations: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
	image_height, image_width = image.shape[:2]
	face_areas = []

	for top, right, bottom, left in face_locations:
		top = max(0, top)
		left = max(0, left)
		right = min(image_width, right)
		bottom = min(image_height, bottom)
		face_areas.append((left, top, right, bottom))

	return face_areas


def select_entire_face_areas(image) -> list[tuple[int, int, int, int]]:
	face_locations = detect_face_locations(image)
	return face_areas_from_locations(image, face_locations)


def detect_face_area_and_landmarks(image) -> tuple[list[dict], list[tuple[int, int, int, int]]]:
	face_locations = detect_face_locations(image)
	face_landmarks_list = face_recognition.face_landmarks(image, face_locations=face_locations)
	face_areas = face_areas_from_locations(image, face_locations)

	return face_landmarks_list, face_areas