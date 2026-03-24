from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

FACE_DETECTION_THRESHOLD = 0.5
FACE_VERIFICATION_THRESHOLD = 0.65

@lru_cache(maxsize=1)
def get_face_analyzer():
	"""Loads to lightweight YuNet face detection model built directly into OpenCV."""
	model_path = Path(__file__).resolve().parents[3] / "checkpoints" / "face_recognition_model" / "face_detection_yunet_2023mar.onnx"
	if not model_path.exists():
		raise FileNotFoundError(f"YuNet model missing at {model_path}. Please download it.")
		
	# Input size will be dynamically set during inference
	yunet = cv2.FaceDetectorYN.create(
		model=str(model_path),
		config="",
		input_size=(320, 320),
		score_threshold=FACE_DETECTION_THRESHOLD,
		nms_threshold=0.3,
		top_k=5000
	)
	return yunet

def face_area_from_locations(image_shape, face_locations: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
	image_height, image_width = image_shape[:2]
	face_areas = []

	for left, top, width, height in face_locations:
		right = left + width
		bottom = top + height
        
		top = max(0, top)
		left = max(0, left)
		right = min(image_width, right)
		bottom = min(image_height, bottom)
		face_areas.append((left, top, right, bottom))

	return face_areas

def detect_face_area_and_landmarks(
	model,
	image,
	min_confidence: float = FACE_DETECTION_THRESHOLD,
) -> tuple[list[dict], list[tuple[int, int, int, int]], list[float]]:
	# YuNet requires BGR input image
	bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
	h, w, _ = bgr_image.shape
	
	# Dynamically set the input size to match the frame
	model.setInputSize((w, h))
	
	# faces format: [x1, y1, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
	_, faces = model.detect(bgr_image)

	face_locations = []
	face_scores = []
	face_landmarks_list = []

	if faces is not None:
		for face in faces:
			score = face[-1]
			if score < min_confidence:
				continue
				
			# Extract bbox coordinates
			x, y, width, height = face[0:4].astype(int)
			face_locations.append((x, y, width, height))
			face_scores.append(float(score))
			
			# Extract landmarks if needed later
			landmarks = face[4:14].astype(int).reshape((5, 2))
			face_landmarks_list.append({"keypoints": [tuple(pt) for pt in landmarks]})

	face_areas = face_area_from_locations(image.shape, face_locations)

	return face_landmarks_list, face_areas, face_scores

def verify_no_faces_recognized(model, image) -> bool:
	bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
	h, w, _ = bgr_image.shape
	model.setInputSize((w, h))
	
	_, faces = model.detect(bgr_image)
	if faces is None:
		return True
		
	return not any(face[-1] >= FACE_VERIFICATION_THRESHOLD for face in faces)

def save_face_boxes_image(image: np.ndarray, face_areas: list[tuple[int, int, int, int]], output_path: Path) -> None:
	boxed_image = Image.fromarray(image.copy())
	draw = ImageDraw.Draw(boxed_image)

	for left, top, right, bottom in face_areas:
		draw.rectangle([(left, top), (right, bottom)], outline="red", width=3)

	boxed_image.save(output_path)

def test_verify_no_faces_recognized(model, folder_path: Path | None = None) -> dict[str, tuple[bool, list[float]]]:
	if folder_path is None:
		folder_path = Path(__file__).resolve().parents[3] / "face_blur_test_images"
	
	image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
	results: dict[str, tuple[bool, list[float]]] = {}

	for image_path in sorted(folder_path.iterdir()):
		if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
			continue
		if image_path.stem.endswith("_detected_boxes"):
			continue

		image = cv2.imread(str(image_path))
		if image is None: 
			continue
		image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
		
		h, w, _ = image.shape
		model.setInputSize((w, h))
		# YuNet requires BGR input
		_, faces = model.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
		
		face_scores = [float(f[-1]) for f in faces] if faces is not None else []
		
		# For this specific test, we check if NO faces are recognized above the threshold
		# (as per the function name `test_verify_no_faces_recognized`)
		passed = not any(s >= FACE_VERIFICATION_THRESHOLD for s in face_scores)
		results[image_path.name] = (passed, face_scores)

		if not passed and faces is not None:
			face_areas = [[int(f[0]), int(f[1]), int(f[0]+f[2]), int(f[1]+f[3])] for f in faces]
			boxed_output_path = image_path.with_name(f"{image_path.stem}_detected_boxes{image_path.suffix}")
			save_face_boxes_image(image, face_areas, boxed_output_path)

	return results


if __name__ == "__main__":
	# Usage
	model = get_face_analyzer()
	verification_results = test_verify_no_faces_recognized(model)
	
	success_count = 0
	total_files = len(verification_results)
	
	for image_name, (has_no_faces, scores) in verification_results.items():
		status = "PASS" if has_no_faces else "FAIL"
		if has_no_faces: success_count += 1
		
		if scores:
			scores_str = ", ".join(f"{s:.3f}" for s in scores)
			print(f"[{status}] {image_name} - Detections: {scores_str}")
		else:
			print(f"[{status}] {image_name} - No detections")
			
	print(f"\nFinal Result: {success_count}/{total_files} passed.")
	for image_name, (has_no_faces, scores) in verification_results.items():
		status = "PASS" if has_no_faces else "FAIL"
		if scores:
			scores_str = ", ".join(f"{s:.3f}" for s in scores)
			print(f"{status}: {image_name} (confidence: {scores_str})")
		else:
			print(f"{status}: {image_name}")