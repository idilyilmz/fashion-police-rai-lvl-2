from datetime import date
from collections import deque

import numpy as np
import argparse
import time
import cv2

from typing import Optional, Union

from pathlib import Path
from PIL import Image, ImageDraw

try:
	from .face_recognizer import detect_face_area_and_landmarks
	from .standing_filter import detect_people_bboxes, frame_has_standing_person, get_setup_quality_info
except ImportError:
	from face_recognizer import detect_face_area_and_landmarks
	from standing_filter import detect_people_bboxes, frame_has_standing_person, get_setup_quality_info

# ========== Frame filtering configuration ==========
# Strict confirmation: Requires multiple frames in a row to confirm standing (reduces false positives).
# These are tunable parameters - adjust for your use case:
STRICT_CONFIRMATION_WINDOW_SIZE = 4  # Keep last 4 strict evaluations
STRICT_CONFIRMATION_MIN_POSITIVES = 2  # Need 2/4 to be "standing" to save (more lenient = 2/4, stricter = 3/4)
STRICT_EVALUATION_INTERVAL_SECONDS = 0.25  # Check strict mode every 250ms
SAVE_INTERVAL_SECONDS = 1.0  # Sample frames every 1 second
SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW = False  # Disable to save disk space (set True for debugging)
REVIEW_OUTPUT_DIR = "face_blur_review_frames"


def should_save_from_confirmation_window(
	confirmation_history: deque[bool],
	window_size: int = STRICT_CONFIRMATION_WINDOW_SIZE,
	min_positives: int = STRICT_CONFIRMATION_MIN_POSITIVES,
) -> bool:
	"""Save only when strict standing is confirmed enough times in the recent window."""

	if len(confirmation_history) < window_size:
		return False

	return sum(confirmation_history) >= min_positives

def blur_face(file_path: Path, np_image, save_frame_to_disk: bool = True):
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	_, face_areas, _ = detect_face_area_and_landmarks(rgb_image)
	image = Image.fromarray(rgb_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		image_censor.rectangle([(left, top), (right, bottom)], fill="black")

	if save_frame_to_disk:
		output_image_path = Path(__file__).resolve().parents[3] / "face_blur_test_images"
		output_image_path.mkdir(parents=True, exist_ok=True)
		output_path = output_image_path / f"{file_path.stem}_blurred.png"
		image.save(output_path)

	return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def save_review_frame(np_image, frame_name: str, subfolder: str = "raw"):
	"""Save sampled frames for later manual review of correct/incorrect decisions."""

	output_dir = Path(__file__).resolve().parents[3] / REVIEW_OUTPUT_DIR / subfolder
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{frame_name}.png"
	cv2.imwrite(str(output_path), np_image)

class WebcamStream:
	"""Captures a webcam or video stream and applies real-time face blurring to every frame."""

	def __init__(self, camera_source: Union[int, str] = 0):
		self.camera_source = camera_source
		self.capture = None
		self._writer = None
		self._fps: float = 30.0

	def start_stream(self, max_seconds: Optional[float] = None):
		"""Open the camera and start reading frames in a loop.""" 
		self.capture = cv2.VideoCapture(self.camera_source)
		if not self.capture.isOpened():
			raise SystemExit("Unable to open camera source.")
			
		fps = self.capture.get(cv2.CAP_PROP_FPS)
		self._fps = fps if fps and fps > 0 else 30.0
					
		start_time = time.monotonic()
		next_save_time = start_time
		next_strict_eval_time = start_time
		strict_confirmation_history: deque[bool] = deque(maxlen=STRICT_CONFIRMATION_WINDOW_SIZE)
		last_strict_standing_confirmed = False
		try:
			while True:
				if max_seconds and (time.monotonic() - start_time) >= max_seconds:
					print(f"Reached {max_seconds:.1f}s. Stopping.")
					break
				
				ret, frame = self.capture.read()
				if not ret:
					print("Failed to grab frame.")
					break

				now = time.monotonic()
				should_sample_frame = now >= next_save_time
				should_run_strict_eval = now >= next_strict_eval_time
				detections = detect_people_bboxes(frame)
				setup_info = get_setup_quality_info(frame, detections=detections)
				live_standing_candidate = frame_has_standing_person(
					frame,
					detections=detections,
					allow_bbox_fallback=True,
					strict=False,
				)
				if should_run_strict_eval:
					last_strict_standing_confirmed = frame_has_standing_person(
						frame,
						detections=detections,
						allow_bbox_fallback=False,
						strict=True,
					)
					strict_confirmation_history.append(last_strict_standing_confirmed)
					next_strict_eval_time = now + STRICT_EVALUATION_INTERVAL_SECONDS

				window_confirmed = should_save_from_confirmation_window(strict_confirmation_history)
				should_save = (
					should_sample_frame
					and window_confirmed
					and last_strict_standing_confirmed
				)
				sample_name = f"Live Video - {format(date.today())} - {time.strftime('%H-%M-%S')}"
				blurred_frame = blur_face(
					Path(sample_name),
					frame,
					save_frame_to_disk=should_save,
				)

				if should_sample_frame and SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW:
					decision_tag = "saved" if should_save else "skipped"
					setup_tag = "setup_ok" if setup_info["setup_ok"] else "setup_adjust"
					review_name = f"{sample_name}_{decision_tag}_{setup_tag}"
					save_review_frame(frame, review_name, subfolder="raw")
					save_review_frame(blurred_frame, review_name, subfolder="preview")

				if should_sample_frame:
					positives = sum(strict_confirmation_history)
					status_text = (
						f"Standing confirmed ({positives}/{STRICT_CONFIRMATION_WINDOW_SIZE}, saved)"
						if should_save
						else f"Standing not confirmed ({positives}/{STRICT_CONFIRMATION_WINDOW_SIZE}, latest={'Y' if last_strict_standing_confirmed else 'N'})"
					)
					status_color = (0, 180, 0) if should_save else (0, 0, 180)
				else:
					status_text = "Standing candidate" if live_standing_candidate else "No standing candidate"
					status_color = (0, 200, 200) if live_standing_candidate else (0, 0, 180)
				cv2.putText(
					blurred_frame,
					status_text,
					(12, 28),
					cv2.FONT_HERSHEY_SIMPLEX,
					0.7,
					status_color,
					2,
					cv2.LINE_AA,
				)

				setup_text = (
					f"Setup: {'OK' if setup_info['setup_ok'] else 'Adjust'} | "
					f"people={setup_info['person_count']} "
					f"h={setup_info['max_height_ratio']:.2f}/{setup_info['required_min_height_ratio']:.2f} "
					f"b={setup_info['max_bottom_ratio']:.2f}/{setup_info['required_min_bottom_ratio']:.2f}"
				)
				setup_color = (0, 180, 0) if setup_info["setup_ok"] else (0, 140, 255)
				cv2.putText(
					blurred_frame,
					setup_text,
					(12, 58),
					cv2.FONT_HERSHEY_SIMPLEX,
					0.6,
					setup_color,
					2,
					cv2.LINE_AA,
				)
				cv2.imshow("Face Blur Preview", blurred_frame)

				if should_sample_frame:
					if should_save:
						print(f"Saved sampled frame: standing confirmed by {STRICT_CONFIRMATION_MIN_POSITIVES}/{STRICT_CONFIRMATION_WINDOW_SIZE} strict window check.")
					else:
						print(f"Skipped sampled frame: standing not confirmed by {STRICT_CONFIRMATION_MIN_POSITIVES}/{STRICT_CONFIRMATION_WINDOW_SIZE} strict window check.")
					next_save_time = now + SAVE_INTERVAL_SECONDS

				if cv2.waitKey(1) & 0xFF == ord("q"):
					break
				
		except KeyboardInterrupt:
			print("Stopping (KeyboardInterrupt).")
		finally:
			self.stop()

	def stop(self):
		"""Release the VideoWriter and camera capture to free resources."""
		if self._writer:
			self._writer.release()
		if self.capture:
			self.capture.release()
		cv2.destroyAllWindows()

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Live face blur for webcam/stream input.")
	parser.add_argument("--source", default="0")
	parser.add_argument("--max-seconds", type=float, default=None)
	args = parser.parse_args()
	
	source = int(args.source) if args.source.isdigit() else args.source
	WebcamStream(camera_source=source).start_stream(
        max_seconds=args.max_seconds
    )