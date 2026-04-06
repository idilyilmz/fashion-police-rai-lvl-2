import threading
from datetime import date
from collections import deque

import sys
from pathlib import Path

# Add project root to sys.path so we can run this file directly
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import argparse
import time
import cv2

from typing import Optional, Union

from PIL import Image, ImageDraw

from src.model.face_blur.face_recognizer import detect_face_area_and_landmarks, get_face_analyzer, verify_no_faces_recognized
from src.model.face_blur.standing_filter import detect_people_bboxes, get_setup_quality_info
from src.model.face_blur.capture_decision import evaluate_capture_decision_from_flags
from src.model.face_blur.pose_standing_filter import (
	PoseStandingFilterConfig,
	PoseStandingThrottleConfig,
	TimedStandingPoseEvaluator,
)
# ========== Frame filtering configuration ==========
# Strict confirmation: Requires multiple frames in a row to confirm standing (reduces false positives).
# These are tunable parameters - adjust for your use case:
STRICT_CONFIRMATION_WINDOW_SIZE = 4  # Keep last 4 strict evaluations
STRICT_CONFIRMATION_MIN_POSITIVES = 2  # Need 2/4 to be "standing" to save (more lenient = 2/4, stricter = 3/4)
STRICT_EVALUATION_INTERVAL_SECONDS = 0.25  # Check strict mode every 250ms
POSE_EVALUATION_INTERVAL_SECONDS = 0.25  # Run pose inference at most every 250ms unless forced by sampling.
SAVE_INTERVAL_SECONDS = 1.0  # Sample frames every 1 second
SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW = False  # Disable to save disk space (set True for debugging)
REVIEW_OUTPUT_DIR = "face_blur_review_frames"
POSE_STANDING_MODEL_NAME = "yolo11n-pose.pt"
POSE_STANDING_DETECTION_CONFIDENCE = 0.25

DATASET_CREATION_RUNS_FOLDER = "dataset_creation_runs"



def get_face_areas(model, np_image) -> list:
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	_, face_areas, _ = detect_face_area_and_landmarks(model, rgb_image)
	return face_areas

def apply_blur(np_image, face_areas: list, file_path: Path, output_dir: Path, save_frame_to_disk: bool = True):
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	image = Image.fromarray(rgb_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		# Ensure coordinates are in the correct order for PIL
		x0, x1 = min(left, right), max(left, right)
		y0, y1 = min(top, bottom), max(top, bottom)
		image_censor.rectangle([(x0, y0), (x1, y1)], fill="black")

	if save_frame_to_disk:
		output_path = output_dir / f"Uploaded - {file_path.stem}.png"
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
		self._processed_frames_per_second = 50
		self.model = get_face_analyzer()
		self.model_lock = threading.Lock()
		self.latest_frame = None
		self.stop_requested = False
		self.current_frame_for_eval = None
		self.eval_thread = None
		self.status_text = ""
		self.status_color = (255, 255, 255)
		self.setup_text = ""
		self.setup_color = (255, 255, 255)

	def _run_evaluation_loop(self, run_output_dir):
		start_time = time.monotonic()
		next_save_time = start_time
		next_strict_eval_time = start_time
		strict_confirmation_history: deque[bool] = deque(maxlen=STRICT_CONFIRMATION_WINDOW_SIZE)
		last_strict_standing_confirmed = False
		pose_evaluator = TimedStandingPoseEvaluator(
			filter_config=PoseStandingFilterConfig(
				model_name=POSE_STANDING_MODEL_NAME,
				detection_confidence=POSE_STANDING_DETECTION_CONFIDENCE,
			),
			throttle_config=PoseStandingThrottleConfig(
				min_interval_seconds=POSE_EVALUATION_INTERVAL_SECONDS,
			),
		)
		last_setup_info = {
			"setup_ok": False,
			"person_count": 0,
			"max_height_ratio": 0.0,
			"max_bottom_ratio": 0.0,
			"required_min_height_ratio": 0.0,
			"required_min_bottom_ratio": 0.0,
		}
		
		while not self.stop_requested:
			if self.current_frame_for_eval is None:
				time.sleep(0.01)
				continue
				
			# Grab the latest frame to evaluate
			frame = self.current_frame_for_eval.copy()
			
			now = time.monotonic()
			should_sample_frame = now >= next_save_time
			should_run_strict_eval = now >= next_strict_eval_time
			should_refresh_setup_info = should_run_strict_eval or should_sample_frame

			# Force a fresh pose result for strict eval or when a sample decision is due.
			live_standing_candidate = pose_evaluator.evaluate(
				frame,
				now_monotonic=now,
				force=should_refresh_setup_info,
			)

			if should_refresh_setup_info:
				detections = detect_people_bboxes(frame)
				setup_info = get_setup_quality_info(frame, detections=detections)
				last_setup_info = setup_info
			else:
				setup_info = last_setup_info

			decision = evaluate_capture_decision_from_flags(
				confirmation_history=strict_confirmation_history,
				should_sample_frame=should_sample_frame,
				should_run_strict_eval=should_run_strict_eval,
				last_strict_standing_confirmed=last_strict_standing_confirmed,
				window_size=STRICT_CONFIRMATION_WINDOW_SIZE,
				min_positives=STRICT_CONFIRMATION_MIN_POSITIVES,
				live_standing_candidate=live_standing_candidate,
				strict_standing_result=live_standing_candidate,
			)
			last_strict_standing_confirmed = decision.last_strict_standing_confirmed
			if should_run_strict_eval:
				next_strict_eval_time = now + STRICT_EVALUATION_INTERVAL_SECONDS

			should_save = decision.should_save
			
			# Safely update the shared UI parameters 
			self.status_text = decision.status_text
			self.status_color = decision.status_color
			self.setup_text = (
				f"Setup: {'OK' if setup_info['setup_ok'] else 'Adjust'} | "
				f"people={setup_info['person_count']} "
				f"h={setup_info['max_height_ratio']:.2f}/{setup_info['required_min_height_ratio']:.2f} "
				f"b={setup_info['max_bottom_ratio']:.2f}/{setup_info['required_min_bottom_ratio']:.2f}"
			)
			self.setup_color = (0, 180, 0) if setup_info["setup_ok"] else (0, 140, 255)

			if should_sample_frame:
				sample_name = f"Live Video - {format(date.today())} - {time.strftime('%H-%M-%S')}"
				if should_save:
					print(f"Saved sampled frame: standing confirmed by {STRICT_CONFIRMATION_MIN_POSITIVES}/{STRICT_CONFIRMATION_WINDOW_SIZE} strict window check.")
					
					# Need to blur the frame for saving. 
					# Use the model lock to prevent the other thread from mutating the C++ model state concurrently
					with self.model_lock:
						face_areas = get_face_areas(self.model, frame)
						
					blurred_frame = apply_blur(frame, face_areas, Path(sample_name), output_dir=run_output_dir, save_frame_to_disk=True)
					
					if SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW:
						setup_tag = "setup_ok" if setup_info["setup_ok"] else "setup_adjust"
						review_name = f"{sample_name}_saved_{setup_tag}"
						save_review_frame(frame, review_name, subfolder="raw")
						save_review_frame(blurred_frame, review_name, subfolder="preview")
				else:
					print(f"Skipped sampled frame: standing not confirmed by {STRICT_CONFIRMATION_MIN_POSITIVES}/{STRICT_CONFIRMATION_WINDOW_SIZE} strict window check.")
					
					if SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW:
						setup_tag = "setup_ok" if setup_info["setup_ok"] else "setup_adjust"
						review_name = f"{sample_name}_skipped_{setup_tag}"
						save_review_frame(frame, review_name, subfolder="raw")

				next_save_time = now + SAVE_INTERVAL_SECONDS
			
			# Don't max out the CPU entirely
			time.sleep(0.01)

	def start_stream(self, max_seconds: Optional[float] = None, headless: bool = False, disable_standing: bool = False):
		"""Open the camera and start reading frames in a loop.""" 
		self.capture = cv2.VideoCapture(self.camera_source)
		if not self.capture.isOpened():
			raise SystemExit("Unable to open camera source.")
			
		self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
		self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
			
		fps = self.capture.get(cv2.CAP_PROP_FPS)
		self._fps = fps if fps and fps > 0 else 30.0
					
		start_time = time.monotonic()
		self.stop_requested = False
		
		dataset_creation_runs_path = Path(__file__).resolve().parents[3] / DATASET_CREATION_RUNS_FOLDER
		dataset_creation_runs_path.mkdir(parents=True, exist_ok=True)
		run_output_dir = dataset_creation_runs_path / f"dataset_creation_run_{format(date.today())} - {time.strftime('%H-%M-%S')}"
		run_output_dir.mkdir(parents=True, exist_ok=True)
		
		try:
			# Start the background evaluation thread if not disabled
			if not disable_standing:
				self.eval_thread = threading.Thread(target=self._run_evaluation_loop, args=(run_output_dir,), daemon=True)
				self.eval_thread.start()

			while not self.stop_requested:
				if max_seconds and (time.monotonic() - start_time) >= max_seconds:
					print(f"Reached {max_seconds:.1f}s. Stopping.")
					break
				
				# Continually read frames from the buffer so it doesn't get stale
				ret, frame = self.capture.read()
				if not ret:
					print("Failed to grab frame.")
					break

				# Pass the raw frame down to the evaluation thread
				self.current_frame_for_eval = frame

				# Use the model lock so the C++ FaceDetectorYN isn't used by both threads at once
				with self.model_lock:
					face_areas = get_face_areas(self.model, frame)
					
				blurred_frame = apply_blur(
					frame,
					face_areas,
					Path("temp"),
					output_dir=run_output_dir,
					save_frame_to_disk=False
				)

				# Draw the most recently evaluated status from the background thread
				if self.status_text:
					cv2.putText(blurred_frame, self.status_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.status_color, 2, cv2.LINE_AA)
				if self.setup_text:
					cv2.putText(blurred_frame, self.setup_text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.setup_color, 2, cv2.LINE_AA)
				
				self.latest_frame = blurred_frame.copy()
				
				if not headless:
					cv2.imshow("Face Blur Preview", blurred_frame)
					if cv2.waitKey(1) & 0xFF == ord("q"):
						break
				else:
					# Minimal sleep to prevent maxing out the core, allowing high FPS
					time.sleep(0.001)

		except KeyboardInterrupt:
			print("Stopping (KeyboardInterrupt).")
		finally:
			self.stop()

	def stop(self):
		"""Release the VideoWriter and camera capture to free resources."""
		self.stop_requested = True
		if self._writer:
			self._writer.release()
		if self.capture:
			self.capture.release()
			self.capture = None
		try:
			cv2.destroyAllWindows()
		except Exception:
			pass
		# Only run verification when running on the main thread
		if threading.current_thread() is threading.main_thread():
			verify_no_faces_recognized(self.model)

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Live face blur for webcam/stream input.")
	parser.add_argument("--source", default="0", help="Camera source index or path.")
	parser.add_argument("--max-seconds", type=float, default=None, help="Stop after N seconds.")
	args = parser.parse_args()
	
	source = int(args.source) if args.source.isdigit() else args.source
	WebcamStream(camera_source=source).start_stream(
        max_seconds=args.max_seconds
    )