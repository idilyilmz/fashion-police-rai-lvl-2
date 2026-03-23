from datetime import date

import numpy as np
import argparse
import time
import cv2

from typing import Optional, Union

from pathlib import Path
from PIL import Image, ImageDraw
from insightface.app import FaceAnalysis

from face_recognizer import detect_face_area_and_landmarks, get_face_analyzer

def get_face_areas(model: FaceAnalysis, np_image) -> list:
	# Downscale image by 50% before sending it to the heavy AI model for faster inference
	small_frame = cv2.resize(np_image, (0, 0), fx=0.5, fy=0.5)
	rgb_image = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
	_, face_areas, _ = detect_face_area_and_landmarks(model, rgb_image)
	
	# Scale the bounding boxes back up by 2x so they match the original image size
	scaled_areas = [(int(l*2), int(t*2), int(r*2), int(b*2)) for l, t, r, b in face_areas]
	return scaled_areas

def apply_blur(np_image, face_areas: list, file_path: Path, save_frame_to_disk: bool = True):
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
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

class WebcamStream:
	"""Captures a webcam or video stream and applies real-time face blurring to every frame."""

	def __init__(self, camera_source: Union[int, str] = 0):
		self.camera_source = camera_source
		self.capture = None
		self._writer = None
		self._fps: float = 30.0
		self._processed_frames_per_second = 4
		self.model = get_face_analyzer()

	def start_stream(self, max_seconds: Optional[float] = None):
		"""Open the camera and start reading frames in a loop.""" 
		self.capture = cv2.VideoCapture(self.camera_source)
		if not self.capture.isOpened():
			raise SystemExit("Unable to open camera source.")
			
		self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
		self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
			
		fps = self.capture.get(cv2.CAP_PROP_FPS)
		self._fps = fps if fps and fps > 0 else 30.0
					
		start_time = time.monotonic()
		next_process_time = start_time
		last_processed_frame = None
		
		try:
			while True:
				if max_seconds and (time.monotonic() - start_time) >= max_seconds:
					print(f"Reached {max_seconds:.1f}s. Stopping.")
					break
				
				# Continually read frames from the buffer so it doesn't get stale
				ret, frame = self.capture.read()
				if not ret:
					print("Failed to grab frame.")
					break

				now = time.monotonic()
				
				# Only process and update the visual N times per second
				if now >= next_process_time or last_processed_frame is None:
					face_areas = get_face_areas(self.model, frame)
					
					current_time_str = time.strftime("%d-%m-%Y - %H:%M:%S")
					
					last_processed_frame = apply_blur(
						frame,
						face_areas,
						Path(f"Live_Video_{current_time_str}"),
						save_frame_to_disk=True,  # Save the frame to disk
					)
					
					next_process_time = now + (1.0 / self._processed_frames_per_second)

				# Always show the static, safely blurred image from the last successful check
				cv2.imshow("Face Blur Preview", last_processed_frame)

				if cv2.waitKey(30) & 0xFF == ord("q"):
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
	parser.add_argument("--source", default="0", help="Camera source index or path.")
	parser.add_argument("--max-seconds", type=float, default=None, help="Stop after N seconds.")
	args = parser.parse_args()
	
	source = int(args.source) if args.source.isdigit() else args.source
	WebcamStream(camera_source=source).start_stream(
        max_seconds=args.max_seconds
    )