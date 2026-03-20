from datetime import date

import numpy as np
import argparse
import time
import cv2

from typing import Optional, Union

from pathlib import Path
from PIL import Image, ImageDraw

from face_recognizer import detect_face_area_and_landmarks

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

class WebcamStream:
	"""Captures a webcam or video stream and applies real-time face blurring to every frame."""

	def __init__(self, camera_source: Union[int, str] = 0):
		self.camera_source = camera_source
		self.capture = None
		self._writer = None
		self._fps: float = 30.0

	def start_stream(self, record_path: Optional[str] = None, max_seconds: Optional[float] = None):
		"""Open the camera and start reading frames in a loop.""" 
		self.capture = cv2.VideoCapture(self.camera_source)
		if not self.capture.isOpened():
			raise SystemExit("Unable to open camera source.")
			
		fps = self.capture.get(cv2.CAP_PROP_FPS)
		self._fps = fps if fps and fps > 0 else 30.0
		
		if record_path:
			Path(record_path).parent.mkdir(parents=True, exist_ok=True)
			fourcc = cv2.VideoWriter_fourcc(*"mp4v")
			print(f"Recording started: {record_path}")
			
		start_time = time.monotonic()
		next_save_time = start_time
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
				should_save = now >= next_save_time
				blurred_frame = blur_face(
					Path(f"Live Video - {format(date.today())} - {time.strftime('%H-%M-%S')}"),
					frame,
					save_frame_to_disk=should_save,
				)
				cv2.imshow("Face Blur Preview", blurred_frame)

				if should_save:
					next_save_time = now + 1.0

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
	parser.add_argument("--record-path", default="recorded_blurred_output.mp4")
	parser.add_argument("--max-seconds", type=float, default=None)
	args = parser.parse_args()
	
	source = int(args.source) if args.source.isdigit() else args.source
	WebcamStream(camera_source=source).start_stream(
        record_path=args.record_path,
        max_seconds=args.max_seconds
    )