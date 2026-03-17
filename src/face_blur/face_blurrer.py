import numpy as np
import argparse
import os
import time
import cv2

from typing import Optional, Union

from pathlib import Path
from PIL import Image, ImageDraw

from face_recognizer import detect_face_area_and_landmarks

def blur_face(file_path: Path, np_image):
	_, face_areas, _ = detect_face_area_and_landmarks(np_image)
	image = Image.fromarray(np_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		image_censor.rectangle([(left, top), (right, bottom)], fill="black")

	output_image_path = Path(__file__).resolve().parents[2] / "face_blur_test_images"
	output_path = output_image_path / f"{file_path.stem}_blurred.png"
	image.save(output_path)

def blur_frame(np_image: np.ndarray) -> np.ndarray:
	"""Blur faces in a single BGR frame while leaving non-face pixels unchanged."""
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	_, face_areas, _ = detect_face_area_and_landmarks(rgb_image)
	blurred_frame = np_image.copy() # Keep in BGR for OpenCV processing.

	for left, top, right, bottom in face_areas:
		face_region = blurred_frame[top:bottom, left:right]
		if face_region.size > 0:
			blurred_frame[top:bottom, left:right] = cv2.GaussianBlur(face_region, (31, 31), 0)

	return blurred_frame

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
		try:
			while True:
				if max_seconds and (time.monotonic() - start_time) >= max_seconds:
					print(f"Reached {max_seconds:.1f}s. Stopping.")
					break
				
				ret, frame = self.capture.read()
				if not ret:
					print("Failed to grab frame.")
					break
				
				blurred_frame = blur_frame(frame)

				cv2.imshow("Face Blur Preview", blurred_frame)
				if cv2.waitKey(1) & 0xFF == ord("q"):
					break

				if record_path:
					if not self._writer:
						h, w = blurred_frame.shape[:2]
						self._writer = cv2.VideoWriter(record_path, fourcc, self._fps, (w, h))
					self._writer.write(blurred_frame)
				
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