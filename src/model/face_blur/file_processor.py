import math
from pathlib import Path
from tkinter import Tk, filedialog

import cv2
import numpy as np
from PIL import Image

from face_blurrer import DATASET_CREATION_RUNS_FOLDER
from face_blurrer import apply_blur, get_face_areas
from face_recognizer import get_face_analyzer, verify_no_faces_recognized
from standing_filter import frame_has_standing_person

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MILLISECONDS_PER_SECOND = 1000
VIDEO_FRAME_SAMPLE_STEP_SECONDS = 1
VIDEO_START_SECOND = 0
FRAME_INDEX_PADDING = 4
FOLDER_ITERATION_START = 1
MANUALLY_PROCESSED_FOLDER_NAME = "manually_processed_frames"
MANUALLY_PROCESSED_OUTPUT_DIR = Path(__file__).resolve().parents[3] / DATASET_CREATION_RUNS_FOLDER / MANUALLY_PROCESSED_FOLDER_NAME

MODEL = None


def get_model():
	global MODEL
	if MODEL is None:
		MODEL = get_face_analyzer()
	return MODEL


def select_path() -> Path:
	root = Tk()
	root.withdraw()
	selected_file = filedialog.askopenfilename(title="Select a file")
	selected_folder = ""
	if not selected_file:
		selected_folder = filedialog.askdirectory(title="Select a folder")

	root.destroy()

	if not selected_file and not selected_folder:
		raise SystemExit("No file or folder selected.")

	selected_path = Path(selected_folder or selected_file).resolve()

	MANUALLY_PROCESSED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

	if selected_path.is_dir():
		process_folder(selected_path)
	else:
		determine_file_type(selected_path)

	verify_no_faces_recognized(get_model())

	return selected_path


def determine_file_type(selected_path: Path, raise_on_unsupported: bool = True):
	extension = selected_path.suffix.lower()
	if extension in IMAGE_EXTENSIONS:
		process_image(selected_path)
	elif extension in VIDEO_EXTENSIONS:
		process_video(selected_path)
	else:
		if raise_on_unsupported:
			raise SystemExit(f"Unsupported file type: {extension}")
		print(f"Skipping unsupported file: {selected_path.name}")

	return selected_path


def process_image(path: Path):
	rgb_image = np.array(Image.open(path).convert("RGB"))
	bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
	has_standing_person = frame_has_standing_person(bgr_image)
	face_areas = get_face_areas(get_model(), bgr_image)
	apply_blur(bgr_image, face_areas, path, MANUALLY_PROCESSED_OUTPUT_DIR, save_frame_to_disk=has_standing_person)
	if has_standing_person:
		face_areas = get_face_areas(get_model(), bgr_image)
		apply_blur(bgr_image, face_areas, path, save_frame_to_disk=True)
		print(f"Saved frame from image: {path.name}")
	else:
		print(f"Skipped image (no standing person): {path.name}")


def process_video(path: Path):
	video = cv2.VideoCapture(str(path))
	if not video.isOpened():
		raise SystemExit(f"Could not open video: {path}")

	second = VIDEO_START_SECOND
	while True:
		frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
		fps = video.get(cv2.CAP_PROP_FPS)
		video_duration_seconds = math.floor(frame_count / fps)

		video.set(cv2.CAP_PROP_POS_MSEC, second * MILLISECONDS_PER_SECOND)
		success, frame = video.read()
		if not success:
			break

		frame_path = path.with_name(f"{path.stem}_sec_{second:0{FRAME_INDEX_PADDING}d}{path.suffix}")
		print(f"Processing {frame_path.name}: {second}/{video_duration_seconds} seconds")
		has_standing_person = frame_has_standing_person(frame)
		if has_standing_person:
			face_areas = get_face_areas(get_model(), frame)
			apply_blur(frame, face_areas, frame_path, MANUALLY_PROCESSED_OUTPUT_DIR, save_frame_to_disk=True)
			print(f"Saved frame: {frame_path.name}")
		else:
			print(f"Skipped frame (no standing person): {frame_path.name}")
		second += VIDEO_FRAME_SAMPLE_STEP_SECONDS

	video.release()


def process_folder(path: Path):
	total_files = [file for file in path.iterdir() if file.is_file()]
	for index, file in enumerate(path.iterdir(), start=FOLDER_ITERATION_START):
		print(f"Processing {str(file.name)}: {index}/{len(total_files)}")
		if file.is_file():
			determine_file_type(file, raise_on_unsupported=False)

if __name__ == "__main__":
	select_path()