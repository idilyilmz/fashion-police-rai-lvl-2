# Face Landmark Detection

## Overview

The `face_recognizer.py` script loads a user-selected image, detects facial landmarks using the `face_recognition` library, and draws those landmarks on top of the image.

Despite the folder name (`face_blur`), the current implementation does **not** blur faces. It visualizes facial features by drawing red lines over detected landmark points.

## File Location

- Script: `src/face_blur/face_recognizer.py`
- Output folder: `face_recognition_test_images/`

## How It Works

1. Opens a file picker dialog (`tkinter`) so the user can select an image.
2. Loads that image into memory with `face_recognition.load_image_file`.
3. Detects facial landmark groups with `face_recognition.face_landmarks`.
4. Draws red lines (`width=3`) for each landmark group using `PIL.ImageDraw`.
5. Saves the result in `face_recognition_test_images/` as:
	- `<original_filename>_landmarks.png`

## Requirements

- Python 3.x
- `face_recognition`
- `Pillow`
- A GUI-capable environment for the file dialog (`tkinter`)

## Usage

1. Select an image in the popup dialog.
2. Wait for processing to finish.
3. Open the generated output image in `face_recognition_test_images/`.

## Output Example

If you select `person1.jpg`, the script will create:

`face_recognition_test_images/person1_landmarks.png`