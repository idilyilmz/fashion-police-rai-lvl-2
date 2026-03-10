# Face Recognizer Helper

## Overview

The `face_recognizer.py` module contains helper functions used by the face blurring pipeline.
It does not open a file dialog, does not save files, and does not draw on images.

The module accepts an image as a NumPy array and returns:
- Face landmarks
- Full face bounding boxes

## File Location

- Module: `src/face_blur/face_recognizer.py`

## Public Functions

### `select_entire_face_areas(image)`

Uses `face_recognition.face_locations(image)` and returns full face regions as:

`[(left, top, right, bottom), ...]`

Bounding boxes are clamped to image boundaries.

### `detect_face_area_and_landmarks(image)`

Runs both:
- `face_recognition.face_landmarks(image)`
- `select_entire_face_areas(image)`

Returns:

`(face_landmarks_list, face_areas)`

## Input and Output

- Input type: `numpy.ndarray` image (RGB)
- Output type:
	- `list[dict]` for landmarks
	- `list[tuple[int, int, int, int]]` for face boxes

## Requirements

- Python 3.x
- `face_recognition`

## Example Usage

```python
import face_recognition
from face_recognizer import detect_face_area_and_landmarks

image = face_recognition.load_image_file("person1.jpg")
landmarks, face_areas = detect_face_area_and_landmarks(image)
```