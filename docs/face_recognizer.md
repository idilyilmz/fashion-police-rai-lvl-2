# Face Recognizer Helper

## Overview

The `face_recognizer.py` module provides face detection helper functions for the blur pipeline.
It does not open files, write output images, or apply blur itself.

The module accepts an RGB image (`numpy.ndarray`) and returns:

- Face locations
- Normalized face areas in `(left, top, right, bottom)` format
- Optional landmark data paired with those areas

## File Location

- Module: `src/face_blur/face_recognizer.py`

## Detection Strategy

Face detection uses a fallback chain to improve recall:

1. HOG with `number_of_times_to_upsample=1`
2. HOG with `number_of_times_to_upsample=2`
3. CNN with `number_of_times_to_upsample=1`

The constants controlling this behavior are:

- `HOG_UPSAMPLE_DEFAULT = 1`
- `HOG_UPSAMPLE_FALLBACK = 2`
- `CNN_UPSAMPLE_FALLBACK = 1`

## Public Functions

### `detect_face_locations(image)`

Returns raw face locations from `face_recognition.face_locations` as:

`[(top, right, bottom, left), ...]`

It applies the HOG/CNN fallback sequence described above.

### `face_areas_from_locations(image, face_locations)`

Converts raw locations from `(top, right, bottom, left)` to `(left, top, right, bottom)` and clamps coordinates to image bounds.

This prevents out-of-range coordinates from causing crop or draw issues.

### `select_entire_face_areas(image)`

Convenience wrapper that:

1. Calls `detect_face_locations(image)`
2. Converts those locations via `face_areas_from_locations(...)`

Returns:

`[(left, top, right, bottom), ...]`

### `detect_face_area_and_landmarks(image)`

Runs one detection pass for locations, then computes:

- `face_recognition.face_landmarks(image, face_locations=face_locations)`
- `face_areas_from_locations(image, face_locations)`

Returns:

`(face_landmarks_list, face_areas)`

## Input and Output

- Input type: `numpy.ndarray` image (RGB)
- `detect_face_locations` output: `list[tuple[int, int, int, int]]` in `(top, right, bottom, left)`
- `select_entire_face_areas` output: `list[tuple[int, int, int, int]]` in `(left, top, right, bottom)`
- `detect_face_area_and_landmarks` output:
  - `list[dict]` for landmarks
  - `list[tuple[int, int, int, int]]` for face areas

## Requirements

- Python 3.x
- `face_recognition`

## Example Usage

```python
import face_recognition
from face_recognizer import detect_face_area_and_landmarks

image = face_recognition.load_image_file("person1.jpg")
landmarks, face_areas = detect_face_area_and_landmarks(image)
print(f"Detected {len(face_areas)} face(s)")
```