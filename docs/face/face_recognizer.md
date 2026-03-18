# Face Recognizer Helper

## Overview

The `face_recognizer.py` module provides face detection helper functions for the blur pipeline.
It does not open files, write output images, or apply blur itself.

The module accepts an RGB image (`numpy.ndarray`) and returns:

- Landmark data per detected face (`{"keypoints": [(x, y), ...]}`)
- Face areas in `(left, top, right, bottom)` format

## File Location

- Module: `src/backend/face_blur/face_recognizer.py`

## Detection Strategy

Face detection uses InsightFace (`buffalo_l`) through `FaceAnalysis` with the CPU runtime provider.

The module converts incoming RGB images to BGR before inference, because InsightFace expects BGR input.

## Public Functions

### `detect_faces(image)`

Converts an RGB image to BGR and runs InsightFace detection.

Returns:

- A list of InsightFace face objects (each containing bbox and optional keypoints).

### `get_face_analyzer()`

Creates and returns a cached `FaceAnalysis` instance:

- Model: `buffalo_l`
- Provider: `CPUExecutionProvider`

Caching is done via `@lru_cache(maxsize=1)` so model setup happens once per process.

### `get_landmarks(face)`

Extracts landmarks from one detected face.

Returns:

- `{"keypoints": [(x, y), ...]}` when keypoints exist
- `{"keypoints": []}` when keypoints are unavailable

### `face_area_from_locations(image, face_locations)`

Converts raw locations from `(top, right, bottom, left)` to `(left, top, right, bottom)` and clamps coordinates to image bounds.

This prevents out-of-range coordinates from causing crop or draw issues.

### `detect_face_area_and_landmarks(image)`

Runs one detection pass, then computes:

- `face_locations` from bbox conversion `(x1, y1, x2, y2) -> (top, right, bottom, left)`
- landmarks via `get_landmarks(face)`
- areas via `face_area_from_locations(image, face_locations)`

Returns:

`(face_landmarks_list, face_areas)`

## Input and Output

- Input type: `numpy.ndarray` image (RGB)
- Internal location format: `list[tuple[int, int, int, int]]` in `(top, right, bottom, left)`
- `face_area_from_locations` output: `list[tuple[int, int, int, int]]` in `(left, top, right, bottom)`
- `detect_face_area_and_landmarks` output:
  - `list[dict]` for landmarks
  - `list[tuple[int, int, int, int]]` for face areas

## Requirements

- Python 3.x
- `insightface`
- `onnxruntime`

## Example Usage

```python
import numpy as np
from PIL import Image
from face_recognizer import detect_face_area_and_landmarks

image = np.array(Image.open("person1.jpg").convert("RGB"))
landmarks, face_areas = detect_face_area_and_landmarks(image)
print(f"Detected {len(face_areas)} face(s)")
```