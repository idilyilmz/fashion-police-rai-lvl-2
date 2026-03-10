# Face Blurring

## Overview

The `face_blurrer.py` script loads a user-selected image, detects face regions, and censors each detected face area.

Current behavior fills each face rectangle with black. (The file name still says "blur", but the implementation is a rectangular censor.)

## File Location

- Script: `src/face_blur/face_blurrer.py`
- Helper module: `src/face_blur/face_recognizer.py`
- Output folder: `face_blur_test_images/`

## How It Works

1. Opens a file picker (`tkinter`) so the user can choose an image.
2. Loads the selected image using Pillow and converts it to an RGB NumPy array.
3. Detects landmarks and full face boxes via `detect_face_area_and_landmarks`.
4. Converts the NumPy image to a PIL image.
5. Draws a black rectangle over each `(left, top, right, bottom)` face area.
6. Saves the result as `<original_filename>_blurred.png`.

## Requirements

- Python 3.x
- `insightface`
- `onnxruntime`
- `Pillow`
- A GUI-capable environment for the file dialog (`tkinter`)

## Usage

Run from the project root:

```bash
python src/face_blur/face_blurrer.py
```

The script immediately starts because it calls `blur_face()` at module level.

## Notes

- If no image is selected, the script exits with `No image selected.`
- If no face is detected, the output image is saved unchanged.
- You can switch from black rectangles to Gaussian blur by replacing the rectangle drawing step with PIL filtering on each face crop.
