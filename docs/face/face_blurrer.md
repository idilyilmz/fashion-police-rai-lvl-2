# Face Blurring

## Overview

The `face_blurrer.py` module censors detected face areas on an already-loaded RGB image.

File and folder selection, image loading, and video frame processing are handled by `file_processor.py`.

Current behavior fills each face rectangle with black. (The file name still says "blur", but the implementation is a rectangular censor.)

## File Location

- Entry point: `src/backend/face_blur/file_processor.py`
- Censor module: `src/backend/face_blur/face_blurrer.py`
- Helper module: `src/backend/face_blur/face_recognizer.py`
- Output folder: `tests/samples/face_blur_test_images/`

## How It Works

1. `file_processor.py` opens a file picker (`tkinter`) for a file or folder.
2. Images are loaded with Pillow and converted to RGB NumPy arrays.
3. Video frames are sampled with OpenCV and converted from BGR to RGB.
4. `blur_face(...)` calls `detect_face_area_and_landmarks(...)`.
5. The module draws black rectangles over `(left, top, right, bottom)` face areas.
6. The result is saved as `<original_filename>_blurred.png` in `face_blur_test_images/`.

## Requirements

- Python 3.x
- `insightface`
- `onnxruntime`
- `Pillow`
- A GUI-capable environment for the file dialog (`tkinter`)

## Usage

Run from the project root:

```bash
python src/backend/face_blur/file_processor.py
```

The processor starts immediately because it calls `select_path()` at module level.

## Notes

- If no file or folder is selected, the script exits with `No file or folder selected.`
- If no face is detected, the output image is saved unchanged.
- You can switch from black rectangles to Gaussian blur by replacing the rectangle drawing step with PIL filtering on each face crop.
