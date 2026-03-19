# Video Processing

## Overview

The video processing flow in `src/backend/face_blur/file_processor.py` samples a video at fixed time intervals, detects faces in sampled frames, and writes a processed output image per sampled second.

The implementation is in:

- `process_video(path: Path)`

## Supported Input Types

A file is treated as a video when its extension is one of:

- `.mp4`
- `.mov`
- `.avi`
- `.mkv`
- `.webm`

These extensions are defined in `VIDEO_EXTENSIONS`.

## How It Works

1. Open the video with `cv2.VideoCapture(str(path))`.
2. Validate that the video stream opened successfully.
3. Start at `VIDEO_START_SECOND` (currently `0`).
4. Jump to a timestamp using:
   `cv2.CAP_PROP_POS_MSEC = second * MILLISECONDS_PER_SECOND`.
5. Read one frame at that timestamp.
6. Convert BGR (OpenCV format) to RGB:
   `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.
7. Build an output path in the same directory:
   `<original_stem>_sec_<padded_second><original_suffix>`.
8. Call `blur_face(frame_path, frame_rgb)` to process and save that frame.
9. Increase `second` by `VIDEO_FRAME_SAMPLE_STEP_SECONDS` and repeat.
10. Stop when no frame can be read and release the video.

## Naming Convention

Output names use:

- `FRAME_INDEX_PADDING` for zero-padding the second index
- `path.stem` for base name
- `path.suffix` for extension

Example:

- Input: `party.mp4`
- Sample at second `7`
- Output path passed to `blur_face`: `party_sec_0007.mp4`

Note:
`blur_face` currently writes PNG output internally (with `_blurred.png`), so the final saved file name is controlled by `blur_face`, not by the video extension alone.

## Configuration Constants

Defined in `src/backend/face_blur/file_processor.py`:

- `MILLISECONDS_PER_SECOND = 1000`
- `VIDEO_FRAME_SAMPLE_STEP_SECONDS = 1`
- `VIDEO_START_SECOND = 0`
- `FRAME_INDEX_PADDING = 4`

## Error Handling

If the video cannot be opened, processing stops with:

`SystemExit: Could not open video: <path>`

## Limitations

- This is frame sampling, not full video re-encoding.
- No output `.mp4` video is generated.
- Audio is not processed.
- Processing frequency depends on `VIDEO_FRAME_SAMPLE_STEP_SECONDS`.