# Face Recognition & Detection Model Selection

## Overview

For the face blur pipeline, I moved to **YuNet** for face detection. This document explains why I made this decision and how it compares to alternatives I considered.

---

## Why YuNet?

I went with **YuNet** for these reasons:

### 1. **Built-in to OpenCV**

YuNet comes natively in OpenCV with no additional dependencies. This means:

- No need to install separate packages like InsightFace or a C++ compiler
- Easier deployment and distribution

### 2. **Lightweight & Fast**

YuNet is optimized for real-time face detection:

- Runs efficiently on CPU and a Raspberry Pi
- Suitable for video streams and webcam processing
- Can process 320x320 input frames quickly

### 3. **ONNX Format**

The model ships as an ONNX file, which is:

- Format-agnostic (not tied to any specific framework)
- Portable across different systems
- Easy to version-control and distribute
- Already included in most OpenCV installations
- No external compilers

---

## Model Specifications

**Model Path:** `checkpoints/face_recognition_model/face_detection_yunet_2023mar.onnx`

**Input:**

- Dynamically sized images (we set `(width, height)` per frame)
- Expects BGR color format (OpenCV standard)

**Output per detected face:**

- Bounding box: `(x, y, width, height)`
- 5 facial landmarks: eyes, nose, mouth corners
- Confidence score: `[0, 1]` range

**Thresholds (configurable):**

- `FACE_DETECTION_THRESHOLD = 0.5` - minimum confidence to report a detection
- `FACE_VERIFICATION_THRESHOLD = 0.65` - higher confidence for critical operations (e.g., verifying removal)

---

## How It Fits in the Pipeline

```plain text
Input Image → YuNet Detection → Face Areas → Blur Application → Output
```

1. **Detection:** YuNet identifies all faces in the image with bounding boxes
2. **Conversion:** Face locations are converted to `(left, top, right, bottom)` format for easier cropping/drawing
3. **Verification:** Before saving, I can verify that all detected faces meet a higher confidence threshold
4. **Blurring:** The face areas are blurred (currently simple black rectangles, but can be Gaussian blur)

---

## Alternatives I Considered

### InsightFace (buffalo_l)

The old model I used.

- **Pros:** Excellent accuracy, supports face verification/recognition
- **Cons:** Additional dependency like a C++  compiler, heavier (~100MB+), overkill for just detection, slower initialization
- **Why I didn't changed it:** Too heavy and slow for the use case. Too slow for live blurring.

---

## Performance Notes

**Speed:** On a typical laptop, YuNet processes ~30-40 FPS at 720p

**Memory:** Minimal overhead (model is ~400KB)

**Accuracy:** Generally reliable for frontal and semi-profile faces

---
