from __future__ import annotations

import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.run_person_extraction import run_camera_person_extraction_loop


def main() -> int:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open webcam.")
        return 1

    return run_camera_person_extraction_loop(cap=cap)


if __name__ == "__main__":
    raise SystemExit(main())