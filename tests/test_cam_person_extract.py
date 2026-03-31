from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import (
    detect_people_with_yolo,
    extract_person_samples,
    filter_detections_by_overlap,
    persist_person_samples,
)


def _normalize_detection(
    detection: dict[str, Any],
) -> tuple[tuple[int, int, int, int], int | None]:
    bbox = tuple(int(v) for v in detection["bbox"])
    tracking_id_raw = detection.get("tracking_id")
    tracking_id = None if tracking_id_raw is None else int(tracking_id_raw)
    return bbox, tracking_id


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    filtered_detections: list[dict[str, Any]],
) -> np.ndarray:
    """
    Teken alle detecties op het beeld.

    Groen = behouden na overlapfilter
    Rood = afgewezen door overlapfilter
    """
    output = frame_bgr.copy()

    kept_counts: dict[tuple[tuple[int, int, int, int], int | None], int] = {}
    for detection in filtered_detections:
        key = _normalize_detection(detection)
        kept_counts[key] = kept_counts.get(key, 0) + 1

    for idx, detection in enumerate(detections, start=1):
        bbox, tracking_id = _normalize_detection(detection)
        x1, y1, x2, y2 = bbox

        key = (bbox, tracking_id)
        is_kept = kept_counts.get(key, 0) > 0
        if is_kept:
            kept_counts[key] -= 1

        color = (0, 255, 0) if is_kept else (0, 0, 255)
        status = "KEEP" if is_kept else "REJECT"
        label = f"#{idx} {status} id={tracking_id}"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        text_y = y1 - 10
        if text_y < 20:
            text_y = y1 + 20

        cv2.putText(
            output,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    return output


def main() -> int:
    model_name = "yolo11n.pt"
    confidence = 0.25
    device = "cpu"
    use_tracking = True
    tracker_config = "bytetrack.yaml"
    overlap_iou_threshold = 0.3
    sample_cooldown_seconds = 10.0
    output_dir = PROJECT_ROOT / "outputs" / "camera_person_crops"

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open webcam.")
        return 1

    print("Webcam gestart.")
    print("Toetsen:")
    print("  s = sla huidige gedetecteerde personen op")
    print("  q = afsluiten")

    saved_total = 0

    try:
        while True:
            success, frame_bgr = cap.read()
            if not success:
                print("Kon geen frame lezen van de webcam.")
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            try:
                detections = detect_people_with_yolo(
                    frame=frame_rgb,
                    model_name=model_name,
                    confidence=confidence,
                    device=device,
                    use_tracking=use_tracking,
                    tracker_config=tracker_config,
                )
            except Exception as exc:
                print(f"YOLO detectie fout: {exc}")
                break

            filtered_detections, overlap_reports = filter_detections_by_overlap(
                detections=detections,
                frame_shape=frame_rgb.shape,
                iou_threshold=overlap_iou_threshold,
            )

            debug_frame = draw_detections(
                frame_bgr=frame_bgr,
                detections=detections,
                filtered_detections=filtered_detections,
            )

            info_line_1 = (
                f"device={device} raw={len(detections)} kept={len(filtered_detections)} "
                f"overlaps={len(overlap_reports)} saved_total={saved_total}"
            )
            info_line_2 = "Druk op 's' om op te slaan, 'q' om te stoppen"

            cv2.putText(
                debug_frame,
                info_line_1,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_frame,
                info_line_2,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Camera Person Extraction Test", debug_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                timestamp = datetime.now(timezone.utc).isoformat()

                samples = extract_person_samples(
                    frame=frame_rgb,
                    detections=filtered_detections,
                    metadata={
                        "source": "webcam",
                        "timestamp": timestamp,
                    },
                )

                image_stem = datetime.now(timezone.utc).strftime(
                    "webcam_%Y%m%d_%H%M%S"
                )

                records, metadata_file = persist_person_samples(
                    samples=samples,
                    output_dir=output_dir,
                    image_stem=image_stem,
                    default_source="webcam",
                    default_timestamp=timestamp,
                    sample_cooldown_seconds=sample_cooldown_seconds,
                )

                saved_total += len(records)

                print(f"Opgeslagen crops: {len(records)}")
                print(f"Metadata file: {metadata_file}")
                for record in records:
                    print(f"- {record['sample_id']} | {record['sample_path']}")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Webcam test gestopt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())