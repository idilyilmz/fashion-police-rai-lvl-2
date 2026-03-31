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
    Draw detections on the frame.

    Green  = accepted after overlap filtering
    Red    = rejected due to overlap/crossing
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
    print("Automatische opslag staat aan.")
    print("Alleen single-person crops zonder overlap worden opgeslagen.")
    print("Per tracking ID geldt een cooldown.")
    print("Druk op q om te stoppen.")

    saved_total = 0
    last_saved_now = 0

    try:
        while True:
            success, frame_bgr = cap.read()
            if not success:
                print("Kon geen frame lezen van de webcam.")
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            timestamp = datetime.now(timezone.utc).isoformat()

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

            samples = extract_person_samples(
                frame=frame_rgb,
                detections=filtered_detections,
                metadata={
                    "source": "webcam",
                    "timestamp": timestamp,
                },
            )

            image_stem = datetime.now(timezone.utc).strftime("webcam_%Y%m%d_%H%M%S_%f")

            records, metadata_file = persist_person_samples(
                samples=samples,
                output_dir=output_dir,
                image_stem=image_stem,
                default_source="webcam",
                default_timestamp=timestamp,
                sample_cooldown_seconds=sample_cooldown_seconds,
            )

            last_saved_now = len(records)
            saved_total += last_saved_now

            debug_frame = draw_detections(
                frame_bgr=frame_bgr,
                detections=detections,
                filtered_detections=filtered_detections,
            )

            raw_count = len(detections)
            kept_count = len(filtered_detections)
            rejected_overlap_count = raw_count - kept_count

            info_line_1 = (
                f"device={device} raw={raw_count} kept={kept_count} "
                f"rejected_overlap={rejected_overlap_count}"
            )
            info_line_2 = (
                f"saved_now={last_saved_now} saved_total={saved_total} "
                f"cooldown={sample_cooldown_seconds:.1f}s"
            )
            info_line_3 = "Automatische opslag actief | q = stoppen"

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
            cv2.putText(
                debug_frame,
                info_line_3,
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Camera Person Extraction Test", debug_frame)

            if last_saved_now > 0:
                print(
                    f"[{timestamp}] raw={raw_count} kept={kept_count} "
                    f"rejected_overlap={rejected_overlap_count} saved_now={last_saved_now}"
                )
                for record in records:
                    print(
                        f"- tracking_id={record['tracking_id']} "
                        f"bbox={record['bbox']} "
                        f"path={record['sample_path']}"
                    )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Webcam test gestopt.")
    print(f"Totaal opgeslagen crops: {saved_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())