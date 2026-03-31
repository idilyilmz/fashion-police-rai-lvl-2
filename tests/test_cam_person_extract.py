from __future__ import annotations

import sys
import time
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


def is_valid_storage_candidate(
    bbox: tuple[int, int, int, int],
    min_width: int = 140,
    min_height: int = 220,
) -> bool:
    """
    Optie 1:
    Filter kleine of verdachte detecties weg zodat deelstukken van een persoon
    of randdetecties niet opgeslagen worden.
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        return False

    if width < min_width:
        return False

    if height < min_height:
        return False

    return True


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    filtered_detections: list[dict[str, Any]],
    saved_track_ids: set[int],
    stable_track_ids: set[int],
) -> np.ndarray:
    """
    Groen  = geldig en nieuw
    Geel   = geldig maar al eerder opgeslagen
    Oranje = geldig maar nog niet stabiel genoeg
    Paars  = te klein / ongeldige opslagkandidaat
    Rood   = afgewezen door overlapfilter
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

        if not is_kept:
            color = (0, 0, 255)
            status = "REJECT"
        elif not is_valid_storage_candidate(bbox):
            color = (255, 0, 255)
            status = "SMALL"
        elif tracking_id is None:
            color = (255, 255, 0)
            status = "NOID"
        elif tracking_id in saved_track_ids:
            color = (0, 255, 255)
            status = "SEEN"
        elif tracking_id not in stable_track_ids:
            color = (0, 165, 255)
            status = "WAIT"
        else:
            color = (0, 255, 0)
            status = "NEW"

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
    confidence = 0.45
    device = "cpu"
    use_tracking = True
    tracker_config = "bytetrack.yaml"

    overlap_iou_threshold = 0.3

    # Optie 2:
    # Een track moet eerst een paar frames stabiel bestaan voordat hij opgeslagen mag worden.
    min_stable_frames_before_save = 8

    # Als een track zo lang niet meer gezien is, mag hij later opnieuw als "nieuw" gelden.
    track_timeout_seconds = 5.0

    output_dir = PROJECT_ROOT / "outputs" / "camera_person_crops"

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open webcam.")
        return 1

    print("Webcam gestart.")
    print("Automatische opslag staat aan.")
    print("Optie 1 actief: minimale bbox-grootte.")
    print("Optie 2 actief: track moet eerst stabiel bestaan.")
    print("Een actieve track wordt maar 1 keer opgeslagen.")
    print("Druk op q om te stoppen.")

    saved_total = 0

    # Laatste tijdstip waarop een tracking ID gezien is
    last_seen_per_track_id: dict[int, float] = {}

    # Hoeveel opeenvolgende geldige frames een track gezien is
    consecutive_valid_frames_per_track_id: dict[int, int] = {}

    # Welke tracks al opgeslagen zijn in hun huidige actieve levensduur
    saved_track_ids: set[int] = set()

    try:
        while True:
            success, frame_bgr = cap.read()
            if not success:
                print("Kon geen frame lezen van de webcam.")
                break

            now_monotonic = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat()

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

            # Eerst tracks updaten die na overlapfilter nog over zijn
            valid_track_ids_seen_now: set[int] = set()

            for detection in filtered_detections:
                bbox, tracking_id = _normalize_detection(detection)

                if tracking_id is None:
                    continue

                if not is_valid_storage_candidate(bbox):
                    continue

                valid_track_ids_seen_now.add(tracking_id)
                last_seen_per_track_id[tracking_id] = now_monotonic
                consecutive_valid_frames_per_track_id[tracking_id] = (
                    consecutive_valid_frames_per_track_id.get(tracking_id, 0) + 1
                )

            # Verlopen tracks opruimen
            expired_track_ids: list[int] = []
            for tracking_id, last_seen_time in list(last_seen_per_track_id.items()):
                if now_monotonic - last_seen_time > track_timeout_seconds:
                    expired_track_ids.append(tracking_id)

            for tracking_id in expired_track_ids:
                last_seen_per_track_id.pop(tracking_id, None)
                consecutive_valid_frames_per_track_id.pop(tracking_id, None)
                saved_track_ids.discard(tracking_id)

            # Tracks die stabiel genoeg zijn om opgeslagen te mogen worden
            stable_track_ids: set[int] = {
                tracking_id
                for tracking_id, frame_count in consecutive_valid_frames_per_track_id.items()
                if frame_count >= min_stable_frames_before_save
            }

            detections_to_save: list[dict[str, Any]] = []
            skipped_overlap_or_other = len(detections) - len(filtered_detections)
            skipped_small = 0
            skipped_no_id = 0
            skipped_wait = 0
            skipped_seen = 0

            for detection in filtered_detections:
                bbox, tracking_id = _normalize_detection(detection)

                # Optie 1: kleine boxes niet opslaan
                if not is_valid_storage_candidate(bbox):
                    skipped_small += 1
                    continue

                if tracking_id is None:
                    skipped_no_id += 1
                    continue

                if tracking_id in saved_track_ids:
                    skipped_seen += 1
                    continue

                # Optie 2: eerst stabiel genoeg laten worden
                if tracking_id not in stable_track_ids:
                    skipped_wait += 1
                    continue

                detections_to_save.append(
                    {
                        "bbox": bbox,
                        "tracking_id": tracking_id,
                    }
                )

            samples = extract_person_samples(
                frame=frame_rgb,
                detections=detections_to_save,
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
                sample_cooldown_seconds=0.0,
            )

            for record in records:
                tracking_id = record.get("tracking_id")
                if tracking_id is not None:
                    saved_track_ids.add(int(tracking_id))

            saved_now = len(records)
            saved_total += saved_now

            debug_frame = draw_detections(
                frame_bgr=frame_bgr,
                detections=detections,
                filtered_detections=filtered_detections,
                saved_track_ids=saved_track_ids,
                stable_track_ids=stable_track_ids,
            )

            info_line_1 = (
                f"raw={len(detections)} kept={len(filtered_detections)} "
                f"saved_now={saved_now} saved_total={saved_total}"
            )
            info_line_2 = (
                f"skip_overlap={skipped_overlap_or_other} skip_small={skipped_small} "
                f"skip_wait={skipped_wait} skip_seen={skipped_seen}"
            )
            info_line_3 = (
                f"conf={confidence:.2f} stable_frames={min_stable_frames_before_save} "
                f"timeout={track_timeout_seconds:.1f}s"
            )
            info_line_4 = "NEW=groen | SEEN=geel | WAIT=oranje | SMALL=paars | q=stop"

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
            cv2.putText(
                debug_frame,
                info_line_4,
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Camera Person Extraction Test", debug_frame)

            if saved_now > 0:
                print(
                    f"[{timestamp}] raw={len(detections)} kept={len(filtered_detections)} "
                    f"saved_now={saved_now} skip_small={skipped_small} "
                    f"skip_wait={skipped_wait} skip_seen={skipped_seen}"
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