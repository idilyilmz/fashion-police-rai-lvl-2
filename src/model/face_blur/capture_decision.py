from collections import deque
from dataclasses import dataclass

import numpy as np

from .standing_filter import frame_has_standing_person


@dataclass
class CaptureDecision:
    live_standing_candidate: bool
    last_strict_standing_confirmed: bool
    window_confirmed: bool
    should_save: bool
    status_text: str
    status_color: tuple[int, int, int]


def should_save_from_confirmation_window(
    confirmation_history: deque[bool],
    window_size: int,
    min_positives: int,
) -> bool:
    """Save only when strict standing is confirmed enough times in the recent window."""

    if len(confirmation_history) < window_size:
        return False

    return sum(confirmation_history) >= min_positives


def evaluate_capture_decision(
    frame: np.ndarray,
    detections,
    confirmation_history: deque[bool],
    should_sample_frame: bool,
    should_run_strict_eval: bool,
    last_strict_standing_confirmed: bool,
    window_size: int,
    min_positives: int,
) -> CaptureDecision:
    """Run lenient + strict standing checks and return a single save decision package."""

    live_standing_candidate = frame_has_standing_person(
        frame,
        detections=detections,
        allow_bbox_fallback=True,
        strict=False,
    )

    updated_last_strict = last_strict_standing_confirmed
    if should_run_strict_eval:
        updated_last_strict = frame_has_standing_person(
            frame,
            detections=detections,
            allow_bbox_fallback=False,
            strict=True,
        )
        confirmation_history.append(updated_last_strict)

    window_confirmed = should_save_from_confirmation_window(
        confirmation_history,
        window_size=window_size,
        min_positives=min_positives,
    )
    should_save = should_sample_frame and window_confirmed and updated_last_strict

    if should_sample_frame:
        positives = sum(confirmation_history)
        status_text = (
            f"Standing confirmed ({positives}/{window_size}, saved)"
            if should_save
            else f"Standing not confirmed ({positives}/{window_size}, latest={'Y' if updated_last_strict else 'N'})"
        )
        status_color = (0, 180, 0) if should_save else (0, 0, 180)
    else:
        status_text = "Standing candidate" if live_standing_candidate else "No standing candidate"
        status_color = (0, 200, 200) if live_standing_candidate else (0, 0, 180)

    return CaptureDecision(
        live_standing_candidate=live_standing_candidate,
        last_strict_standing_confirmed=updated_last_strict,
        window_confirmed=window_confirmed,
        should_save=should_save,
        status_text=status_text,
        status_color=status_color,
    )


def evaluate_capture_decision_from_flags(
    confirmation_history: deque[bool],
    should_sample_frame: bool,
    should_run_strict_eval: bool,
    last_strict_standing_confirmed: bool,
    window_size: int,
    min_positives: int,
    live_standing_candidate: bool,
    strict_standing_result: bool,
) -> CaptureDecision:
    """Build a capture decision from externally precomputed standing flags."""

    updated_last_strict = last_strict_standing_confirmed
    if should_run_strict_eval:
        updated_last_strict = strict_standing_result
        confirmation_history.append(updated_last_strict)

    window_confirmed = should_save_from_confirmation_window(
        confirmation_history,
        window_size=window_size,
        min_positives=min_positives,
    )
    should_save = should_sample_frame and window_confirmed and updated_last_strict

    if should_sample_frame:
        positives = sum(confirmation_history)
        status_text = (
            f"Standing confirmed ({positives}/{window_size}, saved)"
            if should_save
            else f"Standing not confirmed ({positives}/{window_size}, latest={'Y' if updated_last_strict else 'N'})"
        )
        status_color = (0, 180, 0) if should_save else (0, 0, 180)
    else:
        status_text = "Standing candidate" if live_standing_candidate else "No standing candidate"
        status_color = (0, 200, 200) if live_standing_candidate else (0, 0, 180)

    return CaptureDecision(
        live_standing_candidate=live_standing_candidate,
        last_strict_standing_confirmed=updated_last_strict,
        window_confirmed=window_confirmed,
        should_save=should_save,
        status_text=status_text,
        status_color=status_color,
    )
