from collections import deque

from src.model.face_blur.capture_decision import should_save_from_confirmation_window


def test_does_not_save_until_window_is_full():
    history = deque([True, True, True], maxlen=5)
    assert should_save_from_confirmation_window(history, window_size=5, min_positives=3) is False


def test_saves_when_three_of_five_are_true():
    history = deque([True, False, True, False, True], maxlen=5)
    assert should_save_from_confirmation_window(history, window_size=5, min_positives=3) is True


def test_skips_when_less_than_three_of_five_are_true():
    history = deque([True, False, False, False, True], maxlen=5)
    assert should_save_from_confirmation_window(history, window_size=5, min_positives=3) is False
