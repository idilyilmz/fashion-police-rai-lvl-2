from pathlib import Path
from types import SimpleNamespace

from src.model import watch


def test_on_created_processes_stable_image(tmp_path, monkeypatch):
    calls = []
    logs = []

    image_path = tmp_path / "new_photo.jpg"
    image_path.write_bytes(b"fake-jpg")

    monkeypatch.setattr(
        watch,
        "run_segmentation_inference",
        lambda p: calls.append(Path(p)) or {"mask_path": "mask.png", "overlay_path": "overlay.png"},
    )
    monkeypatch.setattr(watch, "wait_for_file_stability", lambda p: True)
    monkeypatch.setattr(watch, "log_integration_run", lambda file_paths, status, details="", log_file=watch.DEFAULT_LOG_FILE: logs.append((file_paths, status, details)))

    handler = watch.NewFileHandler(log_file=tmp_path / "watch.log")
    event = SimpleNamespace(is_directory=False, src_path=str(image_path))

    handler.on_created(event)

    assert len(calls) == 1
    assert calls[0] == image_path
    assert logs and logs[0][1] == "processed"


def test_on_created_skips_non_image(tmp_path, monkeypatch):
    calls = []

    text_path = tmp_path / "notes.txt"
    text_path.write_text("hello")

    monkeypatch.setattr(watch, "run_segmentation_inference", lambda p: calls.append(Path(p)))

    handler = watch.NewFileHandler(log_file=tmp_path / "watch.log")
    event = SimpleNamespace(is_directory=False, src_path=str(text_path))

    handler.on_created(event)

    assert calls == []


def test_on_created_skips_unstable_file(tmp_path, monkeypatch):
    calls = []
    logs = []

    image_path = tmp_path / "incomplete.jpg"
    image_path.write_bytes(b"x")

    monkeypatch.setattr(watch, "run_segmentation_inference", lambda p: calls.append(Path(p)))
    monkeypatch.setattr(watch, "wait_for_file_stability", lambda p: False)
    monkeypatch.setattr(watch, "log_integration_run", lambda file_paths, status, details="", log_file=watch.DEFAULT_LOG_FILE: logs.append((file_paths, status, details)))

    handler = watch.NewFileHandler(log_file=tmp_path / "watch.log")
    event = SimpleNamespace(is_directory=False, src_path=str(image_path))

    handler.on_created(event)

    assert calls == []
    assert logs and logs[0][1] == "skipped"


def test_wait_for_file_stability_true_for_stable_file(tmp_path):
    path = tmp_path / "stable.jpg"
    path.write_bytes(b"abc")

    assert watch.wait_for_file_stability(
        path,
        timeout_seconds=0.5,
        check_interval_seconds=0.05,
        stable_check_count=2,
    )
