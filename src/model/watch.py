import json
import sys
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import importlib

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WATCH_INPUT_DIR = PROJECT_ROOT / "dataset_creation_runs"

# Ensure project root is in path for imports
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_LOG_FILE = PROJECT_ROOT / "outputs" / "integration_watch.log"
SEGMENTATION_CONFIG_PATH = PROJECT_ROOT / "src" / "model" / "segmentation" / "inference_config.yaml"
SEGMENTATION_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_watch"
FILE_STABLE_TIMEOUT_SECONDS = 30.0
FILE_STABLE_CHECK_INTERVAL_SECONDS = 0.5
FILE_STABLE_CHECK_COUNT = 2
EVENT_COOLDOWN_SECONDS = 2.0


@lru_cache(maxsize=1)
def _load_segmentation_config() -> dict:
    with SEGMENTATION_CONFIG_PATH.open("r", encoding="utf-8") as f:
        yaml_module = importlib.import_module("yaml")
        return yaml_module.safe_load(f)


def run_segmentation_inference(
    image_path: Path,
    output_dir: Path = SEGMENTATION_OUTPUT_DIR,
) -> dict[str, str]:
    """Run segmentation inference for one image and save mask + overlay outputs."""
    from src.model.segmentation.predictor import load_model, pre_process, predict
    from src.model.segmentation.visualizer import mask_to_image, overlay_mask
    from PIL import Image
    import io

    config = _load_segmentation_config()
    load_model(config)

    # If a manual mask exists for this sample (derived from the filename stem), use it instead.
    try:
        from src.model.mask_edit import manual_mask_image_path, normalize_sample_id

        try:
            sample_id = normalize_sample_id(image_path.stem)
        except Exception:
            sample_id = image_path.stem

        manual_path = manual_mask_image_path(sample_id)
        if manual_path.exists():
            # Use manual mask directly and produce overlay.
            img_bytes = image_path.read_bytes()
            original = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            mask_img = Image.open(manual_path).convert("RGB")

            overlay_img = overlay_mask(original, mask_img)

            output_dir.mkdir(parents=True, exist_ok=True)
            mask_path = output_dir / f"{image_path.stem}_mask.png"
            overlay_path = output_dir / f"{image_path.stem}_overlay.png"

            mask_img.save(mask_path)
            overlay_img.save(overlay_path)

            return {"mask_path": str(mask_path), "overlay_path": str(overlay_path), "used_manual": True}
    except Exception:
        # If anything goes wrong checking manual mask, fall back to model inference.
        pass

    image_bytes = image_path.read_bytes()
    tensor, original_image = pre_process(image_bytes, config)
    mask_array, annotated_image = predict(tensor)

    if annotated_image is not None:
        overlay_image = Image.fromarray(annotated_image)
        mask_image = mask_to_image(mask_array)
    else:
        mask_image = mask_to_image(mask_array)
        overlay_image = overlay_mask(original_image, mask_image)

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / f"{image_path.stem}_mask.png"
    overlay_path = output_dir / f"{image_path.stem}_overlay.png"

    mask_image.save(mask_path)
    overlay_image.save(overlay_path)

    return {
        "mask_path": str(mask_path),
        "overlay_path": str(overlay_path),
    }


def wait_for_file_stability(
    path: Path,
    timeout_seconds: float = FILE_STABLE_TIMEOUT_SECONDS,
    check_interval_seconds: float = FILE_STABLE_CHECK_INTERVAL_SECONDS,
    stable_check_count: int = FILE_STABLE_CHECK_COUNT,
) -> bool:
    """Wait until a file's size and mtime stop changing."""
    stable_hits = 0
    last_signature = None
    start_time = time.monotonic()

    while (time.monotonic() - start_time) <= timeout_seconds:
        if not path.exists():
            time.sleep(check_interval_seconds)
            continue

        try:
            stat = path.stat()
        except OSError:
            time.sleep(check_interval_seconds)
            continue

        signature = (stat.st_size, stat.st_mtime_ns)
        if signature == last_signature and stat.st_size > 0:
            stable_hits += 1
            if stable_hits >= stable_check_count:
                return True
        else:
            stable_hits = 0
            last_signature = signature

        time.sleep(check_interval_seconds)

    return False


def log_integration_run(
    file_paths: list[Path],
    status: str,
    details: str = "",
    log_file: Path = DEFAULT_LOG_FILE,
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "files": [str(path) for path in file_paths],
        "status": status,
        "details": details,
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


class NewFileHandler(FileSystemEventHandler):
    def __init__(
        self,
        input_dir: Path = DEFAULT_WATCH_INPUT_DIR,
        log_file: Path = DEFAULT_LOG_FILE,
        cooldown_seconds: float = EVENT_COOLDOWN_SECONDS,
    ):
        super().__init__()
        self.input_dir = input_dir
        self.processed_dir = self.input_dir / "processed"
        self.failed_dir = self.input_dir / "failed"
        self.log_file = log_file
        self.cooldown_seconds = cooldown_seconds
        self._last_processed_at: dict[str, float] = {}
        self._lock = threading.Lock()

    def _is_recent_event(self, path: Path) -> bool:
        now = time.monotonic()
        key = str(path.resolve())
        with self._lock:
            last_seen = self._last_processed_at.get(key)
            if last_seen is not None and (now - last_seen) < self.cooldown_seconds:
                return True
            self._last_processed_at[key] = now
            return False

    def _is_inside_processed_tree(self, path: Path) -> bool:
        resolved_path = path.resolve()
        return resolved_path.is_relative_to(self.processed_dir.resolve()) or resolved_path.is_relative_to(self.failed_dir.resolve())

    def _process_new_file(self, path: Path) -> None:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            return
        if self._is_inside_processed_tree(path):
            return
        if self._is_recent_event(path):
            return

        print(f"Nieuw bestand gedetecteerd: {path.name}")

        if not wait_for_file_stability(path):
            log_integration_run(
                [path],
                status="skipped",
                details="Bestand niet stabiel binnen timeout",
                log_file=self.log_file,
            )
            print(f"Overgeslagen (niet stabiel): {path.name}")
            return

        try:
            output_files = run_segmentation_inference(path)
            details = (
                f"mask_path={output_files['mask_path']}; "
                f"overlay_path={output_files['overlay_path']}"
            )
            log_integration_run([path], status="processed", details=details, log_file=self.log_file)
            print(f"Segmentatie opgeslagen voor: {path.name}")
            
            # Move to processed folder
            self.processed_dir.mkdir(parents=True, exist_ok=True)
            dest_path = self.processed_dir / path.name
            path.rename(dest_path)
            print(f"✓ Verplaatst naar: processed/{path.name}")
            
        except Exception as exc:
            log_integration_run(
                [path],
                status="failed",
                details=str(exc),
                log_file=self.log_file,
            )
            print(f"✗ Verwerking mislukt: {path.name}")
            
            # Move to failed folder
            self.failed_dir.mkdir(parents=True, exist_ok=True)
            dest_path = self.failed_dir / path.name
            try:
                path.rename(dest_path)
                print(f"✗ Verplaatst naar: failed/{path.name}")
            except Exception as move_err:
                print(f"✗ Kon niet verplaatsen: {move_err}")

    def on_created(self, event):
        if event.is_directory:
            return
        self._process_new_file(Path(event.src_path))

    def on_moved(self, event):
        if event.is_directory:
            return
        self._process_new_file(Path(event.dest_path))


def watch(input_dir=None, run_forever: bool = True, recursive: bool = True):
    input_path = Path(DEFAULT_WATCH_INPUT_DIR if input_dir is None else input_dir)
    input_path.mkdir(parents=True, exist_ok=True)

    handler = NewFileHandler(input_dir=input_path)
    observer = Observer()
    observer.schedule(handler, str(input_path), recursive=recursive)
    observer.start()

    print(f"Watching: {input_path}")
    if run_forever:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()
        observer.join()

    return observer


def start_watch_in_background(input_dir=None):
    # Returns immediately; watchdog threads keep running in the background.
    return watch(input_dir, run_forever=False, recursive=True)


if __name__ == "__main__":
    watch(DEFAULT_WATCH_INPUT_DIR)
