import cv2
import logging
import threading
import asyncio
from fastapi import APIRouter, Response, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.model.face_blur.face_blurrer import WebcamStream
from src.model.work_direction.predictor import (
    detect_clothing_items_live,
    draw_clothing_detections,
)

router = APIRouter(prefix="/camera", tags=["camera"])
logger = logging.getLogger(__name__)

webcam_stream = None
_bg_thread = None
_stream_lock = threading.RLock()
_watch_paused_for_dataset = False


def _normalize_camera_source(raw_source: str) -> int | str:
    value = str(raw_source).strip()
    if value.isdigit():
        return int(value)
    return value


def _pause_watch_for_dataset_capture(request: Request) -> None:
    global _watch_paused_for_dataset
    if _watch_paused_for_dataset:
        return

    pause_watch = getattr(request.app.state, "pause_watch_for_dataset", None)
    if callable(pause_watch):
        pause_watch()
        _watch_paused_for_dataset = True


def _resume_watch_after_dataset_capture(request: Request) -> None:
    global _watch_paused_for_dataset
    if not _watch_paused_for_dataset:
        return

    resume_watch = getattr(request.app.state, "resume_watch_after_dataset", None)
    if callable(resume_watch):
        resume_watch()
    _watch_paused_for_dataset = False


def shutdown_camera_stream(join_timeout: float = 3.0) -> bool:
    """Stop and join the camera background thread if it is running."""

    global webcam_stream, _bg_thread

    with _stream_lock:
        if webcam_stream is None:
            _bg_thread = None
            return False

        webcam_stream.stop_requested = True
        webcam_stream.stop()

        if _bg_thread is not None and _bg_thread.is_alive():
            _bg_thread.join(timeout=join_timeout)

        _bg_thread = None
        webcam_stream.latest_frame = None
        webcam_stream.current_frame_for_eval = None
        return True

@router.get("/start")
async def start_stream(
    request: Request,
    camera_source: str = "0",
    disable_standing: bool = False,
    dataset_mode: bool = False,
    work_direction_overlay: bool = False,
    clothing_infer_every_n: int = 8,
    clothing_live_imgsz: int = 512,
    clothing_max_det: int = 8,
):
    global webcam_stream, _bg_thread
    selected_source = _normalize_camera_source(camera_source)

    # Backward-compatible dataset mode detection for cached frontend bundles.
    referer = (request.headers.get("referer") or "").lower()
    auto_dataset_mode = ("/camera.html" in referer) or referer.endswith("/camera")
    dataset_mode = bool(dataset_mode or auto_dataset_mode)

    if dataset_mode:
        _pause_watch_for_dataset_capture(request)
    else:
        _resume_watch_after_dataset_capture(request)

    with _stream_lock:
        # Only instantiate once
        if webcam_stream is None:
            webcam_stream = WebcamStream(selected_source)

        # If stream is running, restart only if the requested mode changed.
        if _bg_thread is not None and _bg_thread.is_alive():
            mode_changed = (
                getattr(webcam_stream, "disable_standing", False) != disable_standing
                or getattr(webcam_stream, "dataset_mode", False) != dataset_mode
                or getattr(webcam_stream, "camera_source", 0) != selected_source
            )
            if mode_changed:
                shutdown_camera_stream(join_timeout=3.0)
                webcam_stream = WebcamStream(selected_source)

        # If not running and source changed, rebuild stream object with new source.
        if _bg_thread is None or not _bg_thread.is_alive():
            if getattr(webcam_stream, "camera_source", 0) != selected_source:
                webcam_stream = WebcamStream(selected_source)

        # Start native loop only when no active background camera thread exists.
        if _bg_thread is None or not _bg_thread.is_alive():
            webcam_stream.stop_requested = False
            webcam_stream.disable_standing = disable_standing
            webcam_stream.dataset_mode = dataset_mode
            webcam_stream.last_error = None
            _bg_thread = threading.Thread(
                target=webcam_stream.start_stream,
                kwargs={
                    "headless": True,
                    "disable_standing": disable_standing,
                    "dataset_mode": dataset_mode,
                },
                daemon=True,
            )
            _bg_thread.start()

            # Small startup grace period: if camera fails immediately, return error instead of empty stream.
            for _ in range(20):
                if webcam_stream.latest_frame is not None:
                    break
                if webcam_stream.last_error:
                    logger.error("camera_unavailable: source=%s error=%s", selected_source, webcam_stream.last_error)
                    return JSONResponse(
                        status_code=503,
                        content={
                            "type": "camera_unavailable",
                            "status": 503,
                            "detail": webcam_stream.last_error,
                            "user_message": "Camera niet beschikbaar. Controleer de aansluiting.",
                            "is_streaming": False,
                        },
                    )
                await asyncio.sleep(0.05)

    async def frame_generator():
        global webcam_stream
        last_frame_id = None
        last_live_detections = []
        frame_index = 0
        infer_every = max(1, int(clothing_infer_every_n))
        live_imgsz = max(256, int(clothing_live_imgsz))
        max_det = max(1, int(clothing_max_det))
        try:
            while webcam_stream and not webcam_stream.stop_requested:
                if webcam_stream.last_error:
                    break
                frame = webcam_stream.latest_frame
                
                # Only encode and yield if it's a new frame!
                if frame is not None and id(frame) != last_frame_id:
                    last_frame_id = id(frame)
                    frame_to_send = frame.copy()

                    if work_direction_overlay:
                        frame_index += 1
                        if frame_index % infer_every == 0:
                            try:
                                last_live_detections = detect_clothing_items_live(
                                    frame_to_send,
                                    live_imgsz=live_imgsz,
                                    max_det=max_det,
                                )
                            except Exception:
                                # Keep stream running and keep previous detections if one inference fails.
                                pass
                        frame_to_send = draw_clothing_detections(frame_to_send, last_live_detections)

                    # Serve the latest processed frame down to the browser UI
                    # Use lower JPEG quality (e.g., 70-80) to significantly speed up encoding and network transfer
                    # Offload to a thread to prevent blocking the async loop
                    ret, buffer = await asyncio.to_thread(
                        cv2.imencode,
                        '.jpg',
                        frame_to_send,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 65],
                    )
                    if ret:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # Small sleep to prevent burning CPU
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            pass # Client left the HTTP stream, the background process can keep warming the webcam though!

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@router.post("/stop")
async def stop_stream(request: Request):
    global webcam_stream, _bg_thread
    with _stream_lock:
        if webcam_stream is None or webcam_stream.stop_requested:
            _resume_watch_after_dataset_capture(request)
            return JSONResponse(status_code=400, content={
                "type": "stream_not_active",
                "status": 400,
                "detail": "Camera stream is not running.",
                "user_message": "De stream is niet actief.",
                "is_streaming": False,
            })

    shutdown_camera_stream(join_timeout=3.0)
    _resume_watch_after_dataset_capture(request)
    return JSONResponse(content={
        "type": "stream_stopped",
        "status": 200,
        "detail": "Camera stream stopped.",
        "user_message": "De stream is gestopt.",
        "is_streaming": False,
    })

@router.get("/status")
async def stream_status():
    global webcam_stream
    with _stream_lock:
        is_streaming = webcam_stream is not None and not webcam_stream.stop_requested
        last_error = webcam_stream.last_error if webcam_stream is not None else None
        active_camera_source = str(getattr(webcam_stream, "camera_source", "0")) if webcam_stream is not None else "0"
    return {
        "is_streaming": is_streaming,
        "last_error": last_error,
        "camera_source": active_camera_source,
    }

@router.get("/snapshot")
async def snapshot():
    global webcam_stream
    with _stream_lock:
        if webcam_stream is None or webcam_stream.stop_requested or webcam_stream.latest_frame is None:
            return JSONResponse(status_code=400, content={"message": "No frame available"})
        frame = webcam_stream.latest_frame.copy()

    ret, buffer = await asyncio.to_thread(cv2.imencode, '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ret:
        return JSONResponse(status_code=500, content={"message": "Failed to encode image"})
        
    return Response(content=buffer.tobytes(), media_type="image/jpeg")

