import cv2
import threading
import asyncio
from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse, StreamingResponse

from src.model.face_blur.face_blurrer import WebcamStream
from src.model.work_direction.predictor import (
    detect_clothing_items_live,
    draw_clothing_detections,
)

router = APIRouter(prefix="/camera", tags=["camera"])

webcam_stream = None
_bg_thread = None


def shutdown_camera_stream(join_timeout: float = 3.0) -> bool:
    """Stop and join the camera background thread if it is running."""

    global webcam_stream, _bg_thread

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
    disable_standing: bool = False,
    work_direction_overlay: bool = False,
    clothing_infer_every_n: int = 8,
    clothing_live_imgsz: int = 512,
    clothing_max_det: int = 8,
):
    global webcam_stream, _bg_thread

    # Only instantiate once
    if webcam_stream is None:
        webcam_stream = WebcamStream(0)

    # If stream is running, check if we need to restart it because standing detection mode changed
    if _bg_thread is not None and _bg_thread.is_alive():
        # A simple hack is to just stop it to restart with the right mode if needed
        # We can store the current mode on the webcam_stream
        if getattr(webcam_stream, "disable_standing", False) != disable_standing:
            shutdown_camera_stream(join_timeout=3.0)

    # Start the native loop entirely headless in a background thread if it isn't running
    if _bg_thread is None or not _bg_thread.is_alive():
        if webcam_stream.capture is not None:
            webcam_stream.capture.release()
            webcam_stream.capture = None
        
        webcam_stream.stop_requested = False    
        webcam_stream.disable_standing = disable_standing
        _bg_thread = threading.Thread(
            target=webcam_stream.start_stream, 
            kwargs={"headless": True, "disable_standing": disable_standing}, 
            daemon=True
        )
        _bg_thread.start()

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
async def stop_stream():
    global webcam_stream, _bg_thread
    if webcam_stream is None or webcam_stream.stop_requested:
        return JSONResponse(status_code=400, content={"message": "Stream is not running", "is_streaming": False})

    shutdown_camera_stream(join_timeout=3.0)
    return {"message": "Stream stopped successfully", "is_streaming": False}

@router.get("/status")
async def stream_status():
    global webcam_stream
    is_streaming = webcam_stream is not None and not webcam_stream.stop_requested
    return {"is_streaming": is_streaming}

@router.get("/snapshot")
async def snapshot():
    global webcam_stream
    if webcam_stream is None or webcam_stream.stop_requested or webcam_stream.latest_frame is None:
        return JSONResponse(status_code=400, content={"message": "No frame available"})
    
    frame = webcam_stream.latest_frame
    ret, buffer = await asyncio.to_thread(cv2.imencode, '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ret:
        return JSONResponse(status_code=500, content={"message": "Failed to encode image"})
        
    return Response(content=buffer.tobytes(), media_type="image/jpeg")

