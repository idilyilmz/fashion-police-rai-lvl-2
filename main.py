import sys
import logging
import yaml
import uvicorn
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)

# Fix for Windows ConnectionResetError with ProactorEventLoop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from src.model.segmentation.predictor import load_model
from src.model.segmentation import predictor as segmentation_predictor
from src.backend.api.predict import router as predict_router
from src.backend.api.camera_stream import router as camera_router
from src.backend.api.work_direction import router as work_direction_router
from src.backend.api.camera_stream import shutdown_camera_stream
from src.model.watch import DEFAULT_WATCH_INPUT_DIR, start_watch_in_background

watch_observer = None


def _start_watch_service() -> None:
    global watch_observer
    if watch_observer is None:
        watch_observer = start_watch_in_background(DEFAULT_WATCH_INPUT_DIR)


def _stop_watch_service() -> None:
    global watch_observer
    if watch_observer is not None:
        watch_observer.stop()
        watch_observer.join(timeout=5)
        watch_observer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once when the server starts."""

    global watch_observer

    with open("src/model/segmentation/inference_config.yaml") as f:
        config = yaml.safe_load(f)
    load_model(config)
    _start_watch_service()
    app.state.pause_watch_for_dataset = _stop_watch_service
    app.state.resume_watch_after_dataset = _start_watch_service
    
    try:
        yield  # server runs here
    finally:
        shutdown_camera_stream(join_timeout=3.0)
        _stop_watch_service()


app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health():
    model_loaded = segmentation_predictor._model is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }

app.include_router(predict_router)
app.include_router(camera_router)
app.include_router(work_direction_router)
app.mount("/", StaticFiles(directory="src/frontend", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        timeout_graceful_shutdown=2,
    )