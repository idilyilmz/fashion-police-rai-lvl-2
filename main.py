import sys
import yaml
import uvicorn
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

# Fix for Windows ConnectionResetError with ProactorEventLoop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from src.model.segmentation.predictor import load_model
from src.backend.api.predict import router as predict_router
from src.backend.api.camera_stream import router as camera_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once when the server starts."""

    with open("src/model/segmentation/inference_config.yaml") as f:
        config = yaml.safe_load(f)
    load_model(config)
    
    yield  # server runs here
    # cleanup on shutdown (if needed) goes here


app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

app.include_router(predict_router)
app.include_router(camera_router)
app.mount("/", StaticFiles(directory="src/frontend", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)