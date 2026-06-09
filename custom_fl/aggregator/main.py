"""FastAPI Aggregator for custom Federated Learning architecture."""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from state import FLState

# We need the model definition – neural.py is copied into this container
import sys
_neural_dir = Path(__file__).parent.parent / "worker"
if _neural_dir.exists():
    sys.path.insert(0, str(_neural_dir))
from neural import Cifar10CnnModel

# --------------------------------------------------------------------------- #
#  Global state
# --------------------------------------------------------------------------- #
MODEL_DIR = Path("./models")
UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

fl_state = FLState(model_class=Cifar10CnnModel, model_dir=str(MODEL_DIR))


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Aggregator] Starting up...")
    yield
    print("[Aggregator] Shutting down...")


app = FastAPI(title="Custom FL Aggregator", lifespan=lifespan)


# --------------------------------------------------------------------------- #
#  Endpoints
# --------------------------------------------------------------------------- #
@app.post("/register")
async def register_worker(hostname: str = "unknown", gpu: bool = False):
    """A worker calls this on startup to join the FL session."""
    wid = fl_state.register_worker({"hostname": hostname, "gpu": gpu})
    return {"worker_id": wid}


@app.get("/task/{worker_id}")
async def get_task(worker_id: str):
    """Worker polls this to know what to do next."""
    task = fl_state.get_task(worker_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Worker not found")
    return task


@app.get("/model/current")
async def download_current_model():
    """Download the current global model (SafeTensors format)."""
    path = fl_state.global_model_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="No model available")
    return FileResponse(path, media_type="application/octet-stream",
                        filename=f"model_v{fl_state.current_version}.safetensors")


@app.get("/model/{version}")
async def download_model_version(version: int):
    """Download a specific model version."""
    path = MODEL_DIR / f"model_v{version}.safetensors"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Version not found")
    return FileResponse(path, media_type="application/octet-stream",
                        filename=f"model_v{version}.safetensors")


@app.post("/submit/{worker_id}")
async def submit_update(
    worker_id: str,
    model: UploadFile = File(...),
    round_id: int = Form(...),
    num_samples: int = Form(...),
    loss: float = Form(...),
    accuracy: float = Form(...),
):
    """Worker uploads its locally-trained model update."""
    # Save uploaded file
    suffix = Path(model.filename).suffix or ".safetensors"
    tmp_path = UPLOAD_DIR / f"{worker_id}_r{round_id}{suffix}"
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(model.file, f)

    result = fl_state.submit_update(worker_id, {
        "model_path": str(tmp_path),
        "round": round_id,
        "num_samples": num_samples,
        "metrics": {"loss": loss, "accuracy": accuracy},
    })
    return result


@app.post("/control")
async def control(action: str):
    """Control the FL lifecycle: start | pause | resume | stop."""
    if action not in ("start", "pause", "resume", "stop"):
        raise HTTPException(status_code=400, detail="Invalid action")
    return fl_state.control(action)


@app.get("/status")
async def status():
    """Get current FL status, round, metrics."""
    return fl_state.get_status()
