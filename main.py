from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from app.config import get_settings
from app.image_utils import (
    ImageValidationError,
    OutputEncodingError,
    encode_for_telegram,
    read_image_file,
    resize_for_model,
    validate_resolution,
)
from app.model import VirtualTryOnService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vton-api")

settings = get_settings()
service = VirtualTryOnService(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(title="Qwen Image Edit Virtual Try-On API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
        }
    return JSONResponse({"status": "ok" if service.loaded else "loading", "model_loaded": service.loaded, "gpu": gpu})


@app.post("/generate")
async def generate(
    garment_image: UploadFile = File(...),
    model_image: UploadFile = File(...),
    prompt: str = Form(...),
) -> Response:
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt is required.")

    max_bytes = settings.max_input_mb * 1024 * 1024
    try:
        garment = await read_image_file(garment_image, max_bytes=max_bytes)
        model = await read_image_file(model_image, max_bytes=max_bytes)

        validate_resolution(garment, settings.max_input_megapixels, "garment_image")
        validate_resolution(model, settings.max_input_megapixels, "model_image")
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    garment = resize_for_model(garment, settings.max_image_side)
    model = resize_for_model(model, settings.max_image_side)

    try:
        result = await run_in_threadpool(service.generate, model, garment, prompt)
    except torch.cuda.OutOfMemoryError as exc:
        logger.exception("CUDA out of memory")
        raise HTTPException(status_code=503, detail="GPU out of memory. Try smaller images or fewer steps.") from exc
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed.") from exc

    try:
        body, media_type = encode_for_telegram(
            result.image,
            preferred_format=settings.output_format,
            max_bytes=settings.output_max_mb * 1024 * 1024,
            jpeg_quality=settings.jpeg_quality,
        )
    except OutputEncodingError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc
    headers = {
        "X-Elapsed-Seconds": f"{result.elapsed_seconds:.2f}",
        "X-GPU-Allocated-MB": f"{result.gpu_allocated_mb or 0:.0f}",
        "X-GPU-Reserved-MB": f"{result.gpu_reserved_mb or 0:.0f}",
        "Content-Disposition": 'inline; filename="tryon-result.jpg"',
    }
    return Response(content=body, media_type=media_type, headers=headers)


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
