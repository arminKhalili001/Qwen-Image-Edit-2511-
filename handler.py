from __future__ import annotations

import base64
import logging

import runpod
import torch

from app.config import get_settings
from app.image_utils import (
    ImageValidationError,
    OutputEncodingError,
    decode_base64_image,
    encode_for_telegram,
    resize_for_model,
    validate_resolution,
)
from app.model import VirtualTryOnService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vton-runpod-handler")

settings = get_settings()
service = VirtualTryOnService(settings)
service.load()

# The underlying service protects the pipeline with this threading.Lock, so each
# worker runs only one GPU inference at a time.
WORKER_INFERENCE_LOCK = service.lock
TELEGRAM_MAX_BYTES = int(9.5 * 1024 * 1024)


def handler(job: dict) -> dict:
    started_gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    try:
        payload = job.get("input") or {}
        if not isinstance(payload, dict):
            return error_response("invalid_input", "job.input must be an object.")

        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            return error_response("missing_prompt", "prompt is required.")

        output_format = str(payload.get("output_format") or settings.output_format).upper()
        if output_format not in {"JPEG", "PNG"}:
            return error_response("invalid_output_format", "output_format must be JPEG or PNG.")

        quality = payload.get("quality", settings.jpeg_quality)
        try:
            quality = int(quality)
        except (TypeError, ValueError):
            return error_response("invalid_quality", "quality must be an integer.")

        max_input_bytes = settings.max_input_mb * 1024 * 1024
        model_image = decode_base64_image(payload.get("model_image", ""), max_input_bytes, "model_image")
        garment_image = decode_base64_image(payload.get("garment_image", ""), max_input_bytes, "garment_image")

        validate_resolution(model_image, settings.max_input_megapixels, "model_image")
        validate_resolution(garment_image, settings.max_input_megapixels, "garment_image")

        model_image = resize_for_model(model_image, settings.max_image_side)
        garment_image = resize_for_model(garment_image, settings.max_image_side)

        result = service.generate(model_image=model_image, garment_image=garment_image, prompt=prompt.strip())
        body, mime_type = encode_for_telegram(
            result.image,
            preferred_format=output_format,
            max_bytes=TELEGRAM_MAX_BYTES,
            jpeg_quality=quality,
        )

        return {
            "image_base64": base64.b64encode(body).decode("ascii"),
            "mime_type": mime_type,
            "processing_time_seconds": round(result.elapsed_seconds, 3),
            "gpu": {
                "name": started_gpu_name,
                "allocated_mb": round(result.gpu_allocated_mb or 0, 1),
                "reserved_mb": round(result.gpu_reserved_mb or 0, 1),
            },
        }
    except ImageValidationError as exc:
        return error_response(exc.error_type, exc.message)
    except OutputEncodingError as exc:
        return error_response("output_too_large", exc.message)
    except torch.cuda.OutOfMemoryError:
        logger.exception("CUDA out of memory")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return error_response("cuda_out_of_memory", "GPU out of memory. Try smaller images or fewer inference steps.")
    except Exception as exc:
        logger.exception("Unhandled handler error")
        return error_response(type(exc).__name__, str(exc) or "Unhandled generation error.")


def error_response(error_type: str, message: str) -> dict:
    return {
        "error": True,
        "error_type": error_type,
        "message": message,
    }


runpod.serverless.start({"handler": handler})
