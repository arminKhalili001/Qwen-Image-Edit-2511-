from __future__ import annotations

import base64
import binascii
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_TYPES = {"image/jpeg", "image/png", "image/webp"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    def __init__(self, error_type: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.status_code = status_code


class OutputEncodingError(RuntimeError):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


async def read_image_file(file, max_bytes: int) -> Image.Image:
    if file.content_type not in SUPPORTED_TYPES:
        raise ImageValidationError(
            "unsupported_media_type",
            f"{file.filename or 'image'} must be JPEG, PNG, or WebP.",
            status_code=415,
        )

    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageValidationError(
            "image_too_large",
            f"{file.filename or 'image'} is larger than {max_bytes // (1024 * 1024)} MB.",
            status_code=413,
        )

    return load_image_bytes(data, label=file.filename or "image")


def decode_base64_image(value: str, max_bytes: int, label: str) -> Image.Image:
    if not isinstance(value, str) or not value.strip():
        raise ImageValidationError("missing_image", f"{label} is required.")

    payload = value.strip()
    expected_mime = None
    if payload.startswith("data:"):
        header, separator, payload = payload.partition(",")
        if separator != "," or ";base64" not in header:
            raise ImageValidationError("invalid_data_url", f"{label} must be a base64 data URL.")
        expected_mime = header[5:].split(";", 1)[0].lower()
        if expected_mime not in SUPPORTED_TYPES:
            raise ImageValidationError(
                "unsupported_media_type",
                f"{label} must be JPEG, PNG, or WebP.",
                status_code=415,
            )

    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError("invalid_base64", f"{label} is not valid base64.") from exc

    if len(data) > max_bytes:
        raise ImageValidationError(
            "image_too_large",
            f"{label} decoded image is larger than {max_bytes // (1024 * 1024)} MB.",
            status_code=413,
        )

    image = load_image_bytes(data, label=label)
    if expected_mime and Image.MIME.get(image.format) != expected_mime:
        raise ImageValidationError("mime_mismatch", f"{label} data URL MIME type does not match image content.")
    return image


def load_image_bytes(data: bytes, label: str) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image_format = image.format
        if image_format not in SUPPORTED_FORMATS:
            raise ImageValidationError(
                "unsupported_media_type",
                f"{label} must be JPEG, PNG, or WebP.",
                status_code=415,
            )
        image.verify()
        image = Image.open(BytesIO(data))
        image.format = image_format
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.format = image_format
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("invalid_image", f"{label} is not a valid image.") from exc

    return image


def validate_resolution(image: Image.Image, max_megapixels: int, label: str) -> None:
    megapixels = (image.width * image.height) / 1_000_000
    if megapixels > max_megapixels:
        raise ImageValidationError(
            "resolution_too_large",
            f"{label} resolution is too large ({megapixels:.1f} MP). Limit is {max_megapixels} MP.",
            status_code=413,
        )


def resize_for_model(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image

    scale = max_side / longest
    new_width = max(64, int(width * scale))
    new_height = max(64, int(height * scale))

    # Keep dimensions model-friendly without changing the aspect ratio meaningfully.
    new_width = max(64, (new_width // 16) * 16)
    new_height = max(64, (new_height // 16) * 16)
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def encode_for_telegram(
    image: Image.Image,
    preferred_format: str,
    max_bytes: int,
    jpeg_quality: int,
) -> tuple[bytes, str]:
    image = image.convert("RGB")

    if preferred_format == "PNG":
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        if buffer.tell() <= max_bytes:
            return buffer.getvalue(), "image/png"

    quality = min(95, max(50, jpeg_quality))
    while quality >= 60:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
        if buffer.tell() <= max_bytes:
            return buffer.getvalue(), "image/jpeg"
        quality -= 7

    raise OutputEncodingError(f"Generated image could not be compressed below {max_bytes / 1024 / 1024:.1f} MB.")
