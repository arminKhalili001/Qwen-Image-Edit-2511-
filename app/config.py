from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_id: str = "Qwen/Qwen-Image-Edit-2511"
    torch_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    quantization: Literal["none", "fp8"] = "none"
    fp8_transformer_file: str = ""

    inference_steps: int = 40
    guidance_scale: float = 4.0
    true_cfg_scale: float = 4.0
    seed: int = 42
    max_input_mb: int = 10
    max_input_megapixels: int = 16
    max_image_side: int = 1536
    output_max_mb: int = 10
    output_format: Literal["PNG", "JPEG"] = "JPEG"
    jpeg_quality: int = 92
    two_stage: bool = False
    torch_compile: bool = False
    cpu_offload: bool = False

    host: str = "0.0.0.0"
    port: int = 8000

    model_config = SettingsConfigDict(env_file=".env", env_prefix="VTON_", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
