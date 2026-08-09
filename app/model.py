from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import torch
from PIL import Image

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    image: Image.Image
    elapsed_seconds: float
    gpu_allocated_mb: float | None
    gpu_reserved_mb: float | None


class VirtualTryOnService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.pipe is not None

    def load(self) -> None:
        if self.pipe is not None:
            return

        from diffusers import QwenImageEditPlusPipeline

        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.settings.torch_dtype]

        if self.settings.quantization == "fp8":
            if not self.settings.fp8_transformer_file:
                raise RuntimeError("VTON_FP8_TRANSFORMER_FILE is required when VTON_QUANTIZATION=fp8.")

            from diffusers import QwenImageTransformer2DModel

            transformer = QwenImageTransformer2DModel.from_single_file(
                self.settings.fp8_transformer_file,
                torch_dtype=dtype,
                config=self.settings.model_id,
                subfolder="transformer",
            )
            if hasattr(transformer, "enable_layerwise_casting"):
                transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=dtype)
            self.pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.settings.model_id,
                transformer=transformer,
                torch_dtype=dtype,
            )
        else:
            self.pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.settings.model_id,
                torch_dtype=dtype,
            )

        if self.settings.cpu_offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda" if torch.cuda.is_available() else "cpu")

        if self.settings.torch_compile and hasattr(self.pipe, "transformer"):
            logger.info("Compiling transformer. First request may be slower.")
            self.pipe.transformer = torch.compile(self.pipe.transformer, mode="reduce-overhead", fullgraph=False)

        logger.info("Loaded %s with quantization=%s", self.settings.model_id, self.settings.quantization)

    def generate(self, model_image: Image.Image, garment_image: Image.Image, prompt: str) -> GenerationResult:
        if self.pipe is None:
            raise RuntimeError("Model is not loaded.")

        start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with self.lock:
            try:
                if self.settings.two_stage:
                    dressed = self._run_stage(
                        images=[model_image, garment_image],
                        prompt=self._try_on_prompt(prompt, include_scene=False),
                    )
                    output = self._run_stage(
                        images=[dressed],
                        prompt=self._scene_prompt(prompt),
                    )
                else:
                    output = self._run_stage(
                        images=[model_image, garment_image],
                        prompt=self._try_on_prompt(prompt, include_scene=True),
                    )
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        elapsed = time.perf_counter() - start
        allocated = reserved = None
        if torch.cuda.is_available():
            allocated = torch.cuda.max_memory_allocated() / 1024**2
            reserved = torch.cuda.max_memory_reserved() / 1024**2

        logger.info(
            "generation finished in %.2fs gpu_allocated=%.0fMB gpu_reserved=%.0fMB",
            elapsed,
            allocated or 0,
            reserved or 0,
        )
        return GenerationResult(output, elapsed, allocated, reserved)

    def _run_stage(self, images: list[Image.Image], prompt: str) -> Image.Image:
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(self.settings.seed)
        result = self.pipe(
            image=images,
            prompt=prompt,
            num_inference_steps=self.settings.inference_steps,
            guidance_scale=self.settings.guidance_scale,
            true_cfg_scale=self.settings.true_cfg_scale,
            generator=generator,
        )
        return result.images[0]

    @staticmethod
    def _try_on_prompt(scene_prompt: str, include_scene: bool) -> str:
        scene_line = f"Place the final subject in this scene: {scene_prompt}." if include_scene else ""
        return (
            "Virtual try-on edit. Use the first reference image as the person/model and the second reference "
            "image as the garment. Dress the person in the garment with realistic fit, fabric texture, folds, "
            "occlusion, body pose, lighting consistency, and preserved identity. Do not add extra people, "
            "logos, watermarks, distorted hands, duplicated limbs, or unrelated garments. "
            f"{scene_line}"
        ).strip()

    @staticmethod
    def _scene_prompt(scene_prompt: str) -> str:
        return (
            "Edit the image into the requested environment while preserving the person, garment, face identity, "
            f"body pose, and clothing details. Requested environment: {scene_prompt}."
        )
