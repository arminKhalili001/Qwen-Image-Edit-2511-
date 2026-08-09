# Qwen Image Edit Virtual Try-On API

Virtual try-on service using `Qwen/Qwen-Image-Edit-2511` through diffusers.

The project has two entrypoints:

- `main.py`: FastAPI server for local testing or a normal RunPod Pod.
- `handler.py`: RunPod Serverless queue-based worker. This is the default Docker entrypoint.

## Local FastAPI Run

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

FastAPI request:

```bash
curl -X POST http://localhost:8000/generate \
  -F "garment_image=@garment.jpg" \
  -F "model_image=@person.jpg" \
  -F "prompt=on the model, in a cafe at sunset" \
  --output result.jpg
```

## RunPod Serverless

Build and push the image:

```bash
docker build -t qwen-vton-runpod .
docker push your-registry/qwen-vton-runpod:latest
```

Create a RunPod Serverless endpoint with this image. The container command is already:

```bash
python -u handler.py
```

No HTTP port is exposed by the Dockerfile because RunPod Serverless calls `handler(job)` through the worker runtime.

Recommended GPU: RTX 4090 24 GB minimum. Use L40S, A40, A100, or H100 for more headroom. Keep worker concurrency at `1` to avoid GPU OOM.

## Serverless Input

`handler.py` accepts this job shape:

```json
{
  "input": {
    "model_image": "base64 string or data URL",
    "garment_image": "base64 string or data URL",
    "prompt": "on the model, in a cafe at sunset",
    "output_format": "JPEG",
    "quality": 90
  }
}
```

Output:

```json
{
  "image_base64": "...",
  "mime_type": "image/jpeg",
  "processing_time_seconds": 0,
  "gpu": {
    "name": "...",
    "allocated_mb": 0,
    "reserved_mb": 0
  }
}
```

Errors are returned as:

```json
{
  "error": true,
  "error_type": "...",
  "message": "..."
}
```

## Test RunPod Endpoint

Set credentials:

```bash
export RUNPOD_API_KEY=...
export RUNPOD_ENDPOINT_ID=...
```

On PowerShell:

```powershell
$env:RUNPOD_API_KEY="..."
$env:RUNPOD_ENDPOINT_ID="..."
```

Send a `/runsync` request:

```bash
python test_client.py \
  --garment samples/garment.jpg \
  --model samples/person.jpg \
  --prompt "on the model, in a cafe at sunset" \
  --out output.jpg
```

`test_input.json` contains a minimal valid job payload shape. Replace the tiny embedded images with real base64 images before expecting a useful generation.

## Environment Variables

All settings use the `VTON_` prefix.

| Variable | Default | Notes |
| --- | --- | --- |
| `VTON_MODEL_ID` | `Qwen/Qwen-Image-Edit-2511` | Hugging Face model id |
| `VTON_QUANTIZATION` | `none` | Use `fp8` for lower VRAM if you provide an FP8 transformer file |
| `VTON_FP8_TRANSFORMER_FILE` | empty | Local path or HF single-file checkpoint for FP8 transformer |
| `VTON_TORCH_DTYPE` | `bfloat16` | Use `float16` if your GPU does not support bf16 well |
| `VTON_INFERENCE_STEPS` | `40` | Lower for speed, higher for quality |
| `VTON_GUIDANCE_SCALE` | `4.0` | Prompt adherence |
| `VTON_TRUE_CFG_SCALE` | `4.0` | Qwen pipeline true CFG |
| `VTON_MAX_INPUT_MB` | `10` | Per decoded image |
| `VTON_MAX_INPUT_MEGAPIXELS` | `16` | Rejects overly large images |
| `VTON_MAX_IMAGE_SIDE` | `1536` | Auto-resize before inference |
| `VTON_OUTPUT_FORMAT` | `JPEG` | Default output format |
| `VTON_JPEG_QUALITY` | `92` | Default JPEG quality |
| `VTON_TWO_STAGE` | `false` | `true`: try-on first, then scene edit |
| `VTON_TORCH_COMPILE` | `false` | Can speed repeated inference but increases startup time |
| `VTON_CPU_OFFLOAD` | `false` | Saves VRAM, slower |

## Notes

`QwenImageEditPlusPipeline` supports multiple reference images, so the default path performs person + garment + scene in one pass. If a prompt causes clothing/background leakage, set `VTON_TWO_STAGE=true` to first dress the model and then edit the scene.

The Serverless handler compresses output below 9.5 MB for Telegram-friendly delivery.
