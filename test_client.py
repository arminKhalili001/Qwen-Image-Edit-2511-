from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path

import requests


def image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the RunPod Serverless virtual try-on endpoint.")
    parser.add_argument("--garment", required=True, help="Path to garment image.")
    parser.add_argument("--model", required=True, help="Path to model/person image.")
    parser.add_argument("--prompt", required=True, help="Final scene prompt.")
    parser.add_argument("--out", default="output.jpg", help="Output image path.")
    parser.add_argument("--output-format", default="JPEG", choices=["JPEG", "PNG"])
    parser.add_argument("--quality", type=int, default=90)
    args = parser.parse_args()

    api_key = os.environ.get("RUNPOD_API_KEY")
    endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID")
    if not api_key or not endpoint_id:
        raise SystemExit("RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID environment variables are required.")

    url = f"https://api.runpod.ai/v2/{endpoint_id}/runsync"
    payload = {
        "input": {
            "model_image": image_to_base64(Path(args.model)),
            "garment_image": image_to_base64(Path(args.garment)),
            "prompt": args.prompt,
            "output_format": args.output_format,
            "quality": args.quality,
        }
    }

    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=1200,
    )
    if not response.ok:
        print(response.status_code, response.text)
        response.raise_for_status()

    data = response.json()
    output = data.get("output", data)
    if output.get("error"):
        raise SystemExit(f"{output.get('error_type')}: {output.get('message')}")

    image_base64 = output.get("image_base64")
    if not image_base64:
        raise SystemExit(f"No image_base64 in response: {data}")

    out_path = Path(args.out)
    out_path.write_bytes(base64.b64decode(image_base64))
    print(f"Saved result to {out_path}")
    print("MIME type:", output.get("mime_type"))
    print("Processing time:", output.get("processing_time_seconds"), "seconds")
    print("GPU:", output.get("gpu"))


if __name__ == "__main__":
    main()
