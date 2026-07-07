#!/bin/bash
set -e

mkdir -p /weights

# If weights aren't already present (e.g. via a mounted network volume),
# pull them from your private HuggingFace repo.
# Set HF_TOKEN and HF_REPO_ID as environment variables on the RunPod pod config.
if [ ! -f "/weights/swinir_fyp.onnx" ] && [ -n "$HF_REPO_ID" ]; then
    echo "Downloading model weights from HuggingFace repo: $HF_REPO_ID"
    pip install --no-cache-dir --quiet huggingface_hub
    python3 - <<PYEOF
from huggingface_hub import hf_hub_download
import os, shutil

repo_id = os.environ["HF_REPO_ID"]
token = os.environ.get("HF_TOKEN")

# Only SwinIR needs to be pulled explicitly — ArcFace (buffalo_l) downloads its
# own pretrained weights automatically on first use via the insightface library.
files_to_get = ["swinir_fyp.onnx"]
for fname in files_to_get:
    try:
        path = hf_hub_download(repo_id=repo_id, filename=fname, token=token)
        shutil.copy(path, f"/weights/{fname}")
        print(f"Downloaded {fname}")
    except Exception as e:
        print(f"Skipping {fname}: {e}")
PYEOF
else
    echo "Using weights already present at /weights (network volume or manually copied)"
fi

echo "Starting attendance pipeline API on port 8000..."
exec uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
