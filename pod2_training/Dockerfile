# Pod 2 — Training Pipeline (DreamBooth + Stable Diffusion + Autolabeler) — start on-demand only
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git wget \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pull the official, well-tested diffusers DreamBooth training script instead of
# reimplementing the training loop — much more reliable for a 2-day deadline.
RUN wget -q -O /app/train_dreambooth.py \
    https://raw.githubusercontent.com/huggingface/diffusers/v0.29.2/examples/dreambooth/train_dreambooth.py

COPY app/ .

RUN accelerate config default

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
