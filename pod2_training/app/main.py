"""
Pod 2 — Training Pipeline (turn ON for demos only)
Serves: DreamBooth fine-tuning + synthetic image generation on top of Stable Diffusion,
plus auto-labeling raw photos with a pretrained face-detection model.

This pod is expensive to keep running (SD needs ~8-10GB VRAM) — start it right before
your demo, stop it right after. See RUNPOD_DEPLOY.md for start/stop commands.

Env vars:
  SD_BASE_MODEL   = runwayml/stable-diffusion-v1-5  (or your preferred base checkpoint)
  OUTPUT_DIR      = /outputs
  HF_TOKEN        = (needed if pulling a gated base model)
  FACE_DETECTOR_REPO = arnabdhar/YOLOv8-Face-Detection  (pretrained, no training needed)
"""

import os
import io
import base64
import shutil
import logging
import uuid
import zipfile
from typing import List
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("training-pipeline")

SD_BASE_MODEL = os.getenv("SD_BASE_MODEL", "runwayml/stable-diffusion-v1-5")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/outputs")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
FACE_DETECTOR_REPO = os.getenv("FACE_DETECTOR_REPO", "arnabdhar/YOLOv8-Face-Detection")

os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="AttendanceAI - Pod 2 Training Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Auto-labeler model (pretrained face detector — no training required)
# ---------------------------------------------------------------------------

_face_detector = None


def get_face_detector():
    global _face_detector
    if _face_detector is None:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        model_path = hf_hub_download(repo_id=FACE_DETECTOR_REPO, filename="model.pt")
        _face_detector = YOLO(model_path)
        logger.info("Pretrained face detector loaded from %s", FACE_DETECTOR_REPO)
    return _face_detector

# In-memory job tracker (fine for a demo pod that gets restarted each time;
# swap for Firestore/Redis if this needs to survive restarts).
_jobs = {}


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued | running | done | failed
    message: str = ""
    output_dir: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/autolabel")
async def autolabel_endpoint(
    photos: List[UploadFile] = File(...),
    conf: float = Form(0.25),
):
    """
    Auto-labels a batch of raw photos using a pretrained face-detection model
    (no training required — arnabdhar/YOLOv8-Face-Detection, fine-tuned on 10k+ faces).

    Returns a downloadable zip containing one YOLO-format .txt label file per photo
    (class 0 = face), ready to feed into a YOLO fine-tuning run.
    """
    detector = get_face_detector()

    job_id = str(uuid.uuid4())
    label_dir = Path(OUTPUT_DIR) / f"autolabel_{job_id}"
    label_dir.mkdir(parents=True, exist_ok=True)

    results_summary = []
    no_detection_files = []

    for photo in photos:
        content = await photo.read()
        tmp_path = f"/tmp/{uuid.uuid4()}_{photo.filename}"
        with open(tmp_path, "wb") as f:
            f.write(content)

        results = detector.predict(tmp_path, conf=conf, verbose=False)
        r = results[0]

        stem = Path(photo.filename).stem
        lines = []
        if r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes.xywhn:
                cx, cy, bw, bh = box.tolist()
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            no_detection_files.append(photo.filename)

        (label_dir / f"{stem}.txt").write_text("\n".join(lines))
        results_summary.append({"filename": photo.filename, "faces_found": len(lines)})

        os.remove(tmp_path)

    zip_path = f"{OUTPUT_DIR}/autolabel_{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for label_file in label_dir.glob("*.txt"):
            zf.write(label_file, arcname=label_file.name)

    return {
        "job_id": job_id,
        "photos_processed": len(photos),
        "photos_with_no_detection": no_detection_files,
        "per_photo_results": results_summary,
        "download_path": f"/autolabel/{job_id}/download",
    }


@app.get("/autolabel/{job_id}/download")
def autolabel_download(job_id: str):
    zip_path = f"{OUTPUT_DIR}/autolabel_{job_id}.zip"
    if not os.path.exists(zip_path):
        raise HTTPException(status_code=404, detail="Label zip not found — check the job_id")
    return FileResponse(zip_path, filename=f"autolabel_{job_id}.zip", media_type="application/zip")


def _run_dreambooth_training(job_id: str, student_id: str, instance_dir: str, num_steps: int):
    """Runs in a background thread. Uses diffusers' DreamBooth training script logic inline
    (kept simple/minimal here — swap in the full diffusers examples/dreambooth/train_dreambooth.py
    for production-quality results; this is intentionally lightweight for demo turnaround time)."""
    try:
        _jobs[job_id]["status"] = "running"
        import torch
        from diffusers import StableDiffusionPipeline, DDPMScheduler
        from pathlib import Path

        output_dir = f"{OUTPUT_DIR}/{student_id}_dreambooth"
        os.makedirs(output_dir, exist_ok=True)

        # NOTE: This is a placeholder invocation point. For your actual demo,
        # call the diffusers DreamBooth training script as a subprocess instead of
        # reimplementing the training loop here — it's better tested and faster to get working:
        #
        # accelerate launch train_dreambooth.py \
        #   --pretrained_model_name_or_path=$SD_BASE_MODEL \
        #   --instance_data_dir={instance_dir} \
        #   --output_dir={output_dir} \
        #   --instance_prompt="a photo of sks_{student_id} student" \
        #   --resolution=512 --train_batch_size=1 \
        #   --max_train_steps={num_steps}
        import subprocess
        cmd = [
            "accelerate", "launch", "/app/train_dreambooth.py",
            f"--pretrained_model_name_or_path={SD_BASE_MODEL}",
            f"--instance_data_dir={instance_dir}",
            f"--output_dir={output_dir}",
            f"--instance_prompt=a photo of sks_{student_id} student",
            "--resolution=512",
            "--train_batch_size=1",
            f"--max_train_steps={num_steps}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-2000:])

        _jobs[job_id]["status"] = "done"
        _jobs[job_id]["output_dir"] = output_dir
    except Exception as e:
        logger.exception("DreamBooth training failed")
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["message"] = str(e)


@app.post("/train", response_model=JobStatus)
async def train_endpoint(
    background_tasks: BackgroundTasks,
    student_id: str = Form(...),
    photos: List[UploadFile] = File(...),
    max_train_steps: int = Form(400),  # kept low by default for fast demo turnaround
):
    if len(photos) < 3:
        raise HTTPException(status_code=422, detail="Provide at least 3-5 reference photos")

    job_id = str(uuid.uuid4())
    instance_dir = f"/tmp/dreambooth_input_{job_id}"
    os.makedirs(instance_dir, exist_ok=True)

    for i, photo in enumerate(photos):
        content = await photo.read()
        with open(f"{instance_dir}/img_{i}.jpg", "wb") as f:
            f.write(content)

    _jobs[job_id] = {"status": "queued", "message": "", "output_dir": ""}
    background_tasks.add_task(_run_dreambooth_training, job_id, student_id, instance_dir, max_train_steps)

    return JobStatus(job_id=job_id, status="queued")


@app.get("/train/{job_id}", response_model=JobStatus)
def train_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(job_id=job_id, **job)


@app.get("/train/{job_id}/download")
def train_download(job_id: str):
    """Zips the trained DreamBooth checkpoint for this job and returns it as a downloadable file.
    Reuses an existing zip if one was already created for this job, rather than re-zipping
    on every request."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="Training not yet complete for this job")

    output_dir = job.get("output_dir")
    if not output_dir or not os.path.exists(output_dir):
        raise HTTPException(status_code=404, detail="Trained model checkpoint not found on disk")

    zip_path = f"{output_dir}.zip"
    if not os.path.exists(zip_path):
        # shutil.make_archive(base_name, 'zip', root_dir) produces base_name + '.zip',
        # which matches zip_path exactly since base_name == output_dir here.
        shutil.make_archive(output_dir, "zip", output_dir)

    student_id = os.path.basename(output_dir).replace("_dreambooth", "")
    filename = f"{student_id}_model.zip"
    return FileResponse(zip_path, filename=filename, media_type="application/zip")


class GenerateRequest(BaseModel):
    student_id: str
    num_images: int = 20


_generation_pipeline_cache = {}


@app.post("/generate")
def generate_endpoint(req: GenerateRequest):
    """Generate synthetic images from a previously fine-tuned DreamBooth checkpoint."""
    import torch
    from diffusers import StableDiffusionPipeline

    model_path = f"{OUTPUT_DIR}/{req.student_id}_dreambooth"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"No trained checkpoint found for {req.student_id}. Run /train first.")

    if req.student_id not in _generation_pipeline_cache:
        pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16).to("cuda")
        _generation_pipeline_cache[req.student_id] = pipe
    else:
        pipe = _generation_pipeline_cache[req.student_id]

    prompt = f"a photo of sks_{req.student_id} student, classroom lighting, front facing"
    images = pipe(prompt, num_images_per_prompt=req.num_images).images

    gen_dir = f"{OUTPUT_DIR}/{req.student_id}_generated"
    os.makedirs(gen_dir, exist_ok=True)
    saved_paths = []
    for i, img in enumerate(images):
        path = f"{gen_dir}/gen_{i}.jpg"
        img.save(path)
        saved_paths.append(path)

    return {"student_id": req.student_id, "generated_count": len(saved_paths), "output_dir": gen_dir}