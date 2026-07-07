"""
Pod 1 — Attendance Pipeline (always-on)
Serves: SwinIR image enhancement, ArcFace face detection + recognition (combined).

Face detection is handled by InsightFace's own bundled detector (part of the
`buffalo_l` model pack) — there is no separate YOLO face-detection stage. A single
call to FaceAnalysis.get() returns each detected face's bounding box AND its
512-dim embedding together.

Model weight locations (set via env vars, defaults shown):
  SWINIR_ONNX_PATH   = /weights/swinir_fyp.onnx
  ARCFACE_MODEL_NAME = buffalo_l   (insightface model pack, auto-downloads on first run)

Firestore is used to store/retrieve student embeddings (register writes, recognize reads) —
that write/read is done by the caller (main backend), not this pod; this pod only returns
the computed embedding/matches.
"""

import os
import base64
import logging
from typing import List, Optional

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("attendance-pipeline")

SWINIR_ONNX_PATH = os.getenv("SWINIR_ONNX_PATH", "/weights/swinir_fyp.onnx")
ARCFACE_MODEL_NAME = os.getenv("ARCFACE_MODEL_NAME", "buffalo_l")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.6"))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app = FastAPI(title="AttendanceAI - Pod 1 Attendance Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading (lazy singletons so a single bad model doesn't crash startup)
# ---------------------------------------------------------------------------

_arcface_app = None
_swinir_session = None


def get_arcface():
    """ArcFace's FaceAnalysis bundles its own face detector (RetinaFace) —
    .get(image) returns detection + embedding together, no separate detect step needed."""
    global _arcface_app
    if _arcface_app is None:
        from insightface.app import FaceAnalysis
        _arcface_app = FaceAnalysis(name=ARCFACE_MODEL_NAME, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        _arcface_app.prepare(ctx_id=0, det_size=(320, 320))
        logger.info("ArcFace (%s) loaded, with bundled face detector", ARCFACE_MODEL_NAME)
    return _arcface_app


def get_swinir():
    global _swinir_session
    if _swinir_session is None:
        if not os.path.exists(SWINIR_ONNX_PATH):
            logger.warning("SwinIR weights not found at %s — enhancement will pass through unchanged", SWINIR_ONNX_PATH)
            _swinir_session = "unavailable"
        else:
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            _swinir_session = ort.InferenceSession(SWINIR_ONNX_PATH, providers=providers)
            logger.info("SwinIR ONNX model loaded from %s", SWINIR_ONNX_PATH)
    return _swinir_session


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return img


def encode_image_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode image")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


def enhance_image(img: np.ndarray) -> np.ndarray:
    """Run SwinIR enhancement if the ONNX model is available, otherwise pass through unchanged."""
    session = get_swinir()
    if session == "unavailable":
        return img

    # BGR -> RGB, HWC -> CHW, normalize to [0,1], add batch dim
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0

    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: tensor})[0]

    out_img = np.clip(output[0], 0, 1).transpose(1, 2, 0) * 255.0
    out_img = out_img.astype(np.uint8)
    out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
    return out_bgr


class DetectedFace(BaseModel):
    bbox: List[int]
    confidence: float


def detect_and_embed(img: np.ndarray):
    """Single call: returns list of (bbox_xyxy, det_score, embedding) for every face found."""
    arcface = get_arcface()
    faces = arcface.get(img)
    results = []
    for face in faces:
        bbox = [int(v) for v in face.bbox]
        det_score = float(face.det_score)
        embedding = face.normed_embedding
        results.append((bbox, det_score, embedding))
    return results


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class RecognizeMatch(BaseModel):
    student_id: str
    name: str
    present: bool
    confidence: float
    bbox: List[int]


class AttendanceResponse(BaseModel):
    matches: List[RecognizeMatch]
    unmatched_face_count: int


class StudentEmbedding(BaseModel):
    student_id: str
    name: str
    embedding: List[float]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enhance")
async def enhance_endpoint(image: UploadFile = File(...)):
    img = read_image_bytes(await image.read())
    enhanced = enhance_image(img)
    return {"enhanced_image_b64": encode_image_b64(enhanced)}


@app.post("/detect")
async def detect_endpoint(image: UploadFile = File(...)):
    """Detects faces only (no matching) — useful for previewing/debugging."""
    img = read_image_bytes(await image.read())
    detections = detect_and_embed(img)
    return {
        "count": len(detections),
        "faces": [
            {"bbox": bbox, "confidence": round(score, 4)}
            for bbox, score, _emb in detections
        ],
    }


@app.post("/register")
async def register_endpoint(
    student_id: str = Form(...),
    photos: List[UploadFile] = File(...),
):
    """Generate embeddings for each uploaded photo and average them.
    Caller (backend main service) is responsible for writing the result to Firestore —
    this endpoint just does the CV/ML work and returns the vector.
    """
    embeddings = []
    for photo in photos:
        img = read_image_bytes(await photo.read())
        detections = detect_and_embed(img)
        if not detections:
            continue
        # if multiple faces detected in a registration photo, take the largest (most likely the subject)
        detections.sort(key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]), reverse=True)
        embeddings.append(detections[0][2])

    if not embeddings:
        raise HTTPException(status_code=422, detail="No face detected in any provided photo")

    master_embedding = np.mean(embeddings, axis=0)
    return {
        "student_id": student_id,
        "embedding": master_embedding.tolist(),
        "photos_used": len(embeddings),
        "photos_submitted": len(photos),
    }


@app.post("/recognize", response_model=AttendanceResponse)
async def recognize_endpoint(
    image: UploadFile = File(...),
    student_embeddings_json: str = Form(...),
):
    """
    student_embeddings_json: JSON string of [{student_id, name, embedding: [512 floats]}, ...]
    (sent as a form field alongside the image file, since multipart doesn't support nested JSON bodies directly)
    """
    import json
    student_embeddings = json.loads(student_embeddings_json)

    img = read_image_bytes(await image.read())
    detections = detect_and_embed(img)

    matches = []
    matched_student_ids = set()

    for bbox, det_score, emb in detections:
        best_student = None
        best_sim = -1.0
        for student in student_embeddings:
            sim = cosine_similarity(emb, np.array(student["embedding"]))
            if sim > best_sim:
                best_sim = sim
                best_student = student

        if best_student and best_sim > SIMILARITY_THRESHOLD and best_student["student_id"] not in matched_student_ids:
            matched_student_ids.add(best_student["student_id"])
            matches.append(RecognizeMatch(
                student_id=best_student["student_id"],
                name=best_student["name"],
                present=True,
                confidence=round(best_sim, 4),
                bbox=bbox,
            ))

    unmatched = len(detections) - len(matches)
    return AttendanceResponse(matches=matches, unmatched_face_count=max(0, unmatched))


@app.post("/attendance", response_model=AttendanceResponse)
async def attendance_endpoint(
    image: UploadFile = File(...),
    student_embeddings_json: str = Form(...),
):
    """Full pipeline in one call: enhance (SwinIR) -> detect + recognize (ArcFace)."""
    import json
    student_embeddings = json.loads(student_embeddings_json)

    raw = read_image_bytes(await image.read())
    enhanced = enhance_image(raw)
    detections = detect_and_embed(enhanced)

    matches = []
    matched_student_ids = set()
    for bbox, det_score, emb in detections:
        best_student = None
        best_sim = -1.0
        for student in student_embeddings:
            sim = cosine_similarity(emb, np.array(student["embedding"]))
            if sim > best_sim:
                best_sim = sim
                best_student = student
        if best_student and best_sim > SIMILARITY_THRESHOLD and best_student["student_id"] not in matched_student_ids:
            matched_student_ids.add(best_student["student_id"])
            matches.append(RecognizeMatch(
                student_id=best_student["student_id"],
                name=best_student["name"],
                present=True,
                confidence=round(best_sim, 4),
                bbox=bbox,
            ))

    unmatched = len(detections) - len(matches)
    return AttendanceResponse(matches=matches, unmatched_face_count=max(0, unmatched))
