"""REST API for the coffee bean pipeline, servable locally or tunneled out for
a public demo (see 5_deployment/guides/RUN_MODELS.md and 5_deployment/guides/API.md). Since this can now
face the public internet, it gates the compute-heavy endpoints behind a
shared access key and a per-IP rate limit -- see ACCESS KEY / RATE LIMITING
below. Still no user accounts/login; this is a shared-secret demo gate, not
real auth -- don't point anything sensitive at it.

Run: uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
(0.0.0.0 so a tunnel -- ngrok/cloudflared -- pointed at this port can reach it;
use 127.0.0.1 instead if you only ever want local access.)
"""
from __future__ import annotations

import io
import os
import secrets
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .inference import ModelError, get_pipeline

pillow_heif.register_heif_opener()

app = FastAPI(title="Coffee Bean Grading API", version="0.2.0")

# Same-origin once the frontend is served from this app (see the StaticFiles
# mount at the bottom of this file), but keep CORS open too so the API can
# still be called directly (curl, a frontend hosted elsewhere, etc.).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".heic", ".heif"}
HEIC_SUFFIXES = {".heic", ".heif"}
MAX_BATCH_FILES = 200

# --- ACCESS KEY --------------------------------------------------------
# A shared secret, not a per-user login. Whoever you share the URL with also
# needs this key (the frontend prompts for it and remembers it in the
# browser's localStorage). Gates /predict and /predict/batch only -- /health
# and the static frontend stay open so the page itself always loads.
#
# Prefers the API_ACCESS_KEY env var (set this on a cloud host -- most
# platforms' filesystems are ephemeral/reset on every redeploy, so a
# file-persisted key would silently rotate and lock everyone out). Falls back
# to a local gitignored file for plain local/tunnel runs where there's no env
# var mechanism in play.
ACCESS_KEY_PATH = Path(__file__).resolve().parents[2] / ".api_access_key"


def _load_or_create_access_key() -> str:
    env_key = os.environ.get("API_ACCESS_KEY")
    if env_key:
        return env_key
    if ACCESS_KEY_PATH.exists():
        return ACCESS_KEY_PATH.read_text(encoding="utf-8").strip()
    key = secrets.token_urlsafe(24)
    ACCESS_KEY_PATH.write_text(key, encoding="utf-8")
    return key


ACCESS_KEY = _load_or_create_access_key()


def require_access_key(x_api_key: str | None = Header(default=None)) -> None:
    if not x_api_key or not secrets.compare_digest(x_api_key, ACCESS_KEY):
        raise HTTPException(status_code=401, detail={"error": "unauthorized", "message": "missing or invalid X-Api-Key header"})


# --- RATE LIMITING -------------------------------------------------------
# Simple in-memory sliding window per client IP. Resets on server restart and
# doesn't share state across processes -- fine for a single-instance tunnel
# demo, not a substitute for real infra-level rate limiting at scale.
RATE_LIMIT_MAX_REQUESTS = 100
RATE_LIMIT_WINDOW_SECONDS = 600  # 100 requests per 10 minutes per IP
_request_log: dict[str, deque[float]] = defaultdict(deque)


def enforce_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    log = _request_log[ip]
    while log and now - log[0] > RATE_LIMIT_WINDOW_SECONDS:
        log.popleft()
    if len(log) >= RATE_LIMIT_MAX_REQUESTS:
        retry_after = int(RATE_LIMIT_WINDOW_SECONDS - (now - log[0]))
        raise HTTPException(
            status_code=429,
            detail={"error": "rate_limited", "message": f"Max {RATE_LIMIT_MAX_REQUESTS} requests per {RATE_LIMIT_WINDOW_SECONDS // 60} minutes per IP. Try again later."},
            headers={"Retry-After": str(max(retry_after, 1))},
        )
    log.append(now)


@app.on_event("startup")
def _load_models() -> None:
    # Fail fast at startup rather than on first request.
    get_pipeline()
    print(f"Access key (share with anyone who should be able to run predictions): {ACCESS_KEY}")


@app.get("/health")
def health():
    """No auth required -- lets the frontend show live backend/device status
    without needing the access key, and lets anyone sanity-check the tunnel
    is up before asking for a key."""
    pipeline = get_pipeline()
    device = pipeline.device
    info = {"status": "ok", "device_type": device.type}
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        info["gpu_memory_used_gb"] = round((total_b - free_b) / 1e9, 2)
        info["gpu_memory_total_gb"] = round(total_b / 1e9, 2)
    return info


def _decode_image(raw: bytes, filename: str) -> np.ndarray:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(status_code=415, detail={"error": "invalid_file_type", "message": f"'{suffix}' not supported, expected one of {sorted(ALLOWED_IMAGE_SUFFIXES)}", "filename": filename})

    if suffix in HEIC_SUFFIXES:
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail={"error": "corrupt_image", "message": "file could not be decoded as a HEIC/HEIF image", "filename": filename})
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail={"error": "corrupt_image", "message": "file could not be decoded as an image", "filename": filename})
    return img


def _run_one(raw: bytes, filename: str) -> dict:
    img = _decode_image(raw, filename)
    pipeline = get_pipeline()
    try:
        result = pipeline.predict_image(img)
    except ModelError as e:
        raise HTTPException(status_code=500, detail={"error": "model_failure", "message": str(e), "filename": filename})
    result["filename"] = filename
    return result


@app.post("/predict", dependencies=[Depends(require_access_key), Depends(enforce_rate_limit)])
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail={"error": "empty_file", "message": "uploaded file is empty", "filename": file.filename})
    return _run_one(raw, file.filename)


@app.post("/predict/batch", dependencies=[Depends(require_access_key), Depends(enforce_rate_limit)])
async def predict_batch(files: list[UploadFile] = File(...)):
    if len(files) == 1 and Path(files[0].filename).suffix.lower() == ".zip":
        return await _predict_zip(files[0])

    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail={"error": "batch_too_large", "message": f"{len(files)} files exceeds max {MAX_BATCH_FILES}"})

    results = []
    for f in files:
        raw = await f.read()
        if not raw:
            results.append({"filename": f.filename, "error": "empty_file"})
            continue
        try:
            results.append(_run_one(raw, f.filename))
        except HTTPException as e:
            results.append({"filename": f.filename, **e.detail})
    return _summarize(results)


async def _predict_zip(file: UploadFile) -> JSONResponse:
    raw = await file.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail={"error": "corrupt_zip", "message": "uploaded file is not a valid zip archive", "filename": file.filename})

    names = [n for n in zf.namelist() if not n.endswith("/") and Path(n).suffix.lower() in ALLOWED_IMAGE_SUFFIXES]
    if not names:
        raise HTTPException(status_code=400, detail={"error": "empty_zip", "message": "zip contains no supported image files"})
    if len(names) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail={"error": "batch_too_large", "message": f"{len(names)} images in zip exceeds max {MAX_BATCH_FILES}"})

    results = []
    for name in names:
        raw_img = zf.read(name)
        try:
            results.append(_run_one(raw_img, name))
        except HTTPException as e:
            results.append({"filename": name, **e.detail})
    return JSONResponse(_summarize(results))


def _summarize(results: list[dict]) -> dict:
    ok = [r for r in results if "bean_count" in r]
    total_beans = sum(r["bean_count"] for r in ok)
    total_good = sum(r["good_count"] for r in ok)
    total_bad = sum(r["bad_count"] for r in ok)
    return {
        "results": results,
        "summary": {
            "total_images": len(results),
            "images_ok": len(ok),
            "images_failed": len(results) - len(ok),
            "total_beans": total_beans,
            "total_good": total_good,
            "total_bad": total_bad,
            "overall_good_bad_ratio": (total_good / total_bad) if total_bad > 0 else None,
            "overall_good_percentage": (total_good / total_beans * 100) if total_beans > 0 else None,
        },
    }


# Serves src/frontend/static/index.html at "/" so the API and frontend share one origin
# (no CORS needed, one tunnel/port to expose). Mounted last so it doesn't
# shadow the routes above -- StaticFiles' html=True serves index.html for "/".
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend" / "static"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
