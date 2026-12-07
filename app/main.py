from __future__ import annotations

import base64
import io
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.svd_core import compute_svd, reconstruct, get_singular_values

APP_ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE = 700  # Cap CPU cost for an educational interactive demo.
CACHE_TTL_SECONDS = 30 * 60

app = FastAPI(title="SVD Image Lab", version="1.0.0")


@dataclass
class CachedImage:
    original: np.ndarray
    decomposition: list
    created_at: float
    filename: str
    grayscale: bool
    original_bytes: int

cache: dict[str, CachedImage] = {}
cache_lock = threading.Lock()


def cleanup_cache():
    now = time.monotonic()
    with cache_lock:
        for key in list(cache):
            if now - cache[key].created_at > CACHE_TTL_SECONDS:
                del cache[key]


def load_cached(image_id: str) -> CachedImage:
    cleanup_cache()
    with cache_lock:
        value = cache.get(image_id)
    if value is None:
        raise HTTPException(status_code=404, detail="Ảnh hết hạn hoặc không tồn tại. Vui lòng tải lên lại.")
    return value


def image_png_bytes(img: np.ndarray):
    bio = io.BytesIO()
    Image.fromarray(img, mode="L" if img.ndim == 2 else "RGB").save(bio, format="PNG", optimize=True)
    return bio.getvalue()


@app.get("/", response_class=HTMLResponse)
def homepage():
    return (APP_ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/images")
async def upload_image(file: UploadFile = File(...), grayscale: bool = Form(False)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Vui lòng chọn ảnh JPG, PNG hoặc WebP.")
    body = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh lớn hơn giới hạn 10MB.")
    try:
        image = Image.open(io.BytesIO(body))
        image.verify()
        image = Image.open(io.BytesIO(body))
        image = ImageOps.exif_transpose(image)
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        image = image.convert("L" if grayscale else "RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Tệp ảnh không hợp lệ.")
    data = np.asarray(image, dtype=np.float64)
    if min(data.shape[:2]) < 2:
        raise HTTPException(status_code=400, detail="Ảnh cần tối thiểu 2 × 2 pixel.")
    cleanup_cache()
    try:
        decomposition = compute_svd(data)
    except np.linalg.LinAlgError:
        raise HTTPException(status_code=422, detail="Không thể phân rã SVD cho ảnh này.")
    image_id = str(uuid.uuid4())
    with cache_lock:
        cache[image_id] = CachedImage(data, decomposition, time.monotonic(), file.filename or "image", grayscale, len(body))
    singular_values = get_singular_values(decomposition)
    return {
        "image_id": image_id,
        "filename": file.filename,
        "width": data.shape[1],
        "height": data.shape[0],
        "original_bytes": len(body),
        "max_k": min(data.shape[:2]),
        "grayscale": grayscale,
        "original_preview": "data:image/png;base64," + base64.b64encode(image_png_bytes(data.astype(np.uint8))).decode(),
        "singular_values": singular_values,
    }


class CompressBody(BaseModel):
    image_id: str
    k: int = Field(ge=1)


@app.post("/api/compress")
def compress(request: CompressBody):
    item = load_cached(request.image_id)
    try:
        reconstructed, metrics = reconstruct(item.original, item.decomposition, request.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    png = image_png_bytes(reconstructed)
    return {"preview": "data:image/png;base64," + base64.b64encode(png).decode(), "output_bytes": len(png), "metrics": metrics}


@app.get("/api/download/{image_id}")
def download_image(image_id: str, k: int = 30):
    item = load_cached(image_id)
    try:
        reconstructed, _ = reconstruct(item.original, item.decomposition, k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    content = image_png_bytes(reconstructed)
    return Response(
        content,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="svd-compressed-k{k}.png"'},
    )
