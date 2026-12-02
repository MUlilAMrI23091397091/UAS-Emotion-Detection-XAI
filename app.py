"""Backend FastAPI untuk aplikasi web Deteksi Emosi Wajah & Explainable AI (Grad-CAM)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from emotion_model import CLASS_NAMES, EmotionDetectorService
from eval_data import EVALUATION_DATA

# 1. Menentukan path direktori proyek, file bobot model (.pt), dan folder frontend (static/)
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "best_facenet_fer2013.pt"
STATIC_DIR = BASE_DIR / "static"

# Batas maksimal ukuran file gambar yang boleh diunggah (15 MB)
MAX_IMAGE_BYTES = 15 * 1024 * 1024

# Variabel global penampung instance model agar cukup dimuat 1x saat server menyala
detector_service: EmotionDetectorService | None = None


# 2. Siklus hidup aplikasi (lifespan): memuat model saat startup & membersihkan saat shutdown
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global detector_service
    detector_service = EmotionDetectorService(WEIGHTS_PATH)
    yield
    detector_service = None


# 3. Membuat instance server FastAPI & menghubungkan folder /static untuk CSS, JS, dan gambar
app = FastAPI(
    title="Deteksi Emosi Wajah & Explainable AI (FER2013)",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# 4. Route halaman HTML (mengirim halaman terpisah sesuai menu navigasi)
@app.get("/")
@app.get("/index.html")
async def index() -> FileResponse:
    """Menyajikan halaman utama Unggah Gambar & Grad-CAM."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/webcam")
@app.get("/webcam.html")
async def webcam_page() -> FileResponse:
    """Menyajikan halaman Deteksi Emosi via Webcam (Live & Snapshot)."""
    return FileResponse(STATIC_DIR / "webcam.html")


@app.get("/evaluasi")
@app.get("/evaluasi.html")
async def evaluasi_page() -> FileResponse:
    """Menyajikan halaman Evaluasi Model & Confusion Matrix."""
    return FileResponse(STATIC_DIR / "evaluasi.html")


# 5. Endpoint API status server & kesiapan model (dipanggil oleh common.js)
@app.get("/api/health")
async def health() -> dict:
    """Mengembalikan status model dan daftar 7 kelas emosi."""
    return {
        "status": "ok",
        "model_loaded": detector_service is not None,
        "device": str(detector_service.device) if detector_service else "unknown",
        "classes": CLASS_NAMES,
    }


# 6. Endpoint API data evaluasi statis (dipanggil oleh evaluasi.js)
@app.get("/api/evaluation")
async def evaluation() -> dict:
    """Mengembalikan ringkasan dataset, Confusion Matrix, dan Classification Report."""
    return EVALUATION_DATA


# 7. Endpoint API prediksi emosi (dipanggil oleh upload.js dan webcam.js via POST FormData)
@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    with_gradcam: bool = Form(True),
    annotate: bool = Form(True),
) -> dict:
    """Mendeteksi wajah, memprediksi emosi, dan (opsional) menghasilkan Grad-CAM dari gambar."""
    if detector_service is None:
        raise HTTPException(status_code=503, detail="Model belum siap dimuat.")

    # Membaca byte gambar dan memvalidasi agar tidak kosong atau melebihi batas ukuran
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar terlalu besar (maksimal 15 MB).")

    # Menjalankan inferensi pada engine emotion_model.py
    try:
        result = detector_service.predict_image_bytes(
            content,
            with_gradcam=with_gradcam,
            annotate=annotate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result
