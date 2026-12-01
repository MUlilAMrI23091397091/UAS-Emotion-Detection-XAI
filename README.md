# Deteksi Emosi Wajah & Explainable AI (FER2013)

Aplikasi klasifikasi 7 emosi ekspresi wajah menggunakan **Deep Learning (Transfer Learning EfficientNetV2-S)** dan **Explainable AI (Multi-Layer Grad-CAM)** yang dilengkapi antarmuka web lokal berbasis **FastAPI**.

## Ringkasan Model & Evaluasi
- **Dataset:** FER2013 (`msambare/fer2013`, 35.887 gambar grayscale 48×48 piksel — Train: 25.838 | Val: 2.871 | Test: 7.178)
- **Kelas Emosi (7):** `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`
- **Arsitektur:** `tf_efficientnetv2_s.in21k_ft_in1k` (`timm` + PyTorch)
- **XAI:** Multi-Layer Grad-CAM (`blocks[-2]` & `blocks[-1]`, `gamma=0.65`)
- **Hasil Uji (7.178 Data Test + Horizontal Flip TTA):**
  - Test Accuracy: **72.04%**
  - F1-Score (Macro): **70.71%**
  - F1-Score (Weighted): **71.76%**
  - Best Validation Accuracy: **73.32%** (Epoch 16 / 25)

## Fitur Aplikasi Web
1. **Unggah Gambar (`/`)** — Upload / *drag & drop* foto wajah (atau uji cepat contoh dataset), deteksi wajah OpenCV Haar Cascade, probabilitas 7 emosi, dan visualisasi Grad-CAM berdampingan (mendukung multi-wajah).
2. **Kamera Webcam (`/webcam`)** — Mengakses kamera browser (`getUserMedia`) dengan mode **Ambil Foto & Analisis (Grad-CAM)** serta **Mode Deteksi Live**.
3. **Evaluasi Model (`/evaluasi`)** — Menampilkan kartu ringkasan metrik, *Confusion Matrix* 7×7, *Classification Report*, spesifikasi model, dan contoh Grad-CAM dataset FER2013.

## Struktur Proyek
- `best_fer2013_model.pt` — Bobot model terlatih
- `app.py` — Server FastAPI & routing halaman/API
- `emotion_model.py` — Engine inferensi PyTorch, Haar Cascade, & Multi-Layer Grad-CAM
- `eval_data.py` — Data statis evaluasi & Confusion Matrix
- `static/` — Frontend HTML (`index.html`, `webcam.html`, `evaluasi.html`), CSS (`static/css/`), JS (`static/js/`), & aset contoh

## Cara Menjalankan Secara Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Atau di Windows (jika `.venv` sudah terpasang), klik dua kali `run_web.bat`, lalu buka `http://127.0.0.1:8000`.
