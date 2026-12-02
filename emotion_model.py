"""Modul inferensi PyTorch (FaceNet InceptionResnetV1), deteksi wajah Haar Cascade, dan Multi-Layer Grad-CAM."""

from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image, ImageOps
from torchvision import transforms

# 1. Daftar urutan kelas emosi sesuai folder dataset FER2013 saat training
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Pemetaan label kelas ke format tampilan Bahasa Indonesia + Inggris
CLASS_LABELS_ID = {
    "angry": "Marah (Angry)",
    "disgust": "Jijik (Disgust)",
    "fear": "Takut (Fear)",
    "happy": "Senang (Happy)",
    "neutral": "Netral (Neutral)",
    "sad": "Sedih (Sad)",
    "surprise": "Terkejut (Surprise)",
}

# Resolusi native FaceNet (160x160) dan nama model pretrained
IMG_SIZE = 160
MODEL_NAME = "FaceNet (InceptionResnetV1 - VGGFace2)"
DROPOUT_PROB = 0.4


# 2. Helper untuk mengubah array gambar RGB (numpy) menjadi string Base64 Data URI agar tampil di <img> HTML
def _encode_png_base64(rgb_array: np.ndarray) -> str:
    """Mengonversi array RGB uint8 menjadi string PNG base64 Data URI."""
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_jpeg_base64(rgb_array: np.ndarray, quality: int = 90) -> str:
    """Mengonversi array RGB uint8 menjadi string JPEG base64 Data URI."""
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# 3. Kelas layanan utama yang memuat model FaceNet sekali ke memori dan menangani prediksi + Grad-CAM
class EmotionDetectorService:
    """Memuat checkpoint FaceNet (InceptionResnetV1) FER2013 serta menjalankan prediksi dan Grad-CAM."""

    def __init__(self, weights_path: Path) -> None:
        # Validasi keberadaan file bobot .pt
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        # Memilih GPU (CUDA) jika tersedia, atau CPU jika di laptop biasa
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Membangun kerangka InceptionResnetV1 (pretrained=None karena bobot langsung dimuat dari best_facenet_fer2013.pt)
        self.model = InceptionResnetV1(
            pretrained=None,
            classify=True,
            num_classes=len(CLASS_NAMES),
            dropout_prob=DROPOUT_PROB,
        ).to(self.device)

        # Memuat state_dict hasil training dan mengaktifkan mode evaluasi (.eval())
        state_dict = torch.load(
            self.weights_path,
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        # Memuat detektor wajah Haar Cascade bawaan OpenCV 4.x
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar Cascade from {cascade_path}")

        # Pipeline transformasi evaluasi: sama persis dengan eval_tf FaceNet di Emotion_Detection_(2).ipynb
        self.eval_tf = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # Standardisasi FaceNet [-1, 1]
            ]
        )

        # Lock thread untuk mencegah tabrakan hook gradien Grad-CAM jika ada request bersamaan
        self._lock = threading.Lock()

    # 4. Klasifikasi 1 potongan wajah grayscale memakai TTA (Test-Time Augmentation: gambar asli + flip horizontal)
    def _classify_crop(self, crop_gray: np.ndarray) -> tuple[int, np.ndarray]:
        """Mengklasifikasikan potongan wajah grayscale dengan TTA horizontal-flip."""
        pil_img = Image.fromarray(crop_gray)
        tensor = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits_orig = self.model(tensor)
            logits_flip = self.model(torch.flip(tensor, dims=[3]))
            probs = torch.softmax((logits_orig + logits_flip) / 2.0, dim=1)[0]
        probs_np = probs.cpu().numpy()
        pred_idx = int(np.argmax(probs_np))
        return pred_idx, probs_np

    # 5. Pembangkit peta panas Explainable AI (Multi-Layer Grad-CAM pada repeat_2 8x8 & block8 3x3 FaceNet)
    def _generate_gradcam(
        self,
        crop_gray: np.ndarray,
        target_class_idx: int,
        gamma: float = 0.65,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Menghasilkan gambar input 160x160 dan overlay heatmap Multi-Layer Grad-CAM."""
        pil_img = Image.fromarray(crop_gray)
        target_layers = [self.model.repeat_2, self.model.block8]

        feats_list: list[torch.Tensor] = []
        handles = []

        # Hook untuk menangkap feature map dan menyimpan gradien saat backward pass
        def fwd_hook(_module: Any, _inp: Any, out: torch.Tensor) -> None:
            out.retain_grad()
            feats_list.append(out)

        for layer in target_layers:
            handles.append(layer.register_forward_hook(fwd_hook))

        try:
            x = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
            self.model.zero_grad(set_to_none=True)
            # Aktifkan gradien hanya untuk menghitung kontribusi area wajah terhadap kelas prediksi
            with torch.enable_grad():
                logits = self.model(x)
                logits[0, target_class_idx].backward()

            cams = []
            for feats in feats_list:
                grads = feats.grad[0].detach()
                acts = feats[0].detach()
                # Bobot tiap channel = rata-rata global gradien (Global Average Pooling)
                weights = grads.mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
                cams.append(cam)
        finally:
            # Pastikan hook selalu dilepas agar tidak menumpuk di memori
            for h in handles:
                h.remove()
            self.model.zero_grad(set_to_none=True)

        # Gabungkan heatmap dari 2 blok FaceNet, terapkan gamma scaling (0.65) & GaussianBlur (9, 9) sesuai Cell 3
        cam = np.mean(cams, axis=0)
        cam = np.clip(cam, 0, None)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = np.power(cam, gamma)
        cam = cv2.GaussianBlur(cam, (9, 9), 0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Gabungkan gambar wajah asli (55%) dengan heatmap warna JET (45%)
        orig = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        heatmap = cv2.cvtColor(
            cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        )
        overlay = cv2.addWeighted(orig, 0.55, heatmap, 0.45, 0)
        return orig, overlay

    # 6. Alur utama prediksi dari byte gambar: decode -> deteksi wajah -> klasifikasi -> Grad-CAM -> JSON
    def predict_image_bytes(
        self,
        image_bytes: bytes,
        with_gradcam: bool = True,
        annotate: bool = True,
    ) -> dict[str, Any]:
        """Menjalankan deteksi wajah, klasifikasi emosi, dan opsional Grad-CAM dari bytes gambar."""
        t0 = time.perf_counter()

        # Buka file gambar & perbaiki orientasi EXIF (agar foto dari HP tidak miring)
        try:
            pil_raw = Image.open(io.BytesIO(image_bytes))
            pil_raw = ImageOps.exif_transpose(pil_raw).convert("RGB")
        except Exception as exc:
            raise ValueError(f"File gambar tidak valid atau rusak: {exc}") from exc

        # Perkecil gambar jika terlalu besar (maks 900 px) agar deteksi wajah cepat dan konsisten
        img_rgb = np.array(pil_raw)
        h_orig, w_orig = img_rgb.shape[:2]
        if max(h_orig, w_orig) > 900:
            ratio = 900.0 / max(h_orig, w_orig)
            new_size = (max(1, int(w_orig * ratio)), max(1, int(h_orig * ratio)))
            img_rgb = cv2.resize(img_rgb, new_size, interpolation=cv2.INTER_AREA)

        h_proc, w_proc = img_rgb.shape[:2]
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        # Deteksi lokasi wajah menggunakan Haar Cascade (parameter sama dengan Cell 5 notebook)
        raw_faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(30, 30),
        )

        # Urutkan posisi wajah dari atas ke bawah, kiri ke kanan
        faces_list = (
            sorted([tuple(map(int, box)) for box in raw_faces], key=lambda b: (b[1] // 40, b[0]))
            if len(raw_faces) > 0
            else []
        )

        annotated_rgb = img_rgb.copy() if annotate else None
        face_results: list[dict[str, Any]] = []
        face_detected = len(faces_list) > 0

        # Jika tidak ada kotak wajah terdeteksi (mis. gambar crop dekat), gunakan seluruh gambar sebagai input
        targets = (
            [(idx, box, gray[box[1] : box[1] + box[3], box[0] : box[0] + box[2]]) for idx, box in enumerate(faces_list)]
            if face_detected
            else [(0, (0, 0, w_proc, h_proc), gray)]
        )

        with self._lock:
            for idx, (x, y, w, h), crop_gray in targets:
                pred_idx, probs_np = self._classify_crop(crop_gray)
                pred_label = CLASS_NAMES[pred_idx]
                confidence = float(probs_np[pred_idx] * 100.0)

                # Urutkan probabilitas 7 emosi dari tertinggi ke terendah
                probs_sorted = sorted(
                    [
                        {
                            "key": cls_name,
                            "label": CLASS_LABELS_ID[cls_name],
                            "probability": round(float(probs_np[i] * 100.0), 2),
                        }
                        for i, cls_name in enumerate(CLASS_NAMES)
                    ],
                    key=lambda item: item["probability"],
                    reverse=True,
                )

                # Hitung Grad-CAM hanya jika diminta (dimatikan pada mode live webcam agar cepat)
                crop_b64 = None
                gradcam_b64 = None
                if with_gradcam:
                    orig_crop, overlay = self._generate_gradcam(crop_gray, pred_idx)
                    crop_b64 = _encode_png_base64(orig_crop)
                    gradcam_b64 = _encode_png_base64(overlay)

                # Gambar kotak hijau & teks prediksi di atas salinan gambar jika annotate=True
                if annotated_rgb is not None and face_detected:
                    text = f"{pred_label} ({confidence:.1f}%)"
                    cv2.rectangle(annotated_rgb, (x, y), (x + w, y + h), (22, 163, 74), 3)
                    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                    ty = y - 10 if y - th - 20 > 0 else y + th + 15
                    cv2.rectangle(
                        annotated_rgb,
                        (x, max(0, ty - th - 8)),
                        (min(w_proc, x + tw + 10), min(h_proc, ty + baseline)),
                        (22, 163, 74),
                        -1,
                    )
                    cv2.putText(
                        annotated_rgb,
                        text,
                        (x + 5, max(th + 2, ty - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                face_results.append(
                    {
                        "index": idx + 1,
                        "bbox": {"x": x, "y": y, "w": w, "h": h},
                        "predicted_key": pred_label,
                        "predicted_label": CLASS_LABELS_ID[pred_label],
                        "confidence": round(confidence, 2),
                        "probabilities": probs_sorted,
                        "crop_image": crop_b64,
                        "gradcam_image": gradcam_b64,
                    }
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "face_detected": face_detected,
            "face_count": len(faces_list) if face_detected else 0,
            "image_size": {"width": w_proc, "height": h_proc},
            "elapsed_ms": elapsed_ms,
            "annotated_image": _encode_jpeg_base64(annotated_rgb) if annotated_rgb is not None else None,
            "faces": face_results,
        }
