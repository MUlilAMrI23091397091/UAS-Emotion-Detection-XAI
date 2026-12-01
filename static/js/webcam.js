// ============================================================================
// webcam.js — Logika kamera, Mode Deteksi Live, & Snapshot Grad-CAM (webcam.html)
// ============================================================================
(() => {
  "use strict";

  // 1. Mengambil fungsi utilitas bersama dari common.js
  const { showEl, hideEl, showError, clearError, renderProbBars, postPrediction } = window.AppCommon;

  // 2. Mengambil referensi elemen HTML kamera, overlay, kontrol, & hasil
  const webcamError = document.getElementById("webcamError");
  const webcamVideo = document.getElementById("webcamVideo");
  const webcamOverlay = document.getElementById("webcamOverlay");
  const webcamPlaceholder = document.getElementById("webcamPlaceholder");
  const startCamBtn = document.getElementById("startCamBtn");
  const stopCamBtn = document.getElementById("stopCamBtn");
  const captureCamBtn = document.getElementById("captureCamBtn");
  const toggleLiveBtn = document.getElementById("toggleLiveBtn");
  const webcamModeBadge = document.getElementById("webcamModeBadge");
  const webcamTopLabel = document.getElementById("webcamTopLabel");
  const webcamTopConf = document.getElementById("webcamTopConf");
  const webcamProbList = document.getElementById("webcamProbList");
  const webcamCaptureResult = document.getElementById("webcamCaptureResult");
  const webcamCaptureMeta = document.getElementById("webcamCaptureMeta");
  const webcamAnnotatedImg = document.getElementById("webcamAnnotatedImg");
  const webcamCropImg = document.getElementById("webcamCropImg");
  const webcamGradcamImg = document.getElementById("webcamGradcamImg");

  // State aliran kamera & status loop deteksi live
  let mediaStream = null;
  let isLiveActive = false;
  let liveLoopTimer = null;
  // Penjaga agar tidak mengirim frame baru sebelum respons frame sebelumnya selesai
  let isLiveRequestInFlight = false;

  // Canvas tersembunyi di memori untuk memotret frame video menjadi gambar JPEG
  const offscreenCanvas = document.createElement("canvas");
  const offscreenCtx = offscreenCanvas.getContext("2d");

  // 3. Membersihkan kotak/tulisan pada lapisan canvas overlay
  function clearVideoOverlay() {
    const ctx = webcamOverlay.getContext("2d");
    ctx.clearRect(0, 0, webcamOverlay.width, webcamOverlay.height);
  }

  // 4. Menggambar kotak wajah hijau & label emosi di atas video sesuai koordinat dari server
  function drawOverlayBoxes(data) {
    const rect = webcamVideo.getBoundingClientRect();
    const dw = Math.max(1, Math.round(rect.width));
    const dh = Math.max(1, Math.round(rect.height));
    if (webcamOverlay.width !== dw || webcamOverlay.height !== dh) {
      webcamOverlay.width = dw;
      webcamOverlay.height = dh;
    }

    const ctx = webcamOverlay.getContext("2d");
    ctx.clearRect(0, 0, dw, dh);

    if (!data.face_detected || !data.faces.length) return;

    // Menghitung skala & offset agar koordinat gambar backend pas dengan video (object-fit: contain)
    const sw = data.image_size.width;
    const sh = data.image_size.height;
    const scale = Math.min(dw / sw, dh / sh);
    const ox = (dw - sw * scale) / 2;
    const oy = (dh - sh * scale) / 2;

    ctx.font = "600 15px 'Segoe UI', sans-serif";
    data.faces.forEach((face) => {
      const bx = ox + face.bbox.x * scale;
      const by = oy + face.bbox.y * scale;
      const bw = face.bbox.w * scale;
      const bh = face.bbox.h * scale;

      // Garis kotak wajah
      ctx.strokeStyle = "#16a34a";
      ctx.lineWidth = 3;
      ctx.strokeRect(bx, by, bw, bh);

      // Kotak latar belakang teks label emosi & persentase
      const label = `${face.predicted_key} (${face.confidence.toFixed(1)}%)`;
      const textW = ctx.measureText(label).width;
      const boxH = 24;
      const labelY = by - boxH > 0 ? by - boxH : by;

      ctx.fillStyle = "#16a34a";
      ctx.fillRect(bx, labelY, textW + 12, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, bx + 6, labelY + 17);
    });
  }

  // 5. Memperbarui panel kanan (emosi utama, confidence, & 7 bar probabilitas)
  function updateWebcamPanel(data, modeLabel) {
    if (!data.faces || !data.faces.length) return;
    const primary = data.faces[0];
    webcamModeBadge.textContent = `${modeLabel} • ${data.elapsed_ms} ms`;
    webcamTopLabel.textContent = primary.predicted_label;
    webcamTopConf.textContent = `${primary.confidence.toFixed(1)}%`;
    renderProbBars(webcamProbList, primary.probabilities);
  }

  // 6. Memotret 1 frame video yang sedang berjalan ke format Blob JPEG
  function captureVideoFrameBlob(quality = 0.9) {
    return new Promise((resolve, reject) => {
      if (!webcamVideo.videoWidth || !webcamVideo.videoHeight) {
        reject(new Error("Frame kamera belum siap."));
        return;
      }
      offscreenCanvas.width = webcamVideo.videoWidth;
      offscreenCanvas.height = webcamVideo.videoHeight;
      offscreenCtx.drawImage(webcamVideo, 0, 0, offscreenCanvas.width, offscreenCanvas.height);
      offscreenCanvas.toBlob(
        (blob) => {
          if (!blob) reject(new Error("Gagal mengambil gambar dari kamera."));
          else resolve(blob);
        },
        "image/jpeg",
        quality
      );
    });
  }

  // 7. Menyalakan webcam menggunakan Web API browser navigator.mediaDevices.getUserMedia
  async function startCamera() {
    clearError(webcamError);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(webcamError, "Browser tidak mendukung akses kamera (getUserMedia).");
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      webcamVideo.srcObject = mediaStream;
      await webcamVideo.play();

      hideEl(webcamPlaceholder);
      startCamBtn.disabled = true;
      stopCamBtn.disabled = false;
      captureCamBtn.disabled = false;
      toggleLiveBtn.disabled = false;
      webcamModeBadge.textContent = "Kamera aktif";
    } catch (err) {
      let msg = `Tidak dapat mengakses kamera: ${err.message}`;
      if (err.name === "NotAllowedError") {
        msg = "Izin kamera ditolak. Mohon izinkan akses kamera di browser Anda.";
      } else if (err.name === "NotFoundError") {
        msg = "Perangkat kamera/webcam tidak ditemukan.";
      }
      showError(webcamError, msg);
    }
  }

  // 8. Menghentikan loop deteksi live & membersihkan kotak overlay
  function stopLiveDetection() {
    isLiveActive = false;
    if (liveLoopTimer) {
      clearTimeout(liveLoopTimer);
      liveLoopTimer = null;
    }
    toggleLiveBtn.textContent = "Mulai Deteksi Live";
    toggleLiveBtn.classList.remove("active-live");
    clearVideoOverlay();
    if (mediaStream) {
      webcamModeBadge.textContent = "Kamera aktif";
    }
  }

  // 9. Mematikan aliran kamera & mengembalikan status tombol ke awal
  function stopCamera() {
    stopLiveDetection();
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    webcamVideo.srcObject = null;
    showEl(webcamPlaceholder);
    startCamBtn.disabled = false;
    stopCamBtn.disabled = true;
    captureCamBtn.disabled = true;
    toggleLiveBtn.disabled = true;
    webcamModeBadge.textContent = "Kamera nonaktif";
  }

  // 10. Loop Mode Live: potret frame -> kirim tanpa Grad-CAM (with_gradcam=false) agar cepat -> gambar kotak
  async function runLiveTick() {
    if (!isLiveActive || !mediaStream) return;
    if (!isLiveRequestInFlight) {
      isLiveRequestInFlight = true;
      try {
        const blob = await captureVideoFrameBlob(0.78);
        const data = await postPrediction(blob, "webcam_live.jpg", false, false);
        if (isLiveActive) {
          drawOverlayBoxes(data);
          updateWebcamPanel(
            data,
            data.face_detected ? `Live (${data.face_count} wajah)` : "Live (seluruh frame)"
          );
        }
      } catch (_e) {
        // Abaikan error sesaat pada frame live agar streaming tetap berlanjut
      } finally {
        isLiveRequestInFlight = false;
      }
    }

    // Jadwalkan frame berikutnya setelah jeda 150 ms
    if (isLiveActive) {
      liveLoopTimer = setTimeout(runLiveTick, 150);
    }
  }

  // 11. Menghubungkan tombol Nyalakan, Matikan, & Toggle Mode Live
  startCamBtn.addEventListener("click", startCamera);
  stopCamBtn.addEventListener("click", stopCamera);

  toggleLiveBtn.addEventListener("click", () => {
    if (!mediaStream) return;
    if (isLiveActive) {
      stopLiveDetection();
    } else {
      isLiveActive = true;
      toggleLiveBtn.textContent = "Hentikan Live";
      toggleLiveBtn.classList.add("active-live");
      runLiveTick();
    }
  });

  // 12. Tombol Ambil Foto: ambil snapshot kualitas 92% & kirim dengan Grad-CAM aktif (true)
  captureCamBtn.addEventListener("click", async () => {
    if (!mediaStream) return;
    clearError(webcamError);
    if (isLiveActive) stopLiveDetection();

    captureCamBtn.disabled = true;
    webcamModeBadge.textContent = "Menganalisis snapshot & Grad-CAM...";

    try {
      const blob = await captureVideoFrameBlob(0.92);
      const data = await postPrediction(blob, "webcam_capture.jpg", true, true);
      updateWebcamPanel(data, "Snapshot");

      const primary = data.faces[0];
      webcamAnnotatedImg.src = data.annotated_image;
      webcamCropImg.src = primary.crop_image;
      webcamGradcamImg.src = primary.gradcam_image;
      webcamCaptureMeta.textContent = data.face_detected
        ? `${data.face_count} wajah terdeteksi • Emosi utama: ${primary.predicted_label} (${primary.confidence.toFixed(1)}%) • Waktu proses: ${data.elapsed_ms} ms`
        : `Wajah tidak terdeteksi Haar Cascade (analisis seluruh frame) • Prediksi: ${primary.predicted_label} (${primary.confidence.toFixed(1)}%) • Waktu proses: ${data.elapsed_ms} ms`;

      showEl(webcamCaptureResult);
    } catch (err) {
      showError(webcamError, `Gagal memproses foto webcam: ${err.message}`);
    } finally {
      captureCamBtn.disabled = !mediaStream;
    }
  });

  // Pastikan kamera dimatikan bersih saat pengguna menutup atau pindah halaman
  window.addEventListener("beforeunload", stopCamera);
})();
