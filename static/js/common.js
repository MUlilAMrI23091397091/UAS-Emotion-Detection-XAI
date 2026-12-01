// ============================================================================
// common.js — Fungsi utilitas bersama untuk seluruh halaman web
// ============================================================================
(() => {
  "use strict";

  // 1. Helper sederhana untuk menampilkan/menyembunyikan elemen lewat class .hidden
  function showEl(el) {
    if (el) el.classList.remove("hidden");
  }

  function hideEl(el) {
    if (el) el.classList.add("hidden");
  }

  // 2. Helper untuk menampilkan dan membersihkan kotak pesan error
  function showError(el, msg) {
    if (!el) return;
    el.textContent = msg;
    showEl(el);
  }

  function clearError(el) {
    if (!el) return;
    el.textContent = "";
    hideEl(el);
  }

  // 3. Merender daftar 7 bar probabilitas emosi ke dalam elemen container
  //    probabilities sudah diurutkan dari probabilitas terbesar ke terkecil oleh backend
  function renderProbBars(container, probabilities) {
    container.innerHTML = "";
    probabilities.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "prob-row";

      // Nama kelas emosi (baris pertama/tertinggi diberi class .top agar menonjol)
      const name = document.createElement("span");
      name.className = idx === 0 ? "prob-name top" : "prob-name";
      name.textContent = item.label;

      // Wadah bar abu-abu & isian bar persentase
      const barBg = document.createElement("div");
      barBg.className = "prob-bar-bg";
      const barFill = document.createElement("div");
      barFill.className = idx === 0 ? "prob-bar-fill top" : "prob-bar-fill";
      barFill.style.width = `${Math.max(0, Math.min(100, item.probability))}%`;
      barBg.appendChild(barFill);

      // Angka persentase di sebelah kanan
      const pct = document.createElement("span");
      pct.className = "prob-pct";
      pct.textContent = `${item.probability.toFixed(1)}%`;

      row.appendChild(name);
      row.appendChild(barBg);
      row.appendChild(pct);
      container.appendChild(row);
    });
  }

  // 4. Mengirim gambar (file upload atau blob webcam) ke endpoint backend POST /api/predict
  async function postPrediction(fileOrBlob, filename, withGradcam, annotate) {
    // FormData dipakai untuk mengirim file biner (multipart/form-data) ke FastAPI
    const formData = new FormData();
    formData.append("file", fileOrBlob, filename);
    formData.append("with_gradcam", withGradcam ? "true" : "false");
    formData.append("annotate", annotate ? "true" : "false");

    const resp = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });

    // Jika HTTP gagal (misal 400/503), baca pesan detail dari JSON backend lalu lempar Error
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        if (err && err.detail) detail = err.detail;
      } catch (_e) {
        // Abaikan jika respons error bukan JSON
      }
      throw new Error(detail);
    }

    return resp.json();
  }

  // 5. Mengecek kesiapan server & model lewat GET /api/health saat halaman dimuat
  async function loadHealth() {
    const modelStatusEl = document.getElementById("modelStatus");
    const modelStatusTextEl = document.getElementById("modelStatusText");
    if (!modelStatusEl || !modelStatusTextEl) return;

    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) throw new Error("Server error");
      const data = await resp.json();
      if (data.model_loaded) {
        modelStatusEl.classList.add("ready");
        modelStatusTextEl.textContent = `Model Siap (${String(data.device).toUpperCase()}) • ${data.classes.length} Kelas`;
      } else {
        modelStatusEl.classList.add("error");
        modelStatusTextEl.textContent = "Model belum dimuat";
      }
    } catch (_e) {
      modelStatusEl.classList.add("error");
      modelStatusTextEl.textContent = "Koneksi server terputus";
    }
  }

  // 6. Mengekspos fungsi bersama ke objek global window.AppCommon agar bisa dipakai upload.js & webcam.js
  window.AppCommon = {
    showEl,
    hideEl,
    showError,
    clearError,
    renderProbBars,
    postPrediction,
    loadHealth,
  };

  // Jalankan pengecekan status model otomatis begitu common.js dimuat
  loadHealth();
})();
