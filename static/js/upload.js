// ============================================================================
// upload.js — Logika interaksi halaman Unggah Gambar (index.html)
// ============================================================================
(() => {
  "use strict";

  // 1. Mengambil fungsi utilitas bersama dari common.js
  const { showEl, hideEl, showError, clearError, renderProbBars, postPrediction } = window.AppCommon;

  // 2. Mengambil referensi seluruh elemen HTML di halaman upload
  const dropZone = document.getElementById("dropZone");
  const imageInput = document.getElementById("imageInput");
  const chooseFileBtn = document.getElementById("chooseFileBtn");
  const selectedFileName = document.getElementById("selectedFileName");
  const uploadGradcamToggle = document.getElementById("uploadGradcamToggle");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const sampleBtns = document.querySelectorAll(".sample-btn");
  const uploadError = document.getElementById("uploadError");
  const uploadLoading = document.getElementById("uploadLoading");
  const uploadResults = document.getElementById("uploadResults");
  const uploadSummaryBadge = document.getElementById("uploadSummaryBadge");
  const faceSelectorWrap = document.getElementById("faceSelectorWrap");
  const uploadAnnotatedImg = document.getElementById("uploadAnnotatedImg");
  const uploadTopLabel = document.getElementById("uploadTopLabel");
  const uploadTopConf = document.getElementById("uploadTopConf");
  const uploadProbList = document.getElementById("uploadProbList");
  const uploadGradcamCard = document.getElementById("uploadGradcamCard");
  const uploadCropImg = document.getElementById("uploadCropImg");
  const uploadGradcamImg = document.getElementById("uploadGradcamImg");

  // Variabel state untuk menyimpan file aktif & respons terakhir dari server
  let selectedUploadFile = null;
  let lastUploadResponse = null;

  // 3. Menampilkan detail probabilitas dan Grad-CAM untuk wajah ke-N yang dipilih
  function selectFaceDetail(faceIndex) {
    if (!lastUploadResponse || !lastUploadResponse.faces.length) return;
    const face = lastUploadResponse.faces[faceIndex] || lastUploadResponse.faces[0];

    // Tandai chip wajah yang sedang aktif
    const chips = faceSelectorWrap.querySelectorAll(".face-chip");
    chips.forEach((chip, i) => chip.classList.toggle("active", i === faceIndex));

    // Perbarui emosi teratas dan bar probabilitas 7 kelas
    uploadTopLabel.textContent = face.predicted_label;
    uploadTopConf.textContent = `${face.confidence.toFixed(1)}%`;
    renderProbBars(uploadProbList, face.probabilities);

    // Tampilkan gambar crop wajah & heatmap Grad-CAM jika diaktifkan
    if (face.gradcam_image && face.crop_image) {
      uploadCropImg.src = face.crop_image;
      uploadGradcamImg.src = face.gradcam_image;
      showEl(uploadGradcamCard);
    } else {
      hideEl(uploadGradcamCard);
    }
  }

  // 4. Merender hasil lengkap dari respons JSON /api/predict ke tampilan web
  function renderUploadResult(data) {
    lastUploadResponse = data;
    if (data.face_detected) {
      uploadSummaryBadge.textContent = `${data.face_count} wajah terdeteksi • ${data.elapsed_ms} ms`;
    } else {
      uploadSummaryBadge.textContent = `Wajah tidak terdeteksi Haar Cascade (analisis seluruh gambar) • ${data.elapsed_ms} ms`;
    }

    // Gambar penuh yang sudah digambar kotak hijau oleh backend
    uploadAnnotatedImg.src = data.annotated_image;

    // Jika dalam satu foto ada > 1 wajah, buat tombol pemilih wajah (#1, #2, dst.)
    if (data.faces.length > 1) {
      faceSelectorWrap.innerHTML = "";
      data.faces.forEach((f, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = idx === 0 ? "face-chip active" : "face-chip";
        chip.textContent = `Wajah #${f.index}: ${f.predicted_key} (${f.confidence.toFixed(1)}%)`;
        chip.addEventListener("click", () => selectFaceDetail(idx));
        faceSelectorWrap.appendChild(chip);
      });
      showEl(faceSelectorWrap);
    } else {
      faceSelectorWrap.innerHTML = "";
      hideEl(faceSelectorWrap);
    }

    // Tampilkan detail wajah pertama secara default
    selectFaceDetail(0);
    showEl(uploadResults);
  }

  // 5. Mengirim file yang dipilih ke backend dan menampilkan indikator loading
  async function runUploadPrediction() {
    if (!selectedUploadFile) return;
    clearError(uploadError);
    showEl(uploadLoading);
    analyzeBtn.disabled = true;

    try {
      const data = await postPrediction(
        selectedUploadFile,
        selectedUploadFile.name || "upload.jpg",
        uploadGradcamToggle.checked,
        true
      );
      renderUploadResult(data);
    } catch (err) {
      showError(uploadError, `Gagal menganalisis gambar: ${err.message}`);
    } finally {
      hideEl(uploadLoading);
      analyzeBtn.disabled = false;
    }
  }

  // 6. Menyimpan file baru ke state lalu langsung menjalankan analisis otomatis
  function setSelectedFile(file) {
    if (!file) return;
    selectedUploadFile = file;
    selectedFileName.textContent = file.name;
    analyzeBtn.disabled = false;
    runUploadPrediction();
  }

  // 7. Event listener tombol pilih file & input file tersembunyi
  chooseFileBtn.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files[0]) {
      setSelectedFile(imageInput.files[0]);
    }
  });

  // 8. Event listener area drag & drop gambar
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) {
      setSelectedFile(file);
    }
  });

  // 9. Tombol Analisis ulang & toggle checkbox Grad-CAM otomatis memperbarui hasil
  analyzeBtn.addEventListener("click", runUploadPrediction);
  uploadGradcamToggle.addEventListener("change", () => {
    if (selectedUploadFile) {
      runUploadPrediction();
    }
  });

  // 10. Tombol uji cepat contoh dataset (mengambil file dari /static/samples/*.jpg)
  sampleBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const url = btn.dataset.sample;
      clearError(uploadError);
      try {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error("Contoh gambar tidak ditemukan.");
        const blob = await resp.blob();
        const fname = url.split("/").pop() || "sample.jpg";
        const file = new File([blob], fname, { type: blob.type || "image/jpeg" });
        setSelectedFile(file);
      } catch (err) {
        showError(uploadError, err.message);
      }
    });
  });
})();
