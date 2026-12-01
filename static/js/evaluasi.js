// ============================================================================
// evaluasi.js — Mengambil data evaluasi & merender Confusion Matrix (evaluasi.html)
// ============================================================================
(() => {
  "use strict";

  // 1. Mengambil referensi elemen HTML pada halaman evaluasi
  const metricsCards = document.getElementById("metricsCards");
  const confusionMatrixContainer = document.getElementById("confusionMatrixContainer");
  const classificationReportTable = document.getElementById("classificationReportTable");
  const modelSpecsList = document.getElementById("modelSpecsList");

  // 2. Menghitung warna biru gradasi (putih #f7fbff ke biru tua #08306b) ala seaborn "Blues"
  function bluesColor(ratio) {
    const r = Math.round(247 + (8 - 247) * ratio);
    const g = Math.round(251 + (48 - 251) * ratio);
    const b = Math.round(255 + (107 - 255) * ratio);
    return `rgb(${r}, ${g}, ${b})`;
  }

  // 3. Membangun tabel Confusion Matrix 7x7 secara dinamis lengkap dengan tooltip
  function renderConfusionMatrix(cmData) {
    const labels = cmData.labels;
    const matrix = cmData.matrix;
    const maxVal = Math.max(...matrix.flat(), 1);

    const table = document.createElement("table");
    table.className = "cm-table";

    // Header kolom (label Predicted)
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    const corner = document.createElement("th");
    corner.className = "cm-axis-corner";
    corner.innerHTML = "Actual \\ Pred";
    headRow.appendChild(corner);

    labels.forEach((lbl) => {
      const th = document.createElement("th");
      th.textContent = lbl;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    // Isi baris (label Actual di kiri, lalu 7 sel nilai per baris)
    const tbody = document.createElement("tbody");
    matrix.forEach((rowVals, rIdx) => {
      const rowSum = rowVals.reduce((a, b) => a + b, 0) || 1;
      const tr = document.createElement("tr");

      const rowHead = document.createElement("th");
      rowHead.textContent = labels[rIdx];
      tr.appendChild(rowHead);

      rowVals.forEach((val, cIdx) => {
        const td = document.createElement("td");
        const ratio = val / maxVal;
        td.className = "cm-cell";
        td.style.backgroundColor = bluesColor(ratio);
        // Jika warna sel cukup gelap, ubah teks menjadi putih agar terbaca jelas
        td.style.color = ratio > 0.45 ? "#ffffff" : "#0f172a";
        td.textContent = String(val);
        td.title = `Actual: ${labels[rIdx]} | Predicted: ${labels[cIdx]} -> ${val} (${((val / rowSum) * 100).toFixed(1)}%)`;
        tr.appendChild(td);
      });

      tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    confusionMatrixContainer.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "cm-wrapper";
    wrap.appendChild(table);
    confusionMatrixContainer.appendChild(wrap);
  }

  // 4. Mengisi 4 kartu metrik, Confusion Matrix, Classification Report, & spesifikasi model
  function renderEvaluation(data) {
    const m = data.metrics;
    const cards = [
      { label: "Test Accuracy", val: `${m.test_accuracy.toFixed(2)}%`, sub: `${m.total_support.toLocaleString("id-ID")} data uji FER2013` },
      { label: "F1-Score (Macro)", val: `${m.f1_macro.toFixed(2)}%`, sub: "Rata-rata antar 7 kelas" },
      { label: "F1-Score (Weighted)", val: `${m.f1_weighted.toFixed(2)}%`, sub: "Berbobot jumlah sampel" },
      { label: "Best Val Accuracy", val: `${data.model.best_val_accuracy.toFixed(2)}%`, sub: `Epoch ${data.model.best_val_epoch} dari ${data.model.epochs}` },
    ];

    metricsCards.innerHTML = cards
      .map(
        (c) => `
        <div class="metric-card">
          <div class="metric-label">${c.label}</div>
          <div class="metric-value">${c.val}</div>
          <div class="metric-sub">${c.sub}</div>
        </div>`
      )
      .join("");

    renderConfusionMatrix(data.confusion_matrix);

    // Mengisi baris tiap kelas emosi + ringkasan Macro Avg & Weighted Avg
    const tbody = classificationReportTable.querySelector("tbody");
    tbody.innerHTML = data.classification_report
      .map(
        (r) => `
        <tr>
          <td><strong>${r.class_name}</strong> (${r.label_id})</td>
          <td>${r.precision.toFixed(4)}</td>
          <td>${r.recall.toFixed(4)}</td>
          <td>${r.f1_score.toFixed(4)}</td>
          <td>${r.support}</td>
        </tr>`
      )
      .join("");

    tbody.innerHTML += `
      <tr>
        <td><strong>Macro Avg</strong></td>
        <td>${m.macro_precision.toFixed(4)}</td>
        <td>${m.macro_recall.toFixed(4)}</td>
        <td>${(m.f1_macro / 100).toFixed(4)}</td>
        <td>${m.total_support}</td>
      </tr>
      <tr>
        <td><strong>Weighted Avg</strong></td>
        <td>${m.weighted_precision.toFixed(4)}</td>
        <td>${m.weighted_recall.toFixed(4)}</td>
        <td>${(m.f1_weighted / 100).toFixed(4)}</td>
        <td>${m.total_support}</td>
      </tr>`;

    // Mengisi daftar spesifikasi dataset dan konfigurasi training/XAI
    const d = data.dataset;
    const mod = data.model;
    const specs = [
      ["Dataset", `${d.name} (${d.source})`],
      ["Total Data", `${d.total_images.toLocaleString("id-ID")} gambar (Train ${d.train_images.toLocaleString("id-ID")} | Val ${d.val_images.toLocaleString("id-ID")} | Test ${d.test_images.toLocaleString("id-ID")})`],
      ["Resolusi Asli / Input", `${d.original_resolution} → ${d.model_input_size}`],
      ["Model", mod.architecture],
      ["Pelatihan", `${mod.epochs} epoch, ${mod.optimizer}`],
      ["Inferensi", mod.tta],
      ["Explainable AI", mod.xai_method],
    ];
    modelSpecsList.innerHTML = specs
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
      .join("");
  }

  // 5. Mengambil data JSON dari backend GET /api/evaluation saat halaman evaluasi dibuka
  async function loadEvaluation() {
    try {
      const resp = await fetch("/api/evaluation");
      if (!resp.ok) throw new Error("Gagal memuat data evaluasi.");
      const data = await resp.json();
      renderEvaluation(data);
    } catch (_e) {
      confusionMatrixContainer.innerHTML = "<p class='muted'>Gagal memuat data evaluasi.</p>";
    }
  }

  loadEvaluation();
})();
