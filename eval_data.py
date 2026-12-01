"""Data statis hasil dataset, pelatihan, dan evaluasi uji dari notebook Emotion_Detection_(2).ipynb."""

# Catatan: Aplikasi ini tidak memakai database SQL; seluruh data evaluasi hasil training/test
# disimpan dalam dictionary Python ini untuk disajikan ke frontend melalui endpoint GET /api/evaluation.
EVALUATION_DATA = {
    # 1. Informasi pembagian & format dataset FER2013 (Cell 0 & Cell 1 notebook)
    "dataset": {
        "name": "FER2013 (Facial Expression Recognition 2013)",
        "source": "msambare/fer2013 (Kaggle)",
        "total_images": 35887,
        "train_images": 25838,
        "val_images": 2871,
        "test_images": 7178,
        "original_resolution": "48 x 48 piksel (Grayscale JPG)",
        "model_input_size": "224 x 224 piksel (3 channel RGB)",
        "classes": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
    },
    # 2. Ringkasan arsitektur model, konfigurasi training, dan metode XAI (Cell 2 & Cell 3)
    "model": {
        "architecture": "tf_efficientnetv2_s.in21k_ft_in1k (Transfer Learning CNN via timm)",
        "framework": "PyTorch + timm + OpenCV (Haar Cascade)",
        "epochs": 25,
        "optimizer": "AdamW (lr=3e-4, weight_decay=1e-2) + CosineAnnealingLR",
        "loss": "CrossEntropyLoss (label_smoothing=0.1) + Mixup (alpha=0.4)",
        "best_val_accuracy": 73.32,
        "best_val_epoch": 16,
        "tta": "Horizontal Flip Average (Test-Time Augmentation)",
        "xai_method": "Multi-Layer Grad-CAM (blocks[-2] 14x14 & blocks[-1] 7x7, gamma=0.65)",
    },
    # 3. Ringkasan metrik evaluasi pada 7.178 gambar uji FER2013 (Cell 4)
    "metrics": {
        "test_accuracy": 72.04,
        "f1_macro": 70.71,
        "f1_weighted": 71.76,
        "macro_precision": 0.7231,
        "macro_recall": 0.7002,
        "weighted_precision": 0.7221,
        "weighted_recall": 0.7204,
        "total_support": 7178,
    },
    # 4. Nilai Precision, Recall, F1-Score, dan Support per kelas emosi (Cell 4)
    "classification_report": [
        {"class_name": "angry", "label_id": "Marah", "precision": 0.6136, "recall": 0.6994, "f1_score": 0.6537, "support": 958},
        {"class_name": "disgust", "label_id": "Jijik", "precision": 0.8182, "recall": 0.6486, "f1_score": 0.7236, "support": 111},
        {"class_name": "fear", "label_id": "Takut", "precision": 0.6534, "recall": 0.5117, "f1_score": 0.5739, "support": 1024},
        {"class_name": "happy", "label_id": "Senang", "precision": 0.8968, "recall": 0.8968, "f1_score": 0.8968, "support": 1774},
        {"class_name": "neutral", "label_id": "Netral", "precision": 0.6204, "recall": 0.7583, "f1_score": 0.6825, "support": 1233},
        {"class_name": "sad", "label_id": "Sedih", "precision": 0.6409, "recall": 0.5453, "f1_score": 0.5893, "support": 1247},
        {"class_name": "surprise", "label_id": "Terkejut", "precision": 0.8185, "recall": 0.8412, "f1_score": 0.8297, "support": 831},
    ],
    # 5. Matriks Confusion Matrix 7x7: baris = kelas aktual (Actual), kolom = prediksi (Predicted)
    "confusion_matrix": {
        "labels": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
        "matrix": [
            [670, 11, 59, 28, 100, 81, 9],
            [26, 72, 1, 2, 4, 5, 1],
            [139, 3, 524, 16, 105, 160, 77],
            [27, 0, 9, 1591, 97, 17, 33],
            [57, 0, 51, 68, 935, 110, 12],
            [153, 1, 104, 38, 248, 680, 23],
            [20, 1, 54, 31, 18, 8, 699],
        ],
    },
    # 6. Riwayat training loss dan akurasi validasi selama 25 epoch (Cell 2 notebook)
    "training_history": [
        {"epoch": 1, "loss": 1.9981, "val_acc": 54.96},
        {"epoch": 2, "loss": 1.4442, "val_acc": 63.04},
        {"epoch": 3, "loss": 1.3415, "val_acc": 66.11},
        {"epoch": 4, "loss": 1.2962, "val_acc": 66.42},
        {"epoch": 5, "loss": 1.2518, "val_acc": 67.12},
        {"epoch": 6, "loss": 1.2180, "val_acc": 68.65},
        {"epoch": 7, "loss": 1.1835, "val_acc": 69.31},
        {"epoch": 8, "loss": 1.1441, "val_acc": 70.08},
        {"epoch": 9, "loss": 1.1252, "val_acc": 70.43},
        {"epoch": 10, "loss": 1.0961, "val_acc": 70.99},
        {"epoch": 11, "loss": 1.0845, "val_acc": 70.29},
        {"epoch": 12, "loss": 1.0262, "val_acc": 70.29},
        {"epoch": 13, "loss": 0.9855, "val_acc": 71.26},
        {"epoch": 14, "loss": 0.9471, "val_acc": 71.79},
        {"epoch": 15, "loss": 0.9161, "val_acc": 72.31},
        {"epoch": 16, "loss": 0.9099, "val_acc": 73.32},
        {"epoch": 17, "loss": 0.8658, "val_acc": 72.83},
        {"epoch": 18, "loss": 0.8528, "val_acc": 72.83},
        {"epoch": 19, "loss": 0.8113, "val_acc": 72.94},
        {"epoch": 20, "loss": 0.7815, "val_acc": 72.59},
        {"epoch": 21, "loss": 0.7760, "val_acc": 73.08},
        {"epoch": 22, "loss": 0.7853, "val_acc": 72.87},
        {"epoch": 23, "loss": 0.8187, "val_acc": 72.94},
        {"epoch": 24, "loss": 0.7653, "val_acc": 72.73},
        {"epoch": 25, "loss": 0.7433, "val_acc": 73.08},
    ],
}
