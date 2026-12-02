"""Data statis hasil dataset, pelatihan, dan evaluasi uji FaceNet dari notebook Emotion_Detection_(2).ipynb."""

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
        "model_input_size": "160 x 160 piksel (3 channel RGB, normalisasi [-1, 1])",
        "classes": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
    },
    # 2. Ringkasan arsitektur model, konfigurasi training, dan metode XAI (Cell 2 & Cell 3)
    "model": {
        "architecture": "FaceNet — InceptionResnetV1 (Pretrained VGGFace2 via facenet-pytorch)",
        "framework": "PyTorch + facenet-pytorch + OpenCV (Haar Cascade)",
        "epochs": 30,
        "optimizer": "AdamW (backbone lr=2e-4, head lr=1e-3, weight_decay=1e-2) + CosineAnnealingLR",
        "loss": "CrossEntropyLoss (label_smoothing=0.1) + Mixup (alpha=0.4)",
        "best_val_accuracy": 70.60,
        "best_val_epoch": 20,
        "tta": "Horizontal Flip Average (Test-Time Augmentation)",
        "xai_method": "Multi-Layer Grad-CAM (repeat_2 8x8 & block8 3x3, gamma=0.65)",
    },
    # 3. Ringkasan metrik evaluasi pada 7.178 gambar uji FER2013 (Cell 4)
    "metrics": {
        "test_accuracy": 71.44,
        "f1_macro": 69.72,
        "f1_weighted": 71.28,
        "macro_precision": 0.7014,
        "macro_recall": 0.6962,
        "weighted_precision": 0.7143,
        "weighted_recall": 0.7144,
        "total_support": 7178,
    },
    # 4. Nilai Precision, Recall, F1-Score, dan Support per kelas emosi (Cell 4)
    "classification_report": [
        {"class_name": "angry", "label_id": "Marah", "precision": 0.6267, "recall": 0.6921, "f1_score": 0.6577, "support": 958},
        {"class_name": "disgust", "label_id": "Jijik", "precision": 0.7059, "recall": 0.6486, "f1_score": 0.6761, "support": 111},
        {"class_name": "fear", "label_id": "Takut", "precision": 0.6060, "recall": 0.5361, "f1_score": 0.5689, "support": 1024},
        {"class_name": "happy", "label_id": "Senang", "precision": 0.8909, "recall": 0.8749, "f1_score": 0.8828, "support": 1774},
        {"class_name": "neutral", "label_id": "Netral", "precision": 0.6465, "recall": 0.7461, "f1_score": 0.6928, "support": 1233},
        {"class_name": "sad", "label_id": "Sedih", "precision": 0.6236, "recall": 0.5501, "f1_score": 0.5846, "support": 1247},
        {"class_name": "surprise", "label_id": "Terkejut", "precision": 0.8099, "recall": 0.8255, "f1_score": 0.8176, "support": 831},
    ],
    # 5. Matriks Confusion Matrix 7x7: baris = kelas aktual (Actual), kolom = prediksi (Predicted)
    "confusion_matrix": {
        "labels": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
        "matrix": [
            [663, 14, 73, 26, 80, 90, 12],
            [21, 72, 3, 6, 4, 4, 1],
            [123, 2, 549, 13, 112, 143, 82],
            [28, 1, 22, 1552, 68, 62, 41],
            [68, 3, 48, 75, 920, 107, 12],
            [132, 9, 147, 38, 222, 686, 13],
            [23, 1, 64, 32, 17, 8, 686],
        ],
    },
    # 6. Riwayat training loss dan akurasi validasi selama 30 epoch (Cell 2 notebook)
    "training_history": [
        {"epoch": 1, "loss": 1.4484, "val_acc": 59.35},
        {"epoch": 2, "loss": 1.3324, "val_acc": 65.38},
        {"epoch": 3, "loss": 1.3016, "val_acc": 66.49},
        {"epoch": 4, "loss": 1.2947, "val_acc": 68.13},
        {"epoch": 5, "loss": 1.2627, "val_acc": 65.87},
        {"epoch": 6, "loss": 1.2358, "val_acc": 65.34},
        {"epoch": 7, "loss": 1.2247, "val_acc": 67.78},
        {"epoch": 8, "loss": 1.2107, "val_acc": 68.62},
        {"epoch": 9, "loss": 1.1967, "val_acc": 68.76},
        {"epoch": 10, "loss": 1.1805, "val_acc": 68.76},
        {"epoch": 11, "loss": 1.1817, "val_acc": 64.54},
        {"epoch": 12, "loss": 1.1629, "val_acc": 68.90},
        {"epoch": 13, "loss": 1.1424, "val_acc": 69.91},
        {"epoch": 14, "loss": 1.1108, "val_acc": 67.68},
        {"epoch": 15, "loss": 1.1006, "val_acc": 68.97},
        {"epoch": 16, "loss": 1.0927, "val_acc": 69.59},
        {"epoch": 17, "loss": 1.0690, "val_acc": 69.49},
        {"epoch": 18, "loss": 1.0435, "val_acc": 68.83},
        {"epoch": 19, "loss": 0.9985, "val_acc": 69.77},
        {"epoch": 20, "loss": 0.9692, "val_acc": 70.60},
        {"epoch": 21, "loss": 0.9566, "val_acc": 68.51},
        {"epoch": 22, "loss": 0.9530, "val_acc": 70.01},
        {"epoch": 23, "loss": 0.9691, "val_acc": 70.43},
        {"epoch": 24, "loss": 0.9174, "val_acc": 69.56},
        {"epoch": 25, "loss": 0.8893, "val_acc": 70.15},
        {"epoch": 26, "loss": 0.9061, "val_acc": 69.73},
        {"epoch": 27, "loss": 0.9053, "val_acc": 69.94},
        {"epoch": 28, "loss": 0.9172, "val_acc": 69.24},
        {"epoch": 29, "loss": 0.8822, "val_acc": 70.05},
        {"epoch": 30, "loss": 0.8944, "val_acc": 69.49},
    ],
}
