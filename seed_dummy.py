"""
seed_dummy.py - Kirim gambar dummy dari folder ke cloud OtoSmart.

Baca semua gambar di folder captures/, jalankan inference TensorRT
(bbox digambar oleh engine), lalu kirim hasilnya ke server cloud.
Label murni hasil engine - apa adanya.

Pakai ulang TRTInference / preprocess / postprocess / draw_detections
dari gui_deteksi.py, dan kirim_deteksi() dari cloud_uploader.py.

Cara pakai:
    python3 seed_dummy.py
"""

import os
import sys
import time
import glob

import cv2

# Pakai ulang komponen yang sudah ada & teruji
from gui_deteksi import (
    TRTInference, preprocess, postprocess, draw_detections,
    ENGINE_PATH, CLASS_NAMES,
)
import cloud_uploader


# ---- Konfigurasi ----
CAPTURES_DIR = "/home/jetson/Documents/Ear Deseases/captures"
IMG_EXTS     = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
JEDA_DETIK   = 1.0   # jeda antar kirim, biar server tidak kebanjiran


def cari_gambar(folder):
    """Kumpulkan semua path gambar di folder, urut nama."""
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(folder, ext))
        files += glob.glob(os.path.join(folder, ext.upper()))
    return sorted(set(files))


def main():
    print("=" * 55)
    print("  OtoSmart - Seed Dummy ke Cloud")
    print("=" * 55)

    # Validasi folder
    if not os.path.isdir(CAPTURES_DIR):
        print("[ERROR] Folder tidak ada: %s" % CAPTURES_DIR)
        sys.exit(1)

    gambar = cari_gambar(CAPTURES_DIR)
    if not gambar:
        print("[ERROR] Tidak ada gambar di %s" % CAPTURES_DIR)
        sys.exit(1)

    print("[INFO] Ditemukan %d gambar:" % len(gambar))
    for g in gambar:
        print("   - %s" % os.path.basename(g))

    # Load engine sekali saja
    if not os.path.isfile(ENGINE_PATH):
        print("[ERROR] Engine tidak ada: %s" % ENGINE_PATH)
        sys.exit(1)

    print("\n[INFO] Loading TensorRT engine...")
    try:
        trt_model = TRTInference(ENGINE_PATH)
    except Exception as e:
        print("[ERROR] Gagal load engine: %s" % e)
        sys.exit(1)
    print("[INFO] Engine loaded.\n")

    # Proses tiap gambar
    sukses = 0
    gagal = 0
    for i, path in enumerate(gambar, 1):
        nama = os.path.basename(path)
        print("-" * 55)
        print("[%d/%d] %s" % (i, len(gambar), nama))

        frame = cv2.imread(path)
        if frame is None:
            print("   [SKIP] Gagal baca gambar.")
            gagal += 1
            continue

        # Inference
        inp        = preprocess(frame)
        t0         = time.time()
        outputs    = trt_model.infer(inp)
        inf_ms     = (time.time() - t0) * 1000
        detections = postprocess(outputs, frame.shape)

        # Info hasil deteksi
        if detections:
            for (x1, y1, x2, y2, conf, cls_id) in detections:
                print("   Deteksi: %s (%.0f%%)" % (
                    CLASS_NAMES.get(cls_id, str(cls_id)), conf * 100))
        else:
            print("   Deteksi: tidak ada objek")
        print("   Inferensi: %.0f ms" % inf_ms)

        # Gambar bbox lalu kirim
        result = draw_detections(frame.copy(), detections)
        hasil  = cloud_uploader.kirim_deteksi(result, detections)

        if hasil["ok"]:
            print("   [OK] %s" % hasil["pesan"])
            sukses += 1
        else:
            print("   [GAGAL] %s" % hasil["pesan"])
            gagal += 1

        time.sleep(JEDA_DETIK)

    # Ringkasan
    print("=" * 55)
    print("  Selesai. Sukses: %d  |  Gagal: %d" % (sukses, gagal))
    print("=" * 55)
    print("Cek dashboard: https://noezz952.pythonanywhere.com/detections")


if __name__ == "__main__":
    main()
