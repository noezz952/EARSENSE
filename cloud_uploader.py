"""
cloud_uploader.py - Kirim hasil deteksi OtoSmart ke server cloud.

Dipakai oleh gui_deteksi.py. Bisa juga ditest sendiri:
    python3 cloud_uploader.py
"""

import base64
import cv2
import requests


# ---- Konfigurasi ----
SERVER_URL = "https://otosmart.my.id/api/upload"
API_KEY = "NPqzBeA6J7Mj8DyA85DgyDAUcSFUUVkH_gjaSOPATss"   # samakan dengan .env / WSGI server
DEVICE_ID = "jetson-otoskop-01"
REQUEST_TIMEOUT = 60   # detik

# Mapping cls_id -> nama kelas (samakan dengan gui_deteksi.py)
CLASS_NAMES = {
    0: "Acute Otitis Media",
    1: "Chronic Suppurative Otitis Media",
    2: "Chronic Otitis Media",
    3: "Myringosclerosis",
    4: "Normal",
}


def kirim_deteksi(result_frame, detections):
    """Kirim hasil deteksi ke server cloud.

    Args:
        result_frame: numpy array (BGR) - gambar yang SUDAH ada bbox.
        detections: list of (x1, y1, x2, y2, conf, cls_id).

    Returns:
        dict: {"ok": bool, "pesan": str}
    """
    # Pilih deteksi dengan confidence tertinggi
    if detections:
        best = max(detections, key=lambda d: d[4])
        x1, y1, x2, y2, conf, cls_id = best
        label = CLASS_NAMES.get(int(cls_id), "Unknown")
        confidence = float(conf)
        bbox = [int(x1), int(y1), int(x2), int(y2)]
    else:
        label = "Tidak terdeteksi"
        confidence = 0.0
        bbox = None

    # Encode gambar ke JPEG lalu base64
    ok, buf = cv2.imencode(".jpg", result_frame)
    if not ok:
        return {"ok": False, "pesan": "Gagal encode gambar"}
    image_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    payload = {
        "image": image_b64,
        "label": label,
        "confidence": round(confidence, 4),
        "bbox": bbox,
        "device_id": DEVICE_ID,
    }
    headers = {"X-API-Key": API_KEY}

    # Kirim
    try:
        resp = requests.post(
            SERVER_URL, json=payload, headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        return {"ok": False, "pesan": "Tidak ada koneksi internet"}
    except requests.exceptions.Timeout:
        return {"ok": False, "pesan": "Server timeout"}
    except Exception as e:
        return {"ok": False, "pesan": "Error: %s" % e}

    if resp.status_code == 201:
        return {"ok": True, "pesan": "Terkirim: %s (%.0f%%)" % (label, confidence * 100)}
    elif resp.status_code == 401:
        return {"ok": False, "pesan": "API key salah (401)"}
    else:
        return {"ok": False, "pesan": "Server error %d" % resp.status_code}


# ---- Test mandiri ----
if __name__ == "__main__":
    import numpy as np
    print("Test kirim_deteksi() dengan gambar dummy...")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy[:] = (60, 60, 60)
    hasil = kirim_deteksi(dummy, [(100, 100, 300, 300, 0.87, 4)])
    print("Hasil:", hasil)
