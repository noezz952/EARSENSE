"""
YOLO26 Ear Disease Detection - TensorRT Inference
Jetson Nano | TensorRT 8.2.1 | Webcam (Live & Manual Capture) & Foto

Output engine format: (1, 300, 6) → [x1, y1, x2, y2, confidence, class_id]
NMS sudah built-in di dalam model.

Klasifikasi:
  0: Myringosclerosis
  1: Normal
  2: Otitis_Media_Akut
  3: Otitis_Media_Kronis
  4: Otitis_Media_Supuratif_Kronik

Cara pakai:
  # Mode Webcam Real-time (inferensi terus-menerus)
  python3 yolo26_ear_detection.py --mode webcam

  # Mode Webcam Manual Capture (inferensi hanya saat tekan SPASI)
  python3 yolo26_ear_detection.py --mode manual

  # Mode Foto (single image)
  python3 yolo26_ear_detection.py --mode image --input foto.jpg
  python3 yolo26_ear_detection.py --mode image --input foto.jpg --output hasil.jpg

  # Mode Foto (semua gambar dalam folder)
  python3 yolo26_ear_detection.py --mode image --input /path/to/folder/

Kontrol Window (semua mode webcam/image):
  SPASI  = Capture / Lanjut gambar berikutnya
  F      = Toggle Fullscreen
  S      = Save manual
  Q      = Quit
"""

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import argparse
import time
import os
import glob

# ─────────────────────────────────────────
# Konfigurasi
# ─────────────────────────────────────────
CLASS_NAMES = {
    0: 'Myringosclerosis',
    1: 'Normal',
    2: 'Otitis_Media_Akut',
    3: 'Otitis_Media_Kronis',
    4: 'Otitis_Media_Supuratif_Kronik'
}

CLASS_COLORS = {
    0: (0,   165, 255),   # Orange  - Myringosclerosis
    1: (0,   200,  80),   # Hijau   - Normal
    2: (0,    60, 255),   # Merah   - Otitis Media Akut
    3: (200,   0, 200),   # Ungu    - Otitis Media Kronis
    4: (0,   200, 200),   # Cyan    - Otitis Media Supuratif Kronik
}

INPUT_SIZE    = (640, 640)
CONF_THRESH   = 0.45
IMG_EXTS      = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
DEFAULT_W     = 1280
DEFAULT_H     = 720


# ─────────────────────────────────────────
# TensorRT Engine Loader
# ─────────────────────────────────────────
class TRTInference:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")

        with open(engine_path, "rb") as f:
            runtime     = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

    # DEBUG: print semua binding info
    print("\n[DEBUG] === ENGINE BINDINGS ===")
    for binding in self.engine:
        shape = self.engine.get_binding_shape(binding)
        dtype = self.engine.get_binding_dtype(binding)
        is_input = self.engine.binding_is_input(binding)
        print(f"  {'INPUT ' if is_input else 'OUTPUT'} '{binding}': shape={shape}, dtype={dtype}")
    print("[DEBUG] =======================\n")
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()

    def _allocate_buffers(self):
        inputs, outputs, bindings = [], [], []
        stream = cuda.Stream()

        for binding in self.engine:
            shape      = self.engine.get_binding_shape(binding)
            size       = trt.volume(shape)
            dtype      = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem   = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))

            if self.engine.binding_is_input(binding):
                inputs.append({"host": host_mem, "device": device_mem, "shape": shape})
            else:
                outputs.append({"host": host_mem, "device": device_mem, "shape": shape})

        return inputs, outputs, bindings, stream

    def infer(self, img_input):
        np.copyto(self.inputs[0]["host"], img_input.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()
        return [out["host"].reshape(out["shape"]) for out in self.outputs]


# ─────────────────────────────────────────
# Pre & Post Processing
# ─────────────────────────────────────────
def preprocess(frame, input_size=(640, 640)):
    img = cv2.resize(frame, input_size)
    img = img[:, :, ::-1].astype(np.float32)
    img /= 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


def postprocess(outputs, orig_shape, input_size=(640, 640), conf_thresh=0.45):
    oh, ow = orig_shape[:2]
    iw, ih = input_size
    scale_x = ow / iw
    scale_y = oh / ih

    # DEBUG: cek semua output dari engine
    print(f"\n[DEBUG] === POSTPROCESS ===")
    print(f"[DEBUG] Jumlah output tensor: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"[DEBUG] Output {i} shape: {out.shape}, dtype: {out.dtype}")
        print(f"[DEBUG] Output {i} min={out.min():.4f}, max={out.max():.4f}, mean={out.mean():.4f}")

    detections = outputs[0][0]  # (300, 6)
    print(f"[DEBUG] detections shape setelah [0][0]: {detections.shape}")
    
    if len(detections.shape) == 2 and detections.shape[1] >= 6:
        print(f"[DEBUG] Format: (N, ≥6) - kemungkinan NMS-free [x1,y1,x2,y2,conf,cls]")
        print(f"[DEBUG] Conf column (idx 4): min={detections[:, 4].min():.4f}, max={detections[:, 4].max():.4f}")
        print(f"[DEBUG] Cls column (idx 5): min={detections[:, 5].min():.0f}, max={detections[:, 5].max():.0f}")
        print(f"[DEBUG] Top 10 rows by conf:")
        top_idx = detections[:, 4].argsort()[::-1][:10]
        for idx in top_idx:
            row = detections[idx]
            print(f"  conf={row[4]:.4f} cls={row[5]:.0f} box=[{row[0]:.1f},{row[1]:.1f},{row[2]:.1f},{row[3]:.1f}]")
    else:
        print(f"[DEBUG] Format TIDAK SESUAI asumsi! Shape: {detections.shape}")
        print(f"[DEBUG] First values: {detections.flatten()[:20]}")
    
    print(f"[DEBUG] =================\n")

    results = []

    for det in detections:
        if len(det) < 6:
            continue
        x1, y1, x2, y2, conf, cls_id = det[:6]
        if conf < conf_thresh:
            continue

        x1 = max(0, min(int(x1 * scale_x), ow))
        y1 = max(0, min(int(y1 * scale_y), oh))
        x2 = max(0, min(int(x2 * scale_x), ow))
        y2 = max(0, min(int(y2 * scale_y), oh))

        results.append((x1, y1, x2, y2, float(conf), int(cls_id)))

    return results


# ─────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────
def draw_detections(frame, detections):
    for (x1, y1, x2, y2, conf, cls_id) in detections:
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        name  = CLASS_NAMES.get(cls_id, str(cls_id))
        label = f"{name}: {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ly = max(y1 - 5, th + 5)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), color, -1)
        cv2.putText(frame, label, (x1 + 3, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def draw_fps(frame, fps):
    label = f"FPS: {fps:.1f}"
    cv2.rectangle(frame, (8, 8), (145, 38), (20, 20, 20), -1)
    cv2.putText(frame, label, (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2, cv2.LINE_AA)
    return frame


def draw_info_image(frame, detections, inf_ms, filename=""):
    """Info overlay khusus mode foto: waktu inferensi + jumlah deteksi"""
    h, w = frame.shape[:2]

    if filename:
        cv2.rectangle(frame, (0, 0), (w, 30), (20, 20, 20), -1)
        cv2.putText(frame, f"File: {os.path.basename(filename)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    info1 = f"Inferensi: {inf_ms:.1f} ms"
    info2 = f"Terdeteksi: {len(detections)} objek"
    cv2.rectangle(frame, (0, h - 50), (260, h), (20, 20, 20), -1)
    cv2.putText(frame, info1, (8, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, info2, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1, cv2.LINE_AA)

    return frame


def draw_live_overlay(frame):
    """Overlay untuk mode live (sebelum capture)"""
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "LIVE MODE", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, "[SPASI] Capture & Detect   [F] Fullscreen   [Q] Quit",
                (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    return frame


def toggle_fullscreen(window_name, is_fullscreen):
    """Toggle fullscreen state untuk window. Return state baru."""
    new_state = not is_fullscreen
    cv2.setWindowProperty(
        window_name, cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if new_state else cv2.WINDOW_NORMAL
    )
    print(f"[INFO] Fullscreen: {'ON' if new_state else 'OFF'}")
    return new_state


# ─────────────────────────────────────────
# Mode Webcam Real-time (inferensi terus-menerus)
# ─────────────────────────────────────────
def run_webcam(trt_model, args):
    print(f"\n[INFO] Mode WEBCAM REAL-TIME - kamera index {args.camera}")
    print("[INFO] F = fullscreen | Q = quit\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka kamera index {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DEFAULT_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_H)

    window_name = "YOLO26 - Real-time Detection  |  F: Fullscreen  Q: Quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DEFAULT_W, DEFAULT_H)
    is_fullscreen = False

    fps_avg = 0.0
    alpha   = 0.1

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame tidak terbaca, mencoba lagi...")
            continue

        img_input = preprocess(frame, INPUT_SIZE)

        t0      = time.time()
        outputs = trt_model.infer(img_input)
        t1      = time.time()

        fps_avg    = alpha * (1.0 / max(t1 - t0, 1e-6)) + (1 - alpha) * fps_avg
        detections = postprocess(outputs, frame.shape,
                                 input_size=INPUT_SIZE, conf_thresh=args.conf)

        frame = draw_detections(frame, detections)
        frame = draw_fps(frame, fps_avg)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[INFO] Program dihentikan.")
            break
        elif key == ord('f'):
            is_fullscreen = toggle_fullscreen(window_name, is_fullscreen)

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────
# Mode Webcam Manual Capture (capture saat SPASI ditekan)
# ─────────────────────────────────────────
def run_webcam_manual(trt_model, args):
    print(f"\n[INFO] Mode WEBCAM MANUAL CAPTURE - kamera index {args.camera}")
    print("[INFO] SPASI = capture & detect | F = fullscreen | Q = quit\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka kamera index {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DEFAULT_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_H)

    capture_count = 0
    window_name   = "YOLO26 - Manual Capture  |  SPASI: Capture  F: Fullscreen  Q: Quit"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DEFAULT_W, DEFAULT_H)
    is_fullscreen = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame tidak terbaca, mencoba lagi...")
            continue

        display = draw_live_overlay(frame.copy())
        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n[INFO] Program dihentikan.")
            break

        elif key == ord('f'):
            is_fullscreen = toggle_fullscreen(window_name, is_fullscreen)

        elif key == ord(' '):  # SPASI = capture & infer
            capture_count += 1
            print(f"\n[CAPTURE #{capture_count}] Memproses inferensi...")

            captured  = frame.copy()
            img_input = preprocess(captured, INPUT_SIZE)

            t0      = time.time()
            outputs = trt_model.infer(img_input)
            t1      = time.time()
            inf_ms  = (t1 - t0) * 1000

            detections = postprocess(outputs, captured.shape,
                                     input_size=INPUT_SIZE, conf_thresh=args.conf)

            result = draw_detections(captured, detections)
            result = draw_info_image(result, detections, inf_ms,
                                     filename=f"capture_{capture_count}")

            print(f"  Inferensi : {inf_ms:.1f} ms")
            print(f"  Deteksi   : {len(detections)} objek")
            for (x1, y1, x2, y2, conf, cls_id) in detections:
                print(f"    → {CLASS_NAMES.get(cls_id, cls_id)}: {conf:.2f}  [{x1},{y1},{x2},{y2}]")

            if args.output:
                if os.path.isdir(args.output) or args.output.endswith('/'):
                    os.makedirs(args.output, exist_ok=True)
                    save_path = os.path.join(args.output, f"capture_{capture_count}_{int(time.time())}.jpg")
                else:
                    base, ext = os.path.splitext(args.output)
                    save_path = f"{base}_{capture_count}{ext or '.jpg'}"
                cv2.imwrite(save_path, result)
                print(f"  [SAVED] {save_path}")

            # Tampilkan hasil di window yang sama (fullscreen state ke-preserve)
            cv2.imshow(window_name, result)

            while True:
                key2 = cv2.waitKey(0) & 0xFF
                if key2 == ord('q'):
                    print("\n[INFO] Program dihentikan.")
                    cv2.destroyAllWindows()
                    cap.release()
                    return
                elif key2 == ord(' '):
                    print("[INFO] Kembali ke mode live.")
                    break
                elif key2 == ord('s'):
                    save_path = f"capture_{capture_count}_{int(time.time())}.jpg"
                    cv2.imwrite(save_path, result)
                    print(f"  [SAVED] {save_path}")
                elif key2 == ord('f'):
                    is_fullscreen = toggle_fullscreen(window_name, is_fullscreen)

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────
# Mode Foto
# ─────────────────────────────────────────
def run_image(trt_model, args):
    input_path = args.input
    img_files  = []

    if os.path.isdir(input_path):
        for ext in IMG_EXTS:
            img_files += glob.glob(os.path.join(input_path, f"*{ext}"))
            img_files += glob.glob(os.path.join(input_path, f"*{ext.upper()}"))
        img_files = sorted(img_files)
        if not img_files:
            print(f"[ERROR] Tidak ada gambar ditemukan di folder: {input_path}")
            return
        print(f"\n[INFO] Mode FOTO - ditemukan {len(img_files)} gambar di {input_path}")
    elif os.path.isfile(input_path):
        img_files = [input_path]
        print(f"\n[INFO] Mode FOTO - file: {input_path}")
    else:
        print(f"[ERROR] File/folder tidak ditemukan: {input_path}")
        return

    print("[INFO] SPASI/ENTER = next | F = fullscreen | S = save | Q = quit\n")

    window_name = "YOLO26 - Image Mode  |  SPASI: Next  F: Fullscreen  S: Save  Q: Quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DEFAULT_W, DEFAULT_H)
    is_fullscreen = False

    for idx, img_path in enumerate(img_files):
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[WARNING] Gagal membaca: {img_path}")
            continue

        img_input = preprocess(frame, INPUT_SIZE)

        t0      = time.time()
        outputs = trt_model.infer(img_input)
        t1      = time.time()
        inf_ms  = (t1 - t0) * 1000

        detections = postprocess(outputs, frame.shape,
                                 input_size=INPUT_SIZE, conf_thresh=args.conf)

        result = draw_detections(frame.copy(), detections)
        result = draw_info_image(result, detections, inf_ms, filename=img_path)

        print(f"[{idx+1}/{len(img_files)}] {os.path.basename(img_path)}")
        print(f"  Inferensi : {inf_ms:.1f} ms")
        print(f"  Deteksi   : {len(detections)} objek")
        for (x1, y1, x2, y2, conf, cls_id) in detections:
            print(f"    → {CLASS_NAMES.get(cls_id, cls_id)}: {conf:.2f}  [{x1},{y1},{x2},{y2}]")
        print()

        if args.output:
            if os.path.isdir(args.output) or args.output.endswith('/'):
                os.makedirs(args.output, exist_ok=True)
                save_path = os.path.join(args.output, f"result_{os.path.basename(img_path)}")
            elif len(img_files) == 1:
                save_path = args.output
            else:
                base, ext = os.path.splitext(args.output)
                save_path = f"{base}_{idx+1}{ext}"
            cv2.imwrite(save_path, result)
            print(f"  [SAVED] {save_path}")

        cv2.imshow(window_name, result)

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord('q'), 27):
                print("[INFO] Program dihentikan.")
                cv2.destroyAllWindows()
                return
            elif key in (ord(' '), 13):
                break
            elif key == ord('s'):
                fname = os.path.splitext(os.path.basename(img_path))[0]
                save_path = f"result_{fname}.jpg"
                cv2.imwrite(save_path, result)
                print(f"  [SAVED] {save_path}")
            elif key == ord('f'):
                is_fullscreen = toggle_fullscreen(window_name, is_fullscreen)

    cv2.destroyAllWindows()
    print("[INFO] Semua gambar selesai diproses.")


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="YOLO26 Ear Disease Detection - TensorRT")
    parser.add_argument("--engine", type=str,   default="yolo26_nano.engine",
                        help="Path ke file .engine")
    parser.add_argument("--mode",   type=str,   default="manual",
                        choices=["webcam", "manual", "image"],
                        help="Mode: webcam (real-time) | manual (capture on demand) | image")
    parser.add_argument("--camera", type=int,   default=0,
                        help="Index kamera untuk mode webcam/manual (default: 0)")
    parser.add_argument("--input",  type=str,   default="",
                        help="Path foto atau folder untuk mode image")
    parser.add_argument("--output", type=str,   default="",
                        help="Path simpan hasil (opsional)")
    parser.add_argument("--conf",   type=float, default=CONF_THRESH,
                        help="Confidence threshold (default: 0.45)")
    args = parser.parse_args()

    print("=" * 55)
    print("  YOLO26 Ear Disease Detection - Jetson Nano")
    print("=" * 55)
    print(f"  Engine  : {args.engine}")
    print(f"  Mode    : {args.mode.upper()}")
    print(f"  Conf    : {args.conf}")
    print("=" * 55)

    if args.mode == "image" and not args.input:
        print("[ERROR] Mode image butuh --input, contoh:")
        print("  python3 yolo26_ear_detection.py --mode image --input foto.jpg")
        return

    print("\n[INFO] Loading TensorRT engine...")
    trt_model = TRTInference(args.engine)
    print("[INFO] Engine berhasil dimuat!\n")

    if args.mode == "webcam":
        run_webcam(trt_model, args)
    elif args.mode == "manual":
        run_webcam_manual(trt_model, args)
    else:
        run_image(trt_model, args)


if __name__ == "__main__":
    main()
