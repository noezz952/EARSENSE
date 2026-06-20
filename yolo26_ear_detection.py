"""
YOLO26 Ear Disease Detection - TensorRT Inference
Jetson Nano | TensorRT 8.2.1 | Webcam & Foto

Output engine format: (1, 300, 6) → [x1, y1, x2, y2, confidence, class_id]
NMS sudah built-in di dalam model.

Klasifikasi:
  0: Myringosclerosis
  1: Normal
  2: Otitis_Media_Akut
  3: Otitis_Media_Kronis
  4: Otitis_Media_Supuratif_Kronik

Cara pakai:
  # Mode Webcam (real-time)
  python3 yolo26_ear_detection.py --mode webcam
  python3 yolo26_ear_detection.py --mode webcam --camera 0 --conf 0.5

  # Mode Foto (single image)
  python3 yolo26_ear_detection.py --mode image --input foto.jpg
  python3 yolo26_ear_detection.py --mode image --input foto.jpg --output hasil.jpg

  # Mode Foto (semua gambar dalam folder)
  python3 yolo26_ear_detection.py --mode image --input /path/to/folder/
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

INPUT_SIZE  = (640, 640)
CONF_THRESH = 0.45
IMG_EXTS    = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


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

    detections = outputs[0][0]  # (300, 6)
    results = []

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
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

    # Nama file di atas
    if filename:
        cv2.rectangle(frame, (0, 0), (w, 30), (20, 20, 20), -1)
        cv2.putText(frame, f"File: {os.path.basename(filename)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    # Info inferensi di bawah
    info1 = f"Inferensi: {inf_ms:.1f} ms"
    info2 = f"Terdeteksi: {len(detections)} objek"
    cv2.rectangle(frame, (0, h - 50), (260, h), (20, 20, 20), -1)
    cv2.putText(frame, info1, (8, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, info2, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1, cv2.LINE_AA)

    return frame


# ─────────────────────────────────────────
# Mode Webcam
# ─────────────────────────────────────────
def run_webcam(trt_model, args):
    print(f"\n[INFO] Mode WEBCAM - kamera index {args.camera}")
    print("[INFO] Tekan Q untuk berhenti\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka kamera index {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_avg = 0.0
    alpha   = 0.1

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame tidak terbaca, mencoba lagi...")
            continue

        img_input  = preprocess(frame, INPUT_SIZE)

        t0         = time.time()
        outputs    = trt_model.infer(img_input)
        t1         = time.time()

        fps_avg    = alpha * (1.0 / max(t1 - t0, 1e-6)) + (1 - alpha) * fps_avg
        detections = postprocess(outputs, frame.shape,
                                 input_size=INPUT_SIZE, conf_thresh=args.conf)

        frame = draw_detections(frame, detections)
        frame = draw_fps(frame, fps_avg)

        cv2.imshow("YOLO26 - Ear Disease Detection  |  Q: Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Program dihentikan.")
            break

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────
# Mode Foto
# ─────────────────────────────────────────
def run_image(trt_model, args):
    # Kumpulkan daftar file gambar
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

    print("[INFO] Tekan SPASI/ENTER = gambar berikutnya | Q = keluar | S = simpan\n")

    for idx, img_path in enumerate(img_files):
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[WARNING] Gagal membaca: {img_path}")
            continue

        img_input = preprocess(frame, INPUT_SIZE)

        t0         = time.time()
        outputs    = trt_model.infer(img_input)
        t1         = time.time()
        inf_ms     = (t1 - t0) * 1000

        detections = postprocess(outputs, frame.shape,
                                 input_size=INPUT_SIZE, conf_thresh=args.conf)

        result = draw_detections(frame.copy(), detections)
        result = draw_info_image(result, detections, inf_ms, filename=img_path)

        # Print hasil ke terminal
        print(f"[{idx+1}/{len(img_files)}] {os.path.basename(img_path)}")
        print(f"  Inferensi : {inf_ms:.1f} ms")
        print(f"  Deteksi   : {len(detections)} objek")
        for (x1, y1, x2, y2, conf, cls_id) in detections:
            print(f"    → {CLASS_NAMES.get(cls_id, cls_id)}: {conf:.2f}  [{x1},{y1},{x2},{y2}]")
        print()

        # Auto-save jika --output diberikan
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

        # Tampilkan window
        win_title = f"YOLO26 [{idx+1}/{len(img_files)}] {os.path.basename(img_path)}  |  SPASI=Next  S=Save  Q=Quit"
        cv2.imshow(win_title, result)

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord('q'), 27):           # Q / ESC = keluar
                print("[INFO] Program dihentikan.")
                cv2.destroyAllWindows()
                return
            elif key in (ord(' '), 13):         # SPASI / ENTER = next
                break
            elif key == ord('s'):               # S = simpan manual
                fname = os.path.splitext(os.path.basename(img_path))[0]
                save_path = f"result_{fname}.jpg"
                cv2.imwrite(save_path, result)
                print(f"  [SAVED] {save_path}")

        cv2.destroyAllWindows()

    print("[INFO] Semua gambar selesai diproses.")


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="YOLO26 Ear Disease Detection - TensorRT")
    parser.add_argument("--engine", type=str,   default="yolo26_nano.engine",
                        help="Path ke file .engine")
    parser.add_argument("--mode",   type=str,   default="webcam",
                        choices=["webcam", "image"],
                        help="Mode: webcam | image (default: webcam)")
    parser.add_argument("--camera", type=int,   default=0,
                        help="Index kamera untuk mode webcam (default: 0)")
    parser.add_argument("--input",  type=str,   default="",
                        help="Path foto atau folder untuk mode image")
    parser.add_argument("--output", type=str,   default="",
                        help="Path simpan hasil foto (opsional)")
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

    # Validasi mode image
    if args.mode == "image" and not args.input:
        print("[ERROR] Mode image butuh --input, contoh:")
        print("  python3 yolo26_ear_detection.py --mode image --input foto.jpg")
        return

    print("\n[INFO] Loading TensorRT engine...")
    trt_model = TRTInference(args.engine)
    print("[INFO] Engine berhasil dimuat!\n")

    if args.mode == "webcam":
        run_webcam(trt_model, args)
    else:
        run_image(trt_model, args)


if __name__ == "__main__":
    main()
