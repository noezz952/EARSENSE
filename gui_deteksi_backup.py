"""
GUI Deteksi Penyakit Telinga - Oto-TRE
Jetson Nano | TensorRT + Tkinter
Screen target: 1024x600
"""

import sys
sys.path.insert(0, '/usr/lib/python3.6/dist-packages/cv2/python-3.6')

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import tkinter as tk
from PIL import Image, ImageTk
import time

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENGINE_PATH = "/home/jetson/Documents/Ear Deseases/yolo2600_nano.engine"
CAMERA_IDX  = 0
INPUT_SIZE  = (640, 640)
CONF_THRESH = 0.45

# Layout — disesuaikan dengan screen 1024x600
WIN_W       = 1020
WIN_H       = 590
CANVAS_W    = 780
CANVAS_H    = 440  # navbar 44 + canvas 440 + statusbar 24 + btn 60 + padding = ~590

CLASS_NAMES = {
    0: 'Acute Otitis Media',
    1: 'Chronic Suppurative Otitis Media',
    2: 'Chronic Otitis Media',
    3: 'Myringosclerosis',
    4: 'Normal'
}

CLASS_COLORS_BGR = {
    0: (0,    60, 255),
    1: (0,   200, 200),
    2: (200,   0, 200),
    3: (0,   165, 255),
    4: (0,   200,  80),
}

C_BG         = "#f4f5fb"
C_WHITE      = "#ffffff"
C_BLUE       = "#2563eb"
C_BLUE_DARK  = "#1d4ed8"
C_BLUE_LIGHT = "#dbeafe"
C_TEXT       = "#1e293b"
C_MUTED      = "#64748b"
C_BORDER     = "#e2e8f0"
C_SUCCESS    = "#16a34a"
C_DANGER     = "#dc2626"

CLASS_BADGE_COLOR = {
    0: ("#fee2e2", "#991b1b"),
    1: ("#cffafe", "#155e75"),
    2: ("#f3e8ff", "#6b21a8"),
    3: ("#ffedd5", "#9a3412"),
    4: ("#dcfce7", "#166534"),
}


# ---------------------------------------------------------------------------
# TensorRT inference
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------
def preprocess(frame):
    img = cv2.resize(frame, INPUT_SIZE)
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


def postprocess(outputs, orig_shape, conf_thresh=CONF_THRESH):
    oh, ow = orig_shape[:2]
    iw, ih = INPUT_SIZE
    scale_x = ow / iw
    scale_y = oh / ih
    detections = outputs[0][0]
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


def draw_detections(frame, detections):
    for (x1, y1, x2, y2, conf, cls_id) in detections:
        color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
        name  = CLASS_NAMES.get(cls_id, str(cls_id))
        label = f"{name}: {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ly = max(y1 - 5, th + 5)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), color, -1)
        cv2.putText(frame, label, (x1 + 3, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def primary_btn(parent, text, command):
    return tk.Button(parent,
        text=text,
        font=("Helvetica", 12, "bold"),
        bg=C_BLUE, fg="white",
        activebackground=C_BLUE_DARK,
        activeforeground="white",
        relief="flat", cursor="hand2",
        padx=20, pady=8,
        command=command)


def secondary_btn(parent, text, command):
    return tk.Button(parent,
        text=text,
        font=("Helvetica", 12),
        bg=C_WHITE, fg=C_BLUE,
        activebackground=C_BLUE_LIGHT,
        activeforeground=C_BLUE_DARK,
        relief="flat", cursor="hand2",
        highlightthickness=1,
        highlightbackground=C_BLUE,
        padx=20, pady=8,
        command=command)


def make_navbar(root, subtitle=""):
    nav = tk.Frame(root, bg=C_WHITE, height=44)
    nav.pack(fill="x")
    nav.pack_propagate(False)
    tk.Frame(root, bg=C_BORDER, height=1).pack(fill="x")
    tk.Label(nav, text="oto-tre",
             font=("Helvetica", 15, "bold"),
             bg=C_WHITE, fg=C_BLUE).pack(side="left", padx=16)
    if subtitle:
        tk.Label(nav, text=subtitle,
                 font=("Helvetica", 10),
                 bg=C_WHITE, fg=C_MUTED).pack(side="left")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class App:
    def __init__(self, root):
        self.root          = root
        self.root.title("Oto-TRE")
        self.root.configure(bg=C_BG)
        self.root.geometry(f"{WIN_W}x{WIN_H}+0+0")
        self.root.resizable(False, False)
        self.trt_model     = None
        self.cap           = None
        self.running       = False
        self.current_frame = None
        self._imgtk        = None
        self._show_home()

    # -----------------------------------------------------------------------
    # Screen: Home
    # -----------------------------------------------------------------------
    def _show_home(self):
        self._clear()

        # Navbar
        nav = tk.Frame(self.root, bg=C_WHITE, height=44)
        nav.pack(fill="x")
        nav.pack_propagate(False)
        tk.Frame(self.root, bg=C_BORDER, height=1).pack(fill="x")
        tk.Label(nav, text="oto-tre",
                 font=("Helvetica", 15, "bold"),
                 bg=C_WHITE, fg=C_BLUE).pack(side="left", padx=16)

        # Hero
        hero_outer = tk.Frame(self.root, bg=C_BORDER)
        hero_outer.pack(fill="x", padx=30, pady=16)
        hero = tk.Frame(hero_outer, bg=C_WHITE)
        hero.pack(fill="x", padx=1, pady=1)
        hero_inner = tk.Frame(hero, bg=C_WHITE)
        hero_inner.pack(fill="x", padx=24, pady=16)

        tk.Label(hero_inner, text="Selamat datang,",
                 font=("Helvetica", 18, "bold"),
                 bg=C_WHITE, fg=C_TEXT).pack(anchor="w")
        tk.Label(hero_inner,
                 text="Sistem deteksi penyakit telinga berbasis AI sudah aktif.",
                 font=("Helvetica", 11),
                 bg=C_WHITE, fg=C_MUTED).pack(anchor="w", pady=(4, 14))
        primary_btn(hero_inner, "Mulai Deteksi", self._start_detection).pack(anchor="w")

        # Stats
        stats_row = tk.Frame(self.root, bg=C_BG)
        stats_row.pack(fill="x", padx=30, pady=(0, 12))
        for label, val in [("Kelas Penyakit", "5"), ("Model", "YOLO"), ("Platform", "Jetson Nano")]:
            card = tk.Frame(stats_row, bg=C_WHITE,
                            highlightthickness=1, highlightbackground=C_BORDER)
            card.pack(side="left", expand=True, fill="both", padx=(0, 10))
            tk.Label(card, text=val,
                     font=("Helvetica", 18, "bold"),
                     bg=C_WHITE, fg=C_BLUE).pack(pady=(10, 2))
            tk.Label(card, text=label,
                     font=("Helvetica", 9),
                     bg=C_WHITE, fg=C_MUTED).pack(pady=(0, 10))

        # Badge kelas
        cls_outer = tk.Frame(self.root, bg=C_BORDER)
        cls_outer.pack(fill="x", padx=30)
        cls_card = tk.Frame(cls_outer, bg=C_WHITE)
        cls_card.pack(fill="x", padx=1, pady=1)
        tk.Label(cls_card, text="Kelas Deteksi",
                 font=("Helvetica", 11, "bold"),
                 bg=C_WHITE, fg=C_TEXT).pack(anchor="w", padx=16, pady=(10, 6))
        badge_row = tk.Frame(cls_card, bg=C_WHITE)
        badge_row.pack(anchor="w", padx=16, pady=(0, 10))
        for cls_id, name in CLASS_NAMES.items():
            bg, fg = CLASS_BADGE_COLOR[cls_id]
            tk.Label(badge_row, text=name.upper(),
                     font=("Helvetica", 8, "bold"),
                     bg=bg, fg=fg, padx=7, pady=3).pack(side="left", padx=(0, 6))

    # -----------------------------------------------------------------------
    # Screen: Live feed
    # -----------------------------------------------------------------------
    def _show_live(self):
        self._clear()
        self.running = True

        make_navbar(self.root, "— Live Camera")

        # Canvas kamera — center
        cam_frame = tk.Frame(self.root, bg=C_BG)
        cam_frame.pack(pady=(8, 0))
        self.canvas = tk.Canvas(cam_frame, width=CANVAS_W, height=CANVAS_H,
                                bg="#0f172a", highlightthickness=1,
                                highlightbackground=C_BORDER)
        self.canvas.pack()

        # Tombol + status dalam satu baris
        bottom = tk.Frame(self.root, bg=C_BG)
        bottom.pack(fill="x", padx=20, pady=8)

        self.lbl_status = tk.Label(bottom, text="● Live",
                                   font=("Helvetica", 10),
                                   bg=C_BG, fg=C_SUCCESS)
        self.lbl_status.pack(side="left", padx=(10, 0))

        secondary_btn(bottom, "Kembali", self._back_to_home).pack(side="right", padx=(8, 10))
        primary_btn(bottom, "Capture & Deteksi", self._do_capture).pack(side="right", padx=4)

        self.root.after(50, self._update_feed)

    # -----------------------------------------------------------------------
    # Screen: Hasil deteksi
    # -----------------------------------------------------------------------
    def _show_result(self, result_frame, detections, inf_ms):
        self._clear()

        make_navbar(self.root, "— Hasil Deteksi")

        # Gambar hasil
        cam_frame = tk.Frame(self.root, bg=C_BG)
        cam_frame.pack(pady=(8, 0))

        img_rgb    = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        img_pil    = Image.fromarray(img_rgb).resize((CANVAS_W, CANVAS_H))
        self._imgtk = ImageTk.PhotoImage(img_pil)

        canvas = tk.Canvas(cam_frame, width=CANVAS_W, height=CANVAS_H,
                           bg="#0f172a", highlightthickness=1,
                           highlightbackground=C_BORDER)
        canvas.pack()
        canvas.create_image(0, 0, anchor="nw", image=self._imgtk)

        # Hasil + tombol dalam satu bottom bar
        bottom = tk.Frame(self.root, bg=C_BG)
        bottom.pack(fill="x", padx=20, pady=8)

        # Badge deteksi di kiri
        badge_area = tk.Frame(bottom, bg=C_BG)
        badge_area.pack(side="left")

        if detections:
            for (x1, y1, x2, y2, conf, cls_id) in detections:
                name = CLASS_NAMES.get(cls_id, str(cls_id))
                bg, fg = CLASS_BADGE_COLOR.get(cls_id, (C_BLUE_LIGHT, C_BLUE))
                tk.Label(badge_area,
                         text=f"{name}  {conf:.0%}",
                         font=("Helvetica", 10, "bold"),
                         bg=bg, fg=fg, padx=8, pady=4).pack(side="left", padx=(0, 8))
        else:
            tk.Label(badge_area, text="Tidak ada deteksi",
                     font=("Helvetica", 10),
                     bg=C_BG, fg=C_MUTED).pack(side="left")

        # Waktu inferensi
        tk.Label(badge_area, text=f"{inf_ms:.0f} ms",
                 font=("Helvetica", 9),
                 bg=C_BG, fg=C_MUTED).pack(side="left", padx=8)

        # Tombol di kanan
        secondary_btn(bottom, "Kembali ke Home", self._back_to_home).pack(side="right", padx=(8, 10))
        primary_btn(bottom, "Kembali ke Live", self._resume_live).pack(side="right", padx=4)
	self.btn_kirim = primary_btn(bottom, "Kirim ke Cloud", self._kirim_ke_cloud)
	self.btn_kirim.pack(side="right", padx=4)

    def _kirim_ke_cloud(self):
        """Kirim hasil deteksi ke server cloud (jalan di thread terpisah)."""
        # Cegah klik dobel
        self.btn_kirim.config(state="disabled")
        self.lbl_kirim.config(text="Mengirim...", fg=C_MUTED)

        def worker():
            hasil = cloud_uploader.kirim_deteksi(
                self._result_frame, self._result_detections
            )
            # Update UI dari main thread
            self.root.after(0, lambda: self._kirim_selesai(hasil))

        threading.Thread(target=worker, daemon=True).start()

    def _kirim_selesai(self, hasil):
        """Dipanggil setelah pengiriman selesai."""
        if hasil["ok"]:
            self.lbl_kirim.config(text="✓ " + hasil["pesan"], fg=C_SUCCESS)
        else:
            self.lbl_kirim.config(text="✗ " + hasil["pesan"], fg=C_DANGER)
            # Kalau gagal, izinkan kirim ulang
            self.btn_kirim.config(state="normal")

    # -----------------------------------------------------------------------
    # Actions
    # -----------------------------------------------------------------------
    def _start_detection(self):
        if self.trt_model is None:
            print("[INFO] Loading TensorRT engine...")
            try:
                self.trt_model = TRTInference(ENGINE_PATH)
                print("[INFO] Engine loaded.")
            except Exception as e:
                print(f"[ERROR] Gagal load engine: {e}")
                self._show_error(f"Gagal load model:\n{e}")
                return

        if self.cap is None or not self.cap.isOpened():
            print(f"[INFO] Membuka kamera index {CAMERA_IDX}...")
            self.cap = cv2.VideoCapture(CAMERA_IDX, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.cap.isOpened():
            self._show_error(f"Kamera /dev/video{CAMERA_IDX} tidak ditemukan.\nCek koneksi USB otoskop.")
            return

        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            self._show_error("Kamera terdeteksi tapi tidak bisa di-read.\nCoba cabut dan pasang ulang USB.")
            return

        self.current_frame = test_frame
        print(f"[INFO] Kamera OK — {test_frame.shape}")
        self._show_live()

    def _update_feed(self):
        if not self.running:
            return

        if self.cap is None or not self.cap.isOpened():
            self.canvas.delete("all")
            self.canvas.create_text(CANVAS_W // 2, CANVAS_H // 2,
                                    text="Kamera tidak tersedia",
                                    fill="#ef4444", font=("Helvetica", 13))
            self.root.after(500, self._update_feed)
            return

        ret, frame = self.cap.read()
        if ret and frame is not None:
            self.current_frame = frame.copy()
            img_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil  = Image.fromarray(img_rgb).resize((CANVAS_W, CANVAS_H))
            self._imgtk = ImageTk.PhotoImage(img_pil)
            self.canvas.create_image(0, 0, anchor="nw", image=self._imgtk)
        else:
            self.canvas.create_text(CANVAS_W // 2, CANVAS_H // 2,
                                    text="cap.read() gagal",
                                    fill="#f59e0b", font=("Helvetica", 13))

        self.root.after(30, self._update_feed)

    def _do_capture(self):
        if self.current_frame is None:
            return
        frame      = self.current_frame.copy()
        img_input  = preprocess(frame)
        t0         = time.time()
        outputs    = self.trt_model.infer(img_input)
        inf_ms     = (time.time() - t0) * 1000
        detections = postprocess(outputs, frame.shape)
        result     = draw_detections(frame.copy(), detections)
        print(f"[INFO] Deteksi: {len(detections)} objek, {inf_ms:.1f} ms")
        self._show_result(result, detections, inf_ms)

    def _resume_live(self):
        if self.cap is None or not self.cap.isOpened():
            self._start_detection()
            return
        self._show_live()

    def _back_to_home(self):
        self.running = False
        self._release_cap()
        self._show_home()

    def _release_cap(self):
        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
                print("[INFO] Kamera di-release.")
            self.cap = None

    def _clear(self):
        self.running = False
        for widget in self.root.winfo_children():
            widget.destroy()

    def _show_error(self, msg):
        self._clear()
        make_navbar(self.root)
        outer = tk.Frame(self.root, bg=C_BORDER)
        outer.pack(padx=30, pady=30, fill="x")
        inner = tk.Frame(outer, bg=C_WHITE)
        inner.pack(fill="x", padx=1, pady=1)
        content = tk.Frame(inner, bg=C_WHITE)
        content.pack(padx=24, pady=20)
        tk.Label(content, text="Terjadi Kesalahan",
                 font=("Helvetica", 14, "bold"),
                 bg=C_WHITE, fg=C_DANGER).pack(anchor="w")
        tk.Label(content, text=msg,
                 font=("Helvetica", 11),
                 bg=C_WHITE, fg=C_MUTED,
                 justify="left").pack(anchor="w", pady=(6, 16))
        secondary_btn(content, "Kembali ke Home", self._show_home).pack(anchor="w")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app  = App(root)
    root.mainloop()
