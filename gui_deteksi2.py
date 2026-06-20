
"""
GUI Deteksi Penyakit Telinga - OtoSmart
Jetson Nano | TensorRT + Tkinter | 1024x600
"""
import sys
sys.path.insert(0, '/usr/lib/python3.6/dist-packages/cv2/python-3.6')

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import tkinter as tk
from PIL import Image, ImageTk, ImageDraw, ImageFont
import time
import threading
import os
import cloud_uploader

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENGINE_PATH = "/home/jetson/Documents/Ear Deseases/yolo2600_nano.engine"
ASSETS_DIR  = "/home/jetson/Documents/Ear Deseases"
CAMERA_IDX  = 0
INPUT_SIZE  = (640, 640)
CONF_THRESH = 0.45

WIN_W    = 1024
WIN_H    = 600
CANVAS_W = 780
CANVAS_H = 440

CLASS_NAMES = {
    0: 'Acute Otitis Media',
    1: 'Chronic Suppurative Otitis Media',
    2: 'Chronic Otitis Media',
    3: 'Myringosclerosis',
    4: 'Normal'
}

CLASS_COLORS_BGR = {
    0: (0,   60, 255),
    1: (0,  200, 200),
    2: (200,  0, 200),
    3: (0,  165, 255),
    4: (0,  200,  80),
}

C_BG        = "#daeef8"
C_WHITE     = "#ffffff"
C_BLUE      = "#5aacde"
C_BLUE_DARK = "#3a8bbf"
C_BLUE_LT   = "#e3f0fa"
C_TEXT      = "#1e293b"
C_MUTED     = "#64748b"
C_BORDER    = "#c8dff0"
C_SUCCESS   = "#16a34a"
C_DANGER    = "#dc2626"

CLASS_BADGE = {
    0: ("#fee2e2", "#991b1b"),
    1: ("#cffafe", "#155e75"),
    2: ("#f3e8ff", "#6b21a8"),
    3: ("#ffedd5", "#9a3412"),
    4: ("#dcfce7", "#166534"),
}


# ---------------------------------------------------------------------------
# Asset helpers
# ---------------------------------------------------------------------------
def load_bg(filename, size):
    path = os.path.join(ASSETS_DIR, filename)
    try:
        img = Image.open(path).convert("RGBA")
        img = img.resize(size, Image.LANCZOS)
        # Flatten RGBA ke RGB dengan background putih
        bg = Image.new("RGB", size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return ImageTk.PhotoImage(bg)
    except Exception as e:
        print("[WARN] load_bg %s: %s" % (filename, e))
        return None


def make_btn(text, w, h, bg_hex, fg_hex, fontsize=15):
    """
    Buat rounded-rect button sebagai PhotoImage.
    Kompatibel Python 3.6 (no rounded_rectangle).
    """
    scale = 2
    sw, sh = w * scale, h * scale

    def hex2rgb(c):
        c = c.lstrip('#')
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))

    bg = hex2rgb(bg_hex)
    fg = hex2rgb(fg_hex)

    img  = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    r    = sh // 2  # pill shape

    # Kiri, kanan, tengah
    draw.ellipse([0, 0, r * 2, sh], fill=bg + (255,))
    draw.ellipse([sw - r * 2, 0, sw, sh], fill=bg + (255,))
    draw.rectangle([r, 0, sw - r, sh], fill=bg + (255,))

    # Font
    font = None
    for fpath in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]:
        try:
            font = ImageFont.truetype(fpath, fontsize * scale)
            break
        except Exception:
            pass

    # Ukur teks
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(text, font=font)

    draw.text(((sw - tw) // 2, (sh - th) // 2), text,
              fill=fg + (255,), font=font)

    img = img.resize((w, h), Image.LANCZOS)
    return ImageTk.PhotoImage(img)


# ---------------------------------------------------------------------------
# TRT
# ---------------------------------------------------------------------------
class TRTInference:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(engine_path, "rb") as f:
            runtime     = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = self._alloc()

    def _alloc(self):
        inputs, outputs, bindings = [], [], []
        stream = cuda.Stream()
        for binding in self.engine:
            shape    = self.engine.get_binding_shape(binding)
            size     = trt.volume(shape)
            dtype    = trt.nptype(self.engine.get_binding_dtype(binding))
            host     = cuda.pagelocked_empty(size, dtype)
            device   = cuda.mem_alloc(host.nbytes)
            bindings.append(int(device))
            buf = {"host": host, "device": device, "shape": shape}
            if self.engine.binding_is_input(binding):
                inputs.append(buf)
            else:
                outputs.append(buf)
        return inputs, outputs, bindings, stream

    def infer(self, inp):
        np.copyto(self.inputs[0]["host"], inp.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["device"],
                               self.inputs[0]["host"], self.stream)
        self.context.execute_async_v2(
            bindings=self.bindings, stream_handle=self.stream.handle)
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()
        return [out["host"].reshape(out["shape"]) for out in self.outputs]


def preprocess(frame):
    img = cv2.resize(frame, INPUT_SIZE)
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return np.ascontiguousarray(np.expand_dims(img, 0))


def postprocess(outputs, orig_shape):
    oh, ow = orig_shape[:2]
    sx, sy = ow / INPUT_SIZE[0], oh / INPUT_SIZE[1]
    results = []
    for det in outputs[0][0]:
        if len(det) < 6:
            continue
        x1, y1, x2, y2, conf, cls_id = det[:6]
        if conf < CONF_THRESH:
            continue
        results.append((
            max(0, min(int(x1 * sx), ow)),
            max(0, min(int(y1 * sy), oh)),
            max(0, min(int(x2 * sx), ow)),
            max(0, min(int(y2 * sy), oh)),
            float(conf), int(cls_id)
        ))
    return results


def draw_detections(frame, detections):
    for (x1, y1, x2, y2, conf, cls_id) in detections:
        color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
        name  = CLASS_NAMES.get(cls_id, str(cls_id))
        label = "%s: %.2f" % (name, conf)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ly = max(y1 - 5, th + 5)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), color, -1)
        cv2.putText(frame, label, (x1 + 3, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Reusable widgets
# ---------------------------------------------------------------------------
def primary_btn(parent, text, cmd):
    return tk.Button(parent, text=text, font=("Helvetica", 12, "bold"),
        bg=C_BLUE, fg="white", activebackground=C_BLUE_DARK,
        activeforeground="white", relief="flat", cursor="hand2",
        padx=20, pady=8, command=cmd)


def secondary_btn(parent, text, cmd):
    return tk.Button(parent, text=text, font=("Helvetica", 12),
        bg=C_WHITE, fg=C_BLUE, activebackground=C_BLUE_LT,
        activeforeground=C_BLUE_DARK, relief="flat", cursor="hand2",
        highlightthickness=1, highlightbackground=C_BLUE,
        padx=20, pady=8, command=cmd)


def make_navbar(root, subtitle=""):
    nav = tk.Frame(root, bg=C_WHITE, height=44)
    nav.pack(fill="x")
    nav.pack_propagate(False)
    tk.Frame(root, bg=C_BORDER, height=1).pack(fill="x")
    tk.Label(nav, text="OtoSmart", font=("Helvetica", 15, "bold"),
             bg=C_WHITE, fg=C_BLUE).pack(side="left", padx=16)
    if subtitle:
        tk.Label(nav, text=subtitle, font=("Helvetica", 10),
                 bg=C_WHITE, fg=C_MUTED).pack(side="left")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class App:
    def __init__(self, root):
        self.root          = root
        self.root.title("OtoSmart")
        self.root.configure(bg=C_BG)
        self.root.geometry("%dx%d+0+0" % (WIN_W, WIN_H))
        self.root.resizable(False, False)

        self.trt_model     = None
        self.cap           = None
        self.running       = False
        self.current_frame = None
        self._imgtk        = None
        self._bg_img       = None
        self._btn_mulai    = None
        self._btn_keluar   = None

        self._show_home()

    # -----------------------------------------------------------------------
    # HOME
    # -----------------------------------------------------------------------
    def _show_home(self):
        self._clear()

        canvas = tk.Canvas(self.root, width=WIN_W, height=WIN_H,
                           highlightthickness=0, bd=0)
        canvas.place(x=0, y=0)

        # Background = desain.png fullscreen
        self._bg_img = load_bg("desain.png", (WIN_W, WIN_H))
        if self._bg_img:
            canvas.create_image(0, 0, anchor="nw", image=self._bg_img)
        else:
            canvas.configure(bg=C_BG)
            canvas.create_text(WIN_W // 2, WIN_H // 3,
                               text="OTOSMART", fill=C_TEXT,
                               font=("Helvetica", 48, "bold"))

        # --- Tombol vertikal di tengah layar ---
        btn_w  = 260
        btn_h  = 52	
        gap    = 20
        cx     = WIN_W // 2
        # Total tinggi 2 tombol + gap, ditaruh di tengah vertikal
        total_h = btn_h * 2 + gap
        btn_y1  = (WIN_H - total_h) // 2 + btn_h // 2        # center tombol atas
        btn_y2  = btn_y1 + btn_h + gap                        # center tombol bawah

        # Mulai Deteksi
        self._btn_mulai = make_btn(
            "Mulai Deteksi", btn_w, btn_h, "#5aacde", "#ffffff", fontsize=15)
        id_mulai = canvas.create_image(cx, btn_y1, anchor="center",
                                       image=self._btn_mulai)
        canvas.tag_bind(id_mulai, "<Button-1>",
                        lambda e: self._start_detection())
        canvas.tag_bind(id_mulai, "<Enter>",
                        lambda e: canvas.config(cursor="hand2"))
        canvas.tag_bind(id_mulai, "<Leave>",
                        lambda e: canvas.config(cursor=""))

        # Keluar
        self._btn_keluar = make_btn(
            "Keluar", btn_w, btn_h, "#5aacde", "#ffffff", fontsize=15)
        id_keluar = canvas.create_image(cx, btn_y2, anchor="center",
                                        image=self._btn_keluar)
        canvas.tag_bind(id_keluar, "<Button-1>",
                        lambda e: self.root.quit())
        canvas.tag_bind(id_keluar, "<Enter>",
                        lambda e: canvas.config(cursor="hand2"))
        canvas.tag_bind(id_keluar, "<Leave>",
                        lambda e: canvas.config(cursor=""))

    # -----------------------------------------------------------------------
    # LIVE
    # -----------------------------------------------------------------------
    def _show_live(self):
        self._clear()
        self.running = True
        make_navbar(self.root, "- Live Camera")

        cam_frame = tk.Frame(self.root, bg=C_BG)
        cam_frame.pack(pady=(8, 0))
        self.canvas = tk.Canvas(cam_frame, width=CANVAS_W, height=CANVAS_H,
                                bg="#0f172a", highlightthickness=1,
                                highlightbackground=C_BORDER)
        self.canvas.pack()

        bottom = tk.Frame(self.root, bg=C_BG)
        bottom.pack(fill="x", padx=20, pady=8)
        tk.Label(bottom, text="Live", font=("Helvetica", 10),
                 bg=C_BG, fg=C_SUCCESS).pack(side="left", padx=(10, 0))
        secondary_btn(bottom, "Kembali", self._back_to_home).pack(
            side="right", padx=(8, 10))
        primary_btn(bottom, "Capture & Deteksi", self._do_capture).pack(
            side="right", padx=4)
        self.root.after(50, self._update_feed)

    # -----------------------------------------------------------------------
    # RESULT
    # -----------------------------------------------------------------------
    def _show_result(self, result_frame, detections, inf_ms):
        self._clear()
        make_navbar(self.root, "- Hasil Deteksi")

        self._result_frame      = result_frame
        self._result_detections = detections

        cam_frame = tk.Frame(self.root, bg=C_BG)
        cam_frame.pack(pady=(8, 0))
        img_rgb    = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        img_pil    = Image.fromarray(img_rgb).resize((CANVAS_W, CANVAS_H))
        self._imgtk = ImageTk.PhotoImage(img_pil)
        cv_result = tk.Canvas(cam_frame, width=CANVAS_W, height=CANVAS_H,
                              bg="#0f172a", highlightthickness=1,
                              highlightbackground=C_BORDER)
        cv_result.pack()
        cv_result.create_image(0, 0, anchor="nw", image=self._imgtk)

        bottom = tk.Frame(self.root, bg=C_BG)
        bottom.pack(fill="x", padx=20, pady=8)

        badge_area = tk.Frame(bottom, bg=C_BG)
        badge_area.pack(side="left")
        if detections:
            for (x1, y1, x2, y2, conf, cls_id) in detections:
                name = CLASS_NAMES.get(cls_id, str(cls_id))
                bg, fg = CLASS_BADGE.get(cls_id, (C_BLUE_LT, C_BLUE))
                tk.Label(badge_area,
                         text="%s  %.0f%%" % (name, conf * 100),
                         font=("Helvetica", 10, "bold"),
                         bg=bg, fg=fg, padx=8, pady=4).pack(
                    side="left", padx=(0, 8))
        else:
            tk.Label(badge_area, text="Tidak ada deteksi",
                     font=("Helvetica", 10), bg=C_BG,
                     fg=C_MUTED).pack(side="left")

        tk.Label(badge_area, text="%.0f ms" % inf_ms,
                 font=("Helvetica", 9), bg=C_BG,
                 fg=C_MUTED).pack(side="left", padx=8)

        self.lbl_kirim = tk.Label(badge_area, text="",
                                  font=("Helvetica", 9, "bold"),
                                  bg=C_BG, fg=C_MUTED)
        self.lbl_kirim.pack(side="left", padx=8)

        primary_btn(bottom, "Kembali ke Live",
                    self._resume_live).pack(side="right", padx=4)
        self.btn_kirim = primary_btn(bottom, "Kirim ke Cloud",
                                     self._kirim_ke_cloud)
        self.btn_kirim.pack(side="right", padx=4)

    # -----------------------------------------------------------------------
    # Cloud
    # -----------------------------------------------------------------------
    def _kirim_ke_cloud(self):
        self.btn_kirim.config(state="disabled")
        self.lbl_kirim.config(text="Mengirim...", fg=C_MUTED)

        def worker():
            hasil = cloud_uploader.kirim_deteksi(
                self._result_frame, self._result_detections)
            self.root.after(0, lambda: self._kirim_selesai(hasil))

        threading.Thread(target=worker, daemon=True).start()

    def _kirim_selesai(self, hasil):
        if hasil["ok"]:
            self.lbl_kirim.config(text="OK " + hasil["pesan"], fg=C_SUCCESS)
        else:
            self.lbl_kirim.config(
                text="Gagal: " + hasil["pesan"], fg=C_DANGER)
            self.btn_kirim.config(state="normal")

    # -----------------------------------------------------------------------
    # Camera + inference
    # -----------------------------------------------------------------------
    def _start_detection(self):
        if self.trt_model is None:
            print("[INFO] Loading TensorRT engine...")
            try:
                self.trt_model = TRTInference(ENGINE_PATH)
                print("[INFO] Engine loaded.")
            except Exception as e:
                self._show_error("Gagal load model:\n%s" % e)
                return

        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(CAMERA_IDX, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.cap.isOpened():
            self._show_error(
                "Kamera /dev/video%d tidak ditemukan." % CAMERA_IDX)
            return

        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            self._show_error("Kamera tidak bisa di-read. Cabut dan pasang ulang USB.")
            return

        self.current_frame = test_frame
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
        inp        = preprocess(frame)
        t0         = time.time()
        outputs    = self.trt_model.infer(inp)
        inf_ms     = (time.time() - t0) * 1000
        detections = postprocess(outputs, frame.shape)
        result     = draw_detections(frame.copy(), detections)
        print("[INFO] Deteksi: %d objek, %.1f ms" % (len(detections), inf_ms))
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
        for w in self.root.winfo_children():
            w.destroy()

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
        tk.Label(content, text=msg, font=("Helvetica", 11),
                 bg=C_WHITE, fg=C_MUTED,
                 justify="left").pack(anchor="w", pady=(6, 16))
        secondary_btn(content, "Kembali ke Home",
                      self._show_home).pack(anchor="w")


if __name__ == "__main__":
    root = tk.Tk()
    app  = App(root)
    root.mainloop()

