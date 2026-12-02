"""Windows camera and on-screen preview digit reader."""

import ctypes
import re
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from tkinter import font, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk
from pygrabber.dshow_graph import FilterGraph
from rapidocr_onnxruntime import RapidOCR


PREVIEW = "读取现有预览"
DIRECT = "直接打开 USB 摄像头"
SINGLE = "单行"
MULTI = "多行"
DIGITS = "0123456789"
MAX_DIGITS = 10
NUMBER_CHARACTERS = DIGITS + ".,，．。"
MIN_DIGIT_SCORE = 0.35
NUMBER_FORMAT = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
SCREEN_NUMBER = re.compile(r"[A-Za-z]*\s*([0-9][0-9.,]*)\s*[A-Za-z]*")
PUNCTUATION = str.maketrans("，．。", ",..")


def parse_number(raw, score):
    number = raw.translate(PUNCTUATION).strip(",").rstrip(".")
    if re.fullmatch(r"\.[0-9]+", number):
        return "0" + number, score
    number = number.lstrip(".")
    if NUMBER_FORMAT.fullmatch(number):
        return number, score

    # Some displays have extra separator marks. Try the last interior point
    # as the decimal and keep commas only when the integer has groups of three.
    whole, dot, fraction = number.rpartition(".")
    if not dot:
        whole = number
    whole = whole.replace(".", "")
    if not NUMBER_FORMAT.fullmatch(whole):
        whole = whole.replace(",", "")
    number = whole + dot + fraction
    if NUMBER_FORMAT.fullmatch(number):
        return number, min(score, 0.74)
    return "", 0.0


def grid_period(gray, axis):
    lines = np.moveaxis(gray, axis, -1)
    length = lines.shape[-1]
    if length < 40:
        return None
    lines = lines[::max(1, lines.shape[0] // 48)].astype(np.float32)
    samples = np.diff(lines, axis=-1) * np.hanning(length - 1)
    size = 4 * length
    strength = np.mean(np.abs(np.fft.rfft(samples, n=size, axis=-1)) ** 2, axis=0)
    start, end = max(8, round(size / 26)), round(size / 2.8)
    peak = start + int(np.argmax(strength[start:end]))
    local = np.r_[strength[peak-20:peak-5], strength[peak+6:peak+21]] if peak >= 21 else strength[peak+6:peak+21]
    if strength[peak] < 8 * max(1, np.median(local), np.median(strength[start:end])):
        return None
    return size / peak


def suppress_moire(crop, context):
    gray = cv2.cvtColor(context, cv2.COLOR_BGR2GRAY)
    periods = [grid_period(gray, axis) for axis in (1, 0)]
    if not any(periods):
        return crop, None
    h, w = crop.shape[:2]
    scale = min(1, 1400 / max(w, h))
    if scale < 1:
        crop = cv2.resize(crop, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    result = crop.astype(np.float32)
    for axis, period in enumerate(periods):
        if period is None or period * scale < 2.1:
            continue
        period *= scale
        radius = round(2.5 * period)
        x = np.arange(-radius, radius + 1)
        envelope = np.exp(-0.5 * (x / (0.8 * period)) ** 2)
        band = envelope * np.cos(2 * np.pi * x / period)
        band -= band.sum() * envelope / envelope.sum()
        response = np.sum(band * np.cos(2 * np.pi * x / period))
        kernel = (-0.92 / response * band).astype(np.float32)
        kernel[radius] += 1
        result = cv2.filter2D(result, -1, kernel.reshape((1, -1) if axis == 0 else (-1, 1)))
    pitch = float(np.median([period * scale for period in periods if period is not None]))
    return np.clip(result, 0, 255).astype(np.uint8), pitch


def suppress_coarse_grid(context, bounds):
    # Coarse grids can be slanted. Use paired notches at the actual 2D
    # frequencies, leaving the nearby frequencies that carry text intact.
    h, w = context.shape[:2]
    left, top, right, bottom = bounds
    span = min(h, w, 192)
    if span < 96 or max(right-left, bottom-top) > 0.65 * span:
        return None
    x0 = min(w-span, max(0, (left+right-span)//2))
    y0 = min(h-span, max(0, (top+bottom-span)//2))
    if left < x0 or top < y0 or right > x0+span or bottom > y0+span:
        return None
    gray = cv2.cvtColor(context[y0:y0+span, x0:x0+span], cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = 2 * span
    y, x = np.ogrid[-span:span, -span:span]
    radius = np.hypot(x, y)
    window = np.hanning(span)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(
        (gray - gray.mean()) * np.outer(window, window), s=(size, size)
    ))).astype(np.float32)
    local_max = cv2.dilate(spectrum, np.ones((7, 7), np.uint8))
    half_plane = (x > 0) | ((x == 0) & (y > 0))
    band = half_plane & (radius > size/65) & (radius < size/3)
    peaks = np.argwhere((spectrum == local_max) & band)
    peaks = sorted(peaks, key=lambda point: spectrum[tuple(point)], reverse=True)[:5]
    if len(peaks) < 2:
        return None
    if spectrum[tuple(peaks[1])] < 8 * max(1, np.median(spectrum[band])):
        return None
    first, second = (point - span for point in peaks[:2])
    pitch = size / max(np.linalg.norm(first), np.linalg.norm(second))
    if pitch < 14:
        return None
    if abs(np.dot(first, second)) > 0.45 * np.linalg.norm(first) * np.linalg.norm(second):
        return None
    mask = np.ones((size, size), np.float32)
    for ky, kx in peaks:
        for sign in (-1, 1):
            distance = (y-sign*(ky-span))**2 + (x-sign*(kx-span))**2
            mask *= 1 - 0.98 * np.exp(-0.5 * distance / (0.007 * size)**2)
    extension = cv2.copyMakeBorder(gray, span//2, span-span//2, span//2, span-span//2, cv2.BORDER_REFLECT_101)
    corrected = np.fft.ifft2(np.fft.fft2(extension) * np.fft.ifftshift(mask)).real
    x0 -= span//2
    y0 -= span//2
    crop = np.clip(corrected[top-y0:bottom-y0, left-x0:right-x0], 0, 255).astype(np.uint8)
    return crop, pitch
USER32 = ctypes.windll.user32
WINDOW_CALLBACK = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
USER32.EnumWindows.argtypes = (WINDOW_CALLBACK, wintypes.LPARAM)
for name, args in (
    ("GetWindowThreadProcessId", (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))),
    ("GetWindowTextLengthW", (wintypes.HWND,)),
    ("GetWindowTextW", (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)),
    ("IsWindowVisible", (wintypes.HWND,)),
    ("IsIconic", (wintypes.HWND,)),
    ("GetClientRect", (wintypes.HWND, ctypes.POINTER(wintypes.RECT))),
    ("ClientToScreen", (wintypes.HWND, ctypes.POINTER(wintypes.POINT))),
):
    getattr(USER32, name).argtypes = args


def visible_windows():
    own_pid = ctypes.windll.kernel32.GetCurrentProcessId()
    choices = {}

    @WINDOW_CALLBACK
    def collect(hwnd, _):
        pid = wintypes.DWORD()
        USER32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        length = USER32.GetWindowTextLengthW(hwnd)
        if pid.value != own_pid and length and USER32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(length + 1)
            USER32.GetWindowTextW(hwnd, title, length + 1)
            choices[f"{title.value.strip()}  [{hwnd:X}]"] = hwnd
        return True

    USER32.EnumWindows(collect, 0)
    return choices


def read_preview(hwnd):
    area = wintypes.RECT()
    origin = wintypes.POINT()
    if (
        not USER32.IsWindowVisible(hwnd)
        or USER32.IsIconic(hwnd)
        or not USER32.GetClientRect(hwnd, ctypes.byref(area))
        or not USER32.ClientToScreen(hwnd, ctypes.byref(origin))
        or min(area.right, area.bottom) < 8
    ):
        raise RuntimeError("预览窗口已最小化或关闭，请恢复窗口，或重新选择画面来源。")
    box = (origin.x, origin.y, origin.x + area.right, origin.y + area.bottom)
    desktop = ImageGrab.grab(bbox=box, all_screens=True)
    return cv2.cvtColor(np.asarray(desktop), cv2.COLOR_RGB2BGR)


class FrameSource:
    def __init__(self, mode, target):
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(mode, target), daemon=True)
        self.thread.start()

    def run(self, mode, target):
        camera = None
        try:
            if mode == DIRECT:
                camera = cv2.VideoCapture(target, cv2.CAP_DSHOW)
                if not camera.isOpened():
                    raise RuntimeError("摄像头打开失败。若其他软件正在预览，可切换到「读取现有预览」。")
            last_frame = time.monotonic()
            while not self.stop.is_set():
                if camera is None:
                    frame = read_preview(target)
                else:
                    ok, frame = camera.read()
                    if not ok:
                        if time.monotonic() - last_frame > 3:
                            raise RuntimeError("摄像头未返回画面，请检查连接后重试。")
                        self.stop.wait(0.05)
                        continue
                last_frame = time.monotonic()
                self.latest = (last_frame, frame)
                if camera is None:
                    self.stop.wait(0.12)
        except Exception as error:
            self.error = str(error)
        finally:
            if camera is not None:
                camera.release()


class DigitReader:
    def __init__(self):
        self.engine = None

    def read_frame(self, crop, mode, enhance, context, bounds=None, context_bounds=None):
        if bounds is None:
            bounds = (0, 0, crop.shape[1], crop.shape[0])
        left, top, right, bottom = bounds
        if context is not None and mode == SINGLE:
            original = cv2.cvtColor(crop[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
            panel = self.find_dark_panel(original)
            if panel is not None:
                reading = self.confirm_panel_number(panel)
                if reading:
                    return cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR), reading
        if context_bounds is not None and mode == SINGLE:
            coarse = suppress_coarse_grid(context, context_bounds)
            if coarse is not None:
                coarse, pitch = coarse
                ink = 255 - coarse if np.median(coarse) < 115 else coarse
                return cv2.cvtColor(coarse, cv2.COLOR_GRAY2BGR), self.read_coarse_number(ink, pitch)
        view, pitch = suppress_moire(crop, context) if context is not None else (crop, None)
        sx, sy = view.shape[1] / crop.shape[1], view.shape[0] / crop.shape[0]
        x1, y1 = round(left*sx), round(top*sy)
        x2, y2 = max(x1+1, round(right*sx)), max(y1+1, round(bottom*sy))
        window = (slice(y1, y2), slice(x1, x2))
        if pitch is None:
            roi = view[window]
            return roi, self.read(roi, mode, enhance)

        # Filtering with pixels outside the selection avoids repeating the
        # grid at the box edges. Crop back to the exact selection afterward.
        channels = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
        channels[:, :, 0] = cv2.GaussianBlur(channels[:, :, 0], (0, 0), max(0.5, 0.12*pitch))
        channels[:, :, 1:] = cv2.GaussianBlur(channels[:, :, 1:], (0, 0), max(0.5, 0.34*pitch))
        preview = cv2.cvtColor(channels[window], cv2.COLOR_YCrCb2BGR)
        if mode == SINGLE:
            return preview, self.read_screen_number(view, pitch, window)
        return preview, self.read(preview, mode, enhance)

    def initialize_engine(self):
        if self.engine is None:
            self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, print_verbose=False)
            self.engine.text_rec.postprocess_op = DigitDecoder(self.engine.text_rec.postprocess_op)

    def confirm_panel_number(self, panel):
        self.initialize_engine()
        ink = 255 - panel
        first = self.read_image(ink, SINGLE)
        if not first or first[0][1] < 0.85:
            return []
        _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        second = self.read_image(binary, SINGLE)
        if second and first[0][0] == second[0][0] and second[0][1] >= 0.80:
            return [(first[0][0], min(first[0][1], second[0][1]))]
        return []

    def read_screen_number(self, crop, pitch, window):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        variants = [
            (cv2.GaussianBlur(gray, (0, 0), max(0.5, smoothing*pitch))[window], pixels_per_period / pitch)
            for smoothing, pixels_per_period in ((0.11, 22), (0.16, 24), (0.22, 28))
        ]
        return self.agree_on_number(variants)

    def read_coarse_number(self, gray, pitch):
        middle = float(np.median(gray))
        gray = gray.astype(np.float32)
        magnification = 2 if pitch < 25 else 1
        variants = [
            (np.clip((gray-middle+offset)*5+255, 0, 255).astype(np.uint8), scale*magnification)
            for offset, scale in ((5, 2.0), (5, 2.4), (10, 1.6))
        ]
        return self.agree_on_number(variants)

    def agree_on_number(self, variants):
        self.initialize_engine()
        recognizer = self.engine.text_rec
        digits_only = recognizer.postprocess_op
        readings = {}
        recognizer.postprocess_op = digits_only.decoder
        try:
            for variant, scale in variants:
                height, width = variant.shape
                scale = min(1000 / max(height, width), scale)
                line = cv2.resize(variant, (max(1, round(width*scale)), max(1, round(height*scale))),
                                  interpolation=cv2.INTER_CUBIC)
                line = cv2.copyMakeBorder(line, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=int(np.median(line)))
                result, _ = self.engine(cv2.cvtColor(line, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
                if not result:
                    continue
                text, score = result[0]
                match = SCREEN_NUMBER.fullmatch(text.strip().translate(PUNCTUATION))
                if match and score >= 0.55:
                    number = match.group(1)
                    if NUMBER_FORMAT.fullmatch(number) and sum(c in DIGITS for c in number) <= MAX_DIGITS:
                        readings.setdefault(number, []).append(float(score))
        finally:
            recognizer.postprocess_op = digits_only
        if len(readings) == 1:
            number, scores = next(iter(readings.items()))
            if len(scores) >= 2:
                return [(number, min(scores))]
        return []

    def read(self, crop, mode, enhance):
        self.initialize_engine()
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        panel = self.find_dark_panel(gray) if mode == SINGLE else None
        if panel is not None:
            gray = panel
        result = self.read_variant(gray, mode, enhance, panel is not None)
        narrow = gray.shape[1] < 0.65 * gray.shape[0]
        if mode == SINGLE and (narrow or not result or result[0][1] < 0.75):
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            contrast = self.read_variant(gray, mode, not enhance, panel is not None)
            thresholded = self.read_variant(binary, mode, False, True)
            result = max((result, contrast, thresholded), key=lambda match: match[0][1] if match else 0)
        return result

    def read_variant(self, gray, mode, enhance, has_panel):
        if enhance:
            gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
        dark = np.median(gray) < 115
        if dark:
            gray = cv2.bitwise_not(gray)
        result = self.read_image(gray, mode)
        wide_dark_line = dark and gray.shape[1] >= 1.8 * gray.shape[0]
        if mode == SINGLE and (has_panel or wide_dark_line or not result or result[0][1] < 0.80):
            tight = self.trim_background(gray)
            if tight is not gray:
                tighter = self.read_image(tight, mode)
                if tighter and (not result or tighter[0][1] > result[0][1]):
                    result = tighter
        return result

    @staticmethod
    def find_dark_panel(gray):
        height, width = gray.shape
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if x == 0 or y == 0 or x + w == width or y + h == height:
                continue
            if min(w, h) < 10 or area < 0.005 * gray.size or area < 0.85 * w * h:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            margin = max(1, round(min(w, h) * 0.02))
            mask = cv2.erode(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
            panel = gray[y:y+h, x:x+w].copy()
            if np.median(panel) > 115:
                continue
            panel[mask[y:y+h, x:x+w] == 0] = 0
            return panel
        return None

    def read_image(self, gray, mode):
        height, width = gray.shape
        target_height = 64 if mode == SINGLE else 180
        scale = min(6.0, max(1.0, target_height / height), 1400 / max(width, height))
        if scale != 1.0:
            method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=method)
        image = cv2.copyMakeBorder(gray, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=int(np.median(gray)))
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        detected, _ = self.engine(image, use_det=(mode == MULTI), use_cls=False, text_score=MIN_DIGIT_SCORE)
        numbers = [parse_number(raw, float(score)) for *_, raw, score in (detected or [])]
        return [
            (number, score)
            for number, score in numbers
            if 1 <= sum(char in DIGITS for char in number) <= MAX_DIGITS and score >= MIN_DIGIT_SCORE
        ]

    @staticmethod
    def trim_background(gray):
        height, width = gray.shape
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        _, _, components, _ = cv2.connectedComponentsWithStats(ink)
        glyphs = []
        for x, y, w, h, area in components[1:]:
            if w >= 2 and h >= max(4, 0.14 * height) and area >= max(6, 0.003 * gray.size):
                if w < 0.95 * width or h < 0.95 * height:
                    glyphs.append((x, y, x + w, y + h))
        if not glyphs:
            return gray
        left, top, right, bottom = zip(*glyphs)
        bounds = (min(left), min(top), max(right), max(bottom))
        if bounds == (0, 0, width, height):
            return gray
        x1, y1, x2, y2 = bounds
        return gray[y1:y2, x1:x2]


class DigitDecoder:
    def __init__(self, decoder):
        self.decoder = decoder
        self.allowed = [0] + [decoder.dict[char] for char in NUMBER_CHARACTERS]

    def __call__(self, predictions, *args, **kwargs):
        # Keep the model's original scores and CTC blank class. Renormalizing
        # would make a weak digit look confident when a non-digit scored higher.
        masked = np.full_like(predictions, -1)
        masked[..., self.allowed] = predictions[..., self.allowed]
        return self.decoder(masked, *args, **kwargs)


class ReaderWindow:
    def __init__(self, root):
        self.root = root
        root.title("晶体管数字识别 · 纯数字版")
        root.geometry("1200x740")
        root.minsize(820, 570)
        root.configure(bg="#eef2f7")
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.source = None
        self.targets = {}
        self.frame = None
        self.frame_stamp = self.last_read = None
        self.frame_box = None
        self.roi = None
        self.drag = None
        self.preview_photo = self.crop_photo = None
        self.revision = 0
        self.paused = False
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.reader = DigitReader()
        self.mode = tk.StringVar(value=PREVIEW)
        self.target = tk.StringVar()
        self.ocr_mode = tk.StringVar(value=SINGLE)
        self.enhance = tk.BooleanVar(value=False)
        self.demoire = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="请选择画面来源。")
        self.numbers = tk.StringVar(value="—")
        self.detail = tk.StringVar(value="等待框选")
        self.build()
        self.refresh_targets()
        self.root.after(40, self.tick)

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", padding=(10, 6))
        style.configure("Action.TButton", foreground="white", background="#146766")
        style.map("Action.TButton", background=[("active", "#0e5554"), ("disabled", "#789896")])

        header = tk.Frame(self.root, bg="#12243a", padx=22, pady=13)
        header.pack(fill="x")
        tk.Label(header, text="晶体管数字识别", font=("Microsoft YaHei UI", 19, "bold"),
                 bg="#12243a", fg="white").pack(anchor="w")
        top = ttk.Frame(self.root, padding=(16, 10))
        top.pack(fill="x")
        self.source_modes = ttk.Combobox(
            top, textvariable=self.mode, values=(PREVIEW, DIRECT), width=20, state="readonly"
        )
        self.source_modes.pack(side="left", padx=(0, 8))
        self.source_modes.bind("<<ComboboxSelected>>", lambda _: self.refresh_targets())
        self.targets_box = ttk.Combobox(top, textvariable=self.target, state="readonly", width=32)
        self.targets_box.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.refresh_button = ttk.Button(top, text="刷新列表", command=self.refresh_targets)
        self.refresh_button.pack(side="left", padx=(0, 8))
        self.start_button = ttk.Button(top, text="打开画面", style="Action.TButton", command=self.toggle_source)
        self.start_button.pack(side="left")

        body = tk.Frame(self.root, bg="#eef2f7", padx=16)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg="#0a1523")
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.canvas = tk.Canvas(left, bg="#0a1523", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.roi_item = self.canvas.create_rectangle(0, 0, 0, 0, outline="#3cead0", width=2, state="hidden")
        self.canvas.bind("<Configure>", lambda _: self.draw_preview())
        self.canvas.bind("<ButtonPress-1>", self.begin_roi)
        self.canvas.bind("<B1-Motion>", self.move_roi)
        self.canvas.bind("<ButtonRelease-1>", self.finish_roi)

        right = tk.Frame(body, bg="white", width=320, padx=15, pady=12)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.label(right, "识别到的数字", 13, bold=True)
        self.number_font = font.Font(root=self.root, family="Microsoft YaHei UI", size=30, weight="bold")
        self.numbers.trace_add("write", self.fit_number_text)
        tk.Label(right, textvariable=self.numbers, font=self.number_font,
                 fg="#146766", bg="white", justify="left").pack(anchor="w")
        self.label(right, self.detail, 10, color="#46576c")
        ttk.Separator(right).pack(fill="x", pady=10)
        self.label(right, "对应识别区域", 11, bold=True)
        self.crop_view = tk.Label(right, bg="#0a1523", fg="white", text="等待视频画面")
        self.crop_view.pack(fill="both", expand=True, pady=(6, 10))

        settings = ttk.Frame(right)
        settings.pack(fill="x")
        line_modes = ttk.Combobox(settings, textvariable=self.ocr_mode, values=(SINGLE, MULTI), width=7, state="readonly")
        line_modes.pack(side="left")
        line_modes.bind("<<ComboboxSelected>>", lambda _: self.change_options())
        ttk.Checkbutton(settings, text="增强局部对比度", variable=self.enhance,
                        command=self.change_options).pack(side="left", padx=7)
        ttk.Checkbutton(right, text="抑制摩尔纹", variable=self.demoire,
                        command=self.change_options).pack(anchor="w", pady=(5, 0))
        buttons = ttk.Frame(right)
        buttons.pack(fill="x", pady=(9, 0))
        self.pause_button = ttk.Button(buttons, text="暂停核对", command=self.toggle_pause, state="disabled")
        self.pause_button.pack(side="left")
        ttk.Button(buttons, text="清除选区", command=self.clear_roi).pack(side="right")

        footer = ttk.Frame(self.root, padding=(17, 7))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status, wraplength=1040).pack(anchor="w")

    @staticmethod
    def label(parent, value, size, bold=False, color="#172a41"):
        options = {"textvariable": value} if isinstance(value, tk.Variable) else {"text": value}
        tk.Label(parent, **options, font=("Microsoft YaHei UI", size, "bold" if bold else "normal"),
                 fg=color, bg="white", justify="left", wraplength=286).pack(anchor="w")

    def fit_number_text(self, *_):
        lines = self.numbers.get().splitlines()
        for size in range(30, 7, -1):
            self.number_font.configure(size=size)
            if all(self.number_font.measure(line) <= 284 for line in lines):
                break

    def refresh_targets(self):
        previous = self.target.get()
        try:
            if self.mode.get() == DIRECT:
                self.targets = {f"{name}  [{i + 1}]": i for i, name in enumerate(FilterGraph().get_input_devices())}
            else:
                self.targets = visible_windows()
        except Exception as error:
            self.targets = {}
            self.status.set(f"列出画面来源失败：{error}")
        self.targets_box.configure(values=list(self.targets))
        if previous in self.targets:
            self.target.set(previous)
        elif self.mode.get() == DIRECT:
            default = next((name for name in self.targets if "4K USB Camera" in name), "")
            self.target.set(default or next(iter(self.targets), ""))
        else:
            self.target.set("")
        if self.source is None and self.targets:
            self.status.set("选择正在显示摄像头的窗口，并把它和本工具并排放置。" if self.mode.get() == PREVIEW
                            else "选择 USB 摄像头后，点击「打开画面」。")

    def toggle_source(self):
        if self.source is not None:
            self.source.stop.set()
            self.start_button.configure(state="disabled", text="正在关闭…")
            return
        target = self.targets.get(self.target.get())
        if target is None:
            self.status.set("请先从列表中选择画面来源。")
            return
        self.source = FrameSource(self.mode.get(), target)
        self.source_modes.configure(state="disabled")
        self.targets_box.configure(state="disabled")
        self.refresh_button.configure(state="disabled")
        self.start_button.configure(text="关闭画面")
        self.status.set("正在连接画面…")

    def draw_preview(self):
        if self.frame is None:
            self.frame_box = None
            self.preview_photo = None
            self.canvas.itemconfigure(self.image_item, image="")
        else:
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            h, w = self.frame.shape[:2]
            scale = min(cw / w, ch / h)
            dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
            x, y = (cw - dw) // 2, (ch - dh) // 2
            self.frame_box = (x, y, dw, dh)
            self.preview_photo = self.photo(self.frame, dw, dh)
            self.canvas.coords(self.image_item, x, y)
            self.canvas.itemconfigure(self.image_item, image=self.preview_photo)
        self.draw_roi()

    @staticmethod
    def photo(frame, width, height):
        method = cv2.INTER_AREA if width < frame.shape[1] else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (width, height), interpolation=method)
        return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))

    def draw_roi(self):
        self.canvas.itemconfigure(self.roi_item, state="hidden")
        if self.roi and self.frame_box:
            x, y, w, h = self.frame_box
            l, t, r, b = self.roi
            self.canvas.coords(self.roi_item, x + w*l, y + h*t, x + w*r, y + h*b)
            self.canvas.itemconfigure(self.roi_item, state="normal")

    def point(self, event):
        x, y, w, h = self.frame_box
        return (min(1, max(0, (event.x-x)/w)), min(1, max(0, (event.y-y)/h)))

    def begin_roi(self, event):
        if self.paused or not self.frame_box:
            return
        x, y, w, h = self.frame_box
        if x <= event.x <= x+w and y <= event.y <= y+h:
            self.clear_roi()
            self.drag = self.point(event)
            self.detail.set("正在框选…")

    def move_roi(self, event):
        if self.drag is None or not self.frame_box:
            return
        ax, ay = self.drag
        bx, by = self.point(event)
        self.roi = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        self.draw_roi()

    def finish_roi(self, event):
        if self.drag is None:
            return
        self.move_roi(event)
        self.drag = None
        x, y, w, h = self.crop_bounds()
        if min(w-x, h-y) < 8:
            self.clear_roi()
            self.status.set("选区太小，请拖动鼠标框住完整数字。")
            return
        self.status.set("正在识别。可暂停画面，核对右侧数字与对应区域。")
        self.detail.set("识别中…")

    def crop_bounds(self):
        h, w = self.frame.shape[:2]
        l, t, r, b = self.roi
        return round(l*w), round(t*h), round(r*w), round(b*h)

    def reset_result(self, message):
        self.revision += 1
        self.last_read = None
        self.crop_photo = None
        self.crop_view.configure(image="", text="等待识别区域")
        self.numbers.set("—")
        self.detail.set(message)

    def clear_roi(self):
        self.roi = self.drag = None
        self.reset_result("等待框选")
        self.draw_roi()

    def change_options(self):
        if self.roi:
            self.reset_result("识别中…")

    def toggle_pause(self):
        if self.frame is None:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="继续识别" if self.paused else "暂停核对")
        self.last_read = None
        self.status.set("已暂停，可核对当前画面。" if self.paused else "已恢复实时画面。")

    def complete_read(self, crop, result):
        h, w = crop.shape[:2]
        scale = min(286 / w, max(70, min(250, self.crop_view.winfo_height())) / h)
        self.crop_photo = self.photo(crop, max(1, round(w*scale)), max(1, round(h*scale)))
        self.crop_view.configure(image=self.crop_photo, text="")
        if not result:
            self.numbers.set("—")
            self.detail.set("未读到清楚的数字")
            return
        self.numbers.set("\n".join(digits for digits, _ in result))
        min_score = min(score for _, score in result)
        prefix = "读数不确定 · " if min_score < 0.75 else ""
        self.detail.set(f"{prefix}置信度 {min_score:.0%}")

    def tick(self):
        if self.source is not None:
            if not self.source.thread.is_alive():
                error = self.source.error
                self.source = self.frame = self.frame_stamp = None
                self.paused = False
                self.pause_button.configure(state="disabled", text="暂停核对")
                self.clear_roi()
                self.draw_preview()
                self.source_modes.configure(state="readonly")
                self.targets_box.configure(state="readonly")
                self.refresh_button.configure(state="normal")
                self.start_button.configure(state="normal", text="打开画面")
                self.status.set(error or "画面已关闭。")
            elif not self.paused and not self.source.stop.is_set() and self.source.latest:
                stamp, frame = self.source.latest
                if stamp != self.frame_stamp:
                    first_frame = self.frame is None
                    self.frame_stamp, self.frame = stamp, frame
                    self.draw_preview()
                    if first_frame:
                        h, w = frame.shape[:2]
                        self.pause_button.configure(state="normal")
                        self.status.set(f"画面已连接 · {w} × {h}。在左侧拖动鼠标，框住数字。")

        if self.future and self.future.done():
            future, revision = self.future, self.running_revision
            self.future = None
            if revision == self.revision:
                try:
                    self.complete_read(*future.result())
                except Exception as error:
                    self.detail.set(f"识别失败：{error}")
                    self.last_read = self.frame_stamp
        if (self.future is None and self.roi and self.drag is None and self.frame is not None
                and (self.last_read is None or self.frame_stamp - self.last_read >= 0.25)):
            left, top, right, bottom = self.crop_bounds()
            if min(right-left, bottom-top) >= 8:
                self.last_read = self.frame_stamp
                self.running_revision = self.revision
                context = None
                bounds = None
                context_bounds = None
                if self.demoire.get():
                    h, w = self.frame.shape[:2]
                    cw, ch = min(256, w), min(256, h)
                    x = min(w-cw, max(0, (left+right-cw)//2))
                    y = min(h-ch, max(0, (top+bottom-ch)//2))
                    context = self.frame[y:y+ch, x:x+cw].copy()
                    context_bounds = (left-x, top-y, right-x, bottom-y)
                    x0, y0 = max(0, left-26), max(0, top-26)
                    crop = self.frame[y0:bottom+26, x0:right+26].copy()
                    bounds = (left-x0, top-y0, right-x0, bottom-y0)
                else:
                    crop = self.frame[top:bottom, left:right].copy()
                self.future = self.pool.submit(
                    self.reader.read_frame, crop, self.ocr_mode.get(), self.enhance.get(), context, bounds, context_bounds
                )
        self.root.after(40, self.tick)

    def close(self):
        if self.source is not None:
            self.source.stop.set()
            self.source.thread.join(timeout=0.4)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    USER32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    window = tk.Tk()
    ReaderWindow(window)
    window.mainloop()
