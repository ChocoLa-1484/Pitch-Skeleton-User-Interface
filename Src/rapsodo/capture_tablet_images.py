
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import os
from Src.paths import RAPSODO_DATA_DIR
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QMutex, QThread, QWaitCondition, pyqtSignal

from Src.rapsodo.rapsodo_source import (REFERENCE_SIZE, VELOCITY_UNITS,
                                        ScreenChangeGate, ScreenReadings, device_index,
                                        find_screen_rect, reference_frame, same_pitch, same_rect,
                                        screen_problem)
from Src.rapsodo.RapsodoMetricsOCRV2.config import CM_PER_INCH, KPH_PER_MPH


def in_metric(pitch, velocity_unit):
    """The pitch ({field: value} as the screen shows it) in km/h and cm: the program's units
    (the 2D tab, replay and compare show km/h)."""
    if velocity_unit != "mph":
        return dict(pitch)
    pitch = dict(pitch)
    if pitch.get("velocity_mph") is not None:
        pitch["velocity_mph"] = round(pitch["velocity_mph"] * KPH_PER_MPH, 1)
    for field in ("v_break_in", "h_break_in"):
        if pitch.get(field) is not None:
            pitch[field] = round(pitch[field] * CM_PER_INCH, 1)
    return pitch


WINDOW_NAME = "Tablet Capture"
ROOT_DIR = Path(__file__).resolve().parent
OCR_DIR = ROOT_DIR / "RapsodoMetricsOCRV2"

if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))


def parse_source(value: str):
    if value.isdigit():
        return int(value)
    return value


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def clamp_roi(roi, width, height):
    x, y, w, h = roi
    x = max(0, min(int(x), width - 1))
    y = max(0, min(int(y), height - 1))
    w = max(1, min(int(w), width - x))
    h = max(1, min(int(h), height - y))
    return x, y, w, h


def parse_roi(roi_text: str):
    parts = [p.strip() for p in str(roi_text).split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be 'x,y,w,h'")
    try:
        x, y, w, h = (int(v) for v in parts)
    except ValueError as exc:
        raise ValueError("ROI must be integer values: 'x,y,w,h'") from exc
    return x, y, w, h


def draw_hud(frame, roi, save_count, auto_enabled, frame_idx):
    vis = frame.copy()
    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    hud = [
        "Fixed ROI mode",
        "s: queue save | a: toggle auto save | q: quit",
        f"Saved: {save_count} | Auto: {'ON' if auto_enabled else 'OFF'} | Frame: {frame_idx}",
    ]

    y0 = 24
    for text in hud:
        cv2.putText(vis, text, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 220, 30), 2, cv2.LINE_AA)
        y0 += 24

    return vis


def select_roi_from_frame(frame, window_name="Select ROI", show_crosshair=True, from_center=False):
    x, y, w, h = cv2.selectROI(window_name, frame, show_crosshair, from_center)
    cv2.destroyWindow(window_name)
    if w <= 0 or h <= 0:
        return None
    fh, fw = frame.shape[:2]
    return clamp_roi((x, y, w, h), fw, fh)


class TabletImageCaptureThread(QThread):
    image_saved = pyqtSignal(str)
    roi_frame_ready = pyqtSignal(object)
    ocr_data_ready = pyqtSignal(dict)
    error = pyqtSignal(str)
    # What the 2D tab shows under the source menu: why there is no image or no numbers ("" = fine).
    status = pyqtSignal(str)

    def __init__(
        self,
        output_dir,
        prefix="tablet",
        queue_size=256,
        jpeg_quality=98,
        save_ext="jpg",
        enable_ocr=False,
        ocr_json_output=None,
        ocr_player="1",
        ocr_sample_every_n_frames=15,
        velocity_unit="kph",
        parent=None,
    ):
        super().__init__(parent)
        self.output_dir = ensure_dir(output_dir)
        self.prefix = prefix
        self.queue_size = max(1, int(queue_size))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.save_ext = str(save_ext).lower().lstrip(".")
        if self.save_ext not in ("jpg", "jpeg", "png"):
            self.save_ext = "jpg"

        self._mutex = QMutex()
        self._wait_cond = QWaitCondition()
        self._queue = deque()
        self._running = True
        self._save_index = 0

        self.enable_ocr = bool(enable_ocr)
        self.ocr_json_output = ocr_json_output
        self.ocr_player = str(ocr_player)
        self.ocr_sample_every_n_frames = max(1, int(ocr_sample_every_n_frames))
        if velocity_unit not in VELOCITY_UNITS:
            raise ValueError(f"velocity unit must be one of {VELOCITY_UNITS}, got {velocity_unit!r}")
        self._velocity_unit = velocity_unit  # what the Rapsodo screen shows, see set_velocity_unit
        self._gate_restart = False

        self._ocr_inited = False
        self._ocr_config = None
        self._session_manager = None
        self._writer = None
        self._ocr_process = None  # OcrProcess: the OCR runs in a process of its own
        self._ocr_lock = threading.Lock()
        self._ocr_job = None  # the thread waiting for the OCR process's answer
        self._ocr_pending = None  # (screen, frame_index, screen_number) to read after that
        # The screen being read until its readings agree on a pitch (ScreenReadings), and its
        # number: a reading of an earlier screen, which changed while it was read, is dropped.
        self._readings = None
        self._screen_number = 0
        self._more_wanted = False  # the capture loop sends the next settled sample to read
        self._recorded = []  # the pitches written in this session ({field: value}, km/h)
        # (screen number, entry id, index in _recorded) of the last pitch written.
        self._last_written = None
        # A unit change while the screen still shows the pitch just written (in the wrong unit):
        # that entry, corrected by the first screen read after the change (see _feed_gate).
        self._unit_fix = None
        self._replace = None  # (screen number, entry) the pitch read from that screen replaces
        self._first_after_restart = False  # capture thread: the gate was just reset

        self._source = None
        self._source_name = None  # the device's name: its index is looked up again on reopening
        self._source_cap = None
        self._source_roi = None
        self._source_every_n_frames = 1
        self._source_width = 1920
        self._source_height = 1080
        self._source_frame_index = 0

        self._status = None
        self._ocr_status = "OCR 載入中…" if self.enable_ocr else ""
        self._ocr_thread = None
        self._open_failed = False
        self._read_failures = 0
        self._screen_rect = None  # the Rapsodo screen in the captured image (x, y, w, h)
        self._source_changed = False  # configure_source: the worker reopens the source
        self._gate = None  # ScreenChangeGate over the OCR fields, made with the OCR reader

    def submit(self, frame, roi, frame_index=None):
        if frame is None or roi is None:
            return False

        h, w = frame.shape[:2]
        rois = self._normalize_rois(roi, w, h)
        if not rois:
            return False
        if frame_index is None:
            frame_index = -1
        else:
            try:
                frame_index = int(frame_index)
            except (TypeError, ValueError):
                frame_index = -1

        self._mutex.lock()
        try:
            if not self._running:
                return False
            if len(self._queue) >= self.queue_size:
                self._queue.popleft()
            self._queue.append((frame.copy(), rois, frame_index))
            self._wait_cond.wakeOne()
            return True
        finally:
            self._mutex.unlock()

    def set_velocity_unit(self, unit):
        """The velocity unit the Rapsodo screen shows ("kph" or "mph"); safe while running.
        The screen is read in it and the numbers given in km/h (see in_metric)."""
        if unit not in VELOCITY_UNITS:
            raise ValueError(f"velocity unit must be one of {VELOCITY_UNITS}, got {unit!r}")
        with self._ocr_lock:
            if unit == self._velocity_unit:
                return
            self._velocity_unit = unit
            # The pitch written from the screen shown now was in the other unit: the screen,
            # read again in this unit, replaces it instead of being written as a new pitch.
            last = self._last_written
            if last is not None and last[0] == self._screen_number:
                self._unit_fix = last
            # Readings taken (or being taken) in the other unit are dropped, and the gate starts
            # over: the screen shown now is read again, in this unit.
            self._readings = None
            self._screen_number += 1
            self._more_wanted = False
            self._gate_restart = True

    def configure_source(self, source, roi, capture_every_n_frames=15, width=1920, height=1080,
                         device_name=None):
        """Read from this source (None: read nothing). Safe while running: the worker, which may
        be reading the old source right now, closes it and opens the new one. With device_name,
        a device index is looked up again by that name whenever the device is (re)opened."""
        self._mutex.lock()
        try:
            self._source = None if source is None else parse_source(str(source))
            self._source_name = device_name
            self._source_roi = tuple(roi) if roi is not None else None
            self._source_every_n_frames = max(1, int(capture_every_n_frames))
            self._source_width = int(width)
            self._source_height = int(height)
            self._source_changed = True
            self._wait_cond.wakeAll()
        finally:
            self._mutex.unlock()

    def poll_source_once(self):
        if self._source is None or self._source_roi is None:
            return False
        if not self._ensure_source_opened():
            return False

        ok, frame = self._source_cap.read()
        if not ok or frame is None:
            return False

        self._source_frame_index += 1
        if self._source_frame_index % self._source_every_n_frames != 0:
            return False

        h, w = frame.shape[:2]
        rois = self._normalize_rois(self._source_roi, w, h, scale_from_source_config=True)
        if not rois:
            return False

        return self.submit(frame, rois, frame_index=self._source_frame_index)

    def select_source_roi(
        self,
        window_name="Select ROI",
        show_crosshair=True,
        from_center=False,
        max_read_tries=30,
        return_frame=False,
    ):
        """Open a source frame for manual ROI selection and return the ROI.

        If return_frame is True, also return the source frame used for selection.
        """
        self._mutex.lock()
        try:
            source = self._source
            width = self._source_width
            height = self._source_height
        finally:
            self._mutex.unlock()

        if source is None:
            self.error.emit("source is not configured")
            return None

        cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        if not cap.isOpened():
            self.error.emit(f"source open failed: {source}")
            return None

        ok = False
        frame = None
        try:
            for _ in range(max(1, int(max_read_tries))):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
        finally:
            cap.release()

        if not ok or frame is None:
            self.error.emit("failed to read frame for ROI selection")
            return None

        try:
            x, y, w, h = cv2.selectROI(window_name, frame, show_crosshair, from_center)
            cv2.destroyWindow(window_name)
        except Exception as exc:
            self.error.emit(f"ROI selection failed: {exc}")
            return None

        if w <= 0 or h <= 0:
            return None

        fh, fw = frame.shape[:2]
        roi = clamp_roi((x, y, w, h), fw, fh)
        if return_frame:
            return roi, frame.copy()
        return roi

    def stop(self):
        self._mutex.lock()
        try:
            self._running = False
            self._wait_cond.wakeAll()
        finally:
            self._mutex.unlock()
        self.wait()
        self._release_source()

    def run(self):
        if self.enable_ocr:
            # EasyOCR takes seconds to load (minutes the first time, to download its models):
            # the crops are shown meanwhile.
            from Src.rapsodo.ocr_process import OcrProcess
            self._ocr_process = OcrProcess()
            self._ocr_thread = threading.Thread(target=self._init_ocr_pipeline, daemon=True)
            self._ocr_thread.start()

        while True:
            self._mutex.lock()
            try:
                has_queued_frame = len(self._queue) > 0
                if has_queued_frame:
                    frame, rois, frame_index = self._queue.popleft()
                else:
                    frame = None
                    rois = None
                    frame_index = -1

                running = self._running
                source = self._source
                source_roi = self._source_roi
                source_every_n_frames = self._source_every_n_frames
                source_changed, self._source_changed = self._source_changed, False
            finally:
                self._mutex.unlock()

            if source_changed:
                self._release_source()
                self._source_frame_index = 0
                self._screen_rect = None
                self._open_failed = False
                self._read_failures = 0
                if self._gate is not None:
                    self._gate.reset()
                self._forget_screen()

            if not has_queued_frame:
                if not running:
                    self._shutdown_ocr_pipeline()
                    return

                if source is None or source_roi is None:
                    self._set_status("")
                    self._idle(200)
                    continue

                if not self._ensure_source_opened():
                    self._idle(2000)  # unplugged or in use: try again later, quietly
                    continue

                ok, source_frame = self._source_cap.read()
                if not ok or source_frame is None:
                    self._set_status("擷取卡沒有傳來畫面。")
                    self._read_failures += 1
                    if self._read_failures >= 40:  # about 2 s: unplugged? open it again
                        self._read_failures = 0
                        self._release_source()
                    self.msleep(50)
                    continue
                self._read_failures = 0

                self._source_frame_index += 1
                source_frame_index = self._source_frame_index
                if source_frame_index % source_every_n_frames != 0:
                    continue

                screen_rect = self._locate_screen(source_frame)
                problem = screen_problem(screen_rect)
                if problem:
                    self._set_status(problem)
                    continue
                self._set_status(self._ocr_status)
                # The screen redrawn where the crops and OCR fields were measured: the crops
                # come out the same size whatever the iPad and the capture card.
                screen = reference_frame(source_frame, screen_rect)
                auto_rois = self._normalize_rois(source_roi, *REFERENCE_SIZE)
                if not auto_rois:
                    continue
                self._process_capture_frame(screen, auto_rois, source_frame_index, process_ocr=False)
                if self._ocr_inited and self._gate is not None:
                    self._feed_gate(screen, source_frame_index)
                continue

            self._process_capture_frame(frame, rois, frame_index, process_ocr=True)

    def _idle(self, ms):
        """Sleep, but wake up at once for stop() or configure_source()."""
        self._mutex.lock()
        try:
            if self._running and not self._source_changed:
                self._wait_cond.wait(self._mutex, ms)
        finally:
            self._mutex.unlock()

    def _set_status(self, text):
        if text != self._status:
            self._status = text
            self.status.emit(text)

    def _locate_screen(self, frame):
        """The Rapsodo screen in this frame; small detection noise keeps the previous one so the
        crops do not jitter."""
        rect = find_screen_rect(frame)
        h, w = frame.shape[:2]
        if rect is not None and not same_rect(rect, self._screen_rect, (w, h)):
            self._screen_rect = rect
        elif rect is None:
            self._screen_rect = None
        return self._screen_rect

    def _process_capture_frame(self, frame, rois, frame_index, process_ocr=True):
        if rois is None:
            return

        total_rois = len(rois)
        for idx, roi in enumerate(rois):
            file_suffix = None if total_rois == 1 else idx
            # ok, path_or_err = self._save_crop(frame, roi, roi_index=file_suffix)
            # if ok:
            #     # self.image_saved.emit(path_or_err)
            x, y, w, h = roi
            roi_crop = frame[y:y + h, x:x + w]
            if roi_crop.size > 0:
                if total_rois == 1:
                    self.roi_frame_ready.emit(roi_crop.copy())
                else:
                    self.roi_frame_ready.emit({
                        "roi_index": idx,
                        "roi": roi,
                        "frame": roi_crop.copy(),
                        "ball_center": self.find_ball_center(roi_crop),
                    })

        if process_ocr and self._ocr_inited and frame_index >= 0 and frame_index % self.ocr_sample_every_n_frames == 0:
            self._request_ocr(frame, frame_index)

    def _save_crop(self, frame, roi, roi_index=None):
        x, y, w, h = roi
        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            return False, "empty crop"

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        roi_tag = "" if roi_index is None else f"_r{int(roi_index)}"
        file_name = f"{self.prefix}{roi_tag}_{ts}_{self._save_index:06d}.{self.save_ext}"
        self._save_index += 1
        out_path = os.path.join(self.output_dir, file_name)

        if self.save_ext == "png":
            ok = cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        else:
            ok = cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return False, f"save failed: {out_path}"
        return True, out_path

    def _scale_roi_to_frame(self, roi, width, height):
        """Scale ROI from configured source resolution to current frame size."""
        if roi is None or len(roi) != 4:
            return roi

        ref_w = float(self._source_width) if self._source_width else 0.0
        ref_h = float(self._source_height) if self._source_height else 0.0
        if ref_w <= 0.0 or ref_h <= 0.0:
            return roi

        # No scaling needed if source size matches configured reference.
        if int(ref_w) == int(width) and int(ref_h) == int(height):
            return roi

        x, y, w, h = roi
        sx = float(width) / ref_w
        sy = float(height) / ref_h
        return (
            int(round(float(x) * sx)),
            int(round(float(y) * sy)),
            int(round(float(w) * sx)),
            int(round(float(h) * sy)),
        )

    def _normalize_rois(self, roi, width, height, scale_from_source_config=False):
        if roi is None:
            return []

        if isinstance(roi, (tuple, list)) and len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
            if scale_from_source_config:
                roi = self._scale_roi_to_frame(roi, width, height)
            return [clamp_roi(roi, width, height)]

        normalized = []
        if isinstance(roi, (tuple, list)):
            for item in roi:
                if not isinstance(item, (tuple, list)) or len(item) != 4:
                    continue
                if not all(isinstance(v, (int, float)) for v in item):
                    continue
                if scale_from_source_config:
                    item = self._scale_roi_to_frame(item, width, height)
                normalized.append(clamp_roi(item, width, height))
        return normalized

    def _init_ocr_pipeline(self):
        try:
            import Src.rapsodo.RapsodoMetricsOCRV2.config as ocr_config
            from Src.rapsodo.RapsodoMetricsOCRV2.core.data_writer import DataWriter
            from Src.rapsodo.RapsodoMetricsOCRV2.core.session_manager import SessionManager

            self._ocr_process.start()  # Tesseract and EasyOCR, in the OCR process

            self._ocr_config = ocr_config
            output_json = self.ocr_json_output or ocr_config.OUTPUT_JSON_PITCHING

            self._session_manager = SessionManager()
            session_id = self._session_manager.start_session("pitching", self.ocr_player, json_path=str(output_json))

            # The numbers are written in km/h and cm (in_metric), whatever the screen shows.
            self._writer = DataWriter(str(output_json), "pitching", session_id,
                                      velocity_source_unit="kph", break_source_unit="cm")
            self._writer.set_player(self.ocr_player)
            self._gate = ScreenChangeGate(list(ocr_config.PITCHING_ROI.values()))
            self._ocr_status = ""
            self._ocr_inited = True
        except Exception as exc:
            self._ocr_inited = False
            if self._running:  # not while stopping: closing the OCR process ends a load
                self._ocr_status = f"OCR 無法使用：{exc}"
                self.error.emit(f"OCR init failed: {exc}")

    def _shutdown_ocr_pipeline(self):
        with self._ocr_lock:
            self._ocr_pending = None
            job = self._ocr_job
        if job is not None:
            job.join(timeout=10)  # the read in progress: its numbers are still saved
        if self._ocr_process is not None:
            self._ocr_process.close()  # also ends one still loading EasyOCR
        if self._ocr_thread is not None:
            self._ocr_thread.join(timeout=10)
            self._ocr_thread = None
        if self._session_manager is not None:
            try:
                self._session_manager.end_session()
            except Exception:
                pass
        self._session_manager = None
        self._writer = None
        self._ocr_process = None
        self._ocr_inited = False

    def _feed_gate(self, screen, frame_index):
        """One settled sample of the screen: read it when it shows new numbers, or again when
        the readings of the screen shown so far do not agree yet."""
        with self._ocr_lock:
            restart, self._gate_restart = self._gate_restart, False
        if restart:
            self._gate.reset()
            self._first_after_restart = True
        if self._gate.update(screen):
            first, self._first_after_restart = self._first_after_restart, False
            self._forget_screen()  # new numbers: a new screen to read
            with self._ocr_lock:
                # The first screen read after a unit change is the one shown at the change.
                fix, self._unit_fix = self._unit_fix, None
                self._replace = (self._screen_number, fix) if first and fix else None
            self._request_ocr(screen, frame_index)
        elif self._gate.settled:
            with self._ocr_lock:
                again, self._more_wanted = self._more_wanted, False
            if again:
                self._request_ocr(screen, frame_index)

    def _forget_screen(self):
        """The screen changed: the readings of the last one (also one being taken) are dropped."""
        with self._ocr_lock:
            self._screen_number += 1
            self._readings = None
            self._more_wanted = False

    def _request_ocr(self, screen, frame_index):
        """Read this screen in the OCR process while the capture goes on. During a read only the
        newest screen waits for its turn."""
        with self._ocr_lock:
            request = (screen, frame_index, self._screen_number)
            if self._ocr_job is not None:
                self._ocr_pending = request
                return
            self._ocr_job = threading.Thread(target=self._run_ocr_jobs, args=request, daemon=True)
            self._ocr_job.start()

    def _run_ocr_jobs(self, screen, frame_index, screen_number):
        while True:
            self._process_ocr_frame(screen, frame_index, screen_number)
            with self._ocr_lock:
                if self._ocr_pending is None or not self._running:
                    self._ocr_job = None
                    return
                (screen, frame_index, screen_number), self._ocr_pending = self._ocr_pending, None

    def _build_ocr_base(self, frame):
        return cv2.resize(
            frame,
            (self._ocr_config.SCREEN_WARP_WIDTH, self._ocr_config.SCREEN_WARP_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

    def _ensure_source_opened(self):
        if self._source_cap is not None and self._source_cap.isOpened():
            return True

        if isinstance(self._source, int) and self._source_name:
            index = device_index(self._source_name)
            if index is None:
                self._set_status("擷取卡沒有接上。")
                return False
            self._source = index
        if isinstance(self._source, int):
            # The device list (pygrabber) is in DirectShow order: open by the same index.
            self._source_cap = cv2.VideoCapture(self._source, cv2.CAP_DSHOW)
        else:
            self._source_cap = cv2.VideoCapture(self._source)
        if not self._source_cap.isOpened():
            if not self._open_failed:
                self.error.emit(f"source open failed: {self._source}")
            self._open_failed = True
            self._set_status("無法開啟擷取卡（沒接上，或被其他程式使用中）。")
            self._source_cap = None
            return False
        self._open_failed = False

        if isinstance(self._source, int):
            self._source_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._source_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._source_width)
            self._source_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._source_height)
        return True

    def _release_source(self):
        if self._source_cap is None:
            return
        try:
            self._source_cap.release()
        except Exception:
            pass
        self._source_cap = None

    def _process_ocr_frame(self, frame, frame_index, screen_number):
        """Read one sample of the screen; once the screen's readings agree on a pitch that was
        not written yet, write it and hand it to the 2D tab."""
        try:
            with self._ocr_lock:
                unit = self._velocity_unit
            screen_crop = self._build_ocr_base(frame)
            metrics = self._ocr_process.read(screen_crop, frame_index=frame_index, velocity_unit=unit)
            with self._ocr_lock:
                if screen_number != self._screen_number or unit != self._velocity_unit:
                    return  # the screen (or its unit) changed while it was read
                if self._readings is None:
                    self._readings = ScreenReadings()
                self._readings.add(metrics)
                if not self._readings.done:
                    self._more_wanted = True  # read the next settled sample too
                    return
                pitch, self._readings = self._readings.pitch(), None
            if pitch is None:
                return  # no velocity read twice alike: a screen being redrawn, no pitch
            pitch = in_metric(pitch, unit)
            with self._ocr_lock:
                replace = None
                if self._replace is not None and self._replace[0] == screen_number:
                    replace, self._replace = self._replace[1], None
            from Src.rapsodo.RapsodoMetricsOCRV2.modes.pitching import PitchMetrics
            player = self._session_manager.current_player
            if replace is not None:
                # The same screen read again in the right unit: correct its entry.
                _, entry_id, index = replace
                self._recorded[index] = pitch
                entry_id = self._writer.replace_entry(entry_id, player, PitchMetrics(**pitch))
            else:
                # Rapsodo shows an earlier pitch again when it is tapped in its list.
                if any(same_pitch(pitch, earlier) for earlier in self._recorded):
                    return
                index = len(self._recorded)
                self._recorded.append(pitch)
                entry_id = self._writer.write_entry(player, PitchMetrics(**pitch))
            with self._ocr_lock:
                self._last_written = (screen_number, entry_id, index)
            payload = {
                "entry_id": entry_id,
                "frame_index": frame_index,
                "velocity_mph": pitch["velocity_mph"],  # km/h, as the 2D tab shows it
                "total_spin_rpm": pitch["total_spin_rpm"],
                "spin_direction": pitch["spin_direction"],
                "spin_efficiency_pct": pitch["spin_efficiency_pct"],
                "vB": pitch["v_break_in"],
                "hB": pitch["h_break_in"],
            }
            self.ocr_data_ready.emit(payload)
        except Exception as exc:
            self.error.emit(f"OCR process failed: {exc}")

    @staticmethod
    def find_ball_center(roi_frame):
        if roi_frame is None:
            return None

        # 1. 轉換到 HSV 空間，方便過濾顏色
        hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        
        # 2. 定義「白色」的範圍 (球體通常是亮度最高的部分)
        # 低飽和度 (S), 高亮度 (V) 是白色的特徵
        lower_white = np.array([0, 0, 200])   # 亮度高於 200
        upper_white = np.array([180, 50, 255]) # 飽和度低於 50
        
        mask = cv2.inRange(hsv, lower_white, upper_white)
        
        # 3. 去除雜訊 (侵蝕與膨脹)
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 4. 尋找輪廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_center = None
        max_circularity = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 50: # 過濾太小的雜訊
                continue
                
            # 計算圓形度 (Circularity) = 4 * PI * Area / Perimeter^2
            # 愈接近 1 代表愈像圓形
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0: continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity > 0.6: # 如果這個輪廓夠圓
                # 計算質心 (Centroid)
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    
                    # 在此應用中，通常我們要找的是「最上方」或「最新」的球
                    # 這裡我們先回傳圓形度最高的一個
                    if circularity > max_circularity:
                        max_circularity = circularity
                        best_center = (cX, cY)

        return best_center


def main():
    parser = argparse.ArgumentParser(description="Capture tablet screen crops from camera/video in background thread.")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0/1) or video path.")
    parser.add_argument("--output-dir", default=str(RAPSODO_DATA_DIR), help="Directory to save crops.")
    parser.add_argument("--prefix", default="tablet", help="Saved file name prefix.")
    parser.add_argument("--auto-every", type=int, default=30, help="Auto-save every N frames when auto mode is enabled.")
    parser.add_argument("--width", type=int, default=1920, help="Requested capture width for camera source.")
    parser.add_argument("--height", type=int, default=1080, help="Requested capture height for camera source.")
    parser.add_argument("--jpeg-quality", type=int, default=98, help="JPEG quality (1-100).")
    parser.add_argument("--save-ext", default="jpg", choices=["jpg", "jpeg", "png"], help="Output image format.")
    parser.add_argument("--roi", default="868,536,146,97", help="Fixed ROI as x,y,w,h")
    parser.add_argument("--detect-roi", default="", help="Ball-detection ROI as x,y,w,h. If empty, use --roi.")
    parser.add_argument("--select-roi", action="store_true", help="Interactively select ROI on startup.")
    parser.add_argument("--window-normal", action="store_true", help="Use resizable window. Default uses autosize to avoid misleading scaling.")
    args = parser.parse_args()

    source = parse_source(str(args.source))
    cap = cv2.VideoCapture(source)

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Source opened: {actual_w}x{actual_h}, FPS={actual_fps:.2f}")

    if args.select_roi:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            print("[ERROR] Failed to read first frame for ROI selection.")
            cap.release()
            return
        selected_roi = select_roi_from_frame(first_frame, window_name="Select ROI")
        if selected_roi is None:
            print("[INFO] ROI selection cancelled.")
            cap.release()
            return
        configured_roi = selected_roi
        print(f"[INFO] Selected ROI: {configured_roi}")
    else:
        try:
            configured_roi = parse_roi(args.roi)
        except ValueError as exc:
            print(f"[ERROR] Invalid --roi: {exc}")
            cap.release()
            return

    if args.detect_roi:
        try:
            detect_roi = parse_roi(args.detect_roi)
        except ValueError as exc:
            print(f"[ERROR] Invalid --detect-roi: {exc}")
            cap.release()
            return
    else:
        detect_roi = configured_roi

    worker = TabletImageCaptureThread(
        args.output_dir,
        prefix=args.prefix,
        jpeg_quality=args.jpeg_quality,
        save_ext=args.save_ext,
    )
    state = {
        "roi": configured_roi,
        "detect_roi": detect_roi,
        "save_count": 0,
        "frame_idx": 0,
        "auto_enabled": False,
        "ball_center": None,
    }

    def on_saved(path):
        state["save_count"] += 1
        print(f"[SAVED] {path}")

    def on_error(msg):
        print(f"[WARN] {msg}")

    worker.image_saved.connect(on_saved)
    worker.error.connect(on_error)
    worker.start()

    window_mode = cv2.WINDOW_NORMAL if args.window_normal else cv2.WINDOW_AUTOSIZE
    cv2.namedWindow(WINDOW_NAME, window_mode)

    auto_every = max(1, int(args.auto_every))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[INFO] End of stream or failed to read frame.")
                break

            state["frame_idx"] += 1
            h, w = frame.shape[:2]

            state["roi"] = clamp_roi(state["roi"], w, h)
            state["detect_roi"] = clamp_roi(state["detect_roi"], w, h)
            rx, ry, rw, rh = state["roi"]
            dx, dy, dw, dh = state["detect_roi"]

            roi_crop = frame[dy:dy + dh, dx:dx + dw]
            roi_center = TabletImageCaptureThread.find_ball_center(roi_crop)
            if roi_center is not None:
                cx, cy = roi_center
                state["ball_center"] = (dx + cx, dy + cy)
            else:
                state["ball_center"] = None

            if state["auto_enabled"] and state["frame_idx"] % auto_every == 0:
                worker.submit(frame, state["roi"])

            vis = draw_hud(frame, state["roi"], state["save_count"], state["auto_enabled"], state["frame_idx"])
            cv2.rectangle(vis, (dx, dy), (dx + dw, dy + dh), (255, 180, 0), 2)

            if state["ball_center"] is not None:
                cx, cy = state["ball_center"]
                cv2.circle(vis, (int(cx), int(cy)), 7, (0, 0, 255), -1)
                cv2.circle(vis, (int(cx), int(cy)), 12, (255, 255, 255), 2)
                center_text = f"Ball center: ({int(cx)}, {int(cy)})"
            else:
                center_text = "Ball center: N/A"
            cv2.putText(vis, center_text, (10, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 220, 220), 2, cv2.LINE_AA)
            cv2.putText(vis, f"Detect ROI: ({dx},{dy},{dw},{dh})", (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                state["auto_enabled"] = not state["auto_enabled"]
            if key == ord("s"):
                rx, ry, rw, rh = state["roi"]
                print(f"[INFO] Queue save ROI: {rw}x{rh}")
                worker.submit(frame, state["roi"])
    finally:
        cap.release()
        cv2.destroyAllWindows()
        worker.stop()
        print(f"[DONE] Total saved: {state['save_count']} | Output: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
