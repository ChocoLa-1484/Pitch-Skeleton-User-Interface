"""Manual (button) recording at the full camera rate, without a length limit.

The capture thread keeps every raw Bayer pair, about 0.75 GB per second at 180 fps. Kept in
memory, a recording had to stop after 15 seconds. Here a background thread moves the frames
to two raw files next to the videos while recording. After the stop it encodes them to mp4
(progress in percent) and deletes the raw files.

The recording stops by itself, keeping what it has, only when the disk is nearly full or
cannot keep up (frames pile up in memory); `problem` then says why. Room for the videos is
left on the disk, so what was kept can still be written.
"""
import os
import shutil
import threading
import time

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from Src.cameras.video_threads import normalize_fps, write_videos

SPOOL_SUFFIX = ".frames"
MIN_FREE_BYTES = 3 * 1024 ** 3  # needed to start (the videos need room too)
# Kept free while recording: the raw frames stop here, so the videos can still be written.
RESERVE_BYTES = MIN_FREE_BYTES // 2
# Pairs waiting in memory for the disk: about 3.7 GB of 1080p pairs, 5 seconds at 180 fps.
MAX_BACKLOG_FRAMES = 900


def _existing_folder(folder):
    """The folder, or its nearest parent that exists (a recording's folder may not yet)."""
    folder = os.path.abspath(folder or ".")
    while not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return folder


def free_bytes(folder):
    return shutil.disk_usage(_existing_folder(folder)).free


def free_space_problem(folder, needed=MIN_FREE_BYTES):
    """Why a recording cannot be kept in this folder ("" when it can)."""
    try:
        free = free_bytes(folder)
    except OSError as exc:
        return f"無法讀取磁碟空間：{exc}"
    if free < needed:
        return f"磁碟剩餘空間不足（{free / 1024 ** 3:.1f} GB），請清出空間後再錄影。"
    return ""


def remove_leftover_spools(folders):
    """Delete raw frame files a crash or power cut left behind (they hold no video yet and
    cannot be made into one). Files still open in a running recording cannot be deleted on
    Windows and are skipped. Returns (files deleted, bytes freed)."""
    removed, freed = 0, 0
    for root in folders:
        for folder, _, names in os.walk(root):
            for name in names:
                if not name.endswith(".mp4" + SPOOL_SUFFIX):
                    continue
                path = os.path.join(folder, name)
                try:
                    size = os.path.getsize(path)
                    os.remove(path)
                except OSError:
                    continue
                removed += 1
                freed += size
    if removed:
        print(f"[Record] 已刪除 {removed} 個未完成錄影的暫存檔（{freed / 1024 ** 3:.1f} GB）")
    return removed, freed


def _read_frames(path, shape, dtype, count):
    size = int(np.prod(shape))
    with open(path, "rb") as spool:
        for _ in range(count):
            frame = np.fromfile(spool, dtype=dtype, count=size)
            if frame.size < size:
                return
            yield frame.reshape(shape)


class ManualRecorder(QThread):
    """One manual recording, from its first frame until its videos are written.

    Created by Camera.startRecording, which connects the caller's slots before starting it;
    Camera.stop_recording ends the recording (end). Connect the signals to methods of a widget,
    so they run on the UI thread.
    """

    progress = pyqtSignal(int)  # percent of the videos written
    saved = pyqtSignal(str, str, int, float)  # front video, side video, frames, frames per second
    failed = pyqtSignal(str)

    def __init__(self, raw, session, path_front, path_side, fallback_fps=180.0):
        super().__init__()
        self.raw = raw
        self.session = session
        self.paths = (path_front, path_side)
        self.spools = tuple(path + SPOOL_SUFFIX for path in self.paths)
        self.fallback_fps = fallback_fps
        self.phase = "recording"  # recording → writing → saved or failed
        self.problem = ""  # why the recording stopped by itself (what it has is kept)
        self.error = ""  # why no video was written
        self.frames = 0  # pairs moved to disk
        self.percent = 0
        self.fps = 0.0
        self.started = time.monotonic()
        self.ended = None  # when the recording stopped (monotonic)
        self._first_time = None
        self._last_time = None
        self._formats = None  # (shape, dtype) of the front and side frames
        self._pair_bytes = 0
        self._rest = ([], [])  # the frames taken from the capture buffer by the stop
        self._lock = threading.Lock()
        self._stopped = threading.Event()

    def seconds(self):
        """Length of the recording so far."""
        return (self.ended or time.monotonic()) - self.started

    def end(self):
        """End the recording (the user's stop). The frames not on disk yet are taken from the
        capture buffer at once, so none captured after the stop are kept."""
        self._take_rest()

    def _take_rest(self, problem="", keep=True):
        """Stop the capture buffer's recording and keep its last frames for the writer thread
        (keep=False: drop them, nothing more can be written). The user's stop and a stop by the
        writer thread itself can meet; the lock makes one of them take the frames, and the
        other finds the recording already stopped."""
        with self._lock:
            if problem and not self.problem:
                self.problem = problem
            if not self._stopped.is_set():
                frames, times = self.raw.stop(self.session)
                self._rest = (list(frames), list(times))
                self.ended = time.monotonic()
                self._stopped.set()
            if not keep:
                self._rest = ([], [])  # frees the memory

    def run(self):
        try:
            self._record()
        except Exception as exc:
            self._take_rest(keep=False)
            self._fail(f"錄影寫入失敗：{exc}")
            return
        if self.frames == 0:
            self._fail(self.problem or "沒有錄到任何畫面。")
            return
        self.phase = "writing"
        try:
            self._encode()
        except Exception as exc:
            self._fail(f"影片寫入失敗：{exc}")
            return
        finally:
            self._remove_spools()
        self.phase = "saved"
        self.percent = 100
        self.saved.emit(self.paths[0], self.paths[1], self.frames, self.fps)

    def _record(self):
        folder = os.path.dirname(self.paths[0]) or "."
        files = [open(path, "wb") for path in self.spools]
        try:
            while not self._stopped.is_set():
                frames, times = self.raw.drain(self.session)
                if not frames:
                    self._stopped.wait(0.05)
                    continue
                if len(frames) > MAX_BACKLOG_FRAMES:
                    self._take_rest("硬碟寫入速度跟不上全幀率錄影，已自動停止"
                                    f"（保留前 {self.seconds():.0f} 秒）。")
                if not self._keep(files, folder, frames, times):
                    return
            # Frames taken before the stop that the loop had not picked up, then the rest the
            # stop took (in capture order).
            if self._keep(files, folder, *self.raw.drain(self.session)):
                with self._lock:
                    rest, self._rest = self._rest, ([], [])
                self._keep(files, folder, *rest)
        finally:
            for spool in files:
                try:
                    spool.close()
                except OSError as exc:  # a full disk can fail the last flush; whole pairs stay
                    print(f"[Record] 關閉暫存檔失敗：{exc}")

    def _keep(self, files, folder, frames, times):
        """Write these pairs, as many as the disk has room for; False when it is full."""
        if not frames:
            return True
        if self._formats is None:
            self._formats = tuple((frame.shape, frame.dtype) for frame in frames[0])
            self._pair_bytes = sum(frame.nbytes for frame in frames[0])
        try:
            room = (free_bytes(folder) - RESERVE_BYTES) // max(1, self._pair_bytes)
        except OSError:
            room = len(frames)  # cannot tell: write, and stop if the write fails
        fits = max(0, min(len(frames), int(room)))
        written = self._spool(files, frames[:fits], times[:fits])
        if written < len(frames):
            seconds = self.frames / max(1.0, float(self.fallback_fps or 0))
            self._take_rest("磁碟剩餘空間不足，錄影已自動停止"
                            f"（保留前 {seconds:.0f} 秒，並留下寫成影片的空間）。", keep=False)
            return False
        return True

    def _spool(self, files, frames, times):
        """Append pairs to the raw files; returns how many were written whole. A failed write
        (disk full) keeps the pairs before it: the raw files are read by pair count."""
        for index, pair in enumerate(frames):
            for frame, (shape, dtype) in zip(pair, self._formats):
                if frame.shape != shape or frame.dtype != dtype:
                    raise ValueError(f"畫面大小改變（{shape} → {frame.shape}）")
            try:
                for spool, frame in zip(files, pair):
                    spool.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
            except OSError as exc:
                print(f"[Record] 寫入暫存檔失敗：{exc}")
                return index
            if self._first_time is None:
                self._first_time = times[index]
            self._last_time = times[index]
            self.frames += 1
        return len(frames)

    def _encode(self):
        count = self.frames
        if count >= 2 and self._last_time is not None and self._last_time > self._first_time:
            self.fps = normalize_fps((count - 1) / (self._last_time - self._first_time))
        else:
            self.fps = normalize_fps(self.fallback_fps)
        sources = [_read_frames(spool, shape, dtype, count)
                   for spool, (shape, dtype) in zip(self.spools, self._formats)]

        def progress(done, total):
            percent = int(100 * done / max(1, total))
            if percent != self.percent:
                self.percent = percent
                self.progress.emit(percent)

        try:
            written = write_videos(sources, list(self.paths), round(self.fps), count, progress=progress)
        finally:
            for source in sources:
                source.close()  # closes the raw file, so it can be deleted
        if written < count:
            raise RuntimeError(f"只寫入 {written}／{count} 幀")
        print(f"[Record] 手動錄影已存：{count} 幀，{self.fps:.1f} FPS → {self.paths[0]}")

    def _fail(self, message):
        self.error = message
        self.phase = "failed"
        self._remove_spools()
        print(f"[Record] {message}")
        self.failed.emit(message)

    def _remove_spools(self):
        for spool in self.spools:
            try:
                os.remove(spool)
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(f"[Record] 無法刪除暫存檔 {spool}：{exc}")
