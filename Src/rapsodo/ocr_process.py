"""Rapsodo OCR in a process of its own.

One OCR read runs six threads of Tesseract calls plus EasyOCR. Inside the main program those
threads held Python's GIL so much of the time that the UI thread hardly ran: switching videos
on the 2D tab while the iPad showed new numbers left the window white ("Not Responding") for
many seconds. A separate process shares no GIL with the UI.

The two processes exchange pickled messages, each preceded by its 8-byte length, over the OCR
process's stdin and stdout. Run as `python -m Src.rapsodo.ocr_process` from the repository root.
"""
from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_HEADER = struct.Struct("<Q")


def send(stream, message):
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data)))
    stream.write(data)
    stream.flush()


def receive(stream):
    """The next message; EOFError when the other side has gone."""
    size = _HEADER.unpack(_read_exactly(stream, _HEADER.size))[0]
    return pickle.loads(_read_exactly(stream, size))


def _read_exactly(stream, size):
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            raise EOFError("the other process has ended")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


# The velocity unit Rapsodo shows → the break unit it shows with it (one units setting on the
# iPad: metric km/h and cm, or mph and inches). The reader's ranges must fit the screen's unit:
# read as km/h an mph screen let a misread 164.0 through and dropped a real 64.0.
UNITS = {"kph": "cm", "mph": "in"}


def make_reader():
    """{velocity unit: PitchingOCRReader} for the screen's units (see UNITS)."""
    from Src.rapsodo.RapsodoMetricsOCRV2.modes.base_ocr_reader import tesseract_path, warm_up_easyocr
    from Src.rapsodo.RapsodoMetricsOCRV2.modes.pitching import PitchingOCRReader

    if tesseract_path() is None:
        raise RuntimeError("找不到 Tesseract（C:\\Program Files\\Tesseract-OCR），請執行 install.bat")
    warm_up_easyocr()  # first time: downloads the EasyOCR models (about 100 MB)
    readers = {}
    for velocity_unit, break_unit in UNITS.items():
        reader = PitchingOCRReader(velocity_unit, break_unit)
        reader.SAVE_FAILED_CROPS = False  # read live: no debug image per failed field
        readers[velocity_unit] = reader
    return readers


def serve(requests, replies, make_reader=make_reader):
    """The OCR process: ("ready", None) or ("error", text) once loaded, then for each
    (frame, frame_index, velocity_unit) request ("ok", metrics) or ("error", text). Ends when
    requests end. make_reader gives {velocity unit: reader}, or one reader for every unit."""
    try:
        readers = make_reader()
    except Exception as exc:
        send(replies, ("error", str(exc)))
        return
    send(replies, ("ready", None))
    while True:
        try:
            frame, frame_index, velocity_unit = receive(requests)
        except EOFError:
            return
        try:
            reader = readers[velocity_unit] if isinstance(readers, dict) else readers
            send(replies, ("ok", reader.read(frame, frame_index=frame_index)))
        except Exception as exc:
            send(replies, ("error", f"{type(exc).__name__}: {exc}"))


class OcrProcess:
    """The main program's side: start() once, then read() from one thread at a time."""

    def __init__(self, command=None):
        self.command = command or [sys.executable, "-m", "Src.rapsodo.ocr_process"]
        self._process = None
        self._closed = False
        self._lock = threading.Lock()

    def start(self):
        """Start the process and wait until it can read (seconds; the first time minutes, to
        download the EasyOCR models). RuntimeError with the reason when it cannot."""
        process = subprocess.Popen(self.command, cwd=str(ROOT),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        with self._lock:
            closed = self._closed
            if not closed:
                self._process = process
        if closed:  # close() came first: do not leave it running
            self._end(process, timeout=0)
            raise RuntimeError("OCR 已停止")
        kind, value = self._receive(process)
        if kind != "ready":
            self.close()
            raise RuntimeError(value)

    def read(self, frame, frame_index=-1, velocity_unit="kph"):
        """The PitchMetrics of this screen (SCREEN_WARP size), in the units the screen shows
        (velocity_unit, see UNITS); RuntimeError if not read."""
        process = self._process
        if process is None:
            raise RuntimeError("OCR 程式沒有在執行")
        try:
            send(process.stdin, (frame, frame_index, velocity_unit))
        except (OSError, ValueError):  # ended, or closed meanwhile
            raise RuntimeError("OCR 程式意外結束") from None
        kind, value = self._receive(process)
        if kind != "ok":
            raise RuntimeError(value)
        return value

    @staticmethod
    def _receive(process):
        try:
            return receive(process.stdout)
        except (EOFError, OSError, ValueError):
            raise RuntimeError("OCR 程式意外結束") from None

    def close(self, timeout=2.0):
        """End the process: at once when idle, else after the read in progress (killed after
        `timeout` seconds, e.g. while it is still loading)."""
        with self._lock:
            self._closed = True
            process, self._process = self._process, None
        if process is not None:
            self._end(process, timeout)

    @staticmethod
    def _end(process, timeout):
        try:
            process.stdin.close()  # the process ends when it reads the end of its input
        except OSError:
            pass
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()  # ended: a read still waiting on it has had its end of file


def main():
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # prints and C libraries: not into the replies
    sys.stdout = sys.stderr
    serve(sys.stdin.buffer, replies)


if __name__ == "__main__":
    main()
