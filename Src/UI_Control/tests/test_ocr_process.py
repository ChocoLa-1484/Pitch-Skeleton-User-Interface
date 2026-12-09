"""The Rapsodo OCR process (Src/rapsodo/ocr_process.py), with a stand-in reader instead of
Tesseract and EasyOCR, in a real second process."""
import io
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

from Src.rapsodo import ocr_process

FAKE_PROCESS = """
import sys, time
sys.path.insert(0, {root!r})
from Src.rapsodo.ocr_process import serve

class Reader:
    def read(self, frame, frame_index):
        if frame_index < 0:
            raise ValueError("no frame")
        if frame_index == 99:
            sys.exit(3)
        return frame.shape, int(frame.sum()), frame_index

def make_reader():
    time.sleep({load_seconds})
    if {fail!r}:
        raise RuntimeError({fail!r})
    return Reader()

serve(sys.stdin.buffer, sys.stdout.buffer, make_reader)
"""


def fake_process(fail="", load_seconds=0):
    script = FAKE_PROCESS.format(root=str(ROOT), fail=fail, load_seconds=load_seconds)
    return ocr_process.OcrProcess([sys.executable, "-c", script])


class MessageTests(unittest.TestCase):
    def test_messages_arrive_whole_and_in_order(self):
        stream = io.BytesIO()
        frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        ocr_process.send(stream, (frame, 7))
        ocr_process.send(stream, ("ready", None))
        stream.seek(0)
        got, index = ocr_process.receive(stream)
        self.assertTrue(np.array_equal(got, frame))
        self.assertEqual(index, 7)
        self.assertEqual(ocr_process.receive(stream), ("ready", None))
        with self.assertRaises(EOFError):
            ocr_process.receive(stream)

    def test_a_cut_off_message_is_the_end(self):
        stream = io.BytesIO()
        ocr_process.send(stream, "message")
        stream = io.BytesIO(stream.getvalue()[:-2])
        with self.assertRaises(EOFError):
            ocr_process.receive(stream)


class OcrProcessTests(unittest.TestCase):
    def test_reads_in_the_other_process(self):
        ocr = fake_process()
        self.addCleanup(ocr.close)
        ocr.start()
        frame = np.ones((900, 1200, 3), np.uint8)
        self.assertEqual(ocr.read(frame, 5), ((900, 1200, 3), 900 * 1200 * 3, 5))
        with self.assertRaisesRegex(RuntimeError, "no frame"):
            ocr.read(frame, -1)
        self.assertEqual(ocr.read(frame, 6)[2], 6)  # an error does not end it
        process = ocr._process
        ocr.close()
        self.assertIsNotNone(process.poll())  # ended
        with self.assertRaises(RuntimeError):
            ocr.read(frame, 7)

    def test_a_reader_that_cannot_load_says_why(self):
        ocr = fake_process(fail="找不到 Tesseract")
        self.addCleanup(ocr.close)
        with self.assertRaisesRegex(RuntimeError, "找不到 Tesseract"):
            ocr.start()

    def test_a_process_that_ends_is_reported(self):
        ocr = fake_process()
        self.addCleanup(ocr.close)
        ocr.start()
        with self.assertRaisesRegex(RuntimeError, "意外結束"):
            ocr.read(np.zeros((2, 2, 3), np.uint8), 99)

    def test_closing_while_it_loads_does_not_wait_for_the_load(self):
        ocr = fake_process(load_seconds=30)
        errors = []

        def start():
            try:
                ocr.start()
            except RuntimeError as exc:
                errors.append(exc)

        starter = threading.Thread(target=start)
        starter.start()
        time.sleep(0.5)
        began = time.monotonic()
        ocr.close(timeout=0.5)
        starter.join(10)
        self.assertFalse(starter.is_alive())
        self.assertLess(time.monotonic() - began, 5)
        self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
