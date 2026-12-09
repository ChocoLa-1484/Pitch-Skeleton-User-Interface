"""The Rapsodo screen through the capture card: which device, where the screen is in the image,
when to OCR it, and the background thread reading it (a fake device, never the real card)."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(UI_DIR.parents[1]))

import numpy as np

import Src.rapsodo.rapsodo_source as source
from Src.rapsodo.rapsodo_source import (REFERENCE_SCREEN, ScreenChangeGate, find_screen_rect,
                                        pick_device, reference_frame, screen_problem)

ROIS = [(772, 638, 150, 249), (908, 281, 272, 336), (507, 312, 270, 254)]
# The squeezing card: 2560×1080 sent by the iPad, captured 1920 wide.
SQUEEZED = (377, 0, 1166, 1080)


def capture(rect, size=(1920, 1080), value=200):
    """A captured frame: black, the screen a bright rectangle."""
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    x, y, w, h = rect
    frame[y:y + h, x:x + w] = value
    return frame


def on_screen(roi, rect):
    """Where a rectangle of the reference image is on a screen found at rect."""
    x, y, w, h = roi
    sx, sy = rect[2] / 1554, rect[3] / 1080
    return rect[0] + round((x - 183) * sx), rect[1] + round(y * sy), round(w * sx), round(h * sy)


def marked(rect, roi):
    """A captured frame whose screen is mid gray, white where roi is on it."""
    frame = capture(rect, value=120)
    x, y, w, h = on_screen(roi, rect)
    frame[y + 3:y + h - 3, x + 3:x + w - 3] = 255
    return frame


class DeviceTests(unittest.TestCase):
    DEVICES = [(0, "Iriun Webcam"), (1, "Live Gamer Ultra-Video"), (2, "OBS Virtual Camera")]

    def test_the_capture_card_is_found_by_name(self):
        self.assertEqual(pick_device(self.DEVICES), (1, "Live Gamer Ultra-Video"))
        self.assertIsNone(pick_device([(0, "Iriun Webcam"), (1, "OBS Virtual Camera")]))

    def test_the_remembered_choice_wins_and_none_means_none(self):
        self.assertEqual(pick_device(self.DEVICES, "OBS Virtual Camera"), (2, "OBS Virtual Camera"))
        self.assertIsNone(pick_device(self.DEVICES, ""))
        # Remembered but unplugged: a capture card that is plugged in.
        self.assertEqual(pick_device(self.DEVICES, "AVerMedia BU110"), (1, "Live Gamer Ultra-Video"))

    def test_choice_is_saved_by_name(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(source, "SOURCE_FILE", Path(folder) / "Rapsodo" / "source.json"):
            self.assertIsNone(source.load_source())
            source.save_source("Live Gamer Ultra-Video")
            self.assertEqual(source.load_source(), "Live Gamer Ultra-Video")
            source.save_source("")
            self.assertEqual(source.load_source(), "")
            source.SOURCE_FILE.write_text("not json", encoding="utf-8")
            self.assertIsNone(source.load_source())


class ScreenTests(unittest.TestCase):
    def assertNear(self, rect, expected, tolerance=4):
        self.assertIsNotNone(rect)
        for got, want in zip(rect, expected):
            self.assertLessEqual(abs(got - want), tolerance, (rect, expected))

    def test_screen_between_black_bars_is_found(self):
        self.assertNear(find_screen_rect(capture(REFERENCE_SCREEN)), REFERENCE_SCREEN)
        self.assertNear(find_screen_rect(capture(SQUEEZED)), SQUEEZED)
        self.assertEqual(screen_problem(find_screen_rect(capture(SQUEEZED))), "")

    def test_dark_parts_inside_the_screen_do_not_shrink_it(self):
        frame = capture(REFERENCE_SCREEN)
        frame[0:120, 183:900] = 5  # Rapsodo's black title banner in the top left corner
        self.assertNear(find_screen_rect(frame), REFERENCE_SCREEN)

    def test_a_screen_filling_the_frame_is_the_whole_frame(self):
        self.assertEqual(find_screen_rect(capture((0, 0, 1920, 1080))), (0, 0, 1920, 1080))

    def test_no_screen(self):
        self.assertIsNone(find_screen_rect(capture((0, 0, 0, 0))))
        self.assertIsNone(find_screen_rect(capture((900, 500, 60, 30))))  # "no signal" text
        self.assertTrue(screen_problem(None))

    def test_upright_ipad_is_reported(self):
        rect = find_screen_rect(capture((706, 52, 508, 974)))  # the Photos app, iPad upright
        self.assertIn("直的", screen_problem(rect))

    def test_the_screen_is_redrawn_where_crops_and_ocr_fields_were_measured(self):
        for rect in (SQUEEZED, (0, 0, 1920, 1080), (100, 40, 1600, 1000)):
            redrawn = reference_frame(marked(rect, ROIS[1]), rect)
            self.assertEqual(redrawn.shape, (1080, 1920, 3))
            x, y, w, h = ROIS[1]
            self.assertGreater(redrawn[y + 8:y + h - 8, x + 8:x + w - 8].min(), 200, rect)
            self.assertLess(redrawn[y - 20:y - 10, x:x + w].max(), 200, rect)
            self.assertEqual(redrawn[:, :150].max(), 0)  # black bars as on the reference
        same = capture(REFERENCE_SCREEN)
        np.testing.assert_array_equal(reference_frame(same, REFERENCE_SCREEN), same)


class GateTests(unittest.TestCase):
    FIELD = (0.5, 0.5, 0.25, 0.25)

    def screen(self, value):
        image = np.full((100, 100, 3), 240, np.uint8)
        image[50:75, 50:75] = value
        return image

    def test_reads_new_numbers_once_they_hold_still(self):
        gate = ScreenChangeGate([self.FIELD])
        self.assertFalse(gate.update(self.screen(0)))
        self.assertTrue(gate.update(self.screen(0)))  # still for 2 samples: read
        self.assertFalse(gate.update(self.screen(0)))  # read already
        self.assertFalse(gate.update(self.screen(120)))  # changing
        self.assertFalse(gate.update(self.screen(120)))  # still for 1 sample
        self.assertTrue(gate.update(self.screen(120)))  # new numbers, settled
        gate.reset()
        self.assertFalse(gate.update(self.screen(120)))
        self.assertTrue(gate.update(self.screen(120)))  # e.g. another source: read again

    def test_changes_outside_the_fields_do_not_count(self):
        gate = ScreenChangeGate([self.FIELD])
        gate.update(self.screen(0))
        gate.update(self.screen(0))
        moving = self.screen(0)
        moving[0:40, 0:40] = 0  # the spinning ball, the trajectory
        self.assertFalse(gate.update(moving))


class FakeCapture:
    frame = None
    opened = []

    def __init__(self, *args):
        FakeCapture.opened.append(args[0])

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.005)
        return True, FakeCapture.frame.copy()

    def set(self, *args):
        return True

    def release(self):
        pass


class CaptureThreadTests(unittest.TestCase):
    def setUp(self):
        from PyQt5.QtCore import QCoreApplication, Qt
        import Src.rapsodo.capture_tablet_images as capture_module
        self.app = QCoreApplication.instance() or QCoreApplication([])
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        patcher = patch.object(capture_module.cv2, "VideoCapture", FakeCapture)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.thread = capture_module.TabletImageCaptureThread(output_dir=self.folder.name)
        self.crops, self.statuses = [], []
        self.thread.roi_frame_ready.connect(self.crops.append, Qt.DirectConnection)
        self.thread.status.connect(self.statuses.append, Qt.DirectConnection)
        self.addCleanup(self.thread.stop)

    def run_until(self, done, seconds=5):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(done(), (self.statuses, len(self.crops)))

    def test_crops_are_taken_where_the_screen_is_at_the_reference_size(self):
        FakeCapture.frame = marked(SQUEEZED, ROIS[0])
        self.thread.start()
        self.thread.configure_source(source=0, roi=ROIS, capture_every_n_frames=1)
        self.run_until(lambda: len(self.crops) >= 3)
        first = {item["roi_index"]: item for item in self.crops[:3]}
        for index, roi in enumerate(ROIS):
            self.assertEqual(first[index]["roi"], roi)
            self.assertEqual(first[index]["frame"].shape[:2], (roi[3], roi[2]))
        self.assertGreater(first[0]["frame"][10:-10, 10:-10].min(), 200)  # the marked spot
        self.assertLess(first[1]["frame"].max(), 200)
        self.assertEqual(self.statuses[-1], "")

    def test_upright_screen_gives_a_reason_and_no_crops(self):
        FakeCapture.frame = capture((706, 52, 508, 974))
        self.thread.start()
        self.thread.configure_source(source=0, roi=ROIS, capture_every_n_frames=1)
        self.run_until(lambda: self.statuses and "直的" in self.statuses[-1])
        self.assertEqual(self.crops, [])

    def test_the_card_is_reopened_by_name(self):
        import Src.rapsodo.capture_tablet_images as capture_module
        FakeCapture.frame = capture(SQUEEZED)
        FakeCapture.opened = []
        where = {"index": None}  # unplugged at first
        with patch.object(capture_module, "device_index", side_effect=lambda name: where["index"]):
            self.thread.start()
            self.thread.configure_source(source=1, roi=ROIS, capture_every_n_frames=1,
                                         device_name="Live Gamer Ultra-Video")
            self.run_until(lambda: self.statuses and "沒有接上" in self.statuses[-1])
            self.assertEqual(FakeCapture.opened, [])  # index 1 is another device now
            where["index"] = 2  # plugged in again, at another index
            self.thread.configure_source(source=1, roi=ROIS, capture_every_n_frames=1,
                                         device_name="Live Gamer Ultra-Video")
            self.run_until(lambda: len(self.crops) >= 3)
        self.assertEqual(FakeCapture.opened, [2])

    def test_ocr_runs_beside_the_capture_and_only_the_newest_screen_waits(self):
        release = threading.Event()
        self.addCleanup(release.set)
        read = []

        def slow_read(frame, frame_index):
            read.append(frame_index)
            release.wait(5)

        with patch.object(self.thread, "_process_ocr_frame", side_effect=slow_read):
            began = time.monotonic()
            self.thread._request_ocr("screen 1", 1)
            self.thread._request_ocr("screen 2", 2)
            self.thread._request_ocr("screen 3", 3)  # replaces screen 2
            self.assertLess(time.monotonic() - began, 1)  # the capture thread does not wait
            self.run_until(lambda: read == [1])
            release.set()
            self.run_until(lambda: self.thread._ocr_job is None)
        self.assertEqual(read, [1, 3])

    def test_crops_keep_coming_while_the_ocr_process_reads(self):
        release = threading.Event()
        self.addCleanup(release.set)  # before the thread is stopped: cleanups run last first

        class SlowOcrProcess:
            def read(self, frame, frame_index=-1):
                release.wait(5)
                return None

            def close(self):
                pass

        self.thread._ocr_process = SlowOcrProcess()
        self.thread._ocr_config = SimpleNamespace(SCREEN_WARP_WIDTH=120, SCREEN_WARP_HEIGHT=90)
        self.thread._gate = SimpleNamespace(update=lambda screen: True, reset=lambda: None)
        self.thread._ocr_inited = True
        FakeCapture.frame = capture(SQUEEZED)
        self.thread.start()
        self.thread.configure_source(source=0, roi=ROIS, capture_every_n_frames=1)
        self.run_until(lambda: self.thread._ocr_job is not None)
        count = len(self.crops)
        self.run_until(lambda: len(self.crops) >= count + 9)  # three more screens meanwhile

    def test_no_source_reads_nothing(self):
        FakeCapture.frame = capture(SQUEEZED)
        self.thread.start()
        self.thread.configure_source(source=0, roi=ROIS, capture_every_n_frames=1)
        self.run_until(lambda: len(self.crops) >= 3)
        self.thread.configure_source(source=None, roi=ROIS)
        self.run_until(lambda: self.statuses[-1] == "")
        time.sleep(0.1)
        count = len(self.crops)
        time.sleep(0.2)
        self.assertEqual(len(self.crops), count)


class OcrImportTests(unittest.TestCase):
    def test_ocr_reader_loads_on_this_python(self):
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            self.skipTest("pytesseract is not installed")
        from Src.rapsodo.RapsodoMetricsOCRV2.modes.pitching import PitchingOCRReader
        import Src.rapsodo.RapsodoMetricsOCRV2.config as config
        self.assertLessEqual(set(PitchingOCRReader.ROI_DEFINITIONS), set(config.PITCHING_ROI))

    def test_the_field_threads_take_turns_in_easyocr(self):
        # Several threads in EasyOCR at once on the GPU hung the read for good.
        try:
            from Src.rapsodo.RapsodoMetricsOCRV2.modes.base_ocr_reader import _OneAtATimeReader
        except ImportError:
            self.skipTest("pytesseract is not installed")
        count = threading.Lock()
        inside, most = [0], [0]

        class Reader:
            device = "cuda"

            def readtext(self, image, **kwargs):
                with count:
                    inside[0] += 1
                    most[0] = max(most[0], inside[0])
                time.sleep(0.02)
                with count:
                    inside[0] -= 1
                return [image]

        reader = _OneAtATimeReader(Reader())
        threads = [threading.Thread(target=reader.readtext, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(most[0], 1)
        self.assertEqual(reader.readtext("crop", detail=1), ["crop"])
        self.assertEqual(reader.device, "cuda")


if __name__ == "__main__":
    unittest.main()
