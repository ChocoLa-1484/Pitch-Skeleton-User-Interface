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
FRAME = np.zeros((9, 12, 3), np.uint8)  # a sample of the screen, for a stand-in OCR process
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

    def test_the_velocity_unit_is_remembered_beside_the_card(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(source, "SOURCE_FILE", Path(folder) / "Rapsodo" / "source.json"):
            self.assertEqual(source.load_velocity_unit(), "kph")  # as before there was a choice
            source.save_source("Live Gamer Ultra-Video")
            source.save_velocity_unit("mph")
            self.assertEqual(source.load_velocity_unit(), "mph")
            self.assertEqual(source.load_source(), "Live Gamer Ultra-Video")  # kept
            source.save_source("")
            self.assertEqual(source.load_velocity_unit(), "mph")  # kept
            source.SOURCE_FILE.write_text('{"velocity_unit": "furlongs"}', encoding="utf-8")
            self.assertEqual(source.load_velocity_unit(), "kph")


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

    def test_settled_while_the_screen_read_holds_still(self):
        gate = ScreenChangeGate([self.FIELD])
        gate.update(self.screen(0))
        self.assertFalse(gate.settled)
        self.assertTrue(gate.update(self.screen(0)))
        self.assertTrue(gate.settled)
        self.assertFalse(gate.update(self.screen(0)))
        self.assertTrue(gate.settled)  # the same screen: it can be read again
        gate.update(self.screen(120))
        self.assertFalse(gate.settled)  # changing


def reading(velocity=None, spin=None, direction=None, efficiency=None):
    return SimpleNamespace(velocity_mph=velocity, total_spin_rpm=spin, spin_direction=direction,
                           spin_efficiency_pct=efficiency, v_break_in=None, h_break_in=None)


class ScreenReadingsTests(unittest.TestCase):
    def test_a_pitch_once_two_readings_agree_on_its_velocity(self):
        readings = source.ScreenReadings()
        readings.add(reading(75.1, 1848, "12:46", 95.2))
        self.assertFalse(readings.done)
        readings.add(reading(75.1, 1848, "12:46", None))  # efficiency not read this time
        self.assertTrue(readings.done)
        self.assertEqual(readings.pitch(), {
            "velocity_mph": 75.1, "total_spin_rpm": 1848, "spin_direction": "12:46",
            "spin_efficiency_pct": 95.2, "v_break_in": None, "h_break_in": None})

    def test_a_field_read_differently_stays_empty(self):
        readings = source.ScreenReadings()
        readings.add(reading(75.1, 1848, "12:46", 95.2))
        readings.add(reading(75.1, 1848, "12:46", 93.2))
        self.assertIsNone(readings.pitch()["spin_efficiency_pct"])
        readings = source.ScreenReadings()
        for efficiency in (95.2, 93.2, 95.2):
            readings.add(reading(75.0 if efficiency == 93.2 else 75.1, efficiency=efficiency))
        self.assertEqual(readings.pitch()["spin_efficiency_pct"], 95.2)  # two of three

    def test_no_pitch_without_a_velocity_read_twice_alike(self):
        # The rows of the 06:45 session with only a spin efficiency of 39.0 / 40.0.
        readings = source.ScreenReadings()
        for _ in range(3):
            readings.add(reading(efficiency=40.0))
        self.assertTrue(readings.done)
        self.assertIsNone(readings.pitch())
        readings = source.ScreenReadings()
        for velocity in (75.1, 164.0, None):
            readings.add(reading(velocity))
        self.assertTrue(readings.done)
        self.assertIsNone(readings.pitch())

    def test_the_same_pitch_shown_again(self):
        pitch = {"velocity_mph": 75.7, "total_spin_rpm": 1807, "spin_direction": "12:22",
                 "spin_efficiency_pct": 96.3, "v_break_in": None, "h_break_in": None}
        self.assertTrue(source.same_pitch(dict(pitch, spin_efficiency_pct=None), pitch))
        self.assertFalse(source.same_pitch(dict(pitch, total_spin_rpm=1969), pitch))
        self.assertFalse(source.same_pitch(dict(pitch, velocity_mph=75.1), pitch))

    def test_a_velocity_alone_is_not_the_same_pitch(self):
        # Rapsodo shows dashes for an untracked spin; 0.1 km/h steps repeat in a session.
        earlier = {"velocity_mph": 128.4, "total_spin_rpm": 2210, "spin_direction": "1:15",
                   "spin_efficiency_pct": 92.0, "v_break_in": 40.1, "h_break_in": -20.3}
        alone = dict.fromkeys(earlier)
        alone["velocity_mph"] = 128.4
        self.assertFalse(source.same_pitch(alone, earlier))
        self.assertFalse(source.same_pitch(earlier, alone))
        self.assertFalse(source.same_pitch(alone, dict(alone)))
        self.assertTrue(source.same_pitch(dict(alone, total_spin_rpm=2210), earlier))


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

        def slow_read(frame, frame_index, screen_number):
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
            def read(self, frame, frame_index=-1, velocity_unit="kph"):
                release.wait(5)
                return None

            def close(self):
                pass

        self.thread._ocr_process = SlowOcrProcess()
        self.thread._ocr_config = SimpleNamespace(SCREEN_WARP_WIDTH=120, SCREEN_WARP_HEIGHT=90)
        self.thread._gate = SimpleNamespace(update=lambda screen: True, reset=lambda: None,
                                            settled=True)
        self.thread._ocr_inited = True
        FakeCapture.frame = capture(SQUEEZED)
        self.thread.start()
        self.thread.configure_source(source=0, roi=ROIS, capture_every_n_frames=1)
        self.run_until(lambda: self.thread._ocr_job is not None)
        count = len(self.crops)
        self.run_until(lambda: len(self.crops) >= count + 9)  # three more screens meanwhile

    def recording(self, readings):
        """The thread with an OCR process giving these readings in turn: (what is written,
        what the 2D tab gets, the unit each reading was asked in)."""
        try:
            import pytesseract  # noqa: F401  (PitchMetrics comes with the OCR reader)
        except ImportError:
            self.skipTest("pytesseract is not installed")
        from PyQt5.QtCore import Qt
        readings = iter(readings)
        written, payloads, units = [], [], []

        class Ocr:
            def read(self, frame, frame_index=-1, velocity_unit="kph"):
                units.append(velocity_unit)
                return next(readings)

            def close(self):
                pass

        self.thread._ocr_process = Ocr()
        self.thread._ocr_config = SimpleNamespace(SCREEN_WARP_WIDTH=12, SCREEN_WARP_HEIGHT=9)
        self.thread._writer = SimpleNamespace(
            write_entry=lambda player, metrics: written.append(metrics) or len(written))
        self.thread._session_manager = SimpleNamespace(current_player="1")
        self.thread.ocr_data_ready.connect(payloads.append, Qt.DirectConnection)
        return written, payloads, units

    def read_screen(self, times):
        """A new screen, read this many times."""
        self.thread._forget_screen()
        for index in range(times):
            self.thread._process_ocr_frame(FRAME, index, self.thread._screen_number)

    def test_a_pitch_is_written_once_its_readings_agree_and_only_once(self):
        pitch = reading(75.7, 1807, "12:22", 96.3)
        written, payloads, _ = self.recording(
            [pitch, reading(164.0, 1969, "12:30"), pitch, pitch, pitch, reading(efficiency=40.0)] * 2)
        self.read_screen(1)
        self.assertEqual(written, [])
        self.assertTrue(self.thread._more_wanted)  # the next settled sample is read too
        self.thread._process_ocr_frame(FRAME, 1, self.thread._screen_number)
        self.assertEqual(written, [])  # 75.7 and 164.0: not yet
        self.thread._process_ocr_frame(FRAME, 2, self.thread._screen_number)
        self.assertEqual(len(written), 1)  # 75.7 twice
        self.assertEqual((written[0].velocity_mph, written[0].spin_efficiency_pct), (75.7, 96.3))
        self.assertEqual(payloads[0]["velocity_mph"], 75.7)
        self.read_screen(2)  # the operator taps that pitch again in Rapsodo's list
        self.read_screen(3)  # read as a spin efficiency alone, 75.7, 164.0: no pitch
        self.assertEqual(len(written), 1)

    def test_an_mph_screen_is_read_in_mph_and_written_in_km_h(self):
        written, payloads, units = self.recording([reading(75.1, 1848, "12:46", 95.2)] * 2)
        self.thread.set_velocity_unit("mph")
        self.read_screen(2)
        self.assertEqual(units, ["mph", "mph"])
        self.assertEqual(written[0].velocity_mph, 120.9)
        self.assertEqual(payloads[0]["velocity_mph"], 120.9)
        with self.assertRaises(ValueError):
            self.thread.set_velocity_unit("furlongs")

    def test_a_unit_change_corrects_the_pitch_just_written_instead_of_adding_one(self):
        # The iPad shows mph, the menu said km/h: 80.3 was written as km/h.
        written, payloads, units = self.recording([reading(80.3, 2100, "12:30", 90.0)] * 4
                                                  + [reading(70.0, 1900, "11:00", 80.0)] * 2)
        replaced = []
        self.thread._writer.replace_entry = (
            lambda entry_id, player, metrics: replaced.append((entry_id, metrics)) or entry_id)
        self.read_screen(2)
        self.assertEqual((len(written), written[0].velocity_mph), (1, 80.3))
        self.thread.set_velocity_unit("mph")
        gate = SimpleNamespace(update=lambda screen: True, reset=lambda: None, settled=True)
        self.thread._gate = gate
        with patch.object(self.thread, "_request_ocr"):
            self.thread._feed_gate("screen", 10)  # the gate starts over: the same screen
        for index in (10, 11):
            self.thread._process_ocr_frame(FRAME, index, self.thread._screen_number)
        self.assertEqual(len(written), 1)  # not a second pitch
        [(entry_id, metrics)] = replaced
        self.assertEqual((entry_id, metrics.velocity_mph), (1, 129.2))
        self.assertEqual([pitch["velocity_mph"] for pitch in self.thread._recorded], [129.2])
        self.assertEqual((payloads[-1]["entry_id"], payloads[-1]["velocity_mph"]), (1, 129.2))
        with patch.object(self.thread, "_request_ocr"):
            self.thread._feed_gate("screen", 20)  # the next pitch is a new one again
        for index in (20, 21):
            self.thread._process_ocr_frame(FRAME, index, self.thread._screen_number)
        self.assertEqual((len(written), len(replaced)), (2, 1))
        self.assertEqual(units, ["kph", "kph", "mph", "mph", "mph", "mph"])

    def test_a_unit_change_after_the_screen_moved_on_adds_nothing_twice(self):
        written, _, _ = self.recording([reading(75.1, 1848, "12:46", 95.2)] * 2)
        self.read_screen(2)
        self.thread._forget_screen()  # Rapsodo shows another screen, not read yet
        self.thread.set_velocity_unit("mph")
        self.assertIsNone(self.thread._unit_fix)  # nothing written from the screen shown now

    def test_a_reading_of_a_screen_that_changed_meanwhile_is_dropped(self):
        written, _, _ = self.recording([reading(75.1)] * 3)
        self.thread._forget_screen()
        number = self.thread._screen_number
        self.thread._process_ocr_frame(FRAME, 1, number)
        self.thread._forget_screen()  # new numbers while the second reading was taken
        self.thread._process_ocr_frame(FRAME, 2, number)
        self.assertIsNone(self.thread._readings)
        self.thread.set_velocity_unit("mph")  # also when the unit changes
        self.thread._process_ocr_frame(FRAME, 3, number)
        self.assertEqual(written, [])
        self.assertTrue(self.thread._gate_restart)  # the screen is read again, in mph

    def test_the_settled_screen_is_read_again_when_wanted(self):
        asked = []
        gate = SimpleNamespace(update=lambda screen: False, settled=True, reset=lambda: None)
        self.thread._gate = gate
        with patch.object(self.thread, "_request_ocr",
                          side_effect=lambda screen, frame_index: asked.append(frame_index)):
            self.thread._feed_gate("screen", 5)  # read, no more wanted
            self.thread._more_wanted = True
            self.thread._feed_gate("screen", 6)
            self.thread._feed_gate("screen", 7)  # once
            gate.settled = False
            self.thread._more_wanted = True
            self.thread._feed_gate("screen", 8)  # changing: wait
            number = self.thread._screen_number
            gate.update = lambda screen: True
            self.thread._feed_gate("screen", 9)  # new numbers
        self.assertEqual(asked, [6, 9])
        self.assertEqual(self.thread._screen_number, number + 1)
        self.assertFalse(self.thread._more_wanted)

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


class DataWriterTests(unittest.TestCase):
    def test_an_entry_is_replaced_in_place(self):
        try:
            from Src.rapsodo.RapsodoMetricsOCRV2.core.data_writer import DataWriter
            from Src.rapsodo.RapsodoMetricsOCRV2.modes.pitching import PitchMetrics
        except ImportError:
            self.skipTest("pytesseract is not installed")
        import json
        import Src.rapsodo.RapsodoMetricsOCRV2.config as config
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        with patch.object(config, "BACKUP_DIR", str(folder / "backup")):
            writer = DataWriter(str(folder / "pitching.json"), "pitching", "s1",
                                velocity_source_unit="kph", break_source_unit="cm")
        self.assertEqual(writer.write_entry("1", PitchMetrics(velocity_mph=80.3)), 1)
        self.assertEqual(writer.write_entry("1", PitchMetrics(velocity_mph=120.0)), 2)
        self.assertEqual(writer.replace_entry(1, "1", PitchMetrics(velocity_mph=129.2)), 1)
        entries = json.loads((folder / "pitching.json").read_text(encoding="utf-8"))["entries"]
        self.assertEqual([(e["entry_id"], e["velocity_kph(球速)"]) for e in entries],
                         [(1, 129.2), (2, 120.0)])
        self.assertEqual(writer.replace_entry(9, "1", PitchMetrics(velocity_mph=99.0)), 3)  # unknown: added


if __name__ == "__main__":
    unittest.main()
