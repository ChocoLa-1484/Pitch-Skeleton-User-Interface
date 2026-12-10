"""Capability, persistence and live-dialog behavior without owning a camera."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from Src.cameras.settings import CameraSettings
import yaml


class Number:
    def __init__(self, value, minimum=0, maximum=10, kind=1, step=1, writable=True):
        self.value, self.minimum, self.maximum = value, minimum, maximum
        self.kind, self.step, self.writable = kind, step, writable
        self.writes = []
    def GetPrincipalInterfaceType(self): return self.kind
    def GetValue(self): return self.value
    def GetMin(self): return self.minimum
    def GetMax(self): return self.maximum
    def GetInc(self): return self.step
    def GetUnit(self): return ""
    def SetValue(self, value):
        if not self.writable: raise RuntimeError("read only")
        self.writes.append(value)
        self.value = value


class Enumeration:
    writable = True
    def __init__(self, entries, value=0): self.entries, self.value = entries, value
    def GetIntValue(self): return self.value
    def SetIntValue(self, value): self.value = value
    def GetEntryByName(self, name):
        return SimpleNamespace(GetValue=lambda: self.entries[name]) if name in self.entries else None


class ColorNumber(Number):
    def __init__(self, selector):
        super().__init__(0, .1, 8)
        self.selector, self.values = selector, {0: 1.93, 1: 1.99}
    def GetValue(self): return self.values[self.selector.value]
    def SetValue(self, value):
        self.writes.append((self.selector.value, value))
        self.values[self.selector.value] = value


def fake_camera(folder, serial="front"):
    selector = Enumeration({"Red": 0, "Blue": 1}, 1)
    nodes = {"ExposureTime": Number(2000, 50, 100000), "Gain": Number(5, 0, 29),
             "BalanceRatioSelector": selector, "BalanceRatio": ColorNumber(selector),
             "ExposureAuto": Enumeration({"Off": 0, "Continuous": 1}),
             "GainAuto": Enumeration({"Off": 0}), "BalanceWhiteAuto": Enumeration({"Off": 0})}
    sdk = SimpleNamespace(intfIFloat=1, intfIInteger=2,
        IsAvailable=lambda node: node is not None, IsReadable=lambda node: node is not None,
        IsWritable=lambda node: node is not None and node.writable,
        CFloatPtr=lambda node: node, CIntegerPtr=lambda node: node, CEnumerationPtr=lambda node: node)
    path = Path(folder) / (serial + ".yaml")
    config = {"acquisition_settings": {"fps": 179}, "exposure_settings": {"exposure_time": 2000},
              "gain_settings": {"gain_value": 5},
              "white_balance_settings": {"white_balance_red_ratio": 1.93, "white_balance_blue_ratio": 1.99},
              "gpio_secondary": {"trigger_source": "Line3"}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    camera = SimpleNamespace(_released=False, settings_lock=RLock(), serial_number=serial,
        config_yaml_path=str(path), full_config=config,
        cam=SimpleNamespace(GetNodeMap=lambda: SimpleNamespace(GetNode=nodes.get)))
    camera.settings = CameraSettings(camera, sdk)
    return camera, nodes


class CameraSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.camera, self.nodes = fake_camera(self.temp.name)

    def test_read_capabilities_preserves_values_channel_and_file(self):
        before = Path(self.camera.config_yaml_path).read_bytes()
        states = self.camera.settings.describe()
        self.assertEqual(states["red"].value, 1.93)
        self.assertEqual(states["blue"].value, 1.99)
        self.assertFalse(states["focus"].writable)
        self.assertFalse(states["focal_length"].writable)
        self.assertIn("手動", states["focus"].reason)
        self.assertEqual(self.nodes["BalanceRatioSelector"].value, 1)
        self.assertEqual(self.nodes["BalanceRatio"].writes, [])
        self.assertEqual(before, Path(self.camera.config_yaml_path).read_bytes())
        self.assertAlmostEqual(states["exposure"].maximum, 1e6 / 179)

    def test_selected_camera_and_color_only_are_persisted(self):
        other, _ = fake_camera(self.temp.name, "side")
        before = Path(other.config_yaml_path).read_bytes()
        self.camera.settings.apply("red", 2.1)
        saved = yaml.safe_load(Path(self.camera.config_yaml_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["white_balance_settings"]["white_balance_red_ratio"], 2.1)
        self.assertEqual(saved["white_balance_settings"]["white_balance_blue_ratio"], 1.99)
        self.assertEqual(saved["gpio_secondary"]["trigger_source"], "Line3")
        self.assertEqual(before, Path(other.config_yaml_path).read_bytes())
        self.assertEqual(self.nodes["BalanceRatioSelector"].value, 1)

    def test_invalid_and_unsupported_controls_never_save(self):
        before = deepcopy(self.camera.full_config)
        for key, value in (("exposure", 6000), ("gain", float("nan")), ("focus", 5), ("bad", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.camera.settings.apply(key, value)
        self.assertEqual(self.camera.full_config, before)

    def test_hardware_error_does_not_change_saved_config(self):
        before = Path(self.camera.config_yaml_path).read_bytes()
        with patch.object(self.nodes["ExposureTime"], "SetValue", side_effect=RuntimeError("offline")):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.camera.settings.apply("exposure", 1500)
        self.assertEqual(before, Path(self.camera.config_yaml_path).read_bytes())
        self.assertEqual(self.camera.full_config["exposure_settings"]["exposure_time"], 2000)

    def test_save_failure_rolls_back_hardware_and_auto_mode(self):
        self.nodes["ExposureAuto"].value = 1
        before = deepcopy(self.camera.full_config)
        with patch.object(self.camera.settings, "_save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.camera.settings.apply("exposure", 1500)
        self.assertEqual(self.nodes["ExposureTime"].value, 2000)
        self.assertEqual(self.nodes["ExposureAuto"].value, 1)
        self.assertEqual(self.camera.full_config, before)

    def test_integer_focus_and_read_only_focal_length(self):
        self.nodes["FocusPos"] = Number(10, 0, 100, kind=2, step=5)
        self.nodes["FocalLength"] = Number(8, 8, 8, writable=False)
        self.assertTrue(self.camera.settings.describe()["focus"].writable)
        self.assertFalse(self.camera.settings.describe()["focal_length"].writable)
        with self.assertRaises(ValueError): self.camera.settings.apply("focus", 12)
        self.camera.settings.apply("focus", 15)
        self.assertEqual(self.camera.full_config["lens_settings"], {"focus": 15, "serial_number": "front"})
        with self.assertRaises(ValueError): self.camera.settings.apply("focal_length", 8)

    def test_a_briefly_locked_file_is_retried_instead_of_undoing_the_move(self):
        from Src.cameras import settings
        real = os.replace
        failures = iter([PermissionError("locked"), PermissionError("locked")])
        def flaky(source, target):
            error = next(failures, None)
            if error is not None:
                raise error
            real(source, target)
        with patch.object(settings.os, "replace", side_effect=flaky),                 patch.object(settings.time, "sleep"):
            self.camera.settings.apply("exposure", 1500)
        self.assertEqual(self.nodes["ExposureTime"].value, 1500)
        saved = yaml.safe_load(Path(self.camera.config_yaml_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["exposure_settings"]["exposure_time"], 1500)
        with patch.object(settings.os, "replace", side_effect=PermissionError("locked")),                 patch.object(settings.time, "sleep"), self.assertRaises(PermissionError):
            self.camera.settings.apply("exposure", 1000)
        self.assertEqual(self.nodes["ExposureTime"].value, 1500)  # still rolled back on a real failure

    def test_each_camera_keeps_its_own_values_whatever_its_role(self):
        """The front YAML is shared by the right- and left-handed front cameras; tuning one of
        them must not move its exposure to the other."""
        from Src.cameras.settings import load_serial_settings
        own = Path(self.temp.name) / "camera_settings" / "front.yaml"
        self.camera.settings_path = str(own)
        role_before = Path(self.camera.config_yaml_path).read_bytes()
        self.camera.settings.apply("exposure", 1500)
        self.camera.settings.apply("red", 2.1)
        self.assertEqual(role_before, Path(self.camera.config_yaml_path).read_bytes())
        saved = yaml.safe_load(own.read_text(encoding="utf-8"))
        self.assertEqual(saved["serial_number"], "front")
        self.assertEqual(saved["exposure_settings"]["exposure_time"], 1500)
        self.assertEqual(saved["white_balance_settings"]["white_balance_red_ratio"], 2.1)
        self.assertNotIn("gpio_secondary", saved)  # only what the page tunes
        # Opening this camera again (in either role) starts from its own values ...
        config = yaml.safe_load(Path(self.camera.config_yaml_path).read_text(encoding="utf-8"))
        load_serial_settings(config, str(own))
        self.assertEqual(config["exposure_settings"]["exposure_time"], 1500)
        self.assertEqual(config["gpio_secondary"]["trigger_source"], "Line3")
        # ... and a camera never tuned keeps the role's.
        config = yaml.safe_load(Path(self.camera.config_yaml_path).read_text(encoding="utf-8"))
        load_serial_settings(config, str(Path(self.temp.name) / "camera_settings" / "other.yaml"))
        self.assertEqual(config["exposure_settings"]["exposure_time"], 2000)
        own.write_text("{bad", encoding="utf-8")
        self.assertEqual(load_serial_settings({"a": 1}, str(own)), {"a": 1})  # damaged: role values

    def test_settings_file_is_per_venue_and_serial(self):
        from Src.calibration import calib_store
        self.addCleanup(calib_store.restore_state, calib_store.state())
        calib_store.CALIB_ROOT = self.temp.name
        calib_store.set_venue("Lab")
        self.assertEqual(Path(calib_store.camera_settings_path("25462483")),
                         Path(self.temp.name) / "Lab" / "camera_settings" / "25462483.yaml")

    def test_disconnected_camera_is_rejected(self):
        self.camera._released = True
        with self.assertRaisesRegex(RuntimeError, "關閉"): self.camera.settings.describe()
        with self.assertRaises(RuntimeError): self.camera.settings.apply("gain", 4)


class CameraTuningPageTests(unittest.TestCase):
    """The shared 「相機參數」 page: edits go to the camera while they change, no apply button."""
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PyQt5.QtWidgets import QApplication, QPushButton
        from Src.UI_Control.widgets import camera_tuning
        cls.app = QApplication.instance() or QApplication([])
        cls.module, cls.button_type = camera_tuning, QPushButton

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.front, self.nodes = fake_camera(self.temp.name)
        self.side, self.side_nodes = fake_camera(self.temp.name, "side")
        self.pair = [self.front, self.side]
        self.locked = ""
        self.page = self.module.CameraTuningPage(lambda: tuple(self.pair), lambda: None,
                                                 lambda: self.locked)
        self.addCleanup(self.page.close)
        self.front_column, self.side_column = self.page.columns

    def test_no_apply_buttons_and_front_left_side_right(self):
        texts = [button.text() for button in self.page.findChildren(self.button_type)]
        self.assertNotIn("套用", texts)
        self.assertNotIn("重新讀取", texts)  # reopening the cameras reads them again
        self.assertIn("正面", self.front_column.title())
        self.assertIn("SNfront", self.front_column.title())
        self.assertIn("SNside", self.side_column.title())
        # The test cameras have no lens control, so those rows are hidden.
        self.assertTrue(self.front_column.rows["focus"][1].isHidden())
        self.assertFalse(self.front_column.rows["gain"][1].isHidden())

    def test_slider_moves_are_written_to_that_camera_and_saved(self):
        before = Path(self.front.config_yaml_path).read_bytes()
        _, slider, spin = self.side_column.rows["gain"]
        slider.setValue(round(1000 * 8 / 29))
        self.page.flush()  # what the throttle timer does a moment later
        [written] = self.side_nodes["Gain"].writes
        self.assertAlmostEqual(written, 8, delta=.05)
        self.assertAlmostEqual(spin.value(), written, places=3)
        saved = yaml.safe_load(Path(self.side.config_yaml_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["gain_settings"]["gain_value"], written)
        self.assertEqual(self.nodes["Gain"].writes, [])
        self.assertEqual(before, Path(self.front.config_yaml_path).read_bytes())
        self.assertIn("已儲存", self.side_column.status.text())

    def test_typed_value_is_applied_without_a_button(self):
        self.front_column.rows["exposure"][2].setValue(1500)
        self.page.flush()
        self.assertEqual(self.nodes["ExposureTime"].writes, [1500])
        self.assertEqual(self.front.full_config["exposure_settings"]["exposure_time"], 1500)

    def test_dragging_sends_only_the_latest_value_per_interval(self):
        slider = self.front_column.rows["gain"][1]
        for value in (100, 200, 300):
            slider.setValue(value)
        self.assertTrue(self.page.apply_timer.isActive())
        self.page.flush()
        self.assertEqual(len(self.nodes["Gain"].writes), 1)

    def test_recording_or_replaced_camera_blocks_pending_edits(self):
        self.front_column.rows["gain"][2].setValue(8)
        self.locked = "錄影中暫停調整"
        self.page.flush()
        self.assertEqual(self.nodes["Gain"].writes, [])
        self.assertFalse(self.front_column.rows["gain"][2].isEnabled())
        self.locked = ""
        self.page.sync()
        self.front_column.rows["gain"][2].setValue(9)
        other, other_nodes = fake_camera(self.temp.name, "other")
        self.pair[0] = other  # the host reopened a different camera in between
        self.page.flush()
        self.assertEqual(self.nodes["Gain"].writes, [])
        self.assertEqual(other_nodes["Gain"].writes, [])
        self.assertIn("SNother", self.front_column.title())

    def test_no_queued_edit_reaches_a_camera_swapped_in_meanwhile(self):
        self.front_column.rows["gain"][2].setValue(8)
        self.front_column.rows["exposure"][2].setValue(1500)
        other, other_nodes = fake_camera(self.temp.name, "other")
        self.pair[0] = other
        self.page.flush()
        self.assertEqual(other_nodes["Gain"].writes, [])
        self.assertEqual(other_nodes["ExposureTime"].writes, [])
        self.assertEqual(self.nodes["ExposureTime"].writes, [])

    def test_wheel_changes_a_control_only_after_it_is_clicked(self):
        from PyQt5.QtCore import QPoint, QPointF, Qt
        from PyQt5.QtGui import QWheelEvent
        slider, spin = self.front_column.rows["gain"][1:]
        self.page.show()
        self.addCleanup(self.page.hide)
        def wheel(widget):
            event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120),
                                Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            self.app.sendEvent(widget, event)
        before = (slider.value(), spin.value())
        wheel(slider)
        wheel(spin)
        self.assertEqual((slider.value(), spin.value()), before)
        self.assertFalse(self.page.apply_timer.isActive())
        self.assertEqual(slider.focusPolicy(), Qt.StrongFocus)
        slider.setFocus()
        self.app.processEvents()
        if slider.hasFocus():  # offscreen platforms may not give focus
            wheel(slider)
            self.assertNotEqual(slider.value(), before[0])

    def test_preview_keeps_colours_and_skips_a_frame_already_shown(self):
        import numpy as np
        column = self.front_column
        column.view.resize(200, 100)
        image = np.zeros((300, 600, 3), np.uint8)
        image[..., 0] = 255  # pure blue in BGR
        column.show_image(image)
        colour = column.view.pixmap().toImage().pixelColor(10, 10)
        self.assertEqual((colour.red(), colour.green(), colour.blue()), (0, 0, 255))
        with patch.object(self.module.cv2, "resize") as resize:
            column.show_image(image)
        resize.assert_not_called()

    def test_messages_never_change_the_image_size(self):
        """A message coming or going (a saved value, the recording lock, an error) must not take
        height from the images: recording used to shrink the previews."""
        from PyQt5.QtWidgets import QLabel
        self.page.refresh()
        self.assertTrue(self.page.status.isHidden())  # open and unlocked: nothing to say
        self.assertFalse(self.front_column.status.isHidden())  # an empty line that keeps its room
        self.assertIn("立即套用", self.front_column.toolTip())
        self.page.resize(1000, 700)
        self.page.show()
        self.addCleanup(self.page.hide)

        def sizes():
            for _ in range(3):
                self.app.processEvents()
            return [column.view.size() for column in self.page.columns]
        before = sizes()
        self.locked = "錄影中暫停調整，停止錄影後即可使用。這一行很長，" * 4
        self.page.sync()
        self.assertEqual(sizes(), before)
        self.assertTrue(self.page.status.isHidden())  # said once per camera, not under the page
        self.assertEqual(self.front_column.status.text(), self.locked)
        shown = QLabel.text(self.front_column.status)  # one line, cut short; the rest in the tooltip
        self.assertLess(len(shown), len(self.locked))
        self.assertTrue(self.locked.startswith(shown.rstrip(".…")))
        self.assertEqual(self.front_column.status.toolTip(), self.locked)
        self.locked = ""
        self.page.sync()
        self.front_column.rows["gain"][2].setValue(8)
        self.page.flush()
        self.assertIn("已儲存", self.front_column.status.text())
        self.assertEqual(sizes(), before)

    def test_guides_are_drawn_on_the_preview_not_the_frame(self):
        import numpy as np
        column = self.front_column
        column.view.resize(600, 300)
        image = np.zeros((300, 600, 3), np.uint8)
        self.page.set_guides(True)
        column.show_image(image)
        self.assertFalse(image.any())  # the camera's frame is left alone
        colour = column.view.pixmap().toImage().pixelColor(200, 10)  # first third line
        self.assertEqual(colour.green(), 255)
        self.page.set_guides(False)
        column.show_image(image)
        self.assertEqual(column.view.pixmap().toImage().pixelColor(200, 10).green(), 0)

    def test_measured_fps_is_shown_beside_each_camera(self):
        rate = [None]
        page = self.module.CameraTuningPage(lambda: tuple(self.pair), lambda: None, fps=lambda: rate[0])
        self.addCleanup(page.close)
        front, side = page.columns
        self.assertNotIn("FPS", front.title())
        rate[0] = 179.64
        page.sync()
        self.assertIn("正面", front.title())
        self.assertIn("179.6 FPS", front.title())
        self.assertIn("179.6 FPS", side.title())
        self.pair[:] = [None, None]
        page.sync()
        self.assertNotIn("FPS", front.title())

    def test_rate_meter_counts_frames_per_window(self):
        from Src.cameras.rate_meter import RateMeter
        now = [0.0]
        meter = RateMeter(window_s=1.0, clock=lambda: now[0])
        self.assertIsNone(meter.value)
        for _ in range(200):  # frames 1/180 s apart: the first full second gives the rate
            meter.tick()
            now[0] += 1 / 180
        self.assertAlmostEqual(meter.value, 180, delta=1)

    def test_failed_write_is_reported_and_value_restored(self):
        with patch.object(self.front.settings, "apply", side_effect=RuntimeError("device gone")):
            self.front_column.rows["gain"][2].setValue(8)
            self.page.flush()
        self.assertIn("device gone", self.front_column.status.text())
        self.assertEqual(self.front_column.rows["gain"][2].value(), 5)

    def test_closed_cameras_show_the_hint(self):
        self.pair[:] = [None, None]
        self.page.sync()
        self.assertIn("連接相機", self.page.status.text())
        self.assertFalse(self.front_column.rows["gain"][1].isEnabled())

    def test_integer_values_snap_to_the_node_step(self):
        from Src.cameras.settings import ControlState
        state = ControlState(10, 0, 100, 5, integer=True)
        self.assertEqual(self.module.snap(state, 12), 10)
        self.assertEqual(self.module.snap(state, 13), 15)
        self.assertEqual(self.module.snap(state, 400), 100)

    def test_float_values_keep_one_decimal_inside_the_camera_range(self):
        from Src.cameras.settings import ControlState
        state = ControlState(5, .25, 7.98)
        self.assertEqual(self.module.snap(state, 3.14159), 3.1)
        self.assertEqual(self.module.snap(state, 7.98), 7.9)  # not 8.0, above the camera's maximum
        self.assertEqual(self.module.snap(state, .2), .3)     # not 0.2, below its minimum
        self.assertEqual(self.module.bounds(state), (.3, 7.9))

    def test_boxes_show_one_decimal_and_never_offer_more_than_the_camera(self):
        exposure = self.front_column.states["exposure"]
        self.assertAlmostEqual(exposure.maximum, 1e6 / 179)  # limited by the frame rate
        for key in ("exposure", "gain", "red", "blue"):
            spin = self.front_column.rows[key][2]
            state = self.front_column.states[key]
            self.assertEqual(spin.decimals(), 1, key)
            self.assertLessEqual(spin.maximum(), state.maximum, key)
            self.assertGreaterEqual(spin.minimum(), state.minimum, key)
        self.front_column.rows["exposure"][1].setValue(self.module.SLIDER_STEPS)
        self.page.flush()
        [written] = self.nodes["ExposureTime"].writes
        self.assertEqual(written, 5586.5)
        self.assertLessEqual(written, exposure.maximum)
        self.assertIn("5586.5", self.front_column.status.text())


if __name__ == "__main__":
    unittest.main()
