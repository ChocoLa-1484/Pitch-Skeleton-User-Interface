"""Which person detector runs by default, and when it falls back to YOLOv8-s."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Src.pose import person_detector


class DefaultDetectorTests(unittest.TestCase):
    def test_yolo26m_is_the_default_and_installed_by_install_bat(self):
        self.assertEqual(person_detector.DEFAULT_DETECTOR, 'yolo26m')
        spec = person_detector.DETECTORS[person_detector.DEFAULT_DETECTOR]
        self.assertEqual(spec['backend'], 'ultralytics')
        lock = (ROOT / 'environment/requirements-lock.txt').read_text(encoding='utf-8').split()
        self.assertTrue(any(line.startswith('ultralytics==') for line in lock))
        install = (ROOT / 'install.bat').read_text(encoding='utf-8')
        self.assertIn('for %%f in (epoch_210.pth {}) do'.format(spec['weights'].name), install)
        self.assertIn(":download_detector", install)


class ResolveDetectorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.ultralytics_installed = True
        detectors = {
            'yolo26m': {'backend': 'ultralytics', 'weights': self.folder / 'yolo26m.pt'},
            'yolov8s': {'backend': 'mmdet', 'config': 'yolov8s.py', 'weights': self.folder / 'yolov8s.pth'},
        }
        find_spec = lambda name: object() if self.ultralytics_installed else None
        for patcher in (patch.dict(person_detector.DETECTORS, detectors, clear=True),
                        patch.dict(os.environ),
                        patch.object(person_detector.importlib.util, 'find_spec', side_effect=find_spec)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop('PITCH_DETECTOR', None)

    def weights(self, *names):
        for name in names:
            (self.folder / name).write_bytes(b'w')

    def resolve(self, name=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            chosen, _ = person_detector.resolve_detector(name)
        return chosen, out.getvalue()

    def test_default_is_yolo26m_when_it_can_run(self):
        self.weights('yolo26m.pt', 'yolov8s.pth')
        self.assertEqual(self.resolve(), ('yolo26m', ''))

    def test_default_falls_back_to_yolov8s_without_weights_or_package(self):
        self.weights('yolov8s.pth')
        chosen, message = self.resolve()
        self.assertEqual(chosen, 'yolov8s')
        self.assertIn('install.bat', message)
        self.weights('yolo26m.pt')
        self.ultralytics_installed = False
        self.assertEqual(self.resolve()[0], 'yolov8s')

    def test_explicit_choice_never_falls_back(self):
        self.weights('yolov8s.pth')
        with self.assertRaises(FileNotFoundError):
            self.resolve('yolo26m')
        os.environ['PITCH_DETECTOR'] = 'yolo26m'
        with self.assertRaises(FileNotFoundError):
            self.resolve()
        os.environ['PITCH_DETECTOR'] = 'YOLOv8s'
        self.assertEqual(self.resolve(), ('yolov8s', ''))

    def test_missing_everything_reports_the_default_weights(self):
        with self.assertRaises(FileNotFoundError) as caught:
            self.resolve()
        self.assertIn('yolo26m.pt', str(caught.exception))
        with self.assertRaises(ValueError):
            self.resolve('yolo99')


if __name__ == '__main__':
    unittest.main()
