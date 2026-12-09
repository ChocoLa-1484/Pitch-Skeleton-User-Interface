"""Choosing another video while the previous one is still being read (VideoLoader)."""
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(UI_DIR.parents[1]))


class VideoLoaderSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main  # noqa: F401  the application's Qt/SDK DLL order
        from PyQt5.QtWidgets import QApplication
        import cv2
        import numpy as np
        from Src.cameras.video_control import VideoLoader
        cls.cv2, cls.np, cls.VideoLoader = cv2, np, VideoLoader
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def video(self, name, frames, size):
        path = os.path.join(self.temp.name, name)
        writer = self.cv2.VideoWriter(path, self.cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        for i in range(frames):
            writer.write(self.np.full((size[1], size[0], 3), (i * 20) % 250, self.np.uint8))
        writer.release()
        return path

    def wait(self, loader, seconds=20):
        end = time.monotonic() + seconds
        while (loader.is_loading or loader._replaced_loads) and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)
        for _ in range(20):  # anything still queued from a replaced read
            self.app.processEvents()
            time.sleep(0.005)

    def test_only_the_last_chosen_video_is_loaded(self):
        first = self.video("CS_first.mp4", 60, (320, 240))
        second = self.video("CS_second.mp4", 7, (160, 120))
        loader = self.VideoLoader()
        loader.loadVideo(first, first)
        loader.loadVideo(second, second)  # chosen while the first may still be read
        self.wait(loader)
        self.assertFalse(loader.is_loading)
        self.assertEqual(loader._replaced_loads, [])
        self.assertEqual(loader.video_name, "CS_second")
        self.assertEqual(loader.total_frames, 7)
        self.assertEqual(loader.video_size, (160, 120))
        self.assertEqual(len(loader.video_frames), 7)


if __name__ == "__main__":
    unittest.main()
