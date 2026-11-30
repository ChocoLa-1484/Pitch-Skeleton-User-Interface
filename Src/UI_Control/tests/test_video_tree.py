"""2D replay list: one click opens one pitch, whatever folder was clicked before."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.path.insert(0, str(UI_DIR.parents[1]))


class VideoTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
        from PyQt5.QtWidgets import QApplication, QAbstractItemView
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        cls.module, cls.views = pitch_widget, QAbstractItemView
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        # Dataset folder (no videos of its own) > pitch folders > videos.
        for pitch, names in (("P01", ("CF_a.mp4", "CS_a.mp4")), ("P02", ("CS_b.mp4",))):
            folder = root / "Dataset" / pitch
            folder.mkdir(parents=True)
            for name in names:
                (folder / name).write_bytes(b"")
        self.root = root
        with patch.object(self.module.PosePitchTabControl, "load_video_list"):
            self.tab = self.module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(self.close_tab)
        self.tab.old_record_dir = root / "no_old_data"  # keep the real Db_old out of these tests
        self.tab.load_video_list(str(root))
        self.opened = []
        self.tab._open_replay_videos = self.opened.append
        self.tab.load_cumulative_json_data = Mock()
        self.dataset = self.tab.tree.topLevelItem(0)

    def close_tab(self):
        self.tab.timer.stop()
        self.app.removeEventFilter(self.tab)
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()

    def click(self, item):
        self.tab.tree.setCurrentItem(item)  # what a plain mouse click does
        self.app.processEvents()

    def test_click_selects_one_item_and_ctrl_adds(self):
        self.assertEqual(self.tab.tree.selectionMode(), self.views.ExtendedSelection)

    def test_dataset_folder_expands_and_does_not_block_later_clicks(self):
        self.assertEqual(self.dataset.text(0), "Dataset")
        self.dataset.setExpanded(False)
        self.click(self.dataset)
        self.assertTrue(self.dataset.isExpanded())
        self.assertEqual(self.opened, [])
        first, second = self.dataset.child(0), self.dataset.child(1)
        self.click(first)
        self.click(second)
        self.assertEqual([[os.path.basename(p) for p in paths] for paths in self.opened],
                         [["CS_a.mp4"], ["CS_b.mp4"]])
        self.assertEqual(self.tab.tree.selectedItems(), [second])

    def test_click_runs_the_real_loading_path(self):
        """The click must reach the video loader (a missing import once stopped it)."""
        del self.tab._open_replay_videos  # use the real method
        first = self.dataset.child(0)
        errors = []
        with patch.object(self.tab.video_loader, "loadVideo") as load, \
                patch.object(self.tab, "checkVideoLoad"), \
                patch.object(self.tab, "display_roi_from_json"), \
                patch.object(sys, "excepthook", lambda *exc: errors.append(exc[1])):
            self.click(first)
        self.assertEqual(errors, [])  # exceptions in Qt slots do not fail a test by themselves
        load.assert_called_once()
        self.assertEqual([os.path.basename(p) for p in load.call_args.args], ["CS_a.mp4", "CS_a.mp4"])
        self.assertTrue(self.tab.single_video_mode)

    def test_no_file_picker_and_labels_have_their_own_tab(self):
        self.assertFalse(hasattr(self.tab, "selectVideoButton"))
        self.assertFalse(hasattr(self.tab, "select_video_files"))
        tabs = self.tab.ui.tabWidget
        titles = [tabs.tabText(i) for i in range(tabs.count())]
        self.assertEqual(titles[titles.index("回放") + 1], "關鍵幀標註")
        page = tabs.widget(titles.index("關鍵幀標註"))
        self.assertTrue(page.isAncestorOf(self.tab.label_panel))
        self.assertFalse(tabs.widget(titles.index("回放")).isAncestorOf(self.tab.label_panel))

    def load_fake_clip(self, total=540, fps=180.):
        import numpy as np
        loader = self.tab.video_loader
        loader.video_fps, loader.total_frames = fps, total
        loader.video_frames = loader.video_frames_2 = [np.zeros((4, 4, 3), np.uint8)] * total
        loader.video_name = loader.video_name_2 = "clip"
        self.tab.is_video = True  # set by the real loading path
        self.tab.initFrameSlider()

    def test_phase_durations_are_readable_and_do_not_overlap(self):
        self.load_fake_clip()
        tab = self.tab
        tab.window().resize(1600, 900)
        tab.show()
        # Short phases close together: the case where labels used to collide.
        tab.preparation_frame, tab.foot_contact_frame = 200, 215
        tab.max_shoulder_angle_frame, tab.wrist_speed_frame = 237, 243
        tab._update_phase_segments()
        overlay = tab.overlay
        overlay.repaint()
        self.app.processEvents()
        self.assertGreaterEqual(overlay.label_font().pointSize(), 12)
        rects = overlay.label_rects
        self.assertEqual(len(rects), 4)
        for rect in rects:
            self.assertGreaterEqual(rect.top(), 0)
            self.assertLessEqual(rect.bottom(), overlay.height())
            self.assertGreaterEqual(rect.height(), overlay.fontMetrics().height() - 1)
        for left, right in zip(rects, rects[1:]):
            self.assertLess(left.right(), right.left())

    def test_time_shows_whole_clip_and_labels_show_the_current_frame(self):
        self.load_fake_clip()
        self.tab.ui.skeletonVideoCheckBox.setChecked(False)
        self.tab.preparation_frame, self.tab.wrist_speed_frame = 100, 300
        self.tab.ui.frameSlider.setValue(90)
        self.assertEqual(self.tab.ui.frameNumLabel.text(), "0.50 / 2.99 s")
        self.assertIn("第 90 幀", self.tab.label_frame.text())
        self.assertIn("共 540 幀", self.tab.label_frame.text())
        # The window stylesheet sets 10pt everywhere, so check the polished font.
        import Src.UI_Control.widgets.appearance as appearance
        self.tab.setStyleSheet(appearance.STYLESHEET)
        ui = self.tab.ui
        for widget, size in ((ui.frameNumLabel, 12), (self.tab.label_frame, 16),
                             (ui.footContact_label, 12), (ui.maxER_label, 12), (ui.release_label, 12),
                             (ui.MER_label, 12)):
            widget.ensurePolished()
            self.assertGreaterEqual(widget.font().pointSize(), size, widget.objectName())
        self.tab.window().resize(1366, 768)
        self.tab.show()
        for label in (ui.footContact_label, ui.maxER_label, ui.release_label):
            label.setText("第540幀（候選）")
        self.app.processEvents()
        for label in (ui.footContact_label, ui.maxER_label, ui.release_label):
            self.assertGreaterEqual(label.width(), label.sizeHint().width())

    def test_playback_speed_sits_with_the_replay_list(self):
        speed = self.tab.ui.slowMotionInput
        self.assertIs(speed.parentWidget(), self.tab.tree.parentWidget())
        self.assertTrue(self.tab.ui.comboBox.isHidden())
        self.assertEqual(self.tab._get_video_end_delay_ms(), 5000)

    def test_old_recordings_follow_as_one_folder_and_still_open(self):
        old = self.root / "Db_old" / "Record" / "Db_Ncku" / "P09"
        old.mkdir(parents=True)
        (old / "CS_old.mp4").write_bytes(b"")
        self.tab.old_record_dir = self.root / "Db_old" / "Record"
        self.tab.load_video_list(str(self.root / "Dataset"))
        tree = self.tab.tree
        last = tree.topLevelItem(tree.topLevelItemCount() - 1)
        self.assertEqual(last.text(0), "舊資料（Db_old）")
        self.assertEqual(tree.topLevelItem(0).text(0), "P01")  # new recordings come first
        self.click(last.child(0).child(0))
        self.assertEqual(os.path.basename(self.opened[-1][0]), "CS_old.mp4")

    def test_single_video_click_opens_that_pitch_side_view(self):
        video = self.dataset.child(0).child(0)
        self.assertEqual(video.text(0), "CF_a.mp4")
        self.click(video)
        self.assertEqual(os.path.basename(self.opened[-1][0]), "CS_a.mp4")


if __name__ == "__main__":
    unittest.main()
