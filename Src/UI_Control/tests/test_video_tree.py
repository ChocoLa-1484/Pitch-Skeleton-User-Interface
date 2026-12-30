"""2D replay list: one click opens one pitch, whatever folder was clicked before."""
import os
import re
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

    def test_phase_names_stay_apart_and_inside_on_a_narrow_timeline(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QSlider, QWidget
        from Src.UI_Control.widgets.phase_timeline import SliderColorOverlay, phase_segments
        page = QWidget()
        self.addCleanup(page.close)
        page.resize(700, 60)
        slider = QSlider(Qt.Horizontal, page)
        slider.setRange(0, 539)
        page.show()
        for width in (640, 260):  # with the durations and without room for them
            for events in ((200, 215, 237, 243), (2, 6, 9, 11), (505, 520, 532, 538)):
                with self.subTest(width=width, events=events):
                    slider.setGeometry(0, 0, width, 52)
                    overlay = SliderColorOverlay(slider, phase_segments(*events, 180.), 180.)
                    overlay.repaint()
                    self.app.processEvents()
                    rects = overlay.label_rects
                    self.assertEqual(len(rects), 4)
                    self.assertGreaterEqual(rects[0].left(), 0)
                    self.assertLessEqual(rects[-1].right(), overlay.width())
                    for left, right in zip(rects, rects[1:]):
                        self.assertGreaterEqual(right.left() - left.right(), overlay.LABEL_GAP)
                    overlay.deleteLater()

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
            label.setText("第540幀 候選")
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

    def build_record(self):
        record = self.root / "Record"
        for venue, day, pitcher, pitch in (("NCKU_Bullpen", "20261201", "WangHsiaoMing", "20261201_1000_P01"),
                                           ("NCKU_Bullpen", "20261201", "ChenTa", "20261201_1010_P01"),
                                           ("NCKU_Bullpen", "20250828", "UnNamed01", "20250828_0903_P01"),
                                           ("Lab", "20261202", "WangHsiaoMing", "20261202_0900_P01"),
                                           ("TSG_Bullpen", "20260327", "UnNamed01", "20260327_1404_P01")):
            folder = record / venue / day / pitcher / pitch
            folder.mkdir(parents=True)
            for side in ("CF", "CS"):
                (folder / f"{side}_{pitch}.mp4").write_bytes(b"")
        roster = [{"code": "WangHsiaoMing", "name": "王小明", "english_name": "Wang Hsiao-Ming",
                   "hand": "right", "venue": "成大牛棚"},
                  {"code": "LabTester", "name": "實驗員", "english_name": "Lab Tester",
                   "hand": "right", "venue": "實驗室"}]
        patcher = patch.object(self.module, "load_roster", return_value=roster)
        patcher.start()
        self.addCleanup(patcher.stop)
        old = self.root / "Db_old" / "Record" / "Day" / "P09"  # Db_old is old 成大牛棚 data too
        old.mkdir(parents=True)
        (old / "CS_old.mp4").write_bytes(b"")
        self.tab.old_record_dir = self.root / "Db_old" / "Record"
        self.tab.load_video_list(str(record))

    def menu(self):
        combo = self.tab.replayPitcherCombo
        return [combo.itemText(i) for i in range(combo.count())]

    def visible_top(self):
        root = self.tab.tree.invisibleRootItem()
        return [root.child(i).text(0) for i in range(root.childCount()) if not root.child(i).isHidden()]

    def visible_pitches(self):
        found = []

        def walk(item, path):
            for i in range(item.childCount()):
                child = item.child(i)
                if not child.isHidden():
                    if re.fullmatch(r"\d{8}_\d{4}_P\d\d", child.text(0)):
                        found.append("/".join(path + [child.text(0)]))
                    walk(child, path + [child.text(0)])
        walk(self.tab.tree.invisibleRootItem(), [])
        return sorted(found)

    def test_replay_lists_one_pitcher_and_follows_the_roster_choice(self):
        self.build_record()
        combo = self.tab.replayPitcherCombo
        self.assertEqual(self.tab.current_venue(), "成大牛棚")
        # Only this venue's players and recordings; old data belongs to 成大牛棚.
        self.assertEqual(self.menu(), ["全部選手", "王小明（WangHsiaoMing）", "ChenTa",
                                       "舊資料（UnNamed、Db_old）"])
        self.assertEqual(self.visible_top(), ["NCKU_Bullpen", "舊資料（Db_old）"])
        self.assertEqual(len(self.visible_pitches()), 3)
        # Choosing the player in the live tab switches the replay list to that player.
        self.tab.set_current_player({"code": "WangHsiaoMing", "name": "王小明", "hand": "right"})
        self.assertEqual(combo.currentData(), "WangHsiaoMing")
        self.assertEqual(self.visible_pitches(), ["NCKU_Bullpen/20261201/WangHsiaoMing/20261201_1000_P01"])
        self.assertEqual(self.visible_top(), ["NCKU_Bullpen"])
        # It can still be changed by hand, and a reload keeps the choice.
        combo.setCurrentIndex(combo.findData(self.module.REPLAY_OTHERS))
        self.assertEqual(self.visible_pitches(), ["NCKU_Bullpen/20250828/UnNamed01/20250828_0903_P01"])
        self.assertEqual(self.visible_top(), ["NCKU_Bullpen", "舊資料（Db_old）"])
        self.tab.load_video_list(str(self.root / "Record"))
        self.assertEqual(combo.currentData(), self.module.REPLAY_OTHERS)
        self.tab.set_current_player(None)
        self.assertEqual(len(self.visible_pitches()), 3)

    def test_lab_shows_its_own_players_and_no_old_data(self):
        self.build_record()
        self.tab.set_venue("實驗室")
        self.assertEqual(self.menu(), ["全部選手", "實驗員（LabTester）", "WangHsiaoMing"])
        self.assertEqual(self.visible_top(), ["Lab"])
        self.assertEqual(self.visible_pitches(), ["Lab/20261202/WangHsiaoMing/20261202_0900_P01"])
        self.tab.set_venue("成大牛棚")
        self.assertIn("舊資料（UnNamed、Db_old）", self.menu())

    def test_other_bullpen_lists_its_own_old_data_without_db_old(self):
        self.build_record()
        self.tab.set_venue("台鋼牛棚")
        self.assertEqual(self.menu(), ["全部選手", "舊資料（UnNamed）"])
        combo = self.tab.replayPitcherCombo
        combo.setCurrentIndex(combo.findData(self.module.REPLAY_OTHERS))
        self.assertEqual(self.visible_top(), ["TSG_Bullpen"])
        self.assertEqual(self.visible_pitches(), ["TSG_Bullpen/20260327/UnNamed01/20260327_1404_P01"])

    def test_new_player_without_recordings_shows_an_empty_list(self):
        self.build_record()
        self.tab.set_current_player({"code": "NewGuy", "name": "新人", "hand": "left",
                                     "venue": "成大牛棚"})
        self.assertEqual(self.tab.replayPitcherCombo.currentText(), "NewGuy（尚無錄影）")
        self.assertEqual(self.visible_pitches(), [])

    def test_single_video_click_opens_that_pitch_side_view(self):
        video = self.dataset.child(0).child(0)
        self.assertEqual(video.text(0), "CF_a.mp4")
        self.click(video)
        self.assertEqual(os.path.basename(self.opened[-1][0]), "CS_a.mp4")


if __name__ == "__main__":
    unittest.main()
