"""Player roster file, selector widget and per-pitch recording paths."""
import json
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

from Src.common import players


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "players.json"

    def test_round_trip_keeps_chinese_name(self):
        saved = players.save_roster([{"code": "18", "name": "王小明", "number": "18",
                                      "hand": "left"}], self.file)
        self.assertEqual(players.load_roster(self.file), saved)
        self.assertIn("王小明", self.file.read_text(encoding="utf-8"))

    def test_rejects_bad_code_duplicate_and_missing_name(self):
        good = {"code": "01", "name": "A", "hand": "right"}
        for bad in ({**good, "code": "王"}, {**good, "code": "a/b"}, {**good, "name": " "},
                    {**good, "hand": "both"}):
            with self.assertRaises(ValueError):
                players.save_roster([bad], self.file)
        with self.assertRaises(ValueError):
            players.save_roster([good, {**good, "name": "B"}], self.file)
        self.assertFalse(self.file.exists())

    def test_venue_replaces_team_and_old_rosters_keep_their_value(self):
        self.file.write_text(json.dumps({"schema": players.SCHEMA, "players": [
            {"code": "01", "name": "A", "hand": "right", "team": "實驗室"}]}), encoding="utf-8")
        loaded = players.load_roster(self.file)
        self.assertEqual(loaded[0]["venue"], "實驗室")
        self.assertNotIn("team", loaded[0])
        players.save_roster(loaded, self.file)
        self.assertNotIn("team", self.file.read_text(encoding="utf-8"))
        self.assertEqual(players.VENUES, ("成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室"))

    def test_suggest_code_uses_number_and_stays_unique(self):
        roster = [{"code": "07"}, {"code": "07_1"}]
        self.assertEqual(players.suggest_code([], "7"), "07")
        self.assertEqual(players.suggest_code(roster, "7"), "07_2")
        self.assertEqual(players.suggest_code([], ""), "01")

    def test_folder_is_venue_date_pitcher(self):
        folder = players.pitcher_folder("成大牛棚", "20261201", "01", self.root)
        self.assertEqual(folder, self.root / "NCKU_Bullpen" / "20261201" / "Pitcher01")
        self.assertEqual({players.VENUE_CODES[v] for v in players.VENUES},
                         {"NCKU_Bullpen", "TSG_Bullpen", "KCGH", "Lab"})
        for venue in players.VENUES:
            self.assertTrue(players.VENUE_CODES[venue].isascii())
        with self.assertRaises(ValueError):
            players.pitcher_folder("某球場", "20261201", "01", self.root)
        with self.assertRaises(ValueError):
            players.pitcher_folder("實驗室", "20261201", "王", self.root)

    def test_next_pitch_number_continues_after_restart(self):
        folder = players.pitcher_folder("實驗室", "20261130", "01", self.root)
        self.assertEqual(players.next_pitch_number(folder), 1)
        for name in ("20261130_0901_P01", "20261130_0905_P03", "notes"):
            (folder / name).mkdir(parents=True)
        self.assertEqual(players.next_pitch_number(folder), 4)
        self.assertEqual(players.next_pitch_number(players.pitcher_folder("實驗室", "20261130", "02", self.root)), 1)
        # The same pitcher at another venue starts again from P01.
        self.assertEqual(players.next_pitch_number(players.pitcher_folder("高雄長庚", "20261130", "01", self.root)), 1)


class PlayerUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
        from PyQt5.QtWidgets import QApplication
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        import Src.UI_Control.widgets.player_roster as player_roster
        cls.pitch_widget, cls.player_roster = pitch_widget, player_roster
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "Players" / "players.json"
        players.save_roster([{"code": "18", "name": "王小明", "number": "18", "hand": "left"}],
                            self.file)

    def test_selector_lists_roster_and_emits_choice(self):
        with patch.object(self.player_roster, "load_roster",
                          lambda: players.load_roster(self.file)):
            selector = self.player_roster.PlayerSelector()
            seen = []
            selector.playerChanged.connect(seen.append)
            self.assertIsNone(selector.current_player())
            selector.combo.setCurrentIndex(selector.combo.findData("18"))
            self.assertEqual(seen[-1]["name"], "王小明")
            blocked = self.player_roster.PlayerSelector(can_change=lambda: False)
            blocked.combo.setCurrentIndex(1)
            self.assertIsNone(blocked.current_player())
            self.assertEqual(blocked.combo.currentIndex(), 0)

    def test_editor_picks_venue_from_menu(self):
        dialog = self.player_roster.PlayerEditDialog([])
        items = [dialog.venue.itemText(i) for i in range(dialog.venue.count())]
        self.assertEqual(items, ["（未指定）", "成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室"])
        self.assertFalse(dialog.venue.isEditable())
        old = {"code": "02", "name": "B", "number": "", "hand": "left", "venue": "某球隊", "note": ""}
        edit = self.player_roster.PlayerEditDialog([old], old)
        self.assertEqual(edit.venue.currentData(), "某球隊")  # older free text is not lost

    def test_recording_uses_player_code_and_saves_name(self):
        module = self.pitch_widget
        with patch.object(module.PosePitchTabControl, "load_video_list"):
            tab = module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(tab.deleteLater)
        player = {**players.load_roster(self.file)[0], "venue": "台鋼牛棚"}
        tab.set_current_player(player)
        self.assertTrue(tab.ui.PitcherID.isReadOnly())
        self.assertEqual(tab.venueCombo.currentData(), "台鋼牛棚")  # roster venue as default
        thread = SimpleNamespace(serial_front="F1", serial_side="S1")
        tab.camera = SimpleNamespace(pitch_hand="left", video_thread=thread)
        with patch.object(module, "RECORD_DIR", self.root), \
                patch("Src.cameras.pitch_profiles.get_profile", return_value=None), \
                patch("Src.cameras.pitch_profiles.calibration_path",
                      return_value=self.root / "missing.json"):
            tab._prepare_recording_paths()
            first = Path(tab.output_dir)
            tab._prepare_recording_paths()
        venue_dir, date_dir, pitcher_dir = first.parents[2], first.parents[1], first.parent
        self.assertEqual((venue_dir.name, pitcher_dir.name), ("TSG_Bullpen", "Pitcher18"))
        self.assertEqual(venue_dir.parent, self.root)
        self.assertRegex(date_dir.name, r"^\d{8}$")
        self.assertTrue(first.name.endswith("_P01"))
        self.assertTrue(tab.output_dir.endswith("_P02"))
        self.assertIn("CS_", tab.video_filename_2)
        context = json.loads((first / "recording_context.json").read_text(encoding="utf-8"))
        self.assertEqual(context["pitcher"]["name"], "王小明")
        self.assertEqual(context["pitcher"]["pitch_number"], 1)
        self.assertEqual(context["pitcher"]["recording_venue"], "台鋼牛棚")

        tab.set_current_player(None)
        tab.ui.PitcherID.setText("王 7")
        tab.venueCombo.setCurrentIndex(tab.venueCombo.findData("實驗室"))  # the session menu decides
        with patch.object(module, "RECORD_DIR", self.root), \
                patch("Src.cameras.pitch_profiles.get_profile", return_value=None), \
                patch("Src.cameras.pitch_profiles.calibration_path",
                      return_value=self.root / "missing.json"):
            tab._prepare_recording_paths()
        self.assertEqual(Path(tab.output_dir).parents[2].name, "Lab")
        self.assertIn("Pitcher__7", tab.output_dir)


if __name__ == "__main__":
    unittest.main()
