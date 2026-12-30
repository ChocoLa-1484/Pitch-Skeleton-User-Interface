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
        saved = players.save_roster([{"name": "王小明", "english_name": " Wang  Hsiao-Ming ",
                                      "hand": "left"}], self.file)
        self.assertEqual(players.load_roster(self.file), saved)
        self.assertIn("王小明", self.file.read_text(encoding="utf-8"))
        # The folder name comes from the English name; jersey numbers are no longer kept.
        self.assertEqual(saved[0]["english_name"], "Wang Hsiao-Ming")
        self.assertEqual(saved[0]["code"], "WangHsiaoMing")
        self.assertNotIn("number", saved[0])

    def test_rejects_bad_code_duplicate_and_missing_name(self):
        good = {"code": "Amy", "name": "A", "english_name": "Amy", "hand": "right"}
        for bad in ({**good, "code": "王"}, {**good, "code": "a/b"}, {**good, "name": " "},
                    {**good, "hand": "lefty"}, {**good, "english_name": "王小明"},
                    {**good, "code": "", "english_name": "Un Named"}):
            with self.assertRaises(ValueError):
                players.save_roster([bad], self.file)
        with self.assertRaises(ValueError):
            players.save_roster([good, {**good, "name": "B"}], self.file)
        self.assertFalse(self.file.exists())

    def test_players_who_throw_with_both_hands(self):
        saved = players.save_roster([{"name": "雙投", "english_name": "Shuang Tou", "hand": "both"}],
                                    self.file)
        self.assertEqual(players.load_roster(self.file)[0]["hand"], "both")
        self.assertIn("兩手", players.player_label(saved[0]))

    def test_venue_replaces_team_and_old_rosters_keep_their_value(self):
        self.file.write_text(json.dumps({"schema": players.SCHEMA, "players": [
            {"code": "01", "name": "A", "number": "01", "hand": "right", "team": "實驗室"}]}),
            encoding="utf-8")
        loaded = players.load_roster(self.file)
        self.assertEqual(loaded[0]["venue"], "實驗室")
        self.assertNotIn("team", loaded[0])
        # A roster saved before English names: an English name is filled in, the folder stays.
        self.assertEqual((loaded[0]["english_name"], loaded[0]["code"]), ("A", "01"))
        players.save_roster(loaded, self.file)
        self.assertNotIn("team", self.file.read_text(encoding="utf-8"))
        self.assertEqual(players.VENUES, ("成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室"))

    def test_height_is_optional_and_checked(self):
        normalize, find = players.normalize_player, players.find_player
        player = {"code": "Lin", "name": "林子偉", "hand": "right"}
        for typed, saved in ((None, None), ("", None), ("181.5", 181.5), (181.5, 181.5)):
            self.assertEqual(normalize({**player, "height_cm": typed})["height_cm"], saved)
        for typed in ("1.81", "181cm", "0", 300):
            with self.assertRaisesRegex(ValueError, "身高"):
                normalize({**player, "height_cm": typed})
        self.assertIsNone(normalize(player)["height_cm"])  # rosters saved before
        self.assertEqual(find([normalize(player)], "lin")["code"], "Lin")
        self.assertIsNone(find([normalize(player)], "UnNamed01"))

    def test_folder_name_comes_from_english_name_and_stays_unique(self):
        self.assertEqual(players.name_to_code("Lin Tzu-Wei"), "LinTzuWei")
        self.assertEqual(players.name_to_code("chen ta"), "ChenTa")
        self.assertEqual(players.name_to_code(""), "")
        roster = [{"code": "LinTzuWei"}, {"code": "lintzuwei2"}]
        self.assertEqual(players.unique_code([], "Lin Tzu-Wei"), "LinTzuWei")
        self.assertEqual(players.unique_code(roster, "Lin Tzu-Wei"), "LinTzuWei3")
        self.assertTrue(players.is_unnamed("UnNamed") and players.is_unnamed("UnNamed01"))
        self.assertFalse(players.is_unnamed("LinTzuWei"))

    def test_romanize_gives_taiwan_passport_style(self):
        self.assertEqual(players.romanize(" Lin  Tzu-Wei "), "Lin Tzu-Wei")  # already English
        self.assertEqual(players.romanize(""), "")
        table = {"林子偉": ["lin", "zi", "wei"], "楊乃諺": ["yang", "nai", "yan"],
                 "歐陽娜娜": ["ou", "yang", "na", "na"], "張育成": ["zhang", "yu", "cheng"],
                 "呂學": ["lv", "xue"]}
        fake = SimpleNamespace(Style=SimpleNamespace(NORMAL="normal"),
                               lazy_pinyin=lambda name, style: table[name])
        with patch.dict(sys.modules, {"pypinyin": fake}):
            self.assertEqual(players.romanize("林子偉"), "Lin Tzu-Wei")
            self.assertEqual(players.romanize("楊乃諺"), "Yang Nai-Yen")
            self.assertEqual(players.romanize("歐陽娜娜"), "Ouyang Na-Na")
            self.assertEqual(players.romanize("張育成"), "Chang Yu-Cheng")
            self.assertEqual(players.romanize("呂學"), "Lu Hsueh")
        with patch.dict(sys.modules, {"pypinyin": None}):  # not installed: the user types it
            self.assertEqual(players.romanize("林子偉"), "")

    def test_wade_giles_follows_taiwan_passport_spelling(self):
        expected = {"zhang": "chang", "chen": "chen", "huang": "huang", "cai": "tsai", "xu": "hsu",
                    "zheng": "cheng", "xie": "hsieh", "guo": "kuo", "hong": "hung", "zeng": "tseng",
                    "qiu": "chiu", "lai": "lai", "zhou": "chou", "ye": "yeh", "zhuang": "chuang",
                    "lv": "lu", "jiang": "chiang", "he": "ho", "luo": "lo", "ke": "ko", "zhuo": "cho",
                    "ruan": "juan", "dong": "tung", "deng": "teng", "xue": "hsueh", "yue": "yueh",
                    "jun": "chun", "quan": "chuan", "yuan": "yuan", "yong": "yung", "xiong": "hsiung",
                    "gui": "kuei", "hui": "hui", "shuo": "shuo", "duo": "to", "zhi": "chih", "ri": "jih",
                    "zi": "tzu", "si": "szu", "er": "erh", "yi": "yi", "you": "yu", "yu": "yu",
                    "yan": "yen", "lian": "lien", "tie": "tieh", "nai": "nai", "hai": "hai",
                    "bo": "po", "ge": "ko", "de": "te", "ze": "tse", "nü": "nu", "wu": "wu", "an": "an"}
        self.assertEqual({p: players.wade_giles(p) for p in expected}, expected)

    def test_folder_is_venue_date_pitcher(self):
        folder = players.pitcher_folder("成大牛棚", "20261201", "LinTzuWei", self.root)
        self.assertEqual(folder, self.root / "NCKU_Bullpen" / "20261201" / "LinTzuWei")
        self.assertFalse(players.has_recordings("LinTzuWei", self.root))
        folder.mkdir(parents=True)
        self.assertTrue(players.has_recordings("LinTzuWei", self.root))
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
        players.save_roster([{"name": "王小明", "english_name": "Wang Hsiao-Ming", "hand": "left"}],
                            self.file)

    def test_selector_lists_roster_and_emits_choice(self):
        with patch.object(self.player_roster, "load_roster",
                          lambda: players.load_roster(self.file)):
            selector = self.player_roster.PlayerSelector()
            seen = []
            selector.playerChanged.connect(seen.append)
            self.assertIsNone(selector.current_player())
            selector.combo.setCurrentIndex(selector.combo.findData("WangHsiaoMing"))
            self.assertEqual(seen[-1]["name"], "王小明")
            blocked = self.player_roster.PlayerSelector(can_change=lambda: False)
            blocked.combo.setCurrentIndex(1)
            self.assertIsNone(blocked.current_player())
            self.assertEqual(blocked.combo.currentIndex(), 0)

    def test_selector_lists_only_the_venues_players(self):
        roster = [{"code": "01", "name": "A", "english_name": "A", "hand": "right", "venue": "成大牛棚"},
                  {"code": "02", "name": "B", "english_name": "B", "hand": "right", "venue": "台鋼牛棚"},
                  {"code": "03", "name": "C", "english_name": "C", "hand": "left"}]
        players.save_roster(roster, self.file)
        with patch.object(self.player_roster, "load_roster", lambda: players.load_roster(self.file)):
            selector = self.player_roster.PlayerSelector()
            seen = []
            selector.playerChanged.connect(seen.append)
            selector.set_venue("成大牛棚")
            names = [selector.combo.itemText(i) for i in range(selector.combo.count())]
            self.assertEqual(names, ["（未登記）", "A"])
            selector.combo.setCurrentIndex(selector.combo.findData("01"))
            self.assertEqual(seen[-1]["name"], "A")
            # Moving to another venue drops a player who is not registered there.
            selector.set_venue("台鋼牛棚")
            self.assertEqual(selector.combo.itemText(1), "B")
            self.assertIsNone(selector.current_player())
            self.assertIsNone(seen[-1])
            dialog = self.player_roster.RosterDialog(selector.players, default_venue=selector.venue)
            with patch.object(self.player_roster.PlayerEditDialog, "exec_", return_value=False) as run:
                dialog.add()
            new = run.call_args  # the edit dialog was built with the venue preselected
            self.assertIsNotNone(new)
        added = self.player_roster.PlayerEditDialog([], default_venue="台鋼牛棚")
        self.assertEqual(added.venue.currentData(), "台鋼牛棚")

    def test_venue_row_sits_above_the_player_row(self):
        module = self.pitch_widget
        with patch.object(module.PosePitchTabControl, "load_video_list"):
            tab = module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(tab.deleteLater)
        first = tab.ui.verticalLayout_10.itemAt(0).layout()
        widgets = [first.itemAt(i).widget() for i in range(first.count())]
        self.assertIn(tab.venueCombo, widgets)
        self.assertIs(tab.ui.verticalLayout_10.itemAt(1).layout(), tab.ui.horizontalLayout_6)

    def test_editor_picks_venue_from_menu(self):
        dialog = self.player_roster.PlayerEditDialog([])
        items = [dialog.venue.itemText(i) for i in range(dialog.venue.count())]
        self.assertEqual(items, ["（未指定）", "成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室"])
        self.assertFalse(dialog.venue.isEditable())
        old = {"code": "02", "name": "B", "english_name": "B", "hand": "left", "venue": "某球隊", "note": ""}
        edit = self.player_roster.PlayerEditDialog([old], old)
        self.assertEqual(edit.venue.currentData(), "某球隊")  # older free text is not lost

    def test_recording_uses_player_code_and_saves_name(self):
        module = self.pitch_widget
        with patch.object(module.PosePitchTabControl, "load_video_list"):
            tab = module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(tab.deleteLater)
        player = {**players.load_roster(self.file)[0], "venue": "高雄長庚"}
        tab.set_current_player(player)
        self.assertTrue(tab.ui.PitcherID.isReadOnly())
        # The venue also selects calibration, so a player's roster venue does not change it.
        self.assertEqual(tab.venueCombo.currentData(), players.DEFAULT_VENUE)
        tab.venueCombo.setCurrentIndex(tab.venueCombo.findData("台鋼牛棚"))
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
        self.assertEqual((venue_dir.name, pitcher_dir.name), ("TSG_Bullpen", "WangHsiaoMing"))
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
        # Back to 「未登記」: the roster player's name does not stay; the pitcher is UnNamed.
        self.assertEqual(tab.ui.PitcherID.text(), "UnNamed")
        self.assertFalse(tab.ui.PitcherID.isReadOnly())
        tab.ui.PitcherID.setText("chen ta 7")
        tab.venueCombo.setCurrentIndex(tab.venueCombo.findData("實驗室"))  # the session menu decides
        with patch.object(module, "RECORD_DIR", self.root), \
                patch("Src.cameras.pitch_profiles.get_profile", return_value=None), \
                patch("Src.cameras.pitch_profiles.calibration_path",
                      return_value=self.root / "missing.json"):
            tab._prepare_recording_paths()
        self.assertEqual(Path(tab.output_dir).parents[2].name, "Lab")
        self.assertEqual(Path(tab.output_dir).parent.name, "ChenTa7")
        self.assertIn("_ChenTa7_P01", tab.video_filename)
        # Nobody chosen and no name typed: the pitch goes to UnNamed.
        tab.ui.PitcherID.setText("")
        with patch.object(module, "RECORD_DIR", self.root), \
                patch("Src.cameras.pitch_profiles.get_profile", return_value=None), \
                patch("Src.cameras.pitch_profiles.calibration_path",
                      return_value=self.root / "missing.json"):
            tab._prepare_recording_paths()
        self.assertEqual(Path(tab.output_dir).parent.name, "UnNamed")
        self.assertIn("_UnNamed_P01", tab.video_filename_2)
        tab.onPitcherIDConfirmed()  # 「確定」 with the box cleared shows UnNamed again
        self.assertEqual(tab.ui.PitcherID.text(), "UnNamed")

    def test_unregistered_pitcher_starts_as_unnamed(self):
        module = self.pitch_widget
        with patch.object(module.PosePitchTabControl, "load_video_list"):
            tab = module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(tab.deleteLater)
        self.assertIsNone(tab.current_player)
        self.assertEqual(tab.ui.PitcherID.text(), "UnNamed")
        tab.ui.PitcherID.setText("Lin")
        tab.set_current_player(None)  # still unregistered: a typed name is kept
        self.assertEqual(tab.ui.PitcherID.text(), "Lin")


class PlayerEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
        from PyQt5.QtWidgets import QApplication
        import Src.UI_Control.widgets.player_roster as player_roster
        cls.player_roster = player_roster
        cls.app = QApplication.instance() or QApplication([])

    def make(self, *args, recorded=False, **kwargs):
        with patch.object(self.player_roster, "has_recordings", return_value=recorded):
            return self.player_roster.PlayerEditDialog(*args, **kwargs)

    def test_editor_has_no_jersey_number(self):
        dialog = self.make([])
        form = dialog.layout()
        labels = [form.itemAt(i, form.LabelRole).widget().text() for i in range(form.rowCount())
                  if form.itemAt(i, form.LabelRole) is not None]
        self.assertEqual(labels, ["姓名 *", "英文名字 *", "錄影資料夾", "投球手別", "身高", "場地", "備註"])

    def test_editor_saves_the_height(self):
        dialog = self.make([])
        dialog.name.setText("王小明")
        dialog.english.setText("Wang Hsiao-Ming")
        dialog.body_height.setText("178")
        dialog.accept()
        self.assertEqual(dialog.result_player["height_cm"], 178.)
        dialog = self.make([dialog.result_player], dialog.result_player)
        self.assertEqual(dialog.body_height.text(), "178")
        dialog.body_height.setText("")
        dialog.accept()
        self.assertIsNone(dialog.result_player["height_cm"])

    def test_english_name_follows_chinese_name_until_edited(self):
        dialog = self.make([{"code": "LinTzuWei"}])
        with patch.object(self.player_roster, "romanize",
                          lambda name: {"林子偉": "Lin Tzu-Wei"}.get(name, "")):
            dialog.name.setText("林子偉")
            dialog.name.textEdited.emit("林子偉")
            self.assertEqual(dialog.english.text(), "Lin Tzu-Wei")
            self.assertEqual(dialog.folder.text(), "LinTzuWei2")  # another player has LinTzuWei
            dialog.english.setText("Lin Tzu Wei Jr")
            dialog.english.textEdited.emit("Lin Tzu Wei Jr")
            dialog.name.textEdited.emit("林子偉")  # a typed English name is not overwritten
            self.assertEqual(dialog.english.text(), "Lin Tzu Wei Jr")
            dialog.accept()
        self.assertEqual(dialog.result_player["code"], "LinTzuWeiJr")
        self.assertEqual(dialog.result_player["english_name"], "Lin Tzu Wei Jr")

    def test_folder_name_is_kept_once_the_player_has_recordings(self):
        player = {"code": "LinTzuWei", "name": "林子偉", "english_name": "Lin Tzu-Wei",
                  "hand": "right", "venue": "", "note": ""}
        locked = self.make([player], player, recorded=True)
        locked.english.setText("Lin Tzu-Wei Jr")
        locked.english.textEdited.emit("Lin Tzu-Wei Jr")
        self.assertIn("LinTzuWei", locked.folder.text())
        locked.accept()
        self.assertEqual(locked.result_player["code"], "LinTzuWei")
        self.assertEqual(locked.result_player["english_name"], "Lin Tzu-Wei Jr")
        free = self.make([player], player)
        free.english.setText("Lin Tzu-Wei Jr")
        free.accept()
        self.assertEqual(free.result_player["code"], "LinTzuWeiJr")

    def test_editor_offers_both_hands(self):
        dialog = self.make([])
        self.assertEqual([dialog.hand.itemData(i) for i in range(dialog.hand.count())],
                         ["right", "left", "both"])
        self.assertIn("自動偵測", dialog.hand.toolTip())
        player = {"code": "ShuangTou", "name": "雙投", "english_name": "Shuang Tou",
                  "hand": "both", "venue": "", "note": ""}
        edit = self.make([player], player)
        self.assertEqual(edit.hand.currentData(), "both")
        edit.accept()
        self.assertEqual(edit.result_player["hand"], "both")

    def test_editor_refuses_missing_english_name(self):
        dialog = self.make([])
        dialog.name.setText("林子偉")
        with patch("Src.common.players.romanize", return_value=""), \
                patch.object(self.player_roster.QMessageBox, "warning") as warn:
            dialog.accept()
        self.assertIsNone(dialog.result_player)
        warn.assert_called_once()


if __name__ == "__main__":
    unittest.main()
