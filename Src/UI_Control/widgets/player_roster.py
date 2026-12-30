"""Player selector and roster editor (Db/Players/players.json)."""
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout, QWidget,
    QSizePolicy)

from Src.common.players import (load_roster, save_roster, normalize_player, unique_code, name_to_code,
                                romanize, has_recordings, player_label, ROSTER_FILE, VENUES, HANDS)


class PlayerEditDialog(QDialog):
    """Chinese name, English name (filled in automatically, editable), hand, height, venue, note.

    The English name without spaces becomes the recording folder name. It can be changed
    until the player has recordings; after that the folder name stays.
    """
    def __init__(self, players, player=None, parent=None, default_venue=""):
        super().__init__(parent)
        self.setWindowTitle("編輯選手" if player else "新增選手")
        self.players = players
        self.original = player
        self.original_code = player["code"] if player else None
        self.code_locked = bool(player) and has_recordings(player["code"])
        form = QFormLayout(self)
        self.name = QLineEdit(player["name"] if player else "")
        self.name.setPlaceholderText("中文姓名")
        self.english = QLineEdit(player.get("english_name", "") if player else "")
        self.english.setPlaceholderText("例：Lin Tzu-Wei（輸入中文姓名後自動帶入）")
        # Follow the Chinese name until the English name is edited by hand.
        self._auto_english = not (player and player.get("english_name"))
        self.name.textEdited.connect(self._name_edited)
        self.english.textEdited.connect(self._english_edited)
        self.folder = QLabel()
        self.folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.hand = QComboBox()
        for hand, label in HANDS.items():
            self.hand.addItem("兩手（左右都投）" if hand == "both" else label, hand)
        self.hand.setToolTip("右投／左投：選這位選手時換成該手的相機與設定，自動偵測不會切走。\n"
                             "兩手：選這位選手時不改目前的左右投，投球分析中由「自動偵測」切換。")
        if player:
            self.hand.setCurrentIndex(self.hand.findData(player["hand"]))
        height = (player or {}).get("height_cm")
        self.body_height = QLineEdit(f"{height:g}" if height else "")
        self.body_height.setPlaceholderText("公分，可留白")
        self.body_height.setToolTip("2D 頁用身高把影像換算成公分與 m/s（跨步長度、出手高度、手腕速度…）。\n"
                               "留白時仍以「佔身高的百分比」顯示。")
        self.venue = QComboBox()
        self.venue.addItem("（未指定）", "")
        for venue in VENUES:
            self.venue.addItem(venue, venue)
        saved = player["venue"] if player else (default_venue or "")
        if saved and self.venue.findData(saved) < 0:
            self.venue.addItem(saved, saved)  # keep an older free-text value
        self.venue.setCurrentIndex(max(self.venue.findData(saved), 0))
        self.note = QLineEdit(player["note"] if player else "")
        form.addRow("姓名 *", self.name)
        form.addRow("英文名字 *", self.english)
        form.addRow("錄影資料夾", self.folder)
        form.addRow("投球手別", self.hand)
        form.addRow("身高", self.body_height)
        form.addRow("場地", self.venue)
        form.addRow("備註", self.note)
        if self.code_locked:
            self.folder.setToolTip("這位選手已有錄影，資料夾名稱不會再改，避免同一人的錄影分成兩個資料夾。")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("確定")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.result_player = None
        self._update_folder()

    def _name_edited(self, text):
        if self._auto_english:
            self.english.setText(romanize(text))
        self._update_folder()

    def _english_edited(self, text):
        self._auto_english = not text.strip()  # cleared: follow the Chinese name again
        self._update_folder()

    def _others(self):
        return [p for p in self.players if p["code"] != self.original_code]

    def _code(self):
        if self.code_locked:
            return self.original_code
        if self.original and name_to_code(self.english.text()) == self.original_code:
            return self.original_code
        return unique_code(self._others(), self.english.text())

    def _update_folder(self):
        code = self._code()
        text = code or "（請填英文名字）"
        if self.code_locked:
            text += "（已有錄影，不再變更）"
        self.folder.setText(text)

    def accept(self):
        code = self._code()
        player = {"code": code, "name": self.name.text(), "english_name": self.english.text(),
                  "hand": self.hand.currentData(), "height_cm": self.body_height.text(),
                  "venue": self.venue.currentData(),
                  "note": self.note.text()}
        try:
            player = normalize_player(player)
        except ValueError as exc:
            QMessageBox.warning(self, "資料不完整", str(exc))
            return
        if any(p["code"].lower() == player["code"].lower() for p in self._others()):
            QMessageBox.warning(self, "資料夾名稱重複", f"資料夾 {player['code']} 已被其他選手使用。")
            return
        self.result_player = player
        super().accept()


class RosterDialog(QDialog):
    def __init__(self, players, parent=None, default_venue=""):
        super().__init__(parent)
        self.setWindowTitle("選手名冊")
        self.default_venue = default_venue
        self.resize(460, 360)
        self.players = list(players)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _: self.edit())
        layout.addWidget(self.list)
        row = QHBoxLayout()
        for text, slot in (("新增", self.add), ("編輯", self.edit), ("刪除", self.remove)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("儲存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self, select=None):
        self.list.clear()
        for player in self.players:
            item = QListWidgetItem(player_label(player))
            self.list.addItem(item)
            if player["code"] == select:
                self.list.setCurrentItem(item)

    def add(self):
        dialog = PlayerEditDialog(self.players, parent=self, default_venue=self.default_venue)
        if dialog.exec_():
            self.players.append(dialog.result_player)
            self.refresh(dialog.result_player["code"])

    def edit(self):
        row = self.list.currentRow()
        if row < 0:
            return
        dialog = PlayerEditDialog(self.players, self.players[row], parent=self)
        if dialog.exec_():
            self.players[row] = dialog.result_player
            self.refresh(dialog.result_player["code"])

    def remove(self):
        row = self.list.currentRow()
        if row < 0:
            return
        player = self.players[row]
        if QMessageBox.question(self, "刪除選手",
                                f"從名冊刪除 {player['name']}？\n（已錄的影片不會被刪除）") \
                == QMessageBox.Yes:
            del self.players[row]
            self.refresh()

    def accept(self):
        try:
            self.players = save_roster(self.players)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "無法儲存名冊", str(exc))
            return
        super().accept()


class PlayerSelector(QWidget):
    """Combo box of registered players; emits the chosen player dict or None.

    After set_venue only that venue's players are listed (the roster dialog still edits everyone).
    """
    playerChanged = pyqtSignal(object)

    def __init__(self, can_change=None, parent=None):
        super().__init__(parent)
        self.can_change = can_change or (lambda: True)
        self.players = []
        self.shown = []
        self.venue = None
        self._current = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo.setMinimumContentsLength(6)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.manage = QPushButton("名冊")
        self.manage.setToolTip("新增、編輯或刪除選手")
        layout.addWidget(self.combo, 1)
        layout.addWidget(self.manage)
        self.combo.currentIndexChanged.connect(self._index_changed)
        self.manage.clicked.connect(self.edit_roster)
        self.reload()

    def current_player(self):
        return self._current

    def set_venue(self, venue):
        """List only players registered at this venue; a player from elsewhere is deselected."""
        if venue != self.venue:
            self.venue = venue
            self.reload()

    def reload(self, select=None):
        try:
            self.players = load_roster()
        except (ValueError, OSError) as exc:
            self.players = []
            QMessageBox.warning(self, "選手名冊讀取失敗", f"{exc}\n檔案：{ROSTER_FILE}")
        select = select if select is not None else (self._current or {}).get("code")
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("（未登記）", None)
        self.combo.setItemData(0, "未登記：錄影使用右側手動輸入的英文名字，空白則存到 UnNamed", Qt.ToolTipRole)
        self.shown = [p for p in self.players if self.venue is None or p.get("venue") == self.venue]
        if self.venue is not None:
            self.combo.setToolTip(f"只列出場地為「{self.venue}」的選手（{len(self.shown)} 人）；"
                                  "其他場地的選手請在「名冊」裡修改場地。")
        for player in self.shown:
            self.combo.addItem(player["name"], player["code"])
            self.combo.setItemData(self.combo.count() - 1, player_label(player), Qt.ToolTipRole)
        index = self.combo.findData(select) if select else 0
        self.combo.setCurrentIndex(max(index, 0))
        self.combo.blockSignals(False)
        self._apply(self.combo.currentData(), force=True)

    def _index_changed(self, _):
        code = self.combo.currentData()
        if code == (self._current or {}).get("code"):
            return
        if not self.can_change():
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(max(self.combo.findData((self._current or {}).get("code")), 0))
            self.combo.blockSignals(False)
            return
        self._apply(code)

    def _apply(self, code, force=False):
        player = next((p for p in self.shown if p["code"] == code), None)
        if not force and player == self._current:
            return
        self._current = player
        self.playerChanged.emit(player)

    def edit_roster(self):
        dialog = RosterDialog(self.players, self, default_venue=self.venue or "")
        if dialog.exec_():
            self.reload()
