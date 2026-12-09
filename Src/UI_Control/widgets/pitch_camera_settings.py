"""User-supplied physical camera assignments for each pitching hand."""
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QTabWidget, QVBoxLayout,
    QWidget, QStackedWidget, QSizePolicy)

from Src.cameras.camera_scan import CameraScan
from Src.cameras.pitch_profiles import (get_profile, calibration_path, save_profile,
                                       save_camera_assignments)


class SerialBox(QComboBox):
    """Editable serial menu listing the connected cameras; reads and writes like a QLineEdit."""
    textChanged = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.currentTextChanged.connect(self.textChanged)

    def text(self):
        return self.currentText()

    def setText(self, text):
        self.setCurrentText(text)

    def set_choices(self, serials):
        """Offer these serials in the menu without changing the typed value."""
        text = self.currentText()
        self.blockSignals(True)
        self.clear()
        self.addItems(serials)
        self.setCurrentIndex(-1)
        self.setCurrentText(text)
        self.blockSignals(False)


class PitchCameraAssignmentsPanel(QWidget):
    """Switch camera pairs inside two fixed form rows.

    detect: optional callable returning the connected camera serials. With it the panel scans
    once when created and on 「偵測相機」, offers the serials in each menu, and fills a hand whose
    serials are still empty (saved only when the user presses 儲存).
    can_scan: optional callable returning a reason the scan must wait (cameras open), else "".
    """
    saved = pyqtSignal()

    def __init__(self, can_save, parent=None, detect=None, can_scan=lambda: ""):
        super().__init__(parent)
        self.can_save = can_save
        self.detect = detect
        self.can_scan = can_scan
        self.connected = []
        self._scan = None
        self.hand = "right"
        form = QFormLayout(self)
        self.form = form
        form.setContentsMargins(0, 0, 0, 0)
        self.fields = {}
        self.stacks = {}
        # Which hands have saved cameras, for both hands at once (only one pair is shown below).
        self.hand_status = QLabel()
        self.hand_status.setObjectName("handStatus")
        self.hand_status.setWordWrap(True)
        form.addRow("設定狀態", self.hand_status)
        for role, view in (("front", "正面 CF"), ("side", "側面 CS")):
            stack = QStackedWidget()
            stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            for hand in ("left", "right"):
                edit = SerialBox()
                edit.setObjectName(f"{hand}_{role}_serial")
                edit.lineEdit().setPlaceholderText("實體相機序號")
                edit.textChanged.connect(self._mark_unsaved)
                self.fields[hand, role] = edit
                stack.addWidget(edit)
            form.addRow(view, stack)
            self.stacks[role] = stack
        note = QLabel("尚未設定的手別可留空；同一手別的正面與側面序號須不同。\n"
                      "儲存前請先關閉相機，下次開啟時套用。")
        note.setWordWrap(True)
        form.addRow(note)
        self.save_button = QPushButton("儲存相機配置")
        self.save_button.clicked.connect(self.save)
        self.scan_button = QPushButton("偵測相機")
        self.scan_button.setToolTip("列出目前連接的相機序號，選單中可直接選擇")
        self.scan_button.clicked.connect(self.scan)
        self.scan_button.setVisible(detect is not None)
        buttons = QHBoxLayout()
        buttons.addWidget(self.scan_button)
        buttons.addWidget(self.save_button, 1)
        form.addRow(buttons)
        self.scan_status = QLabel()
        self.scan_status.setWordWrap(True)
        self.scan_status.setVisible(detect is not None)
        form.addRow(self.scan_status)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.reload()
        self.set_hand("right")
        if detect is not None:
            self.scan()

    def scan(self):
        """Look for connected cameras in the background; the result arrives in _scanned."""
        if self.detect is None or (self._scan is not None and self._scan.pending):
            return
        reason = self.can_scan()
        if reason:
            self.scan_status.setText(reason)
            return
        self.scan_button.setEnabled(False)
        self.scan_status.setText("正在偵測相機…")
        if self._scan is not None:
            self._scan.deleteLater()
        self._scan = CameraScan(self.detect, self)
        self._scan.found.connect(self._scanned)
        self._scan.start()

    def stop_scan(self):
        if self._scan is not None:
            self._scan.stop()

    def wait_for_scan(self, timeout_ms=5000):
        """Called before a tab opens cameras: listing them while they are opened could fail
        either side, so a scan still in the driver is waited for (briefly)."""
        if self._scan is not None and self._scan.pending:
            self._scan.wait(timeout_ms)

    def _scanned(self, serials, error):
        self.scan_button.setEnabled(True)
        if error:
            self.scan_status.setText(error)
            return
        self.connected = list(dict.fromkeys(serials))
        self._offer_connected()
        self._fill_empty_hand()
        self._update_scan_status()

    def _offer_connected(self):
        for edit in self.fields.values():
            edit.set_choices(self.connected)

    def _fill_empty_hand(self):
        """A hand without serials gets the first two connected cameras, for the user to check and save."""
        hand = self.hand
        front, side = self.fields[hand, "front"], self.fields[hand, "side"]
        if len(self.connected) >= 2 and not front.text().strip() and not side.text().strip():
            front.setText(self.connected[0])
            side.setText(self.connected[1])
            self.status.setText("已自動填入偵測到的相機，請確認正面／側面後按「儲存相機配置」。")

    def _update_scan_status(self):
        if self.detect is None or self._scan is None or self._scan.pending:
            return
        if not self.connected:
            self.scan_status.setText("未偵測到相機，請確認 USB 連線並關閉其他相機程式後再按「偵測相機」。")
            return
        lines = [f"偵測到 {len(self.connected)} 台：{'、'.join(self.connected)}"]
        for role, view in (("front", "CF"), ("side", "CS")):
            serial = self.fields[self.hand, role].text().strip()
            if serial and serial not in self.connected:
                lines.append(f"{view} {serial} 目前沒有連接。")
        self.scan_status.setText("\n".join(lines))

    def set_hand(self, hand):
        """Keep edits for both hands, showing only the selected CF/CS pair."""
        self.hand = hand
        for role, stack in self.stacks.items():
            stack.setCurrentWidget(self.fields[hand, role])
        if self.connected:
            self._fill_empty_hand()
        self._update_scan_status()

    def _mark_unsaved(self):
        self.status.setText("尚未儲存")

    def reload(self, fill=True):
        """Show the saved serials. After 儲存 nothing is filled in: a hand cleared on purpose must
        stay empty instead of showing detected serials that were never saved."""
        try:
            profiles = {hand: get_profile(hand) or {} for hand in ("left", "right")}
        except (ValueError, OSError) as exc:
            self.status.setText(f"無法讀取相機配置：{exc}")
            self.hand_status.setText("無法讀取")
            return
        for (hand, role), edit in self.fields.items():
            edit.setText(str(profiles[hand].get(role, "")))
        self._show_hand_status(profiles)
        self.status.clear()
        if fill and self.connected:  # another venue may have no serials yet
            self._fill_empty_hand()
        self._update_scan_status()

    def _show_hand_status(self, profiles):
        """「右投：已設定　左投：未設定」 from the saved serials (not the unsaved edits)."""
        parts = []
        for hand, label in (("right", "右投"), ("left", "左投")):
            done = bool(profiles[hand].get("front") and profiles[hand].get("side"))
            colour = "#15803d" if done else "#b45309"
            parts.append(f'{label}：<span style="color:{colour}; font-weight:600;">'
                         f'{"已設定" if done else "未設定"}</span>')
        self.hand_status.setText("　".join(parts))

    def save(self):
        if not self.can_save():
            return
        assignments = {
            # A side distance saved earlier is kept (it is no longer edited here).
            hand: (self.fields[hand, "front"].text(), self.fields[hand, "side"].text())
            for hand in ("left", "right")
        }
        try:
            save_camera_assignments(assignments)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "設定未儲存", str(exc))
            return
        self.reload(fill=False)
        self.status.setText("相機配置已儲存，下次開啟相機時套用。")
        self.saved.emit()


class PitchCameraSettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("左右投相機設定")
        self.resize(680, 400)
        layout = QVBoxLayout(self)
        note = QLabel("依現場實體序號分別指定正面 CF、側面 CS。左右投可共用同一台正面相機。\n"
                      "每組相機都要各自計算外參；選擇該組的 stereo.json 或 fundamental.json。")
        note.setWordWrap(True)
        layout.addWidget(note)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        self.fields = {}
        for hand, label in (("right", "右投"), ("left", "左投")):
            page = QWidget()
            form = QFormLayout(page)
            profile = get_profile(hand) or {}
            front, side = QLineEdit(profile.get("front", "")), QLineEdit(profile.get("side", ""))
            front.setPlaceholderText("正面相機實際序號")
            side.setPlaceholderText("側面相機實際序號")
            form.addRow("正面 CF 序號", front)
            form.addRow("側面 CS 序號", side)
            paths = {}
            for method, title in (("pnp", "PnP／木框外參"), ("8point", "8Points／雙桿外參"), ("legacy", "F 矩陣外參")):
                row = QHBoxLayout()
                path = QLineEdit(str(calibration_path(hand, method)))
                browse = QPushButton("選擇")
                browse.clicked.connect(lambda checked=False, edit=path: self.browse(edit))
                row.addWidget(path, 1)
                row.addWidget(browse)
                form.addRow(title, row)
                paths[method] = path
            self.fields[hand] = (front, side, paths)
            tabs.addTab(page, label)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "選擇校正檔", edit.text(), "JSON (*.json)")
        if path:
            edit.setText(path)

    def save(self):
        entries = []
        for hand, (front, side, paths) in self.fields.items():
            a, b = front.text().strip(), side.text().strip()
            if not a and not b:
                continue
            if not a or not b or a == b:
                QMessageBox.warning(self, "設定未儲存", "每組都要填入不同的正面 CF／側面 CS 序號；尚未使用的一組可留空。")
                return
            entries.append((hand, a, b, {k: v.text().strip() for k, v in paths.items()}))
        try:
            for entry in entries:
                save_profile(*entry)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "設定未儲存", str(exc))
            return
        self.accept()
