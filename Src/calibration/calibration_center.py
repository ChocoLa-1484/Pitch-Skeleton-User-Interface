"""校正中心：內參、外參的所有方法集中在一個視窗，點選方法、填好欄位就能執行。

場地、日期與投球手別在最上方選，和主程式「相機設定 → 場地與左右投相機」共用，任一邊修改都會同步；
正面／側面相機序號依手別帶入。所有方法的結果都存到 Db/Calibration/<場地代碼>/ 底下（內參 Intrinsics/Intrinsic_<日期>/，外參 <方法>/<日期>_CF<序號>_CS<序號>/）。
這些設定以環境變數傳給另開的校正工具（見 calib_store.ENV_*）。

雙擊專案根目錄的 start_calibrate.bat 開啟（Pitcher 環境）。各方法仍呼叫原本的程式，計算結果與單獨執行相同：
- 有自己視窗的工具（calibrate.py、calib.py、03_3d.py、木框、雙棒、手動座標）另開視窗
- 指令型工具（RoMa、棋盤格）在本視窗執行，訊息顯示在下方；RoMa 自動改用 Roma 環境執行
"""
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyQt5.QtCore import QDate, QEvent, QProcess, QProcessEnvironment, Qt
from PyQt5.QtCore import QSize
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDateEdit, QFileDialog, QFormLayout, QFrame,
                             QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                             QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QStackedWidget,
                             QVBoxLayout, QWidget)

from Src.paths import DB_DIR, ROOT_DIR
from Src.calibration import calib_store
from Src.common.players import VENUE_CODES, DEFAULT_VENUE
from Src.cameras import pitch_profiles
from Src.UI_Control.widgets.appearance import ARROWS

CAL = ROOT_DIR / 'Src' / 'calibration'


STYLE = '''
QMainWindow, QWidget#root { background: #f3f5f8; }
QWidget { font-family: 'Microsoft JhengHei UI', 'Microsoft JhengHei'; font-size: 10pt; color: #1f2933; }
QListWidget#nav { background: #ffffff; border: none; border-right: 1px solid #e1e5eb; padding: 10px 8px; outline: 0; }
QListWidget#nav::item { padding: 9px 12px; margin: 2px 0; border-radius: 6px; }
QListWidget#nav::item:hover { background: #eef3fb; }
QListWidget#nav::item:selected { background: #2563eb; color: #ffffff; }
QFrame#card { background: #ffffff; border: 1px solid #e1e5eb; border-radius: 10px; }
QLabel#title { font-size: 15pt; font-weight: bold; color: #111827; }
QLabel#desc { background: #f6f8fb; border-radius: 6px; padding: 10px 12px; color: #4b5563; }
QLabel#tag { border-radius: 9px; padding: 2px 10px; font-size: 9pt; font-weight: bold; }
QLabel#tag[kind=research] { background: #fef3c7; color: #92400e; }
QLabel#tag[kind=baseline] { background: #e0e7ff; color: #3730a3; }
QLabel#tag[kind=classmate] { background: #dcfce7; color: #166534; }
QLabel#section { font-weight: bold; color: #374151; }
QFrame#session { background: #ffffff; border: 1px solid #e1e5eb; border-radius: 10px; }
QLabel#savepath { color: #4b5563; }
QScrollArea#pageScroll, QScrollArea#pageScroll > QWidget#qt_scrollarea_viewport { background: transparent; }
QLineEdit, QComboBox, QDateEdit { background: #ffffff; border: 1px solid #cfd6df; border-radius: 6px; padding: 5px 8px; }
QLineEdit:focus, QComboBox:focus, QDateEdit:focus { border-color: #2563eb; }
QListWidget#folders { background: #ffffff; border: 1px solid #cfd6df; border-radius: 6px; }
QPushButton { background: #ffffff; border: 1px solid #cfd6df; border-radius: 6px; padding: 6px 14px; }
QPushButton:hover { background: #f0f4fa; }
QPushButton:disabled { color: #9ca3af; }
QPushButton#primary { background: #2563eb; border: none; color: #ffffff; font-weight: bold; padding: 8px 22px; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#stop { color: #b91c1c; }
QCheckBox { spacing: 8px; }
QPlainTextEdit#log { background: #111827; color: #d1fae5; border: none; border-radius: 8px; padding: 8px;
                    font-family: Consolas, 'Microsoft JhengHei UI'; font-size: 9.5pt; }
QSplitter::handle { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
''' + ARROWS


def conda_exe():
    """Roma 環境要透過 conda 執行：優先用環境變數，其次 PATH，最後由目前 Python 位置推回 anaconda 根目錄"""
    found = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if found:
        return found
    guess = Path(sys.prefix).parents[1] / 'Scripts' / 'conda.exe'
    return str(guess) if guess.exists() else 'conda'


class FolderField(QWidget):
    """一行路徑輸入＋「選擇…」按鈕"""

    def __init__(self, text='', start=DB_DIR):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(str(text))
        button = QPushButton('選擇…')
        button.clicked.connect(lambda: self._pick(start))
        layout.addWidget(self.edit, 1)
        layout.addWidget(button)

    def _pick(self, start):
        path = QFileDialog.getExistingDirectory(self, '選擇資料夾', str(start))
        if path:
            self.edit.setText(path)

    def text(self):
        return self.edit.text().strip()


class CalibrationCenter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('校正中心')
        self.resize(1000, 720)
        self.process = None
        self.queue = []

        self.setStyleSheet(STYLE)
        self.methods = QListWidget()
        self.methods.setObjectName('nav')
        self.methods.setFixedWidth(230)
        self.pages = QStackedWidget()
        self._add_header('內參（每台相機各做一次）')
        self._add_window_method('即時拍攝棋盤格', CAL / 'calibrate.py',
                                '開啟校正精靈：兩台相機各拍至少 15 組棋盤格，完成後自動儲存內參與正面／側面角色。'
                                '板子要上下、左右、斜向都傾斜；長焦鏡頭請填焦距。'
                                '外參預設「先不做」；想接著做，在精靈裡改選木框或校正桿。', args=('--extrinsic', 'none'))
        self._add_window_method('讀取已拍好的照片資料夾', CAL / 'calib.py',
                                '開啟單台內參工具，在「從照片校正」填相機序號後讀取該台相機的照片資料夾。每台相機各做一次，最後在第 4 區指定正面／側面。')
        self._add_header('外參（選一種方法）')
        self._add_roma()
        self._add_window_method('校正桿手點（學姊方法）', CAL / 'calibrate.py',
                                '開啟校正精靈：兩台內參 → 雙機拍校正桿 → 左右各點 6 個球心 → RANSAC 求 F。'
                                '已有內參時可勾「沿用這兩台已有內參」直接做外參。算完會推算兩台相機的夾角與距離，供現場核對。',
                                tag=('baseline', 'baseline'), args=('--extrinsic', 'wand'))
        self._add_window_method('校正桿 3D 驗證（學姊 03）', ROOT_DIR / 'Src' / 'legacy' / 'calibration' / '03_3d.py',
                                '讀取校正桿外參的標註點，以第 1、4 球實距 340 mm 換算尺度並畫出 3D 點。需先完成「校正桿手點」。',
                                tag=('baseline', 'baseline'))
        self._add_chessboard()
        self._add_window_method('木框幾何／夾角校正', CAL / 'calibrate_wood_frame_geometry.py',
                                '使用一台已有內參的相機拍 12–20 張（至少 5 張），每張都須看見 F1–F4 與 S1–S4。'
                                '自動辨識正面 ArUco 0、側面 ArUco 1 的八角，核對後估計夾角、儲存 target JSON，再到「木框 PnP」載入。'
                                '目前的木框由照片量得約 87°，已是預設值；木框沒有改裝就不必重做。')
        self._add_window_method('木框 PnP', CAL / 'calibrate_wood_frame.py',
                                '木框正面 ArUco 0、側面 ArUco 1（DICT_4X4_50）。拍 5 組以上、每組換 20–30° 的傾斜角度，'
                                '或匯入主程式手動錄影的資料夾；自動辨識四角後，所有照片一起算出外參，'
                                '並檢查相機高度、距離、夾角與投手身高是否符合現場。需先有兩台內參。'
                                '結果存到 Db/Calibration/<場地>/wood_frame/<日期>_CF<序號>_CS<序號>/，3D 分頁的「可用校正」會列出。'
                                '相機只要被碰到或轉動過就要重拍。', tag=('classmate', '同學方法'))
        self._add_window_method('雙棒八球 8-point', CAL / 'calibrate_two_rods.py',
                                '兩根棒各 4 顆螢光球（球徑 50 mm、已知球距），拍或匯入 15 組以上照片，自動找球後確認球號再計算。'
                                '需先有兩台內參。結果存到 Db/Calibration/<場地>/two_rods/<日期>_CF<序號>_CS<序號>/，'
                                '3D 分頁的「可用校正」會列出。尚未用實體相機驗證。', tag=('classmate', '同學方法'))
        self._add_header('其他')
        self._add_window_method('手動座標標註', CAL / 'calibrate_manual_coordinates.py',
                                '在正面、側面照片上標出原點、XYZ 方向與已知長度，存成 JSON。只是人工標註，不能單獨當作外參。',
                                tag=('classmate', '同學方法'))
        self.methods.currentRowChanged.connect(self.pages.setCurrentIndex)

        self.log = QPlainTextEdit()
        self.log.setObjectName('log')
        self.log.setReadOnly(True)
        self.log.setPlaceholderText('執行訊息會顯示在這裡')
        self.stop_button = QPushButton('停止')
        self.stop_button.setObjectName('stop')
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)

        bottom = QWidget()
        blayout = QVBoxLayout(bottom)
        blayout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        section = QLabel('執行訊息')
        section.setObjectName('section')
        row.addWidget(section)
        row.addStretch()
        row.addWidget(self.stop_button)
        blayout.addLayout(row)
        blayout.addWidget(self.log)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.pages)
        right.addWidget(bottom)
        right.setSizes([470, 200])
        right.setChildrenCollapsible(False)
        self.log.setMinimumHeight(70)
        holder = QWidget()
        hlayout = QVBoxLayout(holder)
        hlayout.setContentsMargins(14, 12, 14, 12)
        hlayout.setSpacing(10)
        hlayout.addWidget(self._session_bar())
        hlayout.addWidget(right)
        root = QWidget()
        root.setObjectName('root')
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.methods)
        layout.addWidget(holder, 1)
        self.setCentralWidget(root)
        self.methods.setCurrentRow(1)

    # ---------- 這次校正的場地與日期（與主程式共用，任一邊改都會同步） ----------
    def _session_bar(self):
        bar = QFrame()
        bar.setObjectName('session')
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.venue_combo = QComboBox()
        for name, code in VENUE_CODES.items():
            self.venue_combo.addItem(f'{name}（{code}）', code)
        self.date_edit = QDateEdit()
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat('yyyy/MM/dd')
        # The pitching hand decides which cameras are front and side (pitch camera profiles).
        self.hand_combo = QComboBox()
        self.hand_combo.addItem('右投', 'right')
        self.hand_combo.addItem('左投', 'left')
        self.hand_combo.setToolTip('正面 CF／側面 CS 用這一手的相機序號；與主程式的投球手別共用。')
        for label, widget in (('場地', self.venue_combo), ('日期', self.date_edit),
                              ('投球手別', self.hand_combo)):
            name = QLabel(label)
            name.setObjectName('section')
            row.addWidget(name)
            row.addWidget(widget, 1)
        layout.addLayout(row)
        # Shared with the main program (active_venue.json, calibration_session.json).
        self.venue_combo.currentIndexChanged.connect(self._choice_changed)
        self.date_edit.dateChanged.connect(self._choice_changed)
        self.hand_combo.currentIndexChanged.connect(self._choice_changed)
        hint = QLabel('場地、日期、投球手別和主程式「相機設定 → 場地與左右投相機」共用，任一邊修改都會同步。'
                      '正面 CF／側面 CS 序號依這裡的投球手別。')
        hint.setObjectName('savepath')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.save_path = QLabel()
        self.save_path.setObjectName('savepath')
        self.save_path.setWordWrap(True)
        self.save_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.save_path)
        self.reload_session()
        return bar

    def _choice_changed(self, *_):
        """Save the choice for the main program too (it picks it up when it is next in front)."""
        code = self.venue_combo.currentData()
        date = self.date_edit.date().toString('yyyyMMdd')
        problem = ''
        try:
            calib_store.save_active_venue(code)
            calib_store.save_main_session(date=date, hand=self.hand_combo.currentData())
        except (OSError, ValueError) as exc:
            problem = f'無法儲存場地、日期或手別：{exc}'
        self.reload_session()
        if problem:
            self._session_note = problem
            self._update_save_path()

    def _show_main_choice(self, main):
        code = calib_store.load_active_venue() or VENUE_CODES[DEFAULT_VENUE]
        index = self.venue_combo.findData(code)
        widgets = (self.venue_combo, self.date_edit, self.hand_combo)
        for widget in widgets:
            widget.blockSignals(True)
        if index < 0:  # a venue folder not in the list
            self.venue_combo.addItem(code, code)
            index = self.venue_combo.count() - 1
        self.venue_combo.setCurrentIndex(index)
        self.date_edit.setDate(QDate.fromString(main['date'], 'yyyyMMdd'))
        self.hand_combo.setCurrentIndex(self.hand_combo.findData(main['hand']))
        for widget in widgets:
            widget.blockSignals(False)

    def reload_session(self):
        """The chosen venue, date and pitching hand (shared with the main program), and that
        hand's CF/CS serials."""
        main = calib_store.load_main_session()
        self._show_main_choice(main)
        code = self.venue_combo.currentData()
        date = self.date_edit.date().toString('yyyyMMdd')
        front = side = ''
        problem = ''
        try:
            calib_store.set_venue(code)
            profile = pitch_profiles.get_profile(main['hand'])
            if profile:
                front, side = str(profile['front']), str(profile['side'])
        except (ValueError, OSError) as exc:
            problem = f'相機配置讀取失敗：{exc}'
        self._session = (code, date, front, side)
        self._hand = main['hand']
        self._session_note = problem
        self._update_save_path()

    def changeEvent(self, event):
        # Back from the main program: pick up what was changed there.
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, '_session'):
            self.reload_session()
        super().changeEvent(event)

    def session(self):
        """(場地代碼, 日期, 正面序號, 側面序號)；序號可以空白（只做一台的內參時）。"""
        return self._session

    def session_problem(self):
        code, date, front, side = self.session()
        try:
            if len(date) != 8 or not date.isdigit():  # strptime also accepts 2026113
                raise ValueError
            datetime.strptime(date, '%Y%m%d')
        except ValueError:
            return '日期請填 8 碼，例如 20261201。'
        for serial in (front, side):
            if serial and not (serial.isascii() and serial.isalnum()):
                return f'相機序號只能是英數字：{serial}'
        if front and front == side:
            return '正面與側面要是不同的相機序號。'
        return None

    def session_dir(self):
        return Path(calib_store.CALIB_ROOT) / self._session[0]

    def session_label(self):
        """外參資料夾名稱：<日期>_CF<序號>_CS<序號>（與 calib_store.dated_output_dir 相同，同一天再做會加 _2）。"""
        _, date, front, side = self.session()
        return date + (f'_CF{front}' if front else '') + (f'_CS{side}' if side else '')

    def _update_save_path(self):
        problem = self._session_note or self.session_problem()
        if problem:
            self.save_path.setText('⚠ ' + problem)
            return
        _, date, front, side = self.session()
        base = self.session_dir()
        hand = '左投' if getattr(self, '_hand', 'right') == 'left' else '右投'
        self.save_path.setText(f'{hand}相機：正面 CF {front or "未設定"}、側面 CS {side or "未設定"}\n'
                               f'存檔位置：{base}\n'
                               f'內參 → Intrinsics/Intrinsic_{date}/　'
                               f'外參 → chessboard、wood_frame、two_rods/{self.session_label()}/（同一天再做一次是 _2、_3…），'
                               f'F 矩陣 → extrinsic/')

    def session_env(self):
        """傳給校正工具的環境變數；空白的序號不傳。"""
        code, date, front, side = self.session()
        values = {calib_store.ENV_VENUE: code, calib_store.ENV_DATE: date,
                  calib_store.ENV_FRONT: front, calib_store.ENV_SIDE: side,
                  calib_store.ENV_HAND: getattr(self, '_hand', 'right')}
        env = QProcessEnvironment.systemEnvironment()
        for name, value in values.items():
            env.remove(name)
            if value:
                env.insert(name, value)
        return env

    def _check_session(self):
        self.reload_session()  # the main program may have changed it meanwhile
        problem = self._session_note or self.session_problem()
        if problem:
            QMessageBox.warning(self, '校正中心', problem)
            return False
        return True

    # ---------- 方法清單 ----------
    def _add_header(self, title):
        item = QListWidgetItem(title)
        item.setFlags(Qt.NoItemFlags)
        font = QFont()
        font.setBold(True)
        font.setPointSize(9)
        item.setFont(font)
        item.setForeground(QColor('#6b7280'))
        item.setSizeHint(QSize(0, 40 if self.methods.count() else 30))
        self.methods.addItem(item)
        self.pages.addWidget(QWidget())

    def _page(self, title, description, tag=None):
        """右側的白色卡片：標題（＋標籤）、灰底說明，回傳卡片內的版面供各方法加欄位"""
        # Each card scrolls on its own, so short laptop screens never push the log off the window.
        page = QScrollArea()
        page.setObjectName('pageScroll')
        page.setWidgetResizable(True)
        page.setFrameShape(QFrame.NoFrame)
        card = QFrame()
        card.setObjectName('card')
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 16, 22, 16)
        layout.setSpacing(10)
        head = QHBoxLayout()
        name = QLabel(title)
        name.setObjectName('title')
        head.addWidget(name)
        if tag:
            label = QLabel(tag[1])
            label.setObjectName('tag')
            label.setProperty('kind', tag[0])
            head.addWidget(label)
        head.addStretch()
        layout.addLayout(head)
        text = QLabel(description)
        text.setObjectName('desc')
        text.setWordWrap(True)
        layout.addWidget(text)
        page.setWidget(card)
        return page, layout

    def _add_method(self, title, page):
        self.methods.addItem(QListWidgetItem(title))
        self.pages.addWidget(page)

    def _add_window_method(self, title, script, description, tag=None, args=()):
        page, layout = self._page(title, description, tag)
        button = QPushButton('開啟')
        button.setObjectName('primary')
        button.clicked.connect(lambda: self.open_window(script, args))
        layout.addWidget(button, 0, Qt.AlignLeft)
        layout.addStretch()
        self._add_method(title, page)

    def _add_roma(self):
        page, layout = self._page(
            'RoMa（不需道具，用當天的錄影）',
            '用正面、側面同時拍的錄影畫面直接求外參，不需校正桿或棋盤格。加入當天的錄影資料夾（每球或整天都可以），'
            '程式會檢查是否有某一球前後相機被移動。內參沿用 Db/Calibration 現有的（先完成內參）。'
            '第一次執行會下載模型權重（需要網路）。', tag=('research', '研究測試中'))
        self.roma_folders = QListWidget()
        self.roma_folders.setObjectName('folders')
        self.roma_folders.setMaximumHeight(110)
        add = QPushButton('加入錄影資料夾…')
        remove = QPushButton('移除選取')
        add.clicked.connect(self._roma_add)
        remove.clicked.connect(lambda: [self.roma_folders.takeItem(self.roma_folders.row(i))
                                        for i in self.roma_folders.selectedItems()])
        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch()
        self.roma_frames = QLineEdit('0,30,60')
        self.roma_save = QCheckBox('存成目前的外參（Db/Calibration/extrinsic/fundamental.json，之後錄影會用它）')
        self.roma_snapshot = QCheckBox('也替選到的每一球寫入 calibration.json（3D 分頁會讀它；已有的不覆蓋）')
        self.roma_region = QCheckBox('只用投手附近的匹配點（研究中，需要 CS 骨架 JSON）')
        form = QFormLayout()
        form.addRow('每球取第幾幀', self.roma_frames)
        layout.addWidget(self.roma_folders)
        layout.addLayout(buttons)
        layout.addLayout(form)
        for box in (self.roma_save, self.roma_snapshot, self.roma_region):
            layout.addWidget(box)
        run = QPushButton('開始計算')
        run.setObjectName('primary')
        run.clicked.connect(self.run_roma)
        layout.addWidget(run, 0, Qt.AlignLeft)
        layout.addStretch()
        self._add_method('RoMa（不需道具）', page)

    def _roma_add(self):
        folder = QFileDialog.getExistingDirectory(self, '選擇錄影資料夾', str(DB_DIR / 'Record'))
        if folder and folder not in [self.roma_folders.item(i).text() for i in range(self.roma_folders.count())]:
            self.roma_folders.addItem(folder)

    def _add_chessboard(self):
        page, layout = self._page(
            '棋盤格 PnP／8Points',
            '兩台相機同時拍的棋盤格照片（資料夾內含 cf、cs 兩個子資料夾、同名照片）。先各自算內參，再求雙機外參；'
            '預設 8×7 個內角點（實體棋盤 9×8 格），每格 100×100 mm。結果寫到 Db/Calibration/<場地>/chessboard/<日期>_CF<序號>_CS<序號>/，'
            '3D 分頁選「PnP／8Points」時會依該手別的相機序號自動找到最新的一份。'
            '只適用拍棋盤時的相機位置；3D 分頁的「檢查校正與現場」會比對背景，看相機之後有沒有移動。',
            tag=('classmate', '同學方法'))
        self.cb_images = FolderField(DB_DIR / 'Record')
        self.cb_method = QComboBox()
        for label, value in (('兩種都算', 'both'), ('PnP', 'pnp'), ('8Points', '8point')):
            self.cb_method.addItem(label, value)
        form = QFormLayout()
        form.addRow('照片資料夾（含 cf、cs）', self.cb_images)
        form.addRow('外參方法', self.cb_method)
        layout.addLayout(form)
        run = QPushButton('開始計算')
        run.setObjectName('primary')
        run.clicked.connect(self.run_chessboard)
        layout.addWidget(run, 0, Qt.AlignLeft)
        layout.addStretch()
        self._add_method('棋盤格 PnP／8Points', page)

    # ---------- 執行 ----------
    def write(self, text):
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(text)
        self.log.moveCursor(self.log.textCursor().End)

    def open_window(self, script, args=()):
        if not self._check_session():
            return
        process = QProcess()
        process.setProgram(sys.executable)
        process.setArguments([str(script), *args])
        process.setWorkingDirectory(str(ROOT_DIR))
        process.setProcessEnvironment(self.session_env())
        result = process.startDetached()
        ok = result[0] if isinstance(result, tuple) else result
        venue, date, _, _ = self.session()
        self.write(f'\n已開啟：{Path(script).name}（{venue}・{date}）\n' if ok else f'\n無法開啟 {script}\n')

    def run_roma(self):
        if not self._check_session():
            return
        folders = [self.roma_folders.item(i).text() for i in range(self.roma_folders.count())]
        if not folders:
            QMessageBox.warning(self, 'RoMa', '請先加入至少一個錄影資料夾。')
            return
        args = folders + ['--frames', self.roma_frames.text().replace(' ', '')]
        args += ['--save'] if self.roma_save.isChecked() else []
        args += ['--snapshot'] if self.roma_snapshot.isChecked() else []
        args += ['--pitcher-region'] if self.roma_region.isChecked() else []
        script = str(CAL / 'roma' / 'roma_extrinsic.py')
        self.start([(conda_exe(), ['run', '-n', 'Roma', '--no-capture-output', 'python', '-u', script] + args)])

    def run_chessboard(self):
        images = self.cb_images.text()
        if not (Path(images) / 'cf').is_dir() or not (Path(images) / 'cs').is_dir():
            QMessageBox.warning(self, '棋盤格', '照片資料夾內要有 cf 與 cs 兩個子資料夾。')
            return
        if not self._check_session():
            return
        # A second calibration of the day (a camera was moved) gets its own folder; the same photos do not.
        out = calib_store.unused_output_dir(self.session_dir() / 'chessboard' / self.session_label(), Path(images).resolve())
        py, folder = sys.executable, CAL / 'chessboard_cross'
        self.start([(py, ['-u', str(folder / 'calibrate_chessboard.py'), '--input', images, '--output', str(out)]),
                    (py, ['-u', str(folder / 'calibrate_chessboard_extrinsic.py'), '--calibration', str(out),
                          '--method', self.cb_method.currentData()])])

    def start(self, commands):
        if self.process is not None:
            QMessageBox.information(self, '校正中心', '目前有計算在執行，請等它完成或按「停止」。')
            return
        self.queue = list(commands)
        self.write('\n===== 開始 =====\n')
        self._next()

    def _next(self):
        if not self.queue:
            self.write('===== 完成 =====\n')
            self.process = None
            self.stop_button.setEnabled(False)
            return
        program, args = self.queue.pop(0)
        self.process = QProcess(self)
        env = self.session_env()
        env.insert('PYTHONIOENCODING', 'utf-8')
        env.insert('PYTHONUNBUFFERED', '1')
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(ROOT_DIR))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(
            lambda: self.write(bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace')))
        self.process.finished.connect(self._finished)
        self.stop_button.setEnabled(True)
        self.process.start(program, args)

    def _finished(self, code, status):
        if code != 0 or status != QProcess.NormalExit:
            self.write(f'\n===== 停止（結束代碼 {code}）=====\n')
            self.queue = []
            self.process = None
            self.stop_button.setEnabled(False)
            return
        self._next()

    def stop(self):
        if self.process is not None:
            self.queue = []
            self.process.kill()

    def closeEvent(self, event):
        self.stop()
        event.accept()


def main():
    from Src.UI_Control.widgets.appearance import fit_to_screen, tool_application
    app = tool_application(sys.argv)
    window = CalibrationCenter()
    fit_to_screen(window, 1100, 760)
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
