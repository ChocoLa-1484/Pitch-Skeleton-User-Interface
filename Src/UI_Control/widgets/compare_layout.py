"""The widgets of the comparison page: four views on the left, the numbers and curves of both on the right."""
from types import SimpleNamespace

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFrame, QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout,
                             QLabel, QPushButton, QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from Src.UI_Control.widgets.compare_chart import CompareChart
from Src.UI_Control.widgets.metrics_table import ComparedTable
from Src.UI_Control.widgets.rapsodo_box import RapsodoPicture, SpinDirectionWidget

GROUPS = ('上組 A', '下組 B')
# One colour per pitch wherever it appears (label, curve, difference bar). Checked with a
# palette validator: apart for colour-blind viewers and different from the phase colours.
COLOURS = ('#5b3fb5', '#d9730d')
EVENT_TITLES = (('preparation', '抬腿最高'), ('fc', '前導腳著地'), ('mer', '肩最大外旋'), ('br', '球離手'))
# The object names give the buttons their colours in the stylesheet, as on the other pages.
EVENT_BUTTONS = (('fc', 'FC', 'footContact_ptn'), ('mer', 'MER', 'maxER_ptn'), ('br', 'BR', 'release_ptn'))


def chip(text, colour):
    label = QLabel(text)
    label.setAlignment(Qt.AlignCenter)
    label.setStyleSheet(f'background: {colour}; color: white; border-radius: 4px; padding: 1px 7px; font-weight: 600;')
    label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    return label


class ElidedLabel(QLabel):
    """One line that is cut with … instead of widening the page; the tooltip has all of it."""

    def __init__(self, text=''):
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def paintEvent(self, event):
        from PyQt5.QtGui import QPainter
        painter = QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, self.width())
        painter.setPen(self.palette().windowText().color())
        painter.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, text)


def _choice(title, tip):
    button = QPushButton(title)
    button.setCheckable(True)
    button.setProperty('choice', True)
    button.setToolTip(tip)
    return button


def _view():
    view = QGraphicsView()
    view.setScene(QGraphicsScene(view))
    view.setMinimumSize(200, 118)
    view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return view


def _header(ui):
    row = QHBoxLayout()
    row.setSpacing(6)
    ui.loadOriginalVideoBtn = QPushButton('載入比較影片…')
    ui.loadOriginalVideoBtn.setObjectName('loadOriginalVideoBtn')
    row.addWidget(ui.loadOriginalVideoBtn)
    row.addSpacing(8)
    ui.sideDataBtn = _choice('2D 側面數據', '「2D 投球分析」的側面數值，每一球都有。')
    ui.bodyDataBtn = _choice('3D 數據', '「3D 骨架回放」存的數值，兩球都分析過才能選。')
    ui.data_buttons = QButtonGroup()
    for button in (ui.sideDataBtn, ui.bodyDataBtn):
        ui.data_buttons.addButton(button)
        row.addWidget(button)
    row.addStretch(1)
    row.addWidget(QLabel('對齊'))
    ui.align_buttons = {}
    for key, title in EVENT_TITLES:
        button = _choice(title, f'兩組都跳到「{title}」，並以這一刻為 0 對齊時間。')
        ui.align_buttons[key] = button
        row.addWidget(button)
    row.addStretch(1)
    ui.showSkeletonCheckBox, ui.showBboxCheckBox, ui.showBR_checkBox = (
        QCheckBox('骨架'), QCheckBox('人物框'), QCheckBox('放球點'))
    ui.showSkeletonCheckBox.setChecked(True)
    ui.showBR_checkBox.setToolTip('在側面影片標出球離手時手腕的位置；兩球同一天、同場地拍攝時，兩球的放球點會畫在一起。')
    for box in (ui.showSkeletonCheckBox, ui.showBboxCheckBox, ui.showBR_checkBox):
        row.addWidget(box)
    return row


def _group(ui, index):
    """One pitch: its name and keyframes, the front and the side view, its own slider."""
    group = SimpleNamespace(events={}, spins={})
    suffix = '_2' if index else ''
    card = QFrame()
    card.setProperty('card', True)
    grid = QGridLayout(card)
    grid.setContentsMargins(6, 5, 6, 4)
    grid.setHorizontalSpacing(6)
    grid.setVerticalSpacing(4)
    header = QHBoxLayout()
    header.setSpacing(5)
    header.addWidget(chip(GROUPS[index], COLOURS[index]))
    group.name = ElidedLabel('尚未載入')
    header.addWidget(group.name, 1)
    for key, title, name in EVENT_BUTTONS:
        button, spin = QPushButton(title), QSpinBox()
        button.setObjectName(name + suffix)
        button.setToolTip(f'只把{GROUPS[index]}跳到「{dict(EVENT_TITLES)[key]}」。')
        button.setEnabled(False)
        spin.setRange(-1, -1)
        spin.setSpecialValueText('—')
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QSpinBox.NoButtons)
        spin.setAlignment(Qt.AlignCenter)
        spin.setFixedWidth(52)
        spin.setToolTip('關鍵幀的幀號；可在這裡微調，只影響這次比較，不會改到存檔。\n換成另外兩球時才會還原。')
        spin.setEnabled(False)
        header.addWidget(button)
        header.addWidget(spin)
        group.events[key], group.spins[key] = button, spin
    grid.addLayout(header, 0, 0, 1, 2)
    group.views = _view(), _view()
    for column, view in enumerate(group.views):
        grid.addWidget(view, 1, column)
        grid.setColumnStretch(column, 1)
    grid.setRowStretch(1, 1)
    group.slider, group.frame = QSlider(Qt.Horizontal), QLabel('0 / 0')
    group.slider.setRange(0, 0)
    group.slider.setToolTip(f'只移動{GROUPS[index]}，改變兩組的對齊；底部的拉桿同時移動兩組。')
    group.frame.setMinimumWidth(86)
    group.frame.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    row = QHBoxLayout()
    row.addWidget(group.slider, 1)
    row.addWidget(group.frame)
    grid.addLayout(row, 2, 0, 1, 2)
    return card, group


def _data(ui):
    """The table and the Rapsodo pictures in tabs, above the chart."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 6, 6, 6)
    layout.setSpacing(5)
    ui.summary, ui.notices = QLabel(), QLabel()
    ui.notices.setObjectName('compareNotices')
    ui.notices.setStyleSheet('background: #fff4dc; color: #7a4b00; border-radius: 5px; padding: 4px 8px; font-size: 11pt;')
    ui.notices.hide()
    for label in (ui.summary, ui.notices):
        label.setWordWrap(True)
        layout.addWidget(label)
    ui.table = ComparedTable(GROUPS, COLOURS)
    layout.addWidget(ui.table, 1)
    ui.data_tabs = QTabWidget()
    ui.data_tabs.addTab(page, '數據比較')

    ball = QWidget()
    rows = QVBoxLayout(ball)
    rows.setContentsMargins(6, 6, 6, 6)
    ui.balls = []
    for title, colour in zip(GROUPS, COLOURS):
        box = SimpleNamespace(picture=None, text=QLabel(), clock=SpinDirectionWidget(show_title=False))
        picture = QLabel()
        picture.setMinimumSize(0, 0)
        picture.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        box.picture = RapsodoPicture(picture)
        box.clock.setFixedSize(66, 66)
        numbers = QGridLayout()
        numbers.setHorizontalSpacing(10)
        numbers.addWidget(chip(title, colour), 0, 0, Qt.AlignLeft)
        numbers.addWidget(box.clock, 1, 0)
        numbers.addWidget(box.text, 0, 1, 2, 1, Qt.AlignTop)
        numbers.setRowStretch(2, 1)
        row = QHBoxLayout()
        row.addLayout(numbers)
        row.addWidget(picture, 1)
        rows.addLayout(row, 1)
        ui.balls.append(box)
    ui.data_tabs.addTab(ball, '球路資料')
    return ui.data_tabs


def _transport(ui):
    row = QHBoxLayout()
    row.setSpacing(6)
    ui.backKeyBtn, ui.playBtn, ui.forwardKeyBtn = QPushButton('◀'), QPushButton('▶︎'), QPushButton('▶|')
    ui.backKeyBtn.setToolTip('兩組往前一幀（A）')
    ui.playBtn.setObjectName('playBtn')
    ui.playBtn.setToolTip('同時播放兩組')
    ui.forwardKeyBtn.setToolTip('兩組往後一幀（D）')
    for button in (ui.backKeyBtn, ui.playBtn, ui.forwardKeyBtn):
        button.setFixedSize(52, 34)
        row.addWidget(button)
    ui.slowMotionInput = QComboBox()
    ui.slowMotionInput.addItems(['1.0', '0.75', '0.5', '0.25', '0.1'])
    ui.slowMotionInput.setCurrentText('0.25')
    ui.slowMotionInput.setToolTip('播放速度：1.0 為原速，0.25 為四分之一慢動作。')
    row.addWidget(QLabel('速度'))
    row.addWidget(ui.slowMotionInput)
    ui.frameSlider, ui.frameNumLabel = QSlider(Qt.Horizontal), QLabel('')
    ui.frameSlider.setRange(0, 0)
    ui.frameSlider.setToolTip('同時移動兩組，保留目前的對齊。')
    ui.frameNumLabel.setMinimumWidth(200)
    ui.frameNumLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    row.addWidget(ui.frameSlider, 1)
    row.addWidget(ui.frameNumLabel)
    return row


def build_compare_page(page):
    """Fill ``page`` and return its widgets. ``ui.groups`` has the widgets of A and B."""
    ui = SimpleNamespace()
    root = QVBoxLayout(page)
    root.setContentsMargins(8, 8, 8, 6)
    root.setSpacing(6)
    root.addLayout(_header(ui))
    videos = QWidget()
    column = QVBoxLayout(videos)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(6)
    cards = [_group(ui, index) for index in (0, 1)]
    for card, _ in cards:
        column.addWidget(card, 1)
    ui.groups = tuple(group for _, group in cards)
    ui.chart = CompareChart(GROUPS, COLOURS)
    data = QSplitter(Qt.Vertical)
    data.addWidget(_data(ui))
    data.addWidget(ui.chart)
    body = QSplitter(Qt.Horizontal)
    body.addWidget(videos)
    body.addWidget(data)
    for splitter, sizes in ((data, (58, 42)), (body, (53, 47))):
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        for index, size in enumerate(sizes):
            splitter.setStretchFactor(index, size)
        splitter.setSizes([size * 10 for size in sizes])
    ui.body, ui.data = body, data
    root.addWidget(body, 1)
    root.addLayout(_transport(ui))
    # The metric window reads the first group's own slider under this name.
    ui.frameSlider_2, ui.frameSlider_3 = (group.slider for group in ui.groups)
    return ui
