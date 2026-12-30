"""Keep the 3D replay arranged like the 2D pitch page."""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QVBoxLayout, QGroupBox, QLabel, QPushButton, QWidget,
    QTabWidget, QScrollArea, QSizePolicy,
)
from Src.UI_Control.widgets.analysis_layout import event_card, playback_row, view_title, SIDEBAR_WIDTH


def _empty_layout(layout):
    # Keep Designer-owned widgets alive; only replace their layout containers.
    while layout.count():
        item = layout.takeAt(0)
        if item.layout() is not None:
            _empty_layout(item.layout())
            item.layout().deleteLater()


def _view_buttons(views):
    """One row of exclusive buttons; returns it with {view name: button}."""
    row, group, buttons = QHBoxLayout(), None, {}
    row.setSpacing(4)
    for name, title in views:
        button = QPushButton(title)
        button.setCheckable(True)
        button.setProperty('choice', True)
        button.setMinimumWidth(0)
        group = group or QButtonGroup(button)
        group.addButton(button)
        row.addWidget(button, 1)
        buttons[name] = button
    return row, buttons


def align_video_layout(ui, settings, events, status, views=()):
    root = ui.verticalLayout_6
    _empty_layout(root)
    root.setContentsMargins(8, 8, 8, 8)
    root.setSpacing(10)
    for widget in (ui.label, ui.label_2, ui.NameLabel, ui.NameLabel_2,
                   ui.line, ui.loadProcessedVideoBtn, ui.selectKptCheckBox, ui.selectCheckBox, ui.resetBRBtn):
        widget.hide()
    ui.loadOriginalVideoBtn.setText('載入影片')
    ui.loadOriginalVideoBtn.setToolTip('選擇 Db/Record 下的原始 CF 或 CS 影片，自動配對同一次投球的另一視角。')
    ui.startCodeBtn.setText('重新分析')
    ui.startCodeBtn.setToolTip('清除手動關鍵幀，使用與 2D 相同的骨架重新判定，完成後自動儲存 JSON。')

    grid = QGridLayout()
    grid.setSpacing(8)
    for column, (name, label, view) in enumerate((
            ('正面 CF', ui.videoNameLabel, ui.FrameView),
            ('側面 CS', ui.videoNameLabel_3, ui.FrameView_2))):
        header = QWidget()
        row = QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(view_title(name))
        label.setMinimumWidth(0)
        label.setFont(QFont('Microsoft JhengHei', 10))
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(label, 1)
        header.setFixedHeight(34)
        grid.addWidget(header, 0, column)
        view.setMinimumSize(280, 165)
        view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        grid.addWidget(view, 1, column)
        grid.setColumnStretch(column, 1)

    sidebar = QTabWidget()
    sidebar.setFixedWidth(SIDEBAR_WIDTH)
    controls = QWidget()
    controls_layout = QVBoxLayout(controls)
    action_row = QHBoxLayout()
    for button in (ui.loadOriginalVideoBtn,):
        button.setMinimumHeight(30)
        action_row.addWidget(button)
    controls_layout.addLayout(action_row)
    hint = QLabel('同一次投球：正面 CF ＋ 側面 CS\n已分析直接回放；未分析自動處理。')
    hint.setWordWrap(True)
    controls_layout.addWidget(hint)
    display = QGroupBox('回放顯示')
    display_layout = QGridLayout(display)
    for widget, row, column in ((ui.showSkeletonCheckBox, 0, 0), (ui.showBboxCheckBox, 0, 1),
                                (ui.showBR_checkBox, 1, 0), (ui.label_5, 2, 0),
                                (ui.slowMotionInput, 2, 1)):
        display_layout.addWidget(widget, row, column)
    status.setFont(QFont('Microsoft JhengHei', 10))
    status.setMinimumWidth(0)
    status.setWordWrap(True)
    controls_layout.addWidget(status)
    controls_layout.addWidget(display)
    controls_layout.addStretch()
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setWidget(controls)
    sidebar.addTab(scroll, '操作設定')
    calibration_scroll = QScrollArea()
    calibration_scroll.setWidgetResizable(True)
    calibration_scroll.setFrameShape(QScrollArea.NoFrame)
    calibration_scroll.setWidget(settings)
    sidebar.addTab(calibration_scroll, '校正設定')
    manual = QWidget()
    manual_layout = QVBoxLayout(manual)
    manual_layout.addWidget(events)
    manual_layout.addStretch()
    # Like the other settings pages, isolate wrapped text's height-for-width
    # from the shared grid. Otherwise selecting this tab grows the video row.
    manual_scroll = QScrollArea()
    manual_scroll.setWidgetResizable(True)
    manual_scroll.setFrameShape(QScrollArea.NoFrame)
    manual_scroll.setWidget(manual)
    sidebar.addTab(manual_scroll, '關鍵幀')
    rapsodo = QWidget()
    data_layout = QVBoxLayout(rapsodo)
    # Same arrangement as on the 2D page: the pictures, then the numbers beside the spin clock.
    ui.RoiLabel_2.hide()
    ui.RoiLabel.setMinimumSize(0, 0)
    ui.RoiLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    data_layout.addWidget(ui.RoiLabel, 1)
    numbers = QHBoxLayout()
    ui.RapsodoDataLabel_2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
    ui.RapsodoDataLabel_2.setMinimumHeight(84)
    ui.spinDirectionWidget_2.setFixedSize(84, 84)
    numbers.addWidget(ui.RapsodoDataLabel_2, 1)
    numbers.addWidget(ui.spinDirectionWidget_2)
    data_layout.addLayout(numbers)
    sidebar.addTab(rapsodo, '球路資料')
    ui.graph_widget.setMinimumSize(0, 200)
    ui.graph_widget.setMaximumHeight(16777215)
    sidebar.addTab(ui.graph_widget, '分析曲線')
    ui.replay_sidebar = sidebar

    cards = QHBoxLayout()
    cards.setSpacing(8)
    # Reserve the same two text lines in every card, including the MER card.
    ui.MER_label_2.setText(ui.MER_label_2.text().rstrip() + '\n')
    ui.FC_label_unit.setText('°\ncm')
    ui.MER_label_unit.setText('°\n')
    ui.BR_label_unit.setText('m/s\ncm')
    for button, label, view, metric_labels in (
            (ui.footContact_ptn, ui.footContact_label, ui.fcView, (ui.FC_label_2, ui.FC_label, ui.FC_label_unit)),
            (ui.maxER_ptn, ui.maxER_label, ui.merView, (ui.MER_label_2, ui.MER_label_3, ui.MER_label_unit)),
            (ui.release_ptn, ui.release_label, ui.brView, (ui.BR_label_2, ui.BR_label_3, ui.BR_label_unit))):
        card_widget = event_card(button, label, view, metric_labels)
        cards.addWidget(card_widget, 1)
    grid.addLayout(cards, 2, 0, 1, 2)
    reconstruction = QGroupBox('3D 骨架')
    reconstruction.setFixedWidth(SIDEBAR_WIDTH)
    reconstruction_layout = QVBoxLayout(reconstruction)
    reconstruction_layout.setContentsMargins(4, 4, 4, 4)
    reconstruction_layout.setSpacing(4)
    row, ui.view_buttons = _view_buttons(views)
    reconstruction_layout.addLayout(row)
    reconstruction_layout.addWidget(ui.vispy_widget, 1)
    # The right column is split on its own: the 3D view is taller than the event cards, and the
    # videos and cards keep the sizes they have on the 2D page.
    column = QVBoxLayout()
    column.setSpacing(8)
    column.addWidget(sidebar, 1)
    column.addWidget(reconstruction, 1)
    grid.addLayout(column, 0, 2, 3, 1)
    grid.setRowStretch(1, 3)
    grid.setRowStretch(2, 2)
    ui.analysis_grid = grid
    ui.analysis_column = column
    ui.analysis_sidebar = sidebar
    ui.analysis_auxiliary = reconstruction
    root.addLayout(grid, 1)
    ui.playback_layout = playback_row(ui, ui.startCodeBtn)
    root.addLayout(ui.playback_layout)
    ui.ResolutionLabel.hide()
    for view in (ui.FrameView, ui.FrameView_2, ui.fcView, ui.merView, ui.brView):
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
