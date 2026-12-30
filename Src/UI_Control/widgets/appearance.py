"""Shared desktop styling and layouts in Qt logical (DPI-independent) pixels."""
from pathlib import Path

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtGui import QFont, QGuiApplication
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLayout, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget, QBoxLayout,
)
from Src.UI_Control.widgets.analysis_layout import SIDEBAR_WIDTH


def configure_high_dpi():
    """Must run before QApplication; let Qt follow each monitor's scale."""
    if QApplication.instance() is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        if hasattr(QGuiApplication, 'setHighDpiScaleFactorRoundingPolicy'):
            QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
                Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)


def tool_application(argv):
    """The application of a tool window: Windows' display scale, the font of the main program, and
    errors shown in a message box instead of ending the program."""
    from Src.common.error_hook import install_error_hook
    configure_high_dpi()
    install_error_hook()
    app = QApplication.instance() or QApplication(argv)
    app.setFont(QFont('Microsoft JhengHei', 10))
    return app


def fit_to_screen(window, width, height):
    """Open at ``width`` x ``height`` but never larger than the screen's free area, centred
    (laptops are often 1280 x 680 logical pixels)."""
    screen = (window.screen() if hasattr(window, 'screen') else None) or QApplication.primaryScreen()
    if screen is None:
        return
    area = screen.availableGeometry()
    window.resize(min(width, int(area.width() * 0.95)), min(height, int(area.height() * 0.92)))
    window.move(area.center() - window.rect().center())


def ask_save_path(parent, title, default):
    """Where to save a JSON file; empty when cancelled.

    The offered folder is made first and removed again when it is not used. Qt drops a start folder that
    does not exist and opens the last visited one with the same file name, an earlier calibration's.
    """
    folder = Path(default).parent
    made = [place for place in (folder, *folder.parents) if not place.exists()]
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass                    # not writable: another place can still be chosen
    path, _ = QFileDialog.getSaveFileName(parent, title, str(default), "JSON (*.json)")
    for place in made:
        if path and place in Path(path).parents:
            break
        try:
            place.rmdir()       # only when empty
        except OSError:
            break
    return path


# As soon as a box has a border of its own, Windows draws only a part of its arrow buttons.
# 16 px is their usual width: with it no box, and so no page, becomes wider.
ARROWS = """
QComboBox::drop-down, QDateEdit::drop-down { border: none; width: 16px; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { border: none; width: 16px; }
QComboBox::down-arrow, QDateEdit::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { width: 0; height: 0; border-left: 4px solid white; border-right: 4px solid white; border-top: 5px solid #52657c; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { width: 0; height: 0; border-left: 4px solid white; border-right: 4px solid white; border-bottom: 5px solid #52657c; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QDateEdit:disabled { color: #8091a5; background: #f0f3f7; border-color: #e0e6ed; }
QComboBox::down-arrow:disabled, QDateEdit::down-arrow:disabled, QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled { border-color: #b5c5d5 #f0f3f7 #f0f3f7 #f0f3f7; }
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled { border-color: #f0f3f7 #f0f3f7 #b5c5d5 #f0f3f7; }
"""

STYLESHEET = """
QWidget { font-family: 'Microsoft JhengHei', 'Segoe UI'; font-size: 12pt; color: #24354b; }
QMainWindow, QWidget#centralwidget { background: #edf2f7; }
QFrame#appHeader { background: #132b46; border-radius: 10px; }
QLabel#appTitle { color: #ffffff; font-size: 17pt; font-weight: 700; }
QLabel#appSubtitle { color: #bbd0e4; font-size: 11pt; }
QLabel#appBadge { color: #82e5d5; background: #24445c; padding: 6px 12px; border-radius: 12px; font-weight: 600; }
QLabel#viewTitle { color: #365474; font-weight: 600; }
QTabWidget::pane { background: #f7f9fc; border: 1px solid #d6e0eb; border-radius: 8px; }
QTabBar::tab { background: #e7edf5; color: #52657c; padding: 8px 10px; margin-right: 3px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #ffffff; color: #087f8c; border-bottom: 3px solid #14a6a1; font-weight: 600; }
QTabBar::tab:hover { background: #d8e9ee; }
QTabWidget#Two_d_Tab > QTabBar::tab { padding: 10px 22px; }
QGroupBox { background: #ffffff; border: 1px solid #dce5ef; border-radius: 8px; margin-top: 13px; padding: 12px 7px 7px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 12px; padding: 0 5px; color: #365474; }
QWidget[card="true"] { background: #ffffff; border: 1px solid #dce5ef; border-radius: 8px; }
QWidget[card="true"] QLabel { border: none; background: transparent; }
QPushButton { background: #ffffff; border: 1px solid #cbd8e6; border-radius: 6px; padding: 5px 10px; min-height: 20px; }
QPushButton:hover { background: #eaf6f5; border-color: #30a7a3; }
QPushButton:pressed { background: #ceeae7; }
QPushButton:focus { border: 2px solid #14a6a1; }
QPushButton:disabled { color: #8091a5; background: #f0f3f7; border-color: #e0e6ed; }
QPushButton#loadOriginalVideoBtn, QPushButton#playBtn { background: #087f8c; color: white; border-color: #087f8c; font-weight: 600; }
QPushButton#loadOriginalVideoBtn:hover, QPushButton#playBtn:hover { background: #096d78; }
QPushButton#pictureButton, QPushButton#recordButton { background: #ffffff; color: #000000; }
QPushButton#pictureButton:hover, QPushButton#recordButton:hover { background: #eaf6f5; }
QPushButton#recordButton:checked { background: #ffffff; color: #c62828; border-color: #c62828; font-weight: 600; }
QPushButton#recordButton:checked:hover { background: #fdf0f0; }
QPushButton[choice="true"]:checked { background: #d6efeb; color: #087f8c; border-color: #087f8c; font-weight: 600; }
QPushButton#footContact_ptn, QPushButton#footContact_ptn_2 { border-left: 4px solid #12a486; color: #087861; background: #e9f7f2; }
QPushButton#maxER_ptn, QPushButton#maxER_ptn_2 { border-left: 4px solid #8672d5; color: #6651ae; background: #f0ecfb; }
QPushButton#release_ptn, QPushButton#release_ptn_2 { border-left: 4px solid #e1a129; color: #9b6b0d; background: #fff6df; }
QPushButton#footContact_ptn:disabled, QPushButton#maxER_ptn:disabled, QPushButton#release_ptn:disabled { color: #798799; }
QGraphicsView { background: #172a3e; border: 1px solid #c4d1df; border-radius: 6px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit { background: white; border: 1px solid #cbd8e6; border-radius: 5px; padding: 4px 6px; min-height: 20px; selection-background-color: #087f8c; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QDateEdit:focus { border-color: #14a6a1; }
QComboBox QAbstractItemView { background: white; selection-background-color: #d6efeb; selection-color: #24354b; }
QCheckBox, QRadioButton { spacing: 6px; padding: 3px 0; }
QTreeWidget, QTableWidget { background: white; alternate-background-color: #f3f7fb; border: 1px solid #dce5ef; border-radius: 5px; selection-background-color: #d6efeb; selection-color: #17504f; }
QHeaderView::section { background: #eaf0f6; color: #42607b; border: none; padding: 6px; }
QSlider::groove:horizontal { height: 6px; background: #dce5ef; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #14a6a1; border-radius: 3px; }
QSlider::handle:horizontal { background: #087f8c; width: 14px; margin: -5px 0; border-radius: 7px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #edf2f7; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #b5c5d5; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QLabel#StateLabel { padding: 5px 9px; border-radius: 5px; }
QStatusBar { background: #edf2f7; color: #62768c; }
QToolTip { color: #ffffff; background: #243c56; border: none; padding: 5px; }
""" + ARROWS


class FitHolder(QWidget):
    """Holds a page at exactly the scroll area's size, never taller than its minimum needs.

    A layout with word-wrapped labels reports height-for-width, and QScrollArea then sizes the
    page to every child's preferred height (the settings column asks for ~580 px), adding a
    scroll bar on laptops even though the previews could shrink to fit.
    """
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.compact = False  # stacked layout: keep the full height and let the page scroll
        page.setParent(self)
        page.show()
        self._sync()

    def _sync(self):
        size = self.page.minimumSize().expandedTo(self.page.minimumSizeHint())
        if self.compact:
            height = self.page.heightForWidth(max(self.width(), size.width()))
            size.setHeight(max(size.height(), height if height > 0 else self.page.sizeHint().height()))
        if size != self.minimumSize():
            self.setMinimumSize(size)

    def event(self, event):
        if event.type() == QEvent.LayoutRequest:
            self._sync()
        return super().event(event)

    def sizeHint(self):
        return self.minimumSize()

    def resizeEvent(self, event):
        self.page.setGeometry(self.rect())
        if self.compact:
            self._sync()
        super().resizeEvent(event)


class ResponsivePage(QScrollArea):
    """Keep controls readable; move side panels below previews on small screens.

    Scrolling is a fallback for short screens rather than scaling text/images
    into unreadable sizes. All thresholds are logical pixels, including HiDPI.
    """
    def __init__(self, page, kind, parent=None):
        super().__init__(parent)
        self.page, self.kind = page, kind
        self._compact = None
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        page.setMinimumSize(0, 0)
        if page.layout() is not None:
            page.layout().setSizeConstraint(QLayout.SetMinimumSize)
        # The pages' own parts scroll or shrink; fit them to the window.
        self.holder = FitHolder(page)
        self.setWidget(self.holder)

    def resizeEvent(self, event):
        self._adapt(self.viewport().width())
        super().resizeEvent(event)

    def _adapt(self, width):
        compact = width < 1120
        if compact == self._compact:
            return
        self._compact = compact
        ui = getattr(self.page, 'ui', None)
        if ui is None:
            return
        if hasattr(ui, 'analysis_grid'):
            grid = ui.analysis_grid
            sidebar, auxiliary = ui.analysis_sidebar, ui.analysis_auxiliary
            column = getattr(ui, 'analysis_column', None)  # the 3D page splits its right side itself
            for widget in (sidebar, auxiliary):
                (column or grid).removeWidget(widget)
                grid.removeWidget(widget)
            if compact:
                sidebar.setMinimumWidth(0)
                auxiliary.setMinimumWidth(0)
                sidebar.setMaximumWidth(16777215)
                auxiliary.setMaximumWidth(16777215)
                sidebar.setMinimumHeight(320)
                auxiliary.setMinimumHeight(220)
                grid.addWidget(sidebar, 3, 0)
                grid.addWidget(auxiliary, 3, 1)
                grid.setColumnStretch(2, 0)
                grid.setRowStretch(3, 0)
            else:
                sidebar.setFixedWidth(SIDEBAR_WIDTH)
                auxiliary.setFixedWidth(SIDEBAR_WIDTH)
                sidebar.setMinimumHeight(0)
                auxiliary.setMinimumHeight(0)
                if column is not None:
                    column.addWidget(sidebar, 1)
                    column.addWidget(auxiliary, 1)
                else:
                    grid.addWidget(sidebar, 0, 2, 2, 1)
                    grid.addWidget(auxiliary, 2, 2)
                grid.setColumnStretch(2, 0)
            grid.invalidate()
        elif self.kind == 'camera':
            layout = ui.horizontalLayout_4
            scroll = ui.settingGroupBox.parentWidget().parentWidget()
            layout.setDirection(QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight)
            scroll.setMinimumWidth(0 if compact else 430)
            scroll.setMaximumWidth(16777215 if compact else 460)
            scroll.setMinimumHeight(360 if compact else 0)
            ui.settingGroupBox.setMinimumWidth(0)
            ui.settingGroupBox.setMaximumWidth(16777215)
            for view in (ui.FrameView, ui.FrameView_2):
                view.setMinimumSize(260, 230)
        self.page.updateGeometry()
        self.page.layout().activate()
        self.holder.compact = compact
        self.holder._sync()


class BannerRoom(QObject):
    """Hides the banner while the window is short: on a laptop the pages need its height."""
    TALL_ENOUGH = 740

    def __init__(self, window, banner):
        super().__init__(window)
        self.banner = banner
        window.installEventFilter(self)

    def eventFilter(self, window, event):
        if event.type() == QEvent.Resize:
            self.banner.setVisible(event.size().height() >= self.TALL_ENOUGH)
        return False


def style_main_window(window):
    app = QApplication.instance()
    app.setStyle('Fusion')
    app.setFont(QFont('Microsoft JhengHei', 10))
    window.setStyleSheet(STYLESHEET)
    window.setWindowTitle('Pitch Lab · 投球骨架分析')
    window.ui.menubar.hide()
    root = window.ui.verticalLayout
    root.setContentsMargins(12, 10, 12, 6)
    root.setSpacing(10)
    header = QFrame()
    header.setObjectName('appHeader')
    row = QHBoxLayout(header)
    row.setContentsMargins(18, 10, 18, 10)
    names = QVBoxLayout()
    names.setSpacing(1)
    title = QLabel('PITCH LAB  /  投球骨架分析')
    title.setObjectName('appTitle')
    subtitle = QLabel('雙視角回放 · 三個動作關鍵幀 · 骨架與球路數據')
    subtitle.setObjectName('appSubtitle')
    names.addWidget(title)
    names.addWidget(subtitle)
    row.addLayout(names, 1)
    badge = QLabel('2D  /  3D')
    badge.setObjectName('appBadge')
    row.addWidget(badge)
    root.insertWidget(0, header)
    BannerRoom(window, header)
    tabs = window.ui.Two_d_Tab
    pages = [(window.camera_tab, 'camera', '相機設定'),
             (window.pitch_tab, 'pitch', '2D 投球分析'),
             (window.video_tab, 'video', '3D 骨架回放'),
             (window.video_compare_tab, 'compare', '雙組比較')]
    tabs.clear()
    window.responsive_pages = []
    for page, kind, title in pages:
        wrapper = ResponsivePage(page, kind)
        window.responsive_pages.append(wrapper)
        tabs.addTab(wrapper, title)
    tabs.setCurrentWidget(window.responsive_pages[[kind for _, kind, _ in pages].index('pitch')])
    window.ui.statusbar.showMessage('空白鍵  播放 / 暫停     A / D  逐幀移動     點選 FC / MER / BR  跳至關鍵幀     F / M / B  標註關鍵幀（2D 回放）')
    window.setMinimumSize(720, 480)
    screen = window.screen() or app.primaryScreen()
    if screen is not None:
        area = screen.availableGeometry()
        window.resize(min(1500, max(720, int(area.width() * .94))),
                      min(960, max(480, int(area.height() * .91))))
