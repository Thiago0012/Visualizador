"""Aparência: paletas clara e escura, folha de estilo e ícones vetoriais próprios."""
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    panel: str
    canvas: str
    text: str
    muted: str
    line: str
    hover: str
    accent: str
    accent_soft: str
    grid: str
    axis: str
    series: tuple
    good: str
    warn: str
    bad: str


LIGHT = Theme("claro", "#f4f5f7", "#ffffff", "#ffffff", "#1c2128", "#5f6875", "#d9dde3", "#e9edf3", "#2b5ca6", "#dfe9f7", "#e7e7e7", "#c2c2c2",
              ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"), "#006c10", "#8a5a00", "#c02f30")
DARK = Theme("escuro", "#1d2026", "#23272e", "#171a1f", "#e8eaee", "#9aa3af", "#383e48", "#2e343d", "#6ea0e8", "#2c3d57", "#303030", "#474747",
             ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"), "#53c556", "#e8b04a", "#f07a7b")
current = LIGHT
ART = Path(__file__).resolve().parent.parent / "data" / "icones"


def qss(c):
    art = lambda n: f'url("{(ART / f"{n}-{c.name}.svg").as_posix()}")'
    return f"""
* {{ font-size: 9.5pt; }}
QMainWindow, QDialog {{ background: {c.window}; }}
QWidget {{ color: {c.text}; }}
QMenuBar {{ background: {c.panel}; border-bottom: 1px solid {c.line}; padding: 1px 4px; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; border-radius: 3px; }}
QMenuBar::item:selected {{ background: {c.hover}; }}
QMenu {{ background: {c.panel}; border: 1px solid {c.line}; padding: 4px; }}
QMenu::item {{ padding: 5px 26px 5px 24px; border-radius: 3px; }}
QMenu::item:selected {{ background: {c.accent_soft}; }}
QMenu::item:disabled {{ color: {c.muted}; }}
QMenu::separator {{ height: 1px; background: {c.line}; margin: 4px 8px; }}
QToolBar {{ background: {c.panel}; border: none; border-bottom: 1px solid {c.line}; spacing: 1px; padding: 2px 4px; }}
QToolBar::separator {{ width: 1px; background: {c.line}; margin: 4px 5px; }}
QToolButton {{ border: none; border-radius: 4px; padding: 4px; background: transparent; }}
QToolButton:hover {{ background: {c.hover}; }}
QToolButton:checked, QToolButton:pressed {{ background: {c.accent_soft}; }}
QToolButton::menu-indicator {{ image: none; }}
QToolButton:focus {{ border: 1px solid {c.accent}; padding: 3px; }}
QDockWidget {{ titlebar-close-icon: none; color: {c.muted}; }}
QDockWidget::title {{ background: {c.window}; padding: 5px 8px; border-bottom: 1px solid {c.line}; }}
QMainWindow::separator {{ background: {c.line}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {c.accent}; }}
QSplitter::handle {{ background: {c.line}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QTreeView, QTableView, QListView, QPlainTextEdit, QTextEdit, QTextBrowser {{ background: {c.panel}; border: none; alternate-background-color: {c.window};
    selection-background-color: {c.accent_soft}; selection-color: {c.text}; }}
QTreeView::item {{ padding: 2px 0; }}
QTreeView::item:selected, QTableView::item:selected, QListView::item:selected {{ background: {c.accent_soft}; color: {c.text}; }}
QTreeView::item:hover, QListView::item:hover {{ background: {c.hover}; }}
QHeaderView::section {{ background: {c.window}; color: {c.muted}; border: none; border-bottom: 1px solid {c.line}; padding: 4px 6px; }}
QTableView {{ gridline-color: transparent; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ background: {c.window}; qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {c.muted}; padding: 6px 12px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c.text}; border-bottom: 2px solid {c.accent}; }}
QTabBar::tab:hover {{ color: {c.text}; }}
QTabBar::close-button {{ image: {art("fechar")}; width: 14px; height: 14px; border-radius: 3px; }}
QTabBar::close-button:hover {{ background: {c.line}; }}
QPushButton {{ background: {c.panel}; border: 1px solid {c.line}; border-radius: 4px; padding: 4px 12px; min-height: 17px; }}
QPushButton:hover {{ background: {c.hover}; }}
QPushButton:pressed, QPushButton:checked {{ background: {c.accent_soft}; }}
QPushButton:disabled {{ color: {c.muted}; background: {c.window}; }}
QPushButton:focus {{ border-color: {c.accent}; }}
QPushButton[primary="true"] {{ background: {c.accent}; color: white; border-color: {c.accent}; }}
QPushButton[primary="true"]:disabled {{ background: {c.line}; border-color: {c.line}; color: {c.muted}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {c.panel}; border: 1px solid {c.line}; border-radius: 4px; padding: 3px 6px; min-height: 17px;
    selection-background-color: {c.accent}; selection-color: white; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {c.accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c.muted}; background: {c.window}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: {art("baixo")}; width: 12px; height: 12px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 18px; min-width: 74px; }}
QSpinBox[curto="true"] {{ min-width: 28px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 17px; border: none; margin: 1px 1px 0 0; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 17px; border: none; margin: 0 1px 1px 0; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {c.hover}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: {art("cima")}; width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: {art("baixo")}; width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {c.panel}; border: 1px solid {c.line}; selection-background-color: {c.accent_soft}; selection-color: {c.text}; }}
QGroupBox {{ border: none; border-top: 1px solid {c.line}; margin-top: 16px; padding: 8px 0 2px 0; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 0 6px 0 0; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QTreeView::indicator, QListView::indicator, QTableView::indicator {{ width: 13px; height: 13px; border: 1px solid {c.muted}; border-radius: 3px; background: {c.canvas}; }}
QCheckBox::indicator:hover {{ border-color: {c.accent}; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked, QListView::indicator:checked, QTableView::indicator:checked {{ background: {c.accent}; border-color: {c.accent}; image: {art("marca")}; }}
QCheckBox::indicator:indeterminate {{ background: {c.accent_soft}; border-color: {c.accent}; }}
QCheckBox::indicator:disabled {{ background: {c.window}; border-color: {c.line}; }}
QCheckBox::indicator:checked:disabled {{ background: {c.line}; border-color: {c.line}; }}
QCheckBox:focus {{ color: {c.accent}; }}
QToolButton[secao="true"] {{ font-weight: 600; padding: 3px 0; border: none; background: transparent; }}
#tituloGrafico {{ background: {c.window}; border-bottom: 1px solid {c.line}; }}
QToolButton[modo="true"] {{ padding: 3px 10px; border: 1px solid {c.line}; background: {c.panel}; }}
QToolButton[modo="true"]:checked {{ background: {c.accent_soft}; border-color: {c.accent}; font-weight: 600; }}
QToolButton[secao="true"]:hover {{ color: {c.accent}; }}
QFrame[regua="true"] {{ background: {c.line}; border: none; }}
QStatusBar {{ background: {c.panel}; border-top: 1px solid {c.line}; color: {c.muted}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: {c.text}; color: {c.panel}; border: none; padding: 4px 6px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {c.line}; border-radius: 4px; margin: 2px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {c.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; height: 0; width: 0; }}
QSlider::groove:horizontal {{ height: 3px; background: {c.line}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {c.accent}; border-radius: 1px; }}
QSlider::handle:horizontal {{ width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; background: {c.accent}; }}
QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{ background: {c.line}; }}
QProgressBar {{ border: none; background: {c.line}; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: {c.accent}; border-radius: 2px; }}
QLabel[role="muted"] {{ color: {c.muted}; }}
QLabel[role="title"] {{ font-size: 11pt; font-weight: 600; }}
QLabel[role="bad"] {{ font-size: 11pt; font-weight: 600; color: {c.bad}; }}
QLabel[role="warn"] {{ color: {c.warn}; }}
QLabel[role="nature"] {{ font-weight: 600; padding: 5px 8px; border-left: 3px solid {c.good}; background: {c.window}; }}
QLabel[role="nature"][level="sela"] {{ border-left-color: {c.accent}; background: {c.accent_soft}; }}
QLabel[role="nature"][level="info"] {{ border-left-color: {c.muted}; }}
QLabel[role="nature"][level="warn"] {{ border-left-color: {c.warn}; color: {c.warn}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {c.panel}; border: none; }}
"""


def tone(name):
    """Cor do tema em uso pelo nome do papel."""
    return getattr(current, name)


def apply(app, theme):
    global current
    current = theme
    p = QPalette()
    for role, col in ((QPalette.Window, theme.window), (QPalette.Base, theme.panel), (QPalette.AlternateBase, theme.window), (QPalette.Text, theme.text),
                      (QPalette.WindowText, theme.text), (QPalette.ButtonText, theme.text), (QPalette.Button, theme.panel), (QPalette.Highlight, theme.accent),
                      (QPalette.HighlightedText, "#ffffff"), (QPalette.PlaceholderText, theme.muted), (QPalette.Link, theme.accent)):
        p.setColor(role, QColor(col))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(theme.muted))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(theme.muted))
    app.setPalette(p)
    app.setStyleSheet(qss(theme))


# Ícones em grade de 24 px, traço de 1,6 px. {c} = cor do traço, {a} = cor de destaque.
_S = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">%s</svg>'
ICONS = {
    "open": '<path d="M3 18V6a1 1 0 0 1 1-1h5l2 2.5h7a1 1 0 0 1 1 1V10"/><path d="M3 18.5 5.6 11a1 1 0 0 1 1-.8H21l-2.6 7.6a1 1 0 0 1-1 .7Z"/>',
    "save": '<path d="M5 4h11l3 3v13H5Z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/>',
    "new": '<path d="M6 3h8l4 4v14H6Z"/><path d="M14 3v4h4M12 11v6M9 14h6"/>',
    "select": '<path d="M5 3.5 18.5 11l-6 1.6L9.6 18Z"/><path d="m12.8 13 4 6.5"/>',
    "distance": '<path d="M5 17.5h14"/><g fill="{c}" stroke="none"><circle cx="5" cy="17.5" r="3"/><circle cx="19" cy="17.5" r="3"/></g><path d="M5 11.5V4M19 11.5V4" stroke="{a}" stroke-width="1.2"/><path d="M6.8 7.2h10.4" stroke="{a}"/><path d="m9.6 4.6-3.6 2.6 3.6 2.6ZM14.4 4.6 18 7.2l-3.6 2.6Z" fill="{a}" stroke="none"/>',
    "angle": '<path d="M4.8 18.8h8.9a8.9 8.9 0 0 0-4.4-7.7Z" fill="{a}" fill-opacity=".22" stroke="none"/><path d="M13.5 4.2 4.8 18.8H19"/><path d="M13.7 18.8a8.9 8.9 0 0 0-4.4-7.7" stroke="{a}"/><g fill="{c}" stroke="none"><circle cx="4.8" cy="18.8" r="2.8"/><circle cx="19.2" cy="18.8" r="2.8"/><circle cx="13.6" cy="4.4" r="2.8"/></g>',
    "dihedral": '<path d="M3.6 4.6 7.6 12h8.8l4 7.4"/><g fill="{c}" stroke="none"><circle cx="3.7" cy="4.7" r="2.4"/><circle cx="7.4" cy="12" r="2.4"/><circle cx="16.6" cy="12" r="2.4"/><circle cx="20.3" cy="19.3" r="2.4"/></g><path d="M13.4 5.9A3 6.4 0 1 0 12.9 18" stroke="{a}"/><path d="m11.6 15.4 4.2 1.9-3.9 2.7Z" fill="{a}" stroke="none"/>',
    "edit": '<path d="m4 20 1-4.5L16.5 4a1.4 1.4 0 0 1 2 0L20 5.5a1.4 1.4 0 0 1 0 2L8.5 19Z"/><path d="m14.5 6 3.5 3.5"/>',
    "fit": '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/><circle cx="12" cy="12" r="2.6" stroke="{a}"/>',
    "arrows": '<g fill="{c}" stroke="none"><circle cx="6" cy="17.5" r="3"/><circle cx="18" cy="6.5" r="3"/></g><path d="M6 11.6V4M18 12.4V20" stroke="{a}"/><path d="m3.4 6.6 2.6-3.4 2.6 3.4ZM15.4 17.4l2.6 3.4 2.6-3.4Z" fill="{a}" stroke="none"/>',
    "camera": '<path d="M4 7.5h3.4L9 5h6l1.6 2.5H20V19H4Z"/><circle cx="12" cy="13" r="3.4" stroke="{a}"/>',
    "labels": '<path d="M4 12V4.6a.6.6 0 0 1 .6-.6H12l8 8-8 8Z"/><circle cx="8" cy="8" r="1.2" stroke="{a}"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10a6 6 0 0 1 0 12h-3"/>',
    "redo": '<path d="m15 14 5-5-5-5"/><path d="M20 9H10a6 6 0 0 0 0 12h3"/>',
    "play": '<path d="M7 4.5v15l12-7.5Z" fill="{a}" stroke="{a}"/>',
    "pause": '<path d="M8 5v14M16 5v14" stroke="{a}" stroke-width="3"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1" stroke="{a}"/>',
    "first": '<path d="M6 5v14M18 5 9 12l9 7Z"/>', "last": '<path d="M18 5v14M6 5l9 7-9 7Z"/>',
    "prev": '<path d="m15 5-8 7 8 7"/>', "next": '<path d="m9 5 8 7-8 7"/>',
    "split": '<rect x="3.5" y="5" width="17" height="14" rx="1"/><path d="M12 5v14" stroke="{a}"/>',
    "style": '<circle cx="8" cy="15" r="5" stroke="{a}"/><circle cx="17.5" cy="6.5" r="3"/><path d="m11.8 11.6 3.6-3"/>',
    "surface": '<path d="M12 12C8 5 3 7 3 12s5 7 9 0Z" stroke="{a}"/><path d="M12 12c4-7 9-5 9 0s-5 7-9 0Z"/>',
    "wave": '<path d="M3 12c1.5-6 3-6 4.5 0s3 6 4.5 0 3-6 4.5 0 3 6 4.5 0"/>',
    "calc": '<path d="M9 3v6L4 18.5A1.7 1.7 0 0 0 5.5 21h13a1.7 1.7 0 0 0 1.5-2.5L15 9V3M7.5 3h9"/><path d="M7 15h10" stroke="{a}"/>',
    "plot": '<path d="M4 4v16h16"/><path d="m7 15 4-5 3 3 5-7" stroke="{a}"/>',
    "file": '<path d="M6 3h8l4 4v14H6Z"/><path d="M14 3v4h4"/>', "step": '<circle cx="12" cy="12" r="7.5"/><path d="M12 8v4l3 2"/>',
    "molecule": '<circle cx="7" cy="8" r="2.4"/><circle cx="17" cy="8" r="2.4"/><circle cx="12" cy="17" r="2.4"/><path d="M9.4 8h5.2M8.3 10l2.5 5M15.7 10l-2.5 5"/>',
    "frames": '<rect x="4" y="8" width="12" height="12" rx="1"/><path d="M8 8V4h12v12h-4"/>', "levels": '<path d="M5 19h14M5 14h14M5 7h14M5 4h14"/>',
    "network": '<circle cx="5" cy="12" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="m7 11 10-4.2M7 13l10 4.2"/>',
    "report": '<path d="M6 3h8l4 4v14H6Z"/><path d="m9 14 2 2 4-4.5" stroke="{a}"/>',
    "map": '<rect x="4" y="4" width="16" height="16" rx="1"/><path d="M4 13c4-5 7 3 16-4M4 17.5c5-3.5 8 1 16-3" stroke="{a}"/>',
    "dos": '<path d="M4 20V4M4 20h16"/><path d="M4 19c4 0 3-9 6-9s2 6 4 6 2-11 4-11 1 9 2 14" stroke="{a}"/>',
    "pin": '<path d="M9 4h6l-1 6 3 3H7l3-3Z"/><path d="M12 13v7" stroke="{a}"/>',
    "table": '<rect x="4" y="5" width="16" height="14" rx="1"/><path d="M4 10h16M10 5v14"/>', "warning": '<path d="M12 4 2.8 20h18.4Z" stroke="{w}"/><path d="M12 10v4.5M12 17.3v.1" stroke="{w}"/>',
    "add": '<path d="M12 5v14M5 12h14"/>', "less": '<path d="M5 12h14"/>', "maximize": '<rect x="5" y="5" width="14" height="14" rx="1"/>', "restore": '<rect x="4.5" y="8.5" width="11" height="11" rx="1"/><path d="M8.5 8.5v-4h11v11h-4"/>', "delete": '<path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/>', "pan": '<path d="M12 3v18M3 12h18M9.5 5.5 12 3l2.5 2.5M9.5 18.5 12 21l2.5-2.5M5.5 9.5 3 12l2.5 2.5M18.5 9.5 21 12l-2.5 2.5"/>',
    "bond": '<circle cx="6" cy="18" r="2.4"/><circle cx="18" cy="6" r="2.4"/><path d="m8.2 17.2 9-9M6.8 15.8l9-9" stroke="{a}"/>',
    "hydrogen": '<path d="M7 5v14M17 5v14M7 12h10"/>', "optimize": '<path d="M3 5c3 0 4 14 9 14s6-14 9-14"/><circle cx="12" cy="16" r="2.2" stroke="{a}"/>',
}
_cache = {}


def svg(name, theme=None):
    c = theme or current
    return (_S % ICONS[name]).replace("{c}", c.muted if c is LIGHT else c.text).replace("{a}", c.accent).replace("{w}", c.warn)


def pixmap(name, size, ratio=1.0, theme=None):
    p = QPixmap(int(size * ratio), int(size * ratio))
    p.fill(Qt.transparent)
    q = QPainter(p)
    QSvgRenderer(QByteArray(svg(name, theme).encode())).render(q, QRectF(0, 0, p.width(), p.height()))
    q.end()
    p.setDevicePixelRatio(ratio)
    return p


class _Engine(QIconEngine):
    """Desenha o SVG com as cores do tema em uso, em qualquer densidade de tela."""

    def __init__(self, name, color=None):
        super().__init__()
        self.name, self.color = name, color

    def paint(self, painter, rect, mode, state):
        s = svg(self.name)
        if self.color:
            s = (_S % ICONS[self.name]).replace("{c}", self.color).replace("{a}", self.color)
        painter.save()
        if mode == QIcon.Disabled:
            painter.setOpacity(0.4)
        QSvgRenderer(QByteArray(s.encode())).render(painter, QRectF(rect))
        painter.restore()

    def pixmap(self, size, mode, state):
        p = QPixmap(size)
        p.fill(Qt.transparent)
        q = QPainter(p)
        self.paint(q, p.rect(), mode, state)
        q.end()
        return p

    def scaledPixmap(self, size, mode, state, scale):
        return self.pixmap(size, mode, state)

    def clone(self):
        return _Engine(self.name, self.color)


def icon(name, color=None):
    if name == "app":  # o gerenciador de janelas precisa de imagens prontas
        i = QIcon()
        r = QSvgRenderer(str(files("lqcviw") / "data/icones/lqcviw.svg"))
        for s in (16, 24, 32, 48, 64, 128, 256):
            p = QPixmap(s, s)
            p.fill(Qt.transparent)
            q = QPainter(p)
            r.render(q)
            q.end()
            i.addPixmap(p)
        return i
    k = (name, color)
    if k not in _cache:
        _cache[k] = QIcon(_Engine(name, color))
    return _cache[k]


@contextmanager
def painting(widget):
    """Pintor de um ``paintEvent``. É sempre encerrado: um pintor ativo depois de uma exceção derruba o programa inteiro."""
    q = QPainter(widget)
    try:
        yield q
    finally:
        if q.isActive():
            q.end()
