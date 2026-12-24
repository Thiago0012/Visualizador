"""Tela inicial: ilustração do LQCViw, ações e arquivos recentes."""
from importlib.resources import files

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme


class Banner(QWidget):
    """Ilustração de tools/arte_inicial.py, na versão do tema, sempre inteira e sem ampliar além do original."""
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.image, self.name, self.scaled = None, None, None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 110)
        self.setMaximumHeight(490)
        self.setAccessibleName("Ilustração do LQCViw")

    def sizeHint(self):
        return QSize(860, 420)

    def resizeEvent(self, e):
        self.setMaximumHeight(max(110, min(490, round(self.width() * 0.49))))       # sem faixa vazia acima da figura

    def paintEvent(self, e):
        if self.name != theme.current.name:
            self.name, self.scaled = theme.current.name, None
            self.image = QPixmap(str(files("lqcviw") / f"data/arte/inicio-{self.name}.png"))
        if self.image.isNull():
            return
        r = self.devicePixelRatioF()
        size = self.image.size().scaled(QSize(int(self.width() * r), int(self.height() * r)), Qt.KeepAspectRatio).boundedTo(self.image.size())
        if self.scaled is None or self.scaled.size() != size:
            self.scaled = self.image.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        w, h = self.scaled.width() / r, self.scaled.height() / r
        with theme.painting(self) as p:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawPixmap(QRectF((self.width() - w) / 2, self.height() - h, w, h), self.scaled, QRectF(self.scaled.rect()))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
