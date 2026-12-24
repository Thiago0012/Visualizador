"""Componentes pequenos reutilizados pelos painéis."""
import numpy as np
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..core.units import fmt
from . import theme
from .i18n import t


def label(text, role=None, wrap=False):
    w = QLabel(t(text))
    if role:
        w.setProperty("role", role)
    w.setWordWrap(wrap)
    w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if wrap:
        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
    return w


def button(text, slot=None, icon=None, primary=False, tip=None, checkable=False):
    b = QPushButton(t(text))
    if icon:
        b.setIcon(theme.icon(icon, "#ffffff" if primary else None))
    if primary:
        b.setProperty("primary", "true")
    if tip:
        b.setToolTip(t(tip))
    b.setCheckable(checkable)
    if slot:
        (b.toggled if checkable else b.clicked).connect(slot if checkable else lambda *_: slot())
    return b


def spin(value, lo, hi, slot=None, step=1, suffix="", decimals=None):
    w = QSpinBox() if decimals is None else QDoubleSpinBox()
    if decimals is not None:
        w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    if slot:
        w.valueChanged.connect(slot)
    return w


def combo(items, slot=None, current=None, editable=False):
    """``items``: textos ou pares (dado, texto)."""
    w = QComboBox()
    w.setEditable(editable)
    for i in items:
        w.addItem(t(i[1]), i[0]) if isinstance(i, tuple) else w.addItem(t(i), i)
    if current is not None:
        k = w.findData(current)
        if k >= 0:
            w.setCurrentIndex(k)
        elif editable:
            w.setEditText(current)
    w.setMinimumContentsLength(8)
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    if slot:
        w.currentIndexChanged.connect(lambda _: slot(w.currentData()))
    return w


def line(hint, slot=None, text=""):
    w = QLineEdit(text, placeholderText=hint)
    w.setClearButtonEnabled(True)
    if slot:
        w.textChanged.connect(slot)
    return w


def parse_ranges(text, n):
    """Índices a partir de 0 de um texto como '1-3, 7', ou None se o texto não for válido para ``n`` átomos."""
    out = set()
    for part in text.replace(";", ",").replace("–", "-").split(","):
        a, dash, b = part.strip().partition("-")
        if not a and not b:
            continue
        if not a.strip().isdecimal() or dash and not b.strip().isdecimal():
            return None
        lo, hi = int(a), int(b or a)
        if not 1 <= lo <= hi <= n:
            return None
        out.update(range(lo - 1, hi))
    return sorted(out)


def ranges(ids):
    """Texto curto para índices a partir de 0: [0, 1, 2, 6] vira '1-3, 7'."""
    out = []
    for i in sorted(ids):
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ", ".join(f"{a + 1}" if a == b else f"{a + 1}-{b + 1}" for a, b in out)


def check(text, value, slot=None, tip=None):
    w = QCheckBox(t(text))
    w.setChecked(value)
    if tip:
        w.setToolTip(t(tip))
    if slot:
        w.toggled.connect(slot)
    return w


ARROWS = [("off", "Desligadas"), ("mode", "Sentido fixo"), ("speed", "Seguem o vaivém")]


def arrows(win):
    """Escolha das setas do movimento. A mesma em todos os painéis: a janela mantém as cópias iguais."""
    w = combo(ARROWS, win.set_arrows)
    w.setToolTip(t("Setas do movimento dos átomos, em vibrações e pontos de sela de qualquer arquivo. Sentido fixo: a seta mostra a direção do modo e não inverte. "
                   "Seguem o vaivém: a seta inverte com o átomo e encolhe nos pontos de retorno"))
    w.setAccessibleName(t("Setas do movimento"))
    return w


def row(*items, stretch=False):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    for i in items:
        if i is None:
            h.addStretch(1)
        else:
            h.addWidget(i)
    if stretch:
        h.addStretch(1)
    return w


class Section(QWidget):
    """Seção que abre e fecha. O estado escolhido por quem usa é lembrado."""

    def __init__(self, title, content, opened):
        super().__init__()
        self.key, self.content = "secao/" + title, content
        self.head = QToolButton(text=t(title), checkable=True)
        self.head.setProperty("secao", "true")
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.head.toggled.connect(self._toggle)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(2)
        rule = QFrame(frameShape=QFrame.HLine, fixedHeight=1)
        rule.setProperty("regua", "true")
        for w in (rule, self.head, content):
            v.addWidget(w)
        self.head.setChecked(QSettings("LQC", "LQCViw").value(self.key, opened, bool))
        self._toggle(self.head.isChecked(), False)

    def _toggle(self, on, keep=True):
        self.content.setVisible(on)
        self.head.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        if keep:
            QSettings("LQC", "LQCViw").setValue(self.key, on)

    def open(self):
        self.head.setChecked(True)


def group(title, *items, opened=None):
    """Seção com pares (rótulo, widget) ou widgets soltos. Com ``opened``, pode ser recolhida."""
    g = QGroupBox(t(title)) if opened is None else QWidget()
    f = QFormLayout(g)
    f.setContentsMargins(0, 6, 0, 0)
    f.setHorizontalSpacing(10)
    f.setVerticalSpacing(6)
    f.setRowWrapPolicy(QFormLayout.DontWrapRows)
    f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    for i in items:
        if isinstance(i, tuple):
            f.addRow(t(i[0]), i[1])
        else:
            f.addRow(i)
    return g if opened is None else Section(title, g, opened)


def column(*items, margins=(12, 10, 12, 12), stretch=True):
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(*margins)
    v.setSpacing(8)
    for i in items:
        v.addWidget(i, 1 if isinstance(i, QTableWidget) else 0)
    if stretch:     # com tabela, o espaço só sobra quando ela está oculta
        v.addStretch(0 if any(isinstance(i, QTableWidget) for i in items) else 1)
    return w


class NumItem(QTableWidgetItem):
    """Célula numérica: ordena pelo valor, não pelo texto."""

    def __init__(self, value, digits=2, text=None):
        ok = value is not None and np.isfinite(value)
        super().__init__(text if text is not None else fmt(value, digits) if ok else "—")
        self.value = float(value) if ok else -np.inf
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        return self.value < getattr(other, "value", 0)


def mark(item, strong=True):
    """Destaca uma célula de frequência imaginária: cor e peso, além do ``i`` já escrito no texto."""
    from PySide6.QtGui import QBrush, QColor
    item.setForeground(QBrush(QColor(theme.tone("warn" if strong else "muted"))))
    if strong:
        f = item.font()
        f.setBold(True)
        item.setFont(f)
    item.setToolTip(t("Frequência imaginária") if strong else t("Imaginária abaixo do limite: possível ruído numérico"))


def nature(widget, point):
    """Faixa com a natureza do ponto estacionário."""
    widget.setText(point.title)
    widget.setProperty("level", "sela" if point.kind == "sela" else point.level)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class Table(QTableWidget):
    """Tabela somente leitura com ordenação. ``picked`` emite o identificador da linha."""
    picked = Signal(object)
    opened = Signal(object)

    def __init__(self, headers, sort=True, multi=False, shortest=72, tall=4, snug=False):
        """``tall``: linhas sempre visíveis quando a tabela tem pelo menos essa quantidade."""
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels([t(h) for h in headers])
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection if multi else QAbstractItemView.SingleSelection)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(24)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self._tall, self._snug = tall, snug             # ``snug``: a altura acompanha o número de linhas
        self.setMinimumHeight(126)
        h = self.horizontalHeader()
        h.setMinimumSectionSize(28)
        h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setWordWrap(False)
        self._need, self._min = [], shortest
        h.setHighlightSections(False)
        self._sort, self._quiet = sort, False
        self.itemSelectionChanged.connect(self._changed)
        self.cellDoubleClicked.connect(lambda r, _: self.opened.emit(self.ident(r)))
        self.fill([])

    def fill(self, rows, ids=None):
        """``rows``: listas de texto, (valor, casas) ou itens prontos."""
        self._quiet = True
        self.setSortingEnabled(False)
        self.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, v in enumerate(cells):
                it = v if isinstance(v, QTableWidgetItem) else NumItem(*v) if isinstance(v, tuple) else QTableWidgetItem("—" if v is None else str(v))
                if c == 0:
                    it.setData(Qt.UserRole, r if ids is None else ids[r])
                self.setItem(r, c, it)
        if self._sort:
            self.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)     # antes de habilitar: preserva a ordem recebida
        self.setSortingEnabled(self._sort)
        self._quiet = False
        h = 30 + 24 * max(1 if self._snug else 4, min(self._tall, len(rows)))
        self.setMinimumHeight(h)
        if self._snug:
            self.setMaximumHeight(h)
            q = self.parentWidget()
            if q is not None and q.layout() is not None:
                q.layout().invalidate()         # o QFormLayout guarda a altura das linhas quando há texto com quebra
                q.updateGeometry()
        fm = self.fontMetrics()         # sizeHintForColumn só mede as linhas visíveis
        wide = [max((fm.horizontalAdvance(self.item(r, c).text()) for r in range(min(200, len(rows))) if self.item(r, c)), default=0) + 10 for c in range(self.columnCount())]
        self._need = [max(self.sizeHintForColumn(c), wide[c], self.horizontalHeader().sectionSizeHint(c)) + 6 for c in range(self.columnCount())]
        self._head = [self.horizontalHeader().sectionSizeHint(c) for c in range(self.columnCount())]
        self._text = [all(not isinstance(self.item(r, c), NumItem) for r in range(min(20, len(rows)))) for c in range(self.columnCount())]
        for c in range(self.columnCount()):
            self.horizontalHeaderItem(c).setTextAlignment((Qt.AlignLeft if self._text[c] else Qt.AlignRight) | Qt.AlignVCenter)
        for c in range(1, self.columnCount()):       # coluna sem nenhum dado não ocupa espaço
            self.setColumnHidden(c, bool(rows) and all(self.item(r, c) is None or self.item(r, c).text() in ("—", "") for r in range(len(rows))))
            if self.isColumnHidden(c):
                self._need[c] = 0
        self._fit()

    def _fit(self):
        """Ajusta as colunas à largura: encurta os textos mais longos antes de recorrer à barra horizontal."""
        if not self._need:
            return
        room, w = self.viewport().width(), list(self._need)
        over = sum(w) - room
        if over > 0:            # primeiro a folga entre colunas
            cut = over / max(1, sum(v > 0 for v in w))
            w = [max(0, v - min(10 if t else 5, cut)) for v, t in zip(w, self._text)]
            over = sum(w) - room
        while over > 0:
            k = max((c for c in range(len(w)) if self._text[c] and w[c]), key=lambda c: w[c], default=None)
            if k is None or w[k] <= max(self._min, self._head[k] - 8):
                break
            cut = min(over, max(4, w[k] - max([w[c] for c in range(len(w)) if self._text[c] and c != k] + [self._min])))
            cut = min(cut, w[k] - max(self._min, self._head[k] - 8))
            w[k] -= cut
            over -= cut
        if over < 0:
            text = [c for c in range(len(w)) if self._text[c] and w[c]]
            if text:
                w[max(text, key=lambda c: w[c])] -= over
            else:
                n = max(1, sum(v > 0 for v in w))
                w = [v - over / n if v else 0 for v in w]
        for c, v in enumerate(w):
            if v:
                self.setColumnWidth(c, int(v))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def ident(self, r):
        it = self.item(r, 0)
        return None if it is None else it.data(Qt.UserRole)

    def selected(self):
        return [self.ident(i.row()) for i in self.selectionModel().selectedRows()]

    def choose(self, ident, quiet=True):
        for r in range(self.rowCount()):
            if self.ident(r) == ident:
                self._quiet = quiet
                self.selectRow(r)
                self.scrollToItem(self.item(r, 0))
                self._quiet = False
                return
        self._quiet = True
        self.clearSelection()
        self._quiet = False

    def _changed(self):
        if not self._quiet:
            s = self.selected()
            if s:
                self.picked.emit(s[0] if self.selectionMode() == QAbstractItemView.SingleSelection else s)

    def keyPressEvent(self, e):
        from PySide6.QtGui import QGuiApplication, QKeySequence
        if e.matches(QKeySequence.Copy):
            rows = sorted({i.row() for i in self.selectedIndexes()})
            head = "\t".join(self.horizontalHeaderItem(c).text() for c in range(self.columnCount()))
            QGuiApplication.clipboard().setText("\n".join([head] + ["\t".join(self.item(r, c).text() if self.item(r, c) else "" for c in range(self.columnCount())) for r in rows]))
        else:
            super().keyPressEvent(e)


class ColorButton(QPushButton):
    changed = Signal(tuple)

    def __init__(self, color, tip="Escolher cor"):
        super().__init__()
        self.setFixedSize(34, 24)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.set(color)
        self.clicked.connect(self._pick)

    def set(self, color):
        self.color = tuple(float(v) for v in color[:3])
        c = QColor.fromRgbF(*self.color)
        self.setStyleSheet(f"background:{c.name()}; border:1px solid {theme.current.muted}; border-radius:4px; padding:0;")

    def _pick(self):
        c = QColorDialog.getColor(QColor.fromRgbF(*self.color), self.window(), "Escolher cor")
        if c.isValid():
            self.set((c.redF(), c.greenF(), c.blueF()))
            self.changed.emit(self.color)
