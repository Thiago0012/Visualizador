"""Aba de documento: modelo 3D, coordenadas e texto original, com navegação de geometrias."""
import logging
import mmap
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QSlider, QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit, QToolButton, QVBoxLayout,
                               QWidget)

from ..core import elements as el
from ..core.bonding import contacts, hydrogen_bonds, perceive
from ..core.geometry import to_cartesian, to_fractional
from ..core.model import Bond, Bonds
from ..core.units import HARTREE_KCAL, fmt
from ..io import registry
from ..render.camera import Camera
from ..render.scene import AtomOverrides, Style, atom_radii
from ..science import crystal
from ..science.vibrations import animate
from . import theme, widgets as W
from .viewer import Viewer

log = logging.getLogger(__name__)
TEXT_LIMIT = 24_000_000


class SourceText(QWidget):
    """Texto original, somente leitura. Arquivos grandes são exibidos em janelas em torno da linha pedida."""

    def __init__(self):
        super().__init__()
        self.path, self.first, self._offsets = None, 1, None
        self.edit = QPlainTextEdit(readOnly=True)
        self.edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = QFont("DejaVu Sans Mono")
        f.setStyleHint(QFont.Monospace)
        self.edit.setFont(f)
        self.edit.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; padding: 4px;")
        self.find = QLineEdit(placeholderText="Procurar no arquivo")
        self.find.setClearButtonEnabled(True)
        self.find.returnPressed.connect(self.next)
        self.info = W.label("", "muted")
        self.which = W.combo([], lambda k: k is not None and self.load(Path(k)))        # os textos de um conjunto
        self.which.setMinimumContentsLength(18)
        self.which.setAccessibleName("Arquivo do conjunto")
        self.which.hide()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = W.row(self.which, self.find, W.button("Anterior", lambda: self.next(True)), W.button("Próxima", self.next), self.info)
        bar.layout().setContentsMargins(8, 6, 8, 6)
        v.addWidget(bar)
        v.addWidget(self.edit, 1)

    def choices(self, items):
        """[(caminho, nome)] dos arquivos que podem ser lidos aqui."""
        self.which.blockSignals(True)
        self.which.clear()
        for p, name in items:
            self.which.addItem(name, str(p))
        self.which.setCurrentIndex(-1)
        self.which.blockSignals(False)
        self.which.setVisible(len(items) > 1)

    def load(self, path, line=None):
        self.which.blockSignals(True)
        self.which.setCurrentIndex(self.which.findData(str(path)))
        self.which.blockSignals(False)
        if path != self.path:
            self.path, self._offsets = path, None
            self.first = 1
            self._window(line or 1)
        elif line is not None and not self.first <= line < self.first + self.edit.blockCount():
            self._window(line)
        if line is not None:
            self.goto(line)

    def _window(self, line):
        size = self.path.stat().st_size
        if size <= TEXT_LIMIT or self.path.suffix.lower() in registry._PACKED:
            raw = registry.unpacked(self.path)
            text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", "replace")
            self.first = 1
            self.edit.setPlainText(text.replace("\r\n", "\n"))
            self.info.setText(f"{self.edit.blockCount()} linhas")
            return
        if self._offsets is None:       # índice esparso: um deslocamento a cada 10 000 linhas
            self._offsets = [0]
            n = 0
            with open(self.path, "rb") as st, mmap.mmap(st.fileno(), 0, access=mmap.ACCESS_READ) as m:
                p = m.find(b"\n")
                while p >= 0:
                    n += 1
                    if n % 10000 == 0:
                        self._offsets.append(p + 1)
                    p = m.find(b"\n", p + 1)
            self._total = n + 1
        k = max(0, (line - 1) // 10000 - 1)
        with open(self.path, "rb") as st:
            st.seek(self._offsets[k])
            end = self._offsets[k + 5] if k + 5 < len(self._offsets) else size
            text = st.read(end - self._offsets[k]).decode("utf-8", "replace")
        self.first = k * 10000 + 1
        self.edit.setPlainText(text.rstrip("\n"))
        self.info.setText(f"arquivo grande: linhas {self.first} a {self.first + self.edit.blockCount() - 1} de {self._total}")

    def goto(self, line):
        b = self.edit.document().findBlockByNumber(line - self.first)
        if not b.isValid():
            return
        c = QTextCursor(b)
        self.edit.setTextCursor(c)
        self.edit.centerCursor()
        s = QTextEdit.ExtraSelection()
        fmt_ = QTextCharFormat()
        fmt_.setBackground(QColor(theme.current.accent_soft))
        fmt_.setProperty(QTextFormat.FullWidthSelection, True)
        s.format, s.cursor = fmt_, c
        self.edit.setExtraSelections([s])

    def next(self, back=False):
        from PySide6.QtGui import QTextDocument
        t = self.find.text()
        if not t:
            return
        flags = QTextDocument.FindBackward if back else QTextDocument.FindFlag(0)
        if not self.edit.find(t, flags):
            self.edit.moveCursor(QTextCursor.End if back else QTextCursor.Start)
            if not self.edit.find(t, flags):
                self.info.setText("texto não encontrado")
                return
        self.edit.centerCursor()


class CoordinateTable(QWidget):
    """Coordenadas cartesianas, fracionárias ou matriz Z. Editável quando o documento está em edição."""

    def __init__(self, view):
        super().__init__()
        self.view, self._busy, self._refs = view, False, None
        self.kind = W.combo([("cart", "Cartesianas (Å)"), ("bohr", "Cartesianas (bohr)"), ("frac", "Fracionárias"), ("z", "Matriz Z"), ("text", "Matriz Z (texto)")], lambda _: self.fill())
        self.hint = W.label("", "muted")
        self.apply_z = W.button("Aplicar matriz Z", self._apply_z)
        self.copy = W.button("Copiar", self._copy)
        self.table = QTableWidget(0, 5)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemSelectionChanged.connect(self._select)
        self.table.cellChanged.connect(self._edited)
        self.text = QPlainTextEdit()
        self.text.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; padding: 6px;")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = W.row(self.kind, self.copy, self.apply_z, self.hint, None)
        bar.layout().setContentsMargins(8, 6, 8, 6)
        v.addWidget(bar)
        v.addWidget(self.table, 1)
        v.addWidget(self.text, 1)
        self.fill()

    def fill(self):
        f, k = self.view.viewer.frame, self.kind.currentData()
        edit = self.view.session is not None
        self.apply_z.setVisible(k == "text" and edit)
        self.table.setVisible(k != "text")
        self.text.setVisible(k == "text")
        self.hint.setText("Clique duas vezes para editar. Mudar um valor leva junto os átomos que dependem dele" if edit and k == "z" else "Clique duas vezes para editar" if edit and k != "text" else "" if edit else "Somente leitura; use Editor → Editar estrutura para alterar")
        if f is None:
            self.table.setRowCount(0)
            return
        if k == "z":
            self._fill_z(f, edit)
            return
        if k == "text":
            from ..editor.session import zmatrix, zmatrix_text
            self.text.setReadOnly(not edit)
            self.text.setPlainText(zmatrix_text(zmatrix(f, self.view.viewer.bonds)) if len(f.numbers) <= 2000 else "Matriz Z disponível até 2000 átomos.")
            return
        if k == "frac" and f.cell is None:
            self.hint.setText("Esta estrutura não tem célula unitária")
            self.table.setRowCount(0)
            return
        x = to_fractional(f.coords, f.cell) if k == "frac" else f.coords / 0.529177210544 if k == "bohr" else f.coords
        self._busy = True
        self.table.setUpdatesEnabled(False)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Nº", "Elemento", *("abc" if k == "frac" else "xyz")])
        self.table.setRowCount(len(x))
        for c, w in enumerate((56, 80, 112, 112, 112)):
            self.table.setColumnWidth(c, w)
        flag = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        for i, p in enumerate(x):
            for c, t in enumerate((str(i + 1), el.SYMBOLS[f.numbers[i]], *(f"{v:.6f}" for v in p))):
                it = QTableWidgetItem(t)
                it.setFlags(flag | Qt.ItemIsEditable if edit and c else flag)
                if c != 1:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, c, it)
        self.table.setUpdatesEnabled(True)
        self._busy = False
        self.sync()

    def _fill_z(self, f, edit):
        from ..editor.session import zmatrix, zmatrix_references
        n = len(f.numbers)
        if n > 2000:
            self.hint.setText("Matriz Z disponível até 2000 átomos")
            self.table.setRowCount(0)
            return
        if self._refs is None or len(self._refs) != n:
            self._refs = zmatrix_references(f, self.view.viewer.bonds)
        rows = zmatrix(f, None, self._refs)
        self._busy = True
        self.table.setUpdatesEnabled(False)
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(["Nº", "Elemento", "Ligado a", "Distância (Å)", "Ângulo com", "Ângulo (°)", "Diedro com", "Diedro (°)"])
        self.table.setRowCount(n)
        flag = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        for i, (s, vals) in enumerate(rows):
            cells = [str(i + 1), s] + [t for q, (r, v) in enumerate(vals) for t in (str(r), f"{v:.{4 if q else 5}f}")]
            for c in range(8):
                it = QTableWidgetItem(cells[c] if c < len(cells) else "")
                it.setFlags(flag | Qt.ItemIsEditable if edit and 0 < c < len(cells) else flag)
                if c != 1:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, c, it)
        for c, w in enumerate((44, 74, 72, 104, 86, 88, 88, 88)):
            self.table.setColumnWidth(c, w)
        self.table.setUpdatesEnabled(True)
        self._busy = False
        self.sync()

    def _edited_z(self, r, c, t):
        """Muda uma referência (a geometria não se altera) ou um valor (os átomos dependentes acompanham)."""
        from ..core.geometry import angle
        from ..editor.session import rebuild, zmatrix
        s, q = self.view.session, (c - 2) // 2
        x = s.state.coords
        if c % 2 == 0:
            j, refs = int(t) - 1, list(self._refs[r])
            if not 0 <= j < r or j in refs[:q] + refs[q + 1:]:
                raise ValueError(f"a referência deve ser um átomo entre 1 e {r}, diferente das outras duas")
            refs[q] = j
            if len(refs) == 3 and not 1 < angle(*(x[k] for k in refs)) < 179:
                raise ValueError("as três referências ficariam alinhadas e o diedro não teria sentido")
            self._refs[r] = tuple(refs)
            self.fill()
            return
        v = float(t)
        if q == 0 and not v > 0.1 or q == 1 and not 0 < v < 180 or not np.isfinite(v):
            raise ValueError("a distância deve ser maior que 0,1 Å e o ângulo deve ficar entre 0 e 180°")
        rows = zmatrix(s.frame, None, self._refs)
        rows[r][1][q] = (rows[r][1][q][0], v)
        s.set_coords(rebuild(rows, x, range(r))[1], "Editar matriz Z")

    def sync(self):
        """Reflete a seleção do 3D na tabela."""
        if not self.table.isVisible() or self._busy:
            return
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        self._busy = True
        m, s = self.table.model(), QItemSelection()
        ids = [i for i in self.view.viewer.selection if i < self.table.rowCount()]
        for i in ids[:2000]:
            s.select(m.index(i, 0), m.index(i, self.table.columnCount() - 1))
        self.table.selectionModel().select(s, QItemSelectionModel.ClearAndSelect)
        if ids:
            self.table.scrollToItem(self.table.item(ids[-1], 0))
        self._busy = False

    def showEvent(self, e):
        super().showEvent(e)
        self.fill()

    def _select(self):
        if not self._busy:
            self._busy = True
            self.view.viewer.set_selection(sorted({i.row() for i in self.table.selectedIndexes()}))
            self._busy = False

    def _edited(self, r, c):
        if self._busy or self.view.session is None:
            return
        s, t = self.view.session, self.table.item(r, c).text().strip().replace(",", ".")
        try:
            if c == 1:
                s.set_element([r], el.atomic_number(t))
            elif self.kind.currentData() == "z":
                self._edited_z(r, c, t)
            else:
                k = self.kind.currentData()
                v = float(t)
                x = s.state.coords[r].copy()
                if k == "frac":
                    q = to_fractional(x[None], s.state.cell)[0]
                    q[c - 2] = v
                    x = to_cartesian(q, s.state.cell)
                else:
                    x[c - 2] = v * (0.529177210544 if k == "bohr" else 1)
                s.set_position(r, x)
        except ValueError as exc:
            self.view.message.emit(f"Valor inválido: {exc}")
            self.fill()

    def _apply_z(self):
        from ..core.geometry import kabsch
        from ..editor.session import from_zmatrix
        s = self.view.session
        try:
            z, x = from_zmatrix(self.text.toPlainText())
            if len(z) != len(s.state.numbers) or (z != s.state.numbers).any():
                raise ValueError("os átomos da matriz Z devem ser os mesmos, na mesma ordem")
            r, t, _ = kabsch(x, s.state.coords)
            s.set_coords(x @ r.T + t, "Editar matriz Z")
        except ValueError as exc:
            self.view.message.emit(str(exc))

    def _copy(self):
        from PySide6.QtGui import QGuiApplication
        if self.kind.currentData() == "text":
            t = self.text.toPlainText()
        else:
            t = "\n".join("  ".join(self.table.item(r, c).text() for c in range(1, self.table.columnCount())).rstrip() for r in range(self.table.rowCount()))
        QGuiApplication.clipboard().setText(t)


class Navigator(QWidget):
    """Percorre geometrias: primeira, anterior, reproduzir, próxima, última."""
    moved = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("nav")
        self.n = 0
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 3, 10, 3)
        h.setSpacing(2)
        self.play = self._b("play", self.toggle, "Reproduzir (Espaço)")
        for b in (self._b("first", lambda: self.go(0), "Primeira geometria (Home)"), self._b("prev", lambda: self.go(self.slider.value() - 1), "Anterior (Page Up)"), self.play,
                  self._b("next", lambda: self.go(self.slider.value() + 1), "Próxima (Page Down)"), self._b("last", lambda: self.go(self.n - 1), "Última (End)")):
            h.addWidget(b)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.moved)
        self.slider.setAccessibleName("Geometria")
        h.addWidget(self.slider, 1)
        self.text = QLabel()
        self.text.setMinimumWidth(210)
        self.text.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self.text)
        h.addSpacing(10)
        self.fps = W.spin(12, 1, 60, self._speed, suffix=" qps")
        self.fps.setToolTip("Quadros por segundo")
        h.addWidget(self.fps)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.go((self.slider.value() + 1) % max(1, self.n)))
        self.setStyleSheet(f"#nav {{ border-top: 1px solid {theme.current.line}; background: {theme.current.panel}; }}")

    @staticmethod
    def _b(icon, slot, tip):
        b = QToolButton()
        b.setIcon(theme.icon(icon))
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.clicked.connect(lambda: slot())
        return b

    def _speed(self, v):
        self.timer.setInterval(round(1000 / v))

    def set_count(self, n, index):
        self.n = n
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        if n < 2:
            self.stop()
        self.setVisible(n > 1)

    def go(self, k):
        self.slider.setValue(max(0, min(self.n - 1, k)))

    def toggle(self):
        if self.timer.isActive():
            self.stop()
            self.moved.emit(self.slider.value())        # parado, o ponto mostra o que a animação deixa de fora
        else:
            self.timer.start(round(1000 / self.fps.value()))
            self.play.setIcon(theme.icon("pause"))

    def stop(self):
        self.timer.stop()
        self.play.setIcon(theme.icon("play"))


ARROW = 1.1         # Å, comprimento da seta do átomo que mais se move
ARROW_WIDTH = 0.028


class Motion:
    """Setas do movimento dos átomos, em vibrações e selas. A escolha é do usuário e vale para todos os documentos."""
    arrows = True       # mostrar as setas
    sense = False       # a seta acompanha a velocidade do átomo, em lugar de mostrar a direção do modo


MOTION = Motion()


class DocView(QWidget):
    message = Signal(str)
    frame_changed = Signal(int)
    calc_changed = Signal()
    edited = Signal()
    title_changed = Signal()

    def __init__(self, doc, style=None, session=None):
        super().__init__()
        self.doc, self.session = doc, session
        self.calc, _ = doc.first_structure()
        if self.calc is None:
            self.calc = next(c for c in doc.calculations if c.path or c.modes)
        self.frames, self.index = [], 0
        self.bond_edits = {}            # correções manuais: {(a, b): Bond ou None}
        self.periodic = {"mode": "file", "n": (1, 1, 1)}
        self._bond_cache = {}
        self._bond_frame = None         # quadro em que as ligações da trajetória foram percebidas
        self.mode_index = None          # modo normal em animação
        self.amplitude, self.speed, self._phase = 0.35, 0.8, 0.0
        self.unsaved = False
        self.describe = None            # texto do navegador em lugar do padrão: função do índice
        self.network_state = {}         # rota e ponto atuais, rotas visíveis: tipos do JSON, para o projeto
        self.viewer = Viewer()
        if style is not None:
            self.viewer.style_ = style.copy()
        self.nav = Navigator()
        self.nav.moved.connect(self._navigated)
        model = QWidget()
        v = QVBoxLayout(model)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.viewer, 1)
        v.addWidget(self.nav)
        self.pages = QTabWidget()
        self.pages.setTabPosition(QTabWidget.South)
        self.pages.setDocumentMode(True)
        self.coords, self.source = CoordinateTable(self), SourceText()
        self.pages.addTab(model, "Modelo 3D")
        self.pages.addTab(self.coords, "Coordenadas")
        texts = [(p.doc.path, p.name) for p in doc.bundle.parts if p.doc is not None and p.doc.text] if doc.bundle is not None else []
        self.source.choices(list(dict(texts).items()))
        if doc.path is not None and doc.text or texts:
            self.pages.addTab(self.source, "Texto do arquivo")
        self.pages.currentChanged.connect(self._page)
        h = QVBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.pages)
        self.vibration = QTimer(self)
        self.vibration.setInterval(33)
        self.vibration.timeout.connect(self._vibrate)
        self.viewer.selection_changed.connect(self.coords.sync)
        if session is not None:
            session.listeners.append(self._session_changed)
        f0 = next((q for c in doc.calculations for q in c.frames[:1]), None)
        if session is None and f0 is not None and f0.cell is not None and all(f0.pbc) and len(f0.numbers) <= 400 and len(self.calc.frames) == 1 and self.calc.volume is None:
            self.periodic["mode"] = "cell"      # cristais abrem com a célula completa; o arquivo não muda
        self.set_calc(self.calc, first=True)

    # Estrutura exibida ----------------------------------------------------------------------------

    @property
    def frame(self):
        """Geometria do arquivo no índice atual (sem repetição periódica nem animação)."""
        if self.session is not None:
            return self.session.frame
        return self.frames[self.index] if self.frames else None

    def set_calc(self, calc, first=False, frames=None, index=None):
        self.stop_vibration()
        self.calc, self.describe = calc, None
        fr = frames if frames is not None else calc.path.frames if calc.path is not None and calc.path.frames else calc.frames
        if not fr and calc.modes is not None and calc.modes.frame is not None:
            fr = [calc.modes.frame]
        if not fr and self.frames and not first:
            fr = self.frames
        self.frames = fr
        self.index = len(fr) - 1 if index is None else index
        if calc.path is not None and calc.path.kind in ("ensemble", "md", "neb", "irc") and index is None:
            self.index = 0
        self.nav.set_count(0 if self.session is not None else len(fr), self.index)
        self.show_frame(self.index, fit=first or self.viewer.frame is None or self.viewer.frame.formula != fr[self.index].formula if fr else False)
        self.calc_changed.emit()

    def set_frames(self, frames, index=0, describe=None):
        """Troca as geometrias percorridas pelo navegador sem mudar de cálculo: outra rota da mesma rede."""
        self.stop_vibration()
        self.describe = describe
        if frames is not self.frames:
            self.nav.stop()
            self.frames, self.index = frames, index
            self.nav.set_count(len(frames), index)
            self.show_frame(index)
        elif index != self.index:
            self.go(index)
        else:
            self._nav_text()

    def bonds_for(self, frame):
        if self.session is not None:
            return self.session.bonds
        many = len(self.frames) > 1 and len(frame.numbers) > 400
        key = "todos" if many else id(frame)
        if key not in self._bond_cache:
            c = self.calc
            last = c.frames and frame is c.frames[-1]
            mode = c.modes.vectors[c.modes.imaginary[0]] if last and c.is_ts and c.modes.vectors is not None and len(c.modes.vectors[0]) == len(frame.numbers) else frame.info.get("modo imaginário")
            if len(self._bond_cache) > 4000:
                self._bond_cache.clear()
            self._bond_frame = frame
            found = perceive(frame, charge=c.charge, bond_orders=c.bond_orders if last else None, imaginary_mode=mode)
            self._bond_cache[key] = Bonds(found) if many else found
        b = self._bond_cache[key]
        if many and frame.periodic:         # um átomo que atravessou a borda muda a célula da ligação, não a ligação
            b = crystal.reshift(frame, b, self._bond_frame)
        if self.bond_edits:
            b = [q for q in b if (min(q.a, q.b), max(q.a, q.b)) not in self.bond_edits] + [q for q in self.bond_edits.values() if q is not None]
        return b

    def correct_bond(self, a, b, order, kind=None):
        """Correção manual (order None remove). Não altera a geometria nem o arquivo."""
        k = (min(a, b), max(a, b))
        self.bond_edits[k] = None if order is None else Bond(*k, order, kind or ("aromatic" if order == 1.5 else "covalent"), "usuário")
        self.show_frame(self.index)

    def displayed(self):
        """(Frame, ligações) após as opções periódicas e com contatos não covalentes."""
        f = self.frame
        b = self.bonds_for(f)
        p = self.periodic
        if f.cell is not None and self.session is None and (p["mode"] != "file" or p["n"] != (1, 1, 1)):
            if p["n"] != (1, 1, 1):
                f = crystal.supercell(crystal.wrap(f) if p["mode"] == "cell" else f, *p["n"])
                b = perceive(f)
            if p["mode"] == "molecules":
                f = crystal.whole_molecules(f, b)
                b = perceive(f)
            elif p["mode"] == "cell":
                w = crystal.wrap(f)
                b = perceive(w)
                f = crystal.boundary(w, bonds=b)
                if "imagens" in f.info:
                    b = crystal.image_bonds(b, f)
        st = self.viewer.style_
        if len(f.numbers) <= 5000:
            extra = []
            if st.show_hbonds:
                extra += hydrogen_bonds(f, b)
            if st.show_contacts:
                extra += contacts(f, b + extra)
            b = b + extra
        return f, b

    def chosen(self, exact=False):
        """Átomos selecionados, como índices da geometria do documento. As cópias exibidas de um cristal voltam ao átomo original;
        com ``exact``, para distâncias e ângulos, uma cópia na seleção a anula: a medida entre os originais seria outra."""
        f, shown = self.frame, self.viewer.frame
        if f is None or shown is None:
            return []
        n, src, s = len(f.numbers), shown.info.get("imagens"), self.viewer.selection
        if exact:
            return list(s) if all(i < n for i in s) else []
        return list(dict.fromkeys((src[i] if src is not None and i < len(src) else i) % n for i in s))

    def show_frame(self, k, fit=False):
        if self.session is None:
            if not self.frames:
                return
            self.index = max(0, min(len(self.frames) - 1, k))
        f, b = self.displayed()
        if self.mode_index is None:
            self._saddle_arrows(f)
        self.viewer.set_structure(f.copy(bonds=None) if self.mode_index is not None else f, b, fit)
        self._nav_text()
        if self.coords.isVisible():
            self.coords.fill()
        self.frame_changed.emit(self.index)

    def _saddle_arrows(self, f):
        """Em uma sela parada, as setas do modo imaginário que o arquivo traz. Durante a animação do caminho elas só piscariam."""
        mode = f.info.get("modo imaginário")
        keep = [a for a in self.viewer.arrows if a[3] != ARROW_WIDTH]
        if MOTION.arrows and self.session is None and mode is not None and len(mode) == len(f.numbers) and not self.nav.timer.isActive() and self.viewer.style_.representation != "formula":
            keep.append(self._arrows_of(f.numbers, f.coords, mode))
        self.viewer.arrows = keep

    def show_arrows(self):
        """Aplica a escolha de ``MOTION`` ao que está na tela, sem mudar de geometria nem interromper a animação."""
        if self.mode_index is not None:
            self.pose(self._phase)
        elif self.frames:
            self._saddle_arrows(self.displayed()[0])
            self.viewer.refresh()

    def _nav_text(self):
        if not self.frames or self.session is not None:
            return
        if self.describe is not None:
            self.nav.text.setText(self.describe(self.index))
            return
        f = self.frames[self.index]
        t = f"{self.index + 1} de {len(self.frames)}"
        e = [q.energy for q in self.frames]
        if f.energy is not None:
            known = [v for v in e if v is not None]
            ref = known[0] if self.calc.path is not None else min(known)          # num caminho, a partir do primeiro ponto, como no gráfico e na tabela
            t += f"   ΔE = {fmt((f.energy - ref) * HARTREE_KCAL, 2)} kcal/mol"
        self.nav.text.setText(t)

    def _navigated(self, k):
        self.stop_vibration()
        self.show_frame(k)

    def go(self, k):
        self.nav.go(k)

    def _page(self, _):
        if self.pages.currentWidget() is self.source and self.source.path is None:
            self.source.load(self.origin.path if self.readable(self.origin.path) else Path(self.source.which.itemData(0)))

    @property
    def origin(self):
        """Documento do arquivo de onde veio o cálculo mostrado. Só em um conjunto é diferente de ``doc``."""
        return self.doc.origin(self.calc)

    def readable(self, path):
        """Se o texto de ``path`` pode ser mostrado nesta aba."""
        if self.doc.bundle is None:
            return self.doc.path is not None and self.doc.text and path == self.doc.path
        return self.source.which.findData(str(path)) >= 0

    def show_source(self, line, file=None):
        self.show_file(file or self.origin.path, line or 1)

    def show_file(self, path, line=1):
        if self.readable(path):
            self.pages.setCurrentWidget(self.source)
            self.source.load(path, line)

    def show_model(self):
        self.pages.setCurrentIndex(0)

    # Cena -----------------------------------------------------------------------------------------

    def scene(self):
        """O que se vê, em tipos do JSON: cálculo, geometria, aparência, câmera, medidas e ligações corrigidas."""
        v = self.viewer
        cam, ov = v.camera, v.overrides
        return {"calc": next((k for k, c in enumerate(self.doc.calculations) if c is self.calc), 0), "frame": self.index, "frames": len(self.frames), "periodic": self.periodic, "network": self.network_state, "style": v.style_.to_dict(),
                "camera": {"center": cam.center.tolist(), "quat": cam.quat.tolist(), "scale": float(cam.scale), "ortho": bool(cam.ortho), "fov": float(cam.fov), "radius": float(cam.radius), "shift": cam.shift.tolist()},
                "measures": [[list(e) if isinstance(e, tuple) else int(e) for e in m] for m in v.measures],
                "options": [{k: list(q) if isinstance(q, tuple) else q for k, q in v.measure_options.get(m, {}).items()} for m in v.measures],
                "atoms": {k: [[int(i), list(map(float, q)) if isinstance(q, (tuple, list, np.ndarray)) else q if isinstance(q, str) else float(q)] for i, q in getattr(ov, k).items()] for k in vars(ov)},
                "bonds": [[a, b, None if q is None else [q.order, q.kind, q.source]] for (a, b), q in self.bond_edits.items()]}

    def set_scene(self, d):
        """Repõe uma cena gravada. O arquivo pode ter mudado: o que não cabe mais nele é ignorado."""
        try:
            v, cs = self.viewer, self.doc.calculations
            style, cam = Style.from_dict(d["style"]), d["camera"]
            if self.session is None:
                if 0 <= d["calc"] < len(cs) and cs[d["calc"]] is not self.calc:
                    self.set_calc(cs[d["calc"]])
                if self.calc.network is not None and d.get("network"):
                    self.network_state = d["network"]
                    self.calc_changed.emit()        # o painel da rede repõe a rota e o ponto
                n = len(self.frame.numbers)
                self.bond_edits = {(a, b): None if q is None else Bond(a, b, *q) for a, b, q in d["bonds"] if max(a, b) < n}
                self._bond_cache.clear()
                self.periodic = {"mode": d["periodic"]["mode"], "n": tuple(d["periodic"]["n"])}
                if d["frames"] == len(self.frames):
                    self.nav.set_count(len(self.frames), d["frame"])
                    self.show_frame(d["frame"])
                else:
                    self.show_frame(self.index)
            n = len(v.frame.numbers)
            fits = lambda m: all(max(e) < n if isinstance(e, list) else e < n for e in m)
            v.style_ = style
            v.camera = Camera(np.array(cam["center"], float), np.array(cam["quat"], float), cam["scale"], cam["ortho"], cam["fov"], cam["radius"], np.array(cam["shift"], float))
            v.overrides = AtomOverrides(**{k: {i: tuple(q) if isinstance(q, list) else q for i, q in w if i < n} for k, w in d["atoms"].items()})
            v.measures, v.measure_options = [], {}
            for m, o in zip(d["measures"], d["options"]):
                if fits(m):
                    ids = tuple(tuple(e) if isinstance(e, list) else e for e in m)
                    v.measures.append(ids)
                    v.measure_options[ids] = {k: tuple(q) if isinstance(q, list) else q for k, q in o.items()}
            v.refresh()
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            log.warning("Cena gravada não aplicada: %s", exc)

    # Vibrações ------------------------------------------------------------------------------------

    def start_vibration(self, k, play=True):
        m = self.calc.modes
        if m is None or m.vectors is None:
            return
        self.nav.stop()
        base = m.frame or self.calc.frames[-1]
        if self.mode_index is None or len(self.viewer.frame.numbers) != len(base.numbers):
            self.mode_index = k
            for i, f in enumerate(self.frames):
                if f is base:
                    self.index = i
                    self.nav.set_count(len(self.frames), i)
                    break
            self._vib_bonds = self.bonds_for(base)
            self.viewer.set_structure(base.copy(), self._vib_bonds)
        self.mode_index = k
        self._base = base
        self._phase = 0.0
        self.pose(0.0)
        self.vibration.start() if play else self.vibration.stop()

    def pose(self, phase):
        """Estrutura e setas em um instante da vibração. As setas ficam presas aos átomos e saem da superfície deles."""
        v = self.calc.modes.vectors[self.mode_index]
        x = animate(self._base, v, self.amplitude, phase)
        self.viewer.arrows = []
        if MOTION.arrows:
            # Com a opção ligada, a seta aponta para onde o átomo está indo e encolhe nos pontos de retorno.
            self.viewer.arrows = [self._arrows_of(self._base.numbers, x, v, np.cos(phase) if MOTION.sense else 1.0)]
        self.viewer.set_coords(x)

    def _arrows_of(self, numbers, x, v, way=1.0):
        """Setas de um modo, da superfície de cada átomo que se move; ``way`` dá o sentido e o tamanho."""
        size = np.linalg.norm(v, axis=1)
        u = v / np.maximum(size, 1e-12)[:, None]
        r = atom_radii(self.viewer.style_, numbers, self.viewer.style_.representation)
        on = size > 0.08 * size.max()
        return (x + u * r[:, None] * (np.sign(way) or 1) * 0.9)[on], (v / (size.max() or 1) * ARROW * way)[on], (0.10, 0.52, 0.30), ARROW_WIDTH

    def _vibrate(self):
        self._phase = (self._phase + 0.033 * 2 * np.pi * self.speed) % (2 * np.pi)
        self.pose(self._phase)

    def stop_vibration(self, reset=True):
        self.vibration.stop()
        if self.mode_index is not None and reset:
            self.mode_index = None
            self.viewer.arrows = []
            self.viewer.set_coords(self._base.coords)

    # Edição ---------------------------------------------------------------------------------------

    def _session_changed(self):
        self.unsaved = True
        sel = [i for i in self.viewer.selection if i < len(self.session.state.numbers)]
        same = len(self.session.state.numbers) == len(self.viewer.frame.numbers) if self.viewer.frame is not None else False
        self.show_frame(0)
        if not same:
            self.viewer.set_selection([])
        elif sel != self.viewer.selection:
            self.viewer.set_selection(sel)
        self.edited.emit()

    def closeEvent(self, e):
        self.vibration.stop()
        self.nav.stop()
        super().closeEvent(e)


