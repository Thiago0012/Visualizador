"""Área dos gráficos, embaixo do modelo: gráfico plano e mapa tridimensional, alternados ou lado a lado, com botão de ampliar."""
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QMenu, QSplitter, QToolButton, QVBoxLayout, QWidget

from . import theme, widgets as W
from .docview import Navigator
from .pathmap import PathMap
from .plot import PlotWidget

MODES = {"2D": ("Gráfico 2D", "Energia ao longo do caminho"), "3D": ("Mapa 3D", "Forma da molécula no piso e energia na altura; pode ser girado"), "2D+3D": ("2D e 3D", "Os dois, lado a lado")}


class ChartTitle(QWidget):
    """Barra de título do encaixe. Duplo clique amplia, como na barra de uma janela; arrastar continua movendo o encaixe."""
    zoom = Signal()

    def __init__(self, text):
        super().__init__()
        self.setObjectName("tituloGrafico")
        self.setAttribute(Qt.WA_StyledBackground)
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 2, 6, 2)
        h.setSpacing(4)
        self.text = QLabel(W.t(text))
        self.text.setProperty("role", "muted")
        self.modes, self.box = QButtonGroup(self), QWidget()
        b = QHBoxLayout(self.box)
        b.setContentsMargins(10, 0, 0, 0)
        b.setSpacing(2)
        for key, (name, tip) in MODES.items():
            k = QToolButton(text=W.t(name), checkable=True)
            k.setProperty("modo", "true")
            k.setToolTip(W.t(tip))
            k.setObjectName(key)
            self.modes.addButton(k)
            b.addWidget(k)
        self.full = QToolButton()
        self.full.setIconSize(QSize(17, 17))
        self.full.clicked.connect(self.zoom)
        self.out = QToolButton()
        self.out.setIcon(theme.icon("frames"))
        self.out.setIconSize(QSize(15, 15))
        self.out.setToolTip(W.t("Soltar em uma janela separada, ou encaixar de volta"))
        for w in (self.text, self.box):
            h.addWidget(w)
        h.addStretch(1)
        for w in (self.out, self.full):
            h.addWidget(w)
        self.zoomed(False)

    def zoomed(self, on):
        self.full.setIcon(theme.icon("restore" if on else "maximize"))
        tip = W.t("Voltar ao tamanho normal (Esc)" if on else "Ampliar: o gráfico ocupa a janela inteira (duplo clique na barra)")
        self.full.setToolTip(tip)
        self.full.setAccessibleName(tip)
        self.out.setVisible(not on)

    def mouseDoubleClickEvent(self, e):
        self.zoom.emit()


class Tools(QWidget):
    """Linha de botões que cabe em qualquer largura: o que sobra vai para o menu "…", na ordem de ``first``."""

    def __init__(self, left, right, first):
        super().__init__()
        self.items, self.first, self.off = [*left, *right], first, set()
        self.more = QToolButton(text="…")
        self.more.setPopupMode(QToolButton.InstantPopup)
        self.more.setToolTip(W.t("Mais opções"))
        self.more.setAccessibleName(W.t("Mais opções"))
        self.menu = QMenu(self)
        self.menu.aboutToShow.connect(self._list)
        self.more.setMenu(self.menu)
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 4, 8, 6)
        h.setSpacing(6)
        for w in left:
            h.addWidget(w)
        h.addStretch(1)
        for w in [*right, self.more]:
            h.addWidget(w)
        self.setMinimumWidth(120)
        self._fit()

    def want(self, w, on):
        """Mostra ou retira um botão que só faz sentido às vezes."""
        self.off = self.off - {w} if on else self.off | {w}
        self._fit()

    def _fit(self):
        keep = [w for w in self.items if w not in self.off]
        width = lambda ws: sum(w.sizeHint().width() + 6 for w in ws)
        room, out = self.width() - 24, []
        while width(keep) + (30 if out else 0) > room:
            w = next((w for w in self.first if w in keep), None)
            if w is None:
                break
            keep.remove(w)
            out.append(w)
        self.hidden = [w for w in self.items if w in out]
        for w in self.items:
            w.setVisible(w in keep)
        self.more.setVisible(bool(out))

    def _list(self):
        self.menu.clear()
        for w in self.hidden:
            if w.menu() if hasattr(w, "menu") else None:
                a = self.menu.addMenu(w.menu())
                a.setText(w.text())
                continue
            a = self.menu.addAction(w.text() or w.toolTip(), w.click)
            a.setCheckable(w.isCheckable())
            a.setChecked(w.isChecked())
            a.setEnabled(w.isEnabled())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class Remote(Navigator):
    """Navegador do gráfico ampliado: conduz o da vista, que é quem toca a animação."""
    view = None

    def toggle(self):
        if self.view is not None:
            self.view.nav.toggle()
            self.sync()

    def _speed(self, v):
        if self.view is not None:
            self.view.nav.fps.setValue(v)

    def sync(self):
        n = self.view.nav
        self.play.setIcon(theme.icon("pause" if n.timer.isActive() else "play"))
        self.text.setText(n.text.text())
        for w, v in ((self.slider, self.view.index), (self.fps, n.fps.value())):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)


class ChartArea(QWidget):
    def __init__(self, tools):
        """``tools``: ``Tools`` do gráfico plano."""
        super().__init__()
        self.plot, self.map, self.title = PlotWidget(), PathMap(), ChartTitle("Gráfico")
        self.plot.setToolTipDuration(8000)
        self.mode, self.has_map = "2D", False
        self.spin = W.button("Girar sozinho", self.map.spin, "play", tip="Gira o mapa devagar, para perceber a profundidade. Arrastar continua funcionando", checkable=True)
        self.export3d = W.button("Exportar…")
        self.table3d = W.button("Tabela")
        near, far = self._small("add", "Aproximar (roda do mouse)", lambda: self.map.closer(1.25)), self._small("less", "Afastar (roda do mouse)", lambda: self.map.closer(0.8))
        self.angle = W.button("Vista", tip="Posições prontas do mapa; duplo clique nele volta à inicial")
        self.angle.setMenu(self.map.angles(QMenu(self)))
        self.tools3 = Tools([self.spin, near, far, self.angle], [self.table3d, self.export3d], [self.table3d, far, near, self.angle, self.export3d])
        self.flat, self.solid = self._page(self.plot, tools), self._page(self.map, self.tools3)
        self.pair = QSplitter(Qt.Horizontal)
        self.pair.setChildrenCollapsible(False)
        self.pair.addWidget(self.flat)
        self.pair.addWidget(self.solid)
        self.nav = Remote()
        self.nav.hide()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.pair, 1)
        v.addWidget(self.nav)
        self.view, self.large = None, False
        self.setFocusPolicy(Qt.StrongFocus)
        self.nav.moved.connect(lambda k: self.view is not None and self.view.go(k))
        self.title.modes.buttonClicked.connect(lambda b: self.set_mode(b.objectName()))
        self.set_mode("2D")

    @staticmethod
    def _small(icon, tip, slot):
        b = QToolButton()
        b.setIcon(theme.icon(icon))
        b.setToolTip(W.t(tip))
        b.setAccessibleName(W.t(tip))
        b.clicked.connect(lambda: slot())
        return b

    @staticmethod
    def _page(widget, tools):
        w = QWidget()
        w.setMinimumWidth(240)
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(widget, 1)
        v.addWidget(tools)
        return w

    def set_mode(self, mode):
        """A escolha é lembrada; sem mapa para mostrar, aparece só o gráfico plano."""
        self.mode = mode if mode in MODES else "2D"
        self._arrange()

    def set_has_map(self, on):
        self.has_map = on
        self._arrange()

    def _arrange(self):
        shown = self.mode if self.has_map else "2D"
        self.title.box.setVisible(self.has_map)
        self.title.findChild(QToolButton, shown).setChecked(True)
        both = shown == "2D+3D"
        fresh = both and (self.flat.isHidden() or self.solid.isHidden())
        self.flat.setVisible(shown != "3D")
        self.solid.setVisible(shown != "2D")
        if fresh:
            self.pair.setSizes([1000, 1000])

    # Ampliado: o modelo fica escondido, então o navegador das geometrias aparece aqui --------------

    def follow(self, view):
        """Acompanha a vista ativa."""
        if self.view is not None and self.view is not view:
            try:
                self.view.frame_changed.disconnect(self._moved)
            except RuntimeError:            # documento já fechado
                pass
        if view is not None and self.view is not view:
            view.frame_changed.connect(self._moved)
        self.view = self.nav.view = view
        self._moved()

    def enlarge(self, on):
        self.large = on
        if on:
            self.setFocus()
        self.title.zoomed(on)
        self._moved()

    def keyPressEvent(self, e):
        """Ampliado, o foco está sempre aqui dentro: Esc volta e os comandos do navegador continuam valendo."""
        if e.key() == Qt.Key_Escape and self.large:
            self.title.zoom.emit()
        else:
            super().keyPressEvent(e)

    def _moved(self, _=0):
        v = self.view
        n = v.nav.n if v is not None and self.large else 0
        if n < 2:
            self.nav.set_count(0, 0)
            return
        if self.nav.n != n or self.nav.isHidden():
            self.nav.set_count(n, v.index)
        self.nav.sync()
