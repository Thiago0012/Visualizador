"""Janela de energia livre: metadinâmica do PLUMED, histogramas com correção de viés e janelas de guarda-chuva (WHAM)."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QTabWidget

from ..core.units import fmt
from ..science import freeenergy, landscape
from . import widgets as W
from .dialogs import Dialog
from .plot import HeatMap, Plot, PlotWidget, Series
from .theory import _split, sentence

PERIODS = {"": None, "graus": (-180.0, 180.0), "graus360": (0.0, 360.0), "rad": (-np.pi, np.pi)}


class FreeEnergyDialog(Dialog):
    def __init__(self, win, path=None):
        super().__init__(win, "Energia livre", (1100, 720))
        self.setModal(False)
        self.table_, self.windows, self.turn = None, None, 0
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.file = W.label("Nenhum arquivo aberto.", "muted", True)
        self.x, self.y = W.combo([], up), W.combo([], up)
        self.bias = W.combo([("", "nenhum")], up)
        self.bias.setToolTip("Cada ponto pesa exp(viés/k_BT). Na metadinâmica, use o rbias; num potencial fixo, o próprio viés")
        self.T = W.spin(300, 1, 5000, up, 10, " K", 2)
        self.unit = W.combo(list(freeenergy.KB), up)
        self.unit.setToolTip("Unidade de energia do arquivo. O padrão do PLUMED é kJ/mol")
        self.bins = W.spin(100, 10, 400, up, 10, "", 0)
        self.part = W.spin(100, 1, 100, up, 10, " %", 0)
        self.part.setToolTip("Usa só o começo da simulação: compare para saber se a superfície já parou de mudar")
        self.skip = W.spin(0, 0, 90, up, 5, " %", 0)
        self.period = W.combo([("", "não"), ("graus", "sim, de −180 a 180"), ("graus360", "sim, de 0 a 360"), ("rad", "sim, de −π a π")], up)
        self.depth = W.spin(1, 0, 100, up, 0.5, "", 2)
        self.depth.setToolTip("Mínimos mais rasos que isto são tratados como ruído")
        self.vars_box = W.group("Variáveis", ("Eixo x", self.x), ("Eixo y", self.y))
        self.hills_box = W.group("Gaussianas", ("Usar", self.part))
        self.hist_box = W.group("Histograma", ("Corrigir viés", self.bias))
        self.wham_box = W.group("Janelas", ("Periódica", self.period))
        self.skip_box = W.group("Equilíbrio", ("Descartar o início", self.skip))
        self.head, self.warn = W.label("", "title", True), W.label("", "muted", True)
        self.plot, self.conv = PlotWidget(), PlotWidget()
        self.minima = W.Table(["Mínimo", "F", "Posição", "Profundidade"], tall=5, snug=True)
        self.minima.setToolTip("Profundidade: subida até a passagem mais baixa para um mínimo de menor energia")
        left = W.column(W.group("Arquivo", self.file, W.row(W.button("Abrir HILLS ou COLVAR…", self._open), None), W.row(W.button("Abrir janelas (WHAM)…", self._open_windows, tip="Lista de arquivos com uma linha por janela: arquivo, centro e constante de força"), None)),
                        self.vars_box, self.hills_box, self.hist_box, self.wham_box, self.skip_box,
                        W.group("Análise", ("Temperatura", self.T), ("Energia", self.unit), ("Pontos por eixo", self.bins), ("Ignorar mínimos rasos", self.depth)))
        self.tabs = QTabWidget()
        self.tabs.addTab(W.column(self.plot, self.minima, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), margins=(0, 6, 0, 0), stretch=False), "Superfície")
        self.tabs.addTab(W.column(self.conv, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.conv))), margins=(0, 6, 0, 0), stretch=False), "Convergência")
        self.tabs.currentChanged.connect(up)
        _split(self, left, ((self.head, 0), (self.warn, 0), (self.tabs, 1)), (380, 720))
        self.buttons(None)
        self._mode()
        if path is not None:
            self.load(path)
        else:
            self._calc()

    # Arquivos ---------------------------------------------------------------------------------------

    def _open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir saída do PLUMED", self.win.settings.value("ui/folder", ""))
        if p:
            self.load(p)

    def _open_windows(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir lista de janelas", self.win.settings.value("ui/folder", ""))
        if p:
            self.load(p, True)

    def load(self, path, windows=False):
        path = Path(path)
        read = freeenergy.read_windows if windows else freeenergy.read

        def done(r):
            self.table_, self.windows = (None, r) if windows else (r, None)
            n = len(r) if windows else len(r.data)
            self.file.setText(f"{path.name}: {n} " + ("janelas" if windows else "gaussianas" if r.is_hills else "linhas"))
            if not windows:
                self._names(r)
            self._mode()
            self.timer.start()
        self.win.run(f"Lendo {path.name}", lambda _: read(path), done, lambda e: self._fail(e))

    def _names(self, t):
        v = t.variables
        for w, first in ((self.x, []), (self.y, [("", "nenhuma")])):
            w.blockSignals(True)
            w.clear()
            for k, n in first + [(n, n) for n in v]:
                w.addItem(n, k)
            w.blockSignals(False)
        cv = [n for n in v if "bias" not in n]
        if len(cv) == 2 or t.is_hills and len(cv) > 1:
            self.y.setCurrentIndex(self.y.findData(cv[1]))
        self.bias.blockSignals(True)
        self.bias.clear()
        self.bias.addItem("nenhum", "")
        have = [n for n in v if "bias" in n]
        for n in have:
            self.bias.addItem(n, n)
        best = next((n for n in have if n.endswith("rbias")), None)
        self.bias.setCurrentIndex(self.bias.findData(best) if best else 0)
        self.bias.blockSignals(False)

    def _mode(self):
        hills = self.table_ is not None and self.table_.is_hills
        self.vars_box.setVisible(self.table_ is not None)
        self.hills_box.setVisible(hills)
        self.hist_box.setVisible(self.table_ is not None and not hills)
        self.wham_box.setVisible(self.windows is not None)
        self.skip_box.setVisible(self.table_ is not None and not hills or self.windows is not None)
        self.tabs.setTabEnabled(1, hills or self.windows is not None)
        self.tabs.setTabText(1, "Sobreposição" if self.windows is not None else "Convergência")
        for w in (self.x, self.y):
            w.setEnabled(not hills)

    # Cálculo ------------------------------------------------------------------------------------------

    def _fail(self, text):
        self.turn += 1
        self.head.setText("")
        self.warn.setText("")
        self.minima.fill([])
        for p in (self.plot, self.conv):
            p.set_plot(Plot(note=sentence(text)))

    def _calc(self):
        t, win, T, unit, bins, skip = self.table_, self.windows, self.T.value(), self.unit.currentText(), int(self.bins.value()), self.skip.value() / 100
        if t is None and win is None:
            self._fail("abra um HILLS ou COLVAR do PLUMED, ou a lista de janelas de uma amostragem guarda-chuva")
            return
        self.turn += 1
        turn, tab, depth = self.turn, self.tabs.currentIndex(), self.depth.value()
        if win is not None:
            period = PERIODS[self.period.currentData()]

            def work(q):
                s, err, over = freeenergy.wham(win, T, unit, bins, skip, period, cancelled=q.is_cancelled)
                return s, freeenergy.minima(s, depth), err, over
        elif t.is_hills:
            last = max(1, round(self.part.value() / 100 * len(t.data)))

            def work(q):
                s = freeenergy.sum_hills(t, bins, last)
                s.unit = unit
                m = freeenergy.minima(s, depth)
                c = None
                if tab == 1 and len(m) > 1:
                    ends = m[0][1][0], m[1][1][0]
                    c = (ends, freeenergy.basin_difference(t, *ends, unit, T))
                return s, m, c, None
        else:
            names = [self.x.currentData()] + ([self.y.currentData()] if self.y.currentData() and self.y.currentData() != self.x.currentData() else [])
            bias = (self.bias.currentData(),) if self.bias.currentData() else ()

            def work(q):
                s = freeenergy.histogram(t, names, T, unit, bias, bins, skip)
                return s, freeenergy.minima(s, depth), None, None

        def done(r):
            if turn == self.turn:
                self._show(*r)
        self.win.run("Energia livre", work, done, lambda e: self._fail(e) if turn == self.turn else None)

    def _show(self, s, m, extra, over):
        u = s.unit
        self.head.setText(f"{len(m)} mínimo(s)" + (f"; ΔF entre os dois mais fundos: {fmt(m[1][0] - m[0][0], 2)} {u}" if len(m) > 1 else ""))
        self.warn.setText(s.note + ".")
        self.minima.setHorizontalHeaderLabels(["Mínimo", f"F ({u})", "Posição", f"Profundidade ({u})"])
        self.minima.fill([[(k + 1.0, 0), (e, 2), "; ".join(fmt(x, 3) for x in p), None if d is None or not np.isfinite(d) else (float(d), 2)] for k, (e, p, d) in enumerate(m)])
        marks = [f"F = {fmt(e, 2)} {u}" for e, *_ in m]
        if s.f.ndim == 1:
            ser = [Series(s.axes[0], s.f, "energia livre")]
            if over is not None:
                ok = np.isfinite(extra)
                ser = [Series(s.axes[0][ok], (s.f + q * extra)[ok], n, slot=2) for q, n in ((1, "± 1 desvio"), (-1, ""))] + ser
            if m:
                ser.append(Series([p[0] for _, p, _ in m], [e for e, *_ in m], "mínimos", "points", 1, list(range(len(m))), marks))
            self.plot.set_plot(Plot("Energia livre", s.names[0], f"F ({u})", ser))
        else:
            top = float(np.nanmax(s.f))
            step = next(q for q in (0.5, 1, 2, 5, 10, 20, 50, 100, 1e9) if top / q <= 14)
            lines = landscape.contours(s.axes[0], s.axes[1], s.f, np.arange(step, top, step)) if np.isfinite(s.f).all() else []
            ser = [Series([p[0] for _, p, _ in m], [p[1] for _, p, _ in m], "mínimos", "points", 1, list(range(len(m))), marks)] if m else []
            self.plot.set_plot(Plot("Energia livre", s.names[0], s.names[1], ser, heat=HeatMap(s.axes[0], s.axes[1], s.f, np.full(s.f.shape, -1), f"F ({u})", lines)))
        if over is not None:
            low = [q for q in over if q[2] < 0.05]
            if low:
                self.warn.setText(s.note + f". {len(low)} par(es) de janelas vizinhas quase não se sobrepõem: o perfil entre elas não é confiável.")
            c = [(self.windows[a].center + self.windows[b].center) / 2 for a, b, _ in over]
            self.conv.set_plot(Plot("Sobreposição entre janelas vizinhas", "Posição entre os centros", "Área comum (%)", [Series(np.array(c), np.array([100 * q[2] for q in over]), "", "points", 0, None,
                               [f"{self.windows[a].name} e {self.windows[b].name}: {fmt(100 * v, 1)}%" for a, b, v in over])], zero=True))
        elif extra is not None and len(extra[1]):
            (a, b), r = extra
            self.conv.set_plot(Plot(f"Bacia em {s.names[0]} = {fmt(b, 2)} menos a de {fmt(a, 2)}", "Tempo da simulação", f"ΔF ({u})", [Series(r[:, 0], r[:, 1], "")]))
        elif self.table_ is not None and self.table_.is_hills:
            self.conv.set_plot(Plot(note="São necessários dois mínimos para acompanhar a diferença entre eles." if len(m) < 2 else "Calculando…"))
