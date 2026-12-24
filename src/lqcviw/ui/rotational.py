"""Janela do espectro rotacional puro (micro-ondas e ondas milimétricas)."""
import re

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QTabWidget

from ..core.elements import ISOTOPE_MASSES, SYMBOLS
from ..core.units import fmt, sci
from ..science import molecule, rotational
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series
from .theory import _names, _split, sentence


def isotopes(text, frame):
    """Massas com as trocas escritas como ``C1=13; H4=2`` (átomo = número de massa)."""
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    m = np.array(ISOTOPE_MASSES[frame.numbers], float)
    for part in re.split(r"[;,\n]+", text):
        if not part.strip():
            continue
        q = re.fullmatch(r"\s*([A-Z][a-z]?)?\s*(\d+)\s*=\s*(\d+)\s*", part)
        if q is None:
            raise ValueError(f"não entendi “{part.strip()}”: escreva átomo = número de massa, como C1=13")
        i, a = int(q[2]) - 1, int(q[3])
        if not 0 <= i < len(m):
            raise ValueError(f"não há átomo {i + 1}")
        z = int(frame.numbers[i])
        if q[1] and q[1] != SYMBOLS[z]:
            raise ValueError(f"o átomo {i + 1} é {SYMBOLS[z]}, não {q[1]}")
        w = pt.GetMassForIsotope(z, a) if 0 < a < 400 else 0
        if not w:
            raise ValueError(f"massa desconhecida para {SYMBOLS[z]}-{a}")
        m[i] = w
    return m


class RotationalDialog(Dialog):
    def __init__(self, win):
        super().__init__(win, "Espectro rotacional", (1100, 720))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].frames[-1].cell is None and 2 <= len(q[2].frames[-1].numbers) <= 500]
        self.timer = QTimer(self, singleShot=True, interval=350)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.turn, self.lines, self.linear, self.note = 0, None, False, ""
        self.which = W.combo([(k, q[0]) for k, q in enumerate(self.items)] + [(None, "valores digitados")], lambda _: self._load())
        self.iso = W.line("C1=13; H4=2", lambda _: self._load())
        self.iso.setToolTip("Troca de isótopos: átomo = número de massa. Sem nada, vale o isótopo mais abundante de cada elemento")
        self.abc = [W.spin(v, 0, 1e6, up, 0.1, " GHz", 6) for v in (10, 5, 4)]
        self.mu = [W.spin(0, -50, 50, up, 0.1, " D", 4) for _ in range(3)]
        self.dist = [W.spin(0, -1e6, 1e6, up, 1, " kHz", 4) for _ in range(3)]
        self.temp = W.spin(298.15, 0.5, 3000, up, 10, " K", 2)
        self.lo, self.hi = W.spin(0, 0, 1e5, up, 10, " GHz", 3), W.spin(500, 0.1, 1e5, up, 10, " GHz", 3)
        self.fwhm = W.spin(100, 0.01, 1e5, up, 10, " MHz", 2)
        self.head, self.warn, self.plot = W.label("", "title", True), W.label("", "muted", True), PlotWidget()
        self.table = W.Table(["J′ Ka′ Kc′", "J″ Ka″ Kc″", "ν (MHz)", "Intensidade (nm²·MHz)", "E″ (cm⁻¹)", "Sμ² (D²)"], tall=8)
        left = W.column(W.group("Molécula", ("Cálculo", self.which), ("Isótopos", self.iso)),
                        W.group("Constantes rotacionais", *zip("ABC", self.abc)),
                        W.group("Dipolo nos eixos principais", *zip(("μa", "μb", "μc"), self.mu)),
                        W.group("Condições", ("Temperatura", self.temp), ("De", self.lo), ("Até", self.hi), ("Largura (FWHM)", self.fwhm)),
                        W.group("Distorção centrífuga", *zip(("D_J", "D_JK", "D_K"), self.dist), opened=False), margins=(0, 0, 8, 0))
        tabs = QTabWidget()
        tabs.addTab(W.column(self.plot, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), margins=(0, 6, 0, 0), stretch=False), "Espectro")
        tabs.addTab(W.column(self.table, W.row(None, W.button("Exportar linhas…", self._export)), margins=(0, 6, 0, 0), stretch=False), "Linhas")
        _split(self, left, ((self.head, 0), (self.warn, 0), (tabs, 1)), (380, 720))
        self.buttons(None)
        self._ready = True
        k = next((k for k, q in enumerate(self.items) if q[1] is win.active), 0 if self.items else None)
        self.which.setCurrentIndex(max(0, self.which.findData(k)))
        self._load(True)

    def _alive(self):
        import shiboken6
        return shiboken6.isValid(self)

    def _load(self, window=False):
        if not hasattr(self, "_ready"):
            return
        k = self.which.currentData()
        self.iso.setEnabled(k is not None)
        self.linear, self.note = False, ""
        if k is not None:
            c = self.items[k][2]
            f = c.frames[-1]
            try:
                i = molecule.inertia(f, isotopes(self.iso.text(), f))
            except ValueError as exc:
                self._fail(exc)
                return
            self.linear = i.top == "linear"
            mu = molecule.dipole(c)
            v = np.zeros(3) if mu is None else rotational.dipole_in_axes(mu, i)
            for w, q in zip((*self.abc, *self.mu), (*np.nan_to_num(i.rotational), *np.where(np.abs(v) < 5e-5, 0, np.abs(v)))):
                w.blockSignals(True)
                w.setValue(float(q))
                w.blockSignals(False)
            self.note = f"{i.top.capitalize()}. " + ("O arquivo não traz o vetor dipolo: digite as componentes. " if mu is None else "")
            if c.charge:
                self.note += "Num íon, o dipolo depende da origem: ele deve estar no centro de massa. "
            # Faixa inicial: até pouco depois do máximo do envoltório rotacional.
            peak = 2.2 * np.sqrt(rotational.KB_GHZ * self.temp.value() * max(1e-6, (i.rotational[1] + i.rotational[2]) / 2))
            if np.isfinite(peak):
                top = float(f"{2 * peak:.1g}")
                for w, q in ((self.lo, 0), (self.hi, top), (self.fwhm, max(0.01, top))):
                    w.blockSignals(True)
                    w.setValue(q)
                    w.blockSignals(False)
        self.abc[0].setEnabled(not self.linear)
        self.timer.start()

    def _fail(self, exc):
        self.turn += 1
        self.lines = None
        self.head.setText("")
        self.warn.setText(self.note)
        self.table.fill([])
        self.plot.set_plot(Plot(note=sentence(exc)))

    def _calc(self):
        abc, mu = [w.value() for w in self.abc], [w.value() for w in self.mu]
        t, lo, hi, d = self.temp.value(), self.lo.value(), self.hi.value(), tuple(w.value() * 1e-6 for w in self.dist)
        try:
            if hi <= lo:
                raise ValueError("a faixa de frequência está vazia")
            rotational.check(abc, mu, self.linear)
        except ValueError as exc:
            self._fail(ValueError("digite o dipolo nos eixos principais para ver o espectro") if "digite" in self.note and not any(mu) else exc)
            return
        self.turn += 1
        turn, linear = self.turn, self.linear
        self.win.run("Espectro rotacional", lambda q: rotational.spectrum(abc, mu, t, d, (lo, hi), linear, 120, 1e-5, q.report, q.is_cancelled),
                     lambda r: self._alive() and turn == self.turn and self._draw(r), lambda e: self._alive() and turn == self.turn and self._fail(e))

    def _draw(self, r):
        self.lines = r
        lo, hi, w = self.lo.value(), self.hi.value(), self.fwhm.value() / 1e3
        name = self.which.currentText()
        if not len(r.freq):
            self._fail(ValueError("nenhuma linha permitida nesta faixa"))
            return
        x = np.linspace(lo, hi, int(min(60000, max(4000, 6 * (hi - lo) / w))))
        if w > 2 * (x[1] - x[0]):
            y = rotational.profile(r, x, w)
        else:
            y = None            # linhas mais finas que a tela: só os traços
        order = np.argsort(-r.intensity)[:3000]
        order = order[np.argsort(r.freq[order])]
        text = lambda q: f"{q[0]} {q[1]} {q[2]}"
        tips = [f"{text(r.labels[k][:3])} ← {text(r.labels[k][3:])}: {fmt(1e3 * r.freq[k], 3)} MHz" for k in order]
        ser = [Series(r.freq[order], r.intensity[order], "", "sticks", 1, order.tolist(), tips)]
        if y is not None:
            ser.append(Series(x, y))
        self.plot.set_plot(Plot(f"Espectro rotacional de {name} a {fmt(self.temp.value(), 1)} K", "ν (GHz)", "Intensidade (nm²·MHz)", ser, xlim=(lo, hi), zero=True), True)
        self.table.fill([[text(r.labels[k][:3]), text(r.labels[k][3:]), (1e3 * r.freq[k], 3), (float(r.intensity[k]), 8), (r.lower[k] / rotational.CM_GHZ, 3), (r.strength[k], 4)] for k in order])
        k = int(np.argmax(r.intensity))
        self.head.setText(f"{len(r.freq)} linhas. A mais intensa é {text(r.labels[k][:3])} ← {text(r.labels[k][3:])}, em {fmt(r.freq[k], 4)} GHz.")
        self.warn.setText(self.note + f"Soma de estados rotacional: {sci(r.partition, 4)}. "
                          + ("" if r.complete else f"Níveis até J = {r.j_max}: nesta temperatura faltam os mais altos, e as intensidades são aproximadas. ")
                          + "Constantes da geometria de equilíbrio, sem correção vibracional nem estatística de spin nuclear.")

    def _export(self):
        r = self.lines
        p = self.win.save_name("Exportar linhas", "rotacional.csv", "CSV (*.csv)") if r is not None else None
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write("J1,Ka1,Kc1,J0,Ka0,Kc0,frequencia_MHz,intensidade_nm2MHz,E_inferior_cm1,Smu2_D2\n")
                f.writelines(",".join(map(str, q)) + f",{1e3 * a:.4f},{b:.6e},{c / rotational.CM_GHZ:.5f},{d:.6f}\n" for q, a, b, c, d in zip(r.labels, r.freq, r.intensity, r.lower, r.strength))
            self.win.notify(f"{len(r.freq)} linhas gravadas em {p}")
