"""Ressonância paramagnética eletrônica: acoplamentos hiperfinos do cálculo e simulação do espectro."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QPlainTextEdit

from ..core import elements as el
from ..core.bonding import perceive
from ..core.units import fmt
from ..science import epr, spectra
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series
from .theory import _names, _split, sentence

SPINS = [(k / 2, t) for k, t in ((1, "1/2"), (2, "1"), (3, "3/2"), (4, "2"), (5, "5/2"), (6, "3"), (7, "7/2"))]


class EprDialog(Dialog):
    def __init__(self, win):
        super().__init__(win, "RPE: acoplamentos e espectro", (1180, 760))
        self.setModal(False)
        self.items = [q for q in _names(win) if self._source(q)]
        self.rows, self.data, self.shown, self.copied = [], None, None, ""
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self._draw)
        up = lambda *_: self.timer.start()
        self.calc = W.combo([(k, q[0]) for k, q in enumerate(self.items)] or [(None, "nenhum cálculo de camada aberta")], lambda _: self._load())
        self.table = W.Table(["Átomo", "ρₛ (ua)", "A (MHz)", "A (mT)", "T₁", "T₂", "T₃"], multi=True, tall=7)
        self.table.picked.connect(self._select)
        self.use = W.button("Usar os marcados", self._use, tip="Copia para a simulação os acoplamentos das linhas marcadas. Sem marcação, copia os núcleos abundantes com |A| acima de 1 MHz")
        self.rotor = W.check("Média de CH₃ em rotação livre", True, None, "Os três hidrogênios de cada metila entram como equivalentes, com a média dos acoplamentos")
        self.note = W.label("", "muted", True)
        self.state = W.combo([("sol", "solução (isotrópico)"), ("po", "pó ou solução congelada")], lambda _: (self._enable(), self._regime(), up()))
        self.freq = W.spin(9.5, 0.1, 1000, up, 0.1, " GHz", 4)
        self.spin = W.combo(SPINS, lambda _: (self._enable(), up()))
        self.g = [W.spin(epr.GE, 0.1, 20, up, 0.001, "", 5) for _ in range(3)]
        self.g[0].valueChanged.connect(self._same_g)
        self.d, self.ed = W.spin(0.0, -100, 100, up, 0.01, " cm⁻¹", 5), W.spin(0.0, 0, 1 / 3, up, 0.01, "", 4)
        self.T = W.spin(298.15, 0.1, 1000, up, 10, " K", 2)
        self.unit = W.combo([("MHz", "MHz"), ("mT", "mT"), ("G", "G")], up)
        self.nuclei = QPlainTextEdit()
        self.nuclei.setPlaceholderText("3 1H ; −64,5\n1 14N ; 18 18 95")
        self.nuclei.setMinimumHeight(90)
        self.nuclei.textChanged.connect(up)
        self.width_ = W.spin(0.1, 0.001, 100, up, 0.02, " mT", 3)
        self.line = W.combo([("gauss", "gaussiana"), ("lorentz", "lorentziana")], up)
        self.deriv = W.check("Primeira derivada", True, up)
        self.auto = W.check("Campo automático", True, lambda _: (self._enable(), up()))
        self.lo, self.hi = W.spin(330, 0, 20000, up, 5, " mT", 1), W.spin(350, 0, 20000, up, 5, " mT", 1)
        self.exp = W.button("Abrir espectro medido…", self._experiment, tip="Duas colunas: campo em mT ou G e sinal")
        self.fit_ = W.button("Ajustar ao medido", self._fit, tip="Ajusta g, largura e acoplamentos ao espectro medido, em solução, a partir dos valores atuais")
        self.close_ = W.button("Retirar", lambda: self.set_experiment(None))
        self.head, self.plot = W.label("", "title", True), PlotWidget()
        left = W.column(W.group("Acoplamentos hiperfinos", self.calc, self.table, W.row(self.use, self.rotor, None), self.note),
                        W.group("Sistema de spin", ("Spin S", self.spin), ("g (x, y, z)", W.row(*self.g)), ("D", self.d), ("E/D", self.ed), ("Núcleos em", self.unit), self.nuclei,
                                W.label("Uma linha por grupo de núcleos equivalentes: quantidade, isótopo e, depois de “;”, um valor isotrópico, três principais ou seis (xx yy zz xy xz yz).", "muted", True)),
                        W.group("Experimento", ("Amostra", self.state), ("Frequência", self.freq), ("Temperatura", self.T), ("Largura pico a pico", self.width_), ("Linha", self.line), self.deriv, self.auto, ("Campo", W.row(self.lo, self.hi))),
                        W.group("Comparação", W.row(self.exp, self.close_, None), W.row(self.fit_, None)), margins=(0, 0, 8, 0))
        _split(self, left, ((self.head, 0), (self.plot, 1), (W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)), (560, 640))
        self.buttons(None)
        self._ready = True
        self._enable()
        self._load()
        self._draw()

    @staticmethod
    def _source(q):
        _, v, c = q
        return c.wavefunction is not None and c.wavefunction.unrestricted or v.doc.origin(c).report is not None and any(t.key == "hfc" for t in v.doc.origin(c).report.tables)

    def _enable(self):
        s, solid = self.spin.currentData(), self.state.currentData() == "po"
        for w in (self.d, self.ed, self.T):
            w.setEnabled(solid and s > 0.5)
            w.setToolTip("" if w.isEnabled() else "Só entra em pó, com S maior que 1/2")
        for w in self.g[1:]:
            w.setEnabled(solid)
        for w in (self.lo, self.hi):
            w.setEnabled(not self.auto.isChecked())
        self.fit_.setEnabled(self.data is not None and not solid)
        self.close_.setEnabled(self.data is not None)

    def _regime(self):
        """Ao trocar solução e pó, refaz a lista copiada do cálculo, se ela não foi editada."""
        if self.rows and self.nuclei.toPlainText() == self.copied:
            self._use()

    def _same_g(self, v):
        if self.state.currentData() == "sol":
            for w in self.g[1:]:
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)

    # Acoplamentos do cálculo --------------------------------------------------------------------

    def _load(self):
        if not hasattr(self, "_ready"):
            return
        self.rows = []
        self.table.fill([])
        self.use.setEnabled(False)
        k = self.calc.currentData()
        if k is None:
            self.note.setText("Abra um cálculo de camada aberta com orbitais (Molden, FCHK, WFX, saída com orbitais) ou digite os acoplamentos abaixo.")
            return
        _, v, c = self.items[k]
        gs = c.value("g principais")
        if gs is not None:
            for w, x in zip(self.g, sorted(float(q) for q in gs)):
                w.blockSignals(True)
                w.setValue(x)
                w.blockSignals(False)
            self.timer.start()
        d = c.value("Desdobramento de campo zero D")
        if d is not None:
            self.d.setValue(float(d))
            self.ed.setValue(min(1 / 3, float(c.value("E/D") or 0)))
        w = c.wavefunction
        if w is None or not w.unrestricted:
            self._from_file(v, c)
            return
        self.note.setText("Calculando…")
        sym = [el.SYMBOLS[int(z)] for z in c.frames[-1].numbers]

        def done(rows):
            if self.calc.currentData() != k:
                return
            self.rows = [(a, iso, rho, t) for a, iso, rho, t in rows]
            two_s = int(round(float(w.occ[0].sum() - w.occ[1].sum())))
            self.spin.setCurrentIndex(max(0, self.spin.findData(two_s / 2)))
            self.note.setText("Da densidade de spin da função de onda: contato de Fermi (A, da densidade de spin ρₛ no núcleo) e termo dipolar T₁ ≤ T₂ ≤ T₃, em MHz. Sem a parte órbita–spin, que pesa em metais. Bases com funções s internas flexíveis (EPR-II, EPR-III, pcJ, IGLO) dão valores mais confiáveis."
                              + (" Os elétrons internos foram trocados por pseudopotencial em algum átomo: o contato nesse átomo não vale." if (w.nuclear != w.numbers).any() else ""))
            self._fill(c)

        def failed(e):
            self.note.setText(sentence(e))
        self.win.run("Acoplamentos hiperfinos", lambda task: epr.couplings(w, sym, cancel=task.is_cancelled, progress=task.report), lambda r: self._alive() and done(r), lambda e: self._alive() and failed(e))

    def _alive(self):
        import shiboken6
        return shiboken6.isValid(self)

    def _from_file(self, v, c):
        t = next(t for t in v.doc.origin(c).report.tables if t.key == "hfc")
        iso, col = t.headers.index("Isótopo"), next(i for i, h in enumerate(t.headers) if h in ("MHz", "A iso (MHz)"))
        for r, at in zip(t.rows, t.atoms):
            if r[iso] in epr.NUCLEI:
                a = np.eye(3) * r[col]
                if len(r) >= 6 and "A₁ (MHz)" in t.headers:
                    i = t.headers.index("A₁ (MHz)")
                    a = np.diag([float(q) for q in r[i:i + 3]])
                self.rows.append((at[0], r[iso], None, a))
        m = c.multiplicity
        if m and m > 1:
            self.spin.setCurrentIndex(max(0, self.spin.findData((m - 1) / 2)))
        self.note.setText("Valores impressos no arquivo. Os eixos principais dos tensores são tratados como coincidentes.")
        self._fill(c)

    def _fill(self, c):
        z = c.frames[-1].numbers
        gb = self._g_iso() * epr.BETA
        out = []
        for a, iso, rho, t in self.rows:
            m = np.trace(t) / 3
            p = np.linalg.eigvalsh(t - np.eye(3) * m)
            out.append([f"{el.SYMBOLS[int(z[a])]}{a + 1} ({iso})", (rho, 5) if rho is not None else None, (m, 2), (m / gb, 3), *((q, 2) for q in p)])
        self.table.fill(out, list(range(len(out))))
        self.use.setEnabled(bool(out))
        if out and not self.nuclei.toPlainText().strip():
            self._use()

    def _g_iso(self):
        return float(np.mean([w.value() for w in self.g]))

    def _select(self, rows):
        v = self.items[self.calc.currentData()][1]
        self.win.activate(v)
        v.viewer.set_selection([self.rows[k][0] for k in rows])

    def _use(self):
        c = self.items[self.calc.currentData()][2]
        f = c.frames[-1]
        z = f.numbers
        pick = self.table.selected() or [k for k, r in enumerate(self.rows) if el.SYMBOLS[int(z[r[0]])] in epr.ABUNDANT and abs(np.trace(r[3]) / 3) > 1]
        pool = {self.rows[k][0]: (self.rows[k][1], self.rows[k][3]) for k in pick}
        groups = []
        if self.rotor.isChecked():
            near = [[] for _ in z]
            for b in perceive(f, charge=c.charge):
                near[b.a].append(b.b)
                near[b.b].append(b.a)
            for i in range(len(z)):
                h = [j for j in near[i] if z[j] == 1]
                if z[i] == 6 and len(near[i]) == 4 and len(h) == 3 and all(j in pool for j in h):
                    groups.append((3, "1H", np.mean([pool.pop(j)[1] for j in h], axis=0)))
        solid = self.state.currentData() == "po"
        for iso, t in pool.values():
            groups.append((1, iso, t))
        k = {"MHz": 1.0, "mT": self._g_iso() * epr.BETA, "G": self._g_iso() * epr.BETA / 10}[self.unit.currentData()]
        merged = []
        for n, iso, t in groups:                # em solução, núcleos com o mesmo A (dentro de 0,1 MHz) formam um só grupo
            a = np.trace(t) / 3
            q = None if solid else next((m for m in merged if m[1] == iso and abs(m[2] / m[0] - a) < 0.1), None)
            if q is not None:
                q[0], q[2] = q[0] + n, q[2] + n * a
            else:
                merged.append([n, iso, n * a, t])
        merged.sort(key=lambda m: -abs(m[2] / m[0]))
        num = lambda x: fmt(x / k, 3)
        full = lambda t: " ".join(num(x) for x in (t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]))
        self.copied = "\n".join(f"{n} {iso} ; {full(t) if solid else num(s / n)}" for n, iso, s, t in merged)
        self.nuclei.setPlainText(self.copied)

    # Espectro -----------------------------------------------------------------------------------

    def system(self):
        solid = self.state.currentData() == "po"
        g = [w.value() for w in self.g] if solid else [self.g[0].value()] * 3
        s = self.spin.currentData()
        d = self.d.value() * epr.CM if solid and s > 0.5 else 0.0
        return epr.System(s, np.diag(g), d, d * self.ed.value(), epr.parse(self.nuclei.toPlainText(), self.unit.currentData(), float(np.mean(g))))

    def _draw(self):
        solid = self.state.currentData() == "po"
        try:
            sysm = self.system()
            span = None if self.auto.isChecked() else (self.lo.value(), self.hi.value())
            if span and span[1] <= span[0]:
                raise ValueError("o campo final precisa ser maior que o inicial")
            if span is None and self.data is not None:
                span = float(self.data[0, 0]), float(self.data[-1, 0])
            x, y, sticks = epr.spectrum(sysm, self.freq.value(), self.width_.value(), span, kind=self.line.currentData(), derivative=self.deriv.isChecked(), solid=solid, temperature=self.T.value())
        except ValueError as exc:
            self.head.setText("")
            self.shown = None
            self.plot.set_plot(Plot(note=sentence(exc)))
            return
        self.shown = (x, y)
        if span is None:
            for w, v in ((self.lo, x[0]), (self.hi, x[-1])):
                w.blockSignals(True)
                w.setValue(float(v))
                w.blockSignals(False)
        series = [Series(x, y, "Simulado")]
        extra = ""
        if self.data is not None:
            e = self.data[:, 1] / np.abs(self.data[:, 1]).max()
            series.insert(0, Series(self.data[:, 0], e, "Medido", slot=1))
            m = np.interp(self.data[:, 0], x, y)
            n = np.linalg.norm(m) * np.linalg.norm(e)
            extra = f" Correlação com o medido: {fmt(float(m @ e / n), 3)}." if n else ""
        elif sticks is not None and len(sticks[0]) <= 400:
            series.append(Series(sticks[0], sticks[1] / sticks[1].max(), "Linhas", "sticks", slot=2, axis_scale=0.25, muted=True, tips=[f"{fmt(b, 3)} mT, peso {fmt(100 * w, 2)}%" for b, w in zip(*sticks)]))
        b0 = self.freq.value() * 1e3 / (float(np.trace(sysm.g)) / 3 * epr.BETA)
        lines = epr.lines_count(sysm)
        self.head.setText(f"Centro em {fmt(b0, 2)} mT a {fmt(self.freq.value(), 3)} GHz." + (f" {lines} linhas hiperfinas em primeira ordem." if lines > 1 else "") + extra)
        self.plot.set_plot(Plot("RPE em pó" if solid else "RPE em solução", "Campo magnético (mT)", "dχ″/dB (u. a.)" if self.deriv.isChecked() else "Absorção (u. a.)", series, xlim=(float(x[0]), float(x[-1])), hide_y=True))

    def _experiment(self):
        p, _ = QFileDialog.getOpenFileName(self, "Espectro medido", self.win.settings.value("ui/folder", str(Path.home())), "Espectro (*.csv *.txt *.dat *.asc *.jdx *.dx);;Todos os arquivos (*)")
        if not p:
            return
        try:
            d = spectra.read_experimental(p)
        except (OSError, ValueError) as exc:
            self.win.error("Espectro não aberto", str(exc))
            return
        self.set_experiment(d)

    def set_experiment(self, data):
        """Curva (campo, sinal). O campo em gauss é reconhecido pela posição do centro na frequência atual."""
        if data is not None:
            data = np.array(data, float)
            b0 = self.freq.value() * 1e3 / (self._g_iso() * epr.BETA)
            c = float(data[:, 0].mean())
            if abs(np.log(c / 10 / b0)) < abs(np.log(c / b0)) if c > 0 else False:
                data[:, 0] /= 10
            data[:, 1] -= (data[0, 1] + data[-1, 1]) / 2
            if not np.abs(data[:, 1]).max() > 0:
                self.win.error("Espectro não aberto", "o sinal é constante")
                return
        self.data = data
        self._enable()
        self._draw()

    def _fit(self):
        try:
            s = self.system()
        except ValueError as exc:
            self.win.error("Ajuste não feito", str(exc))
            return
        x, y, f, w, kind, der = self.data[:, 0], self.data[:, 1], self.freq.value(), self.width_.value(), self.line.currentData(), self.deriv.isChecked()

        def done(r):
            if not self._alive():
                return
            q, width, _ = r
            k = {"MHz": 1.0, "mT": float(q.g[0, 0]) * epr.BETA, "G": float(q.g[0, 0]) * epr.BETA / 10}[self.unit.currentData()]
            for v, t in ((self.g[0], float(q.g[0, 0])), (self.width_, width)):
                v.blockSignals(True)
                v.setValue(t)
                v.blockSignals(False)
            self._same_g(float(q.g[0, 0]))
            self.nuclei.setPlainText("\n".join(f"{n.count} {n.isotope} ; {fmt(n.iso / k, 3)}" for n in q.nuclei))
            self._draw()
        self.win.run("Ajuste do espectro de RPE", lambda task: epr.fit(s, f, w, x, y, kind, der), done)
