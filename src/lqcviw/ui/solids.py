"""Janelas de sólidos e difração: constantes elásticas, equação de estado, difratograma de pó e espalhamento por moléculas."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QPlainTextEdit, QTabWidget

from ..core.elements import MASSES, SYMBOLS
from ..core.units import BOHR, HARTREE_EV, HARTREE_KCAL, HARTREE_KJ, fmt
from ..science import diffraction, elastic, eos, spectra
from ..science.crystal import parameters
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series
from .theory import _names, _split, sentence

PLANES = [("xy", (0, 1)), ("xz", (0, 2)), ("yz", (1, 2))]
QUANTITIES = [("E", "Módulo de Young"), ("G", "Módulo de cisalhamento, mín. e máx."), ("v", "Razão de Poisson, mín. e máx."), ("b", "Compressibilidade linear")]
UNITS = {"E": "E (GPa)", "G": "G (GPa)", "v": "ν", "b": "β (TPa⁻¹)"}


class ElasticDialog(Dialog):
    def __init__(self, win):
        super().__init__(win, "Constantes elásticas", (1080, 700))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].frames[-1].cell is not None]
        self.timer = QTimer(self, singleShot=True, interval=200)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("166 64 64 0 0 0\n64 166 64 0 0 0\n64 64 166 0 0 0\n0 0 0 80 0 0\n0 0 0 0 80 0\n0 0 0 0 0 80")
        self.text.setMinimumHeight(150)
        self.text.textChanged.connect(up)
        self.crystal = W.combo([(None, "nenhuma")] + [(k, q[0]) for k, q in enumerate(self.items)], lambda _: self._load())
        self.what = W.combo(QUANTITIES, up)
        self.head, self.warn, self.table, self.plot = W.label("", "title", True), W.label("", "warn", True), W.Table(["Propriedade", "Voigt", "Reuss", "Hill"], sort=False, tall=13), PlotWidget()
        left = W.column(W.group("Cristal aberto", ("Estrutura", self.crystal), W.label("Fornece a densidade para as velocidades do som. As constantes entram sozinhas quando o OUTCAR do VASP as traz (IBRION = 5 ou 6 com ISIF = 3).", "muted", True)),
                        W.group("Matriz C (GPa)", self.text, W.label("Ordem de Voigt: xx, yy, zz, yz, xz, xy. Seis linhas completas ou um triângulo. Cole direto da saída ou de uma planilha.", "muted", True)),
                        W.group("Gráfico por direção", ("Grandeza", self.what)), margins=(0, 0, 8, 0))
        tabs = QTabWidget()
        tabs.addTab(self.table, "Valores")
        tabs.addTab(W.column(self.plot, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), margins=(0, 6, 0, 0), stretch=False), "Nos planos xy, xz e yz")
        self.what.currentIndexChanged.connect(lambda _: tabs.setCurrentIndex(1))
        _split(self, left, ((self.head, 0), (self.warn, 0), (tabs, 1)), (400, 680))
        self.buttons(None)
        self._ready = True
        with_c = next((k for k, q in enumerate(self.items) if q[2].value("Constantes elásticas") is not None), None)
        front = next((k for k, q in enumerate(self.items) if q[1] is win.active), None)           # o cristal que está na frente
        if with_c is not None or front is not None or len(self.items) == 1:
            self.crystal.setCurrentIndex(1 + (with_c if with_c is not None else front or 0))
        self._load()
        self._calc()

    def _load(self):
        if not hasattr(self, "_ready"):
            return
        k = self.crystal.currentData()
        c = None if k is None else self.items[k][2].value("Constantes elásticas")
        if c is not None:
            self.text.setPlainText("\n".join(" ".join(f"{v:.2f}" for v in r) for r in c))
        self.timer.start()

    def _calc(self):
        self.warn.setText("")
        self.warn.hide()
        try:
            if not self.text.toPlainText().strip():
                raise ValueError("escreva ou cole a matriz de constantes elásticas")
            c = elastic.parse(self.text.toPlainText())
            m = elastic.moduli(c)
        except ValueError as exc:
            self.head.setText("")
            self.table.fill([])
            self.plot.set_plot(Plot(note=sentence(exc)))
            return
        rows = [["Módulo volumétrico K (GPa)", *((v, 2) for v in m.bulk)], ["Módulo de cisalhamento G (GPa)", *((v, 2) for v in m.shear)],
                ["Módulo de Young E (GPa)", *((9 * k * g / (3 * k + g), 2) for k, g in zip(m.bulk, m.shear))],
                ["Razão de Poisson ν", *(((3 * k - 2 * g) / (2 * (3 * k + g)), 4) for k, g in zip(m.bulk, m.shear))],
                ["Razão de Pugh K/G", None, None, (m.pugh, 3)], ["Anisotropia universal", None, None, (m.universal, 3)]]
        if m.zener is not None:
            rows.append(["Anisotropia de Zener (cúbico)", None, None, (m.zener, 3)])
        rows.append(["Menor autovalor de C (GPa)", None, None, (float(m.eigenvalues[0]), 2)])
        k = self.crystal.currentData()
        if m.stable:
            d = elastic.sphere()
            e, s = elastic.young(c, d), elastic.shear(c, d)
            rows += [["E mínimo e máximo por direção (GPa)", None, (e.min(), 2), (e.max(), 2)], ["G mínimo e máximo por direção (GPa)", None, (s[0].min(), 2), (s[1].max(), 2)], ["ν mínimo e máximo por direção", None, (s[2].min(), 3), (s[3].max(), 3)]]
            if k is not None:
                f = self.items[k][2].frames[-1]
                vl, vt, vm, td = elastic.debye(m, parameters(f)["Densidade"], len(f.numbers), float(MASSES[f.numbers].sum()))
                rows += [["Som longitudinal (m/s)", None, None, (vl, 0)], ["Som transversal (m/s)", None, None, (vt, 0)], ["Temperatura de Debye (K)", None, None, (td, 1)]]
            self.head.setText(f"Elasticamente estável. K = {fmt(m.bulk[2], 1)}, G = {fmt(m.shear[2], 1)} e E = {fmt(m.young, 1)} GPa (Hill).")
        else:
            self.head.setText("Elasticamente instável")
            self.warn.setText("A matriz tem autovalor negativo: existe uma deformação que baixa a energia, e as médias não descrevem um sólido real.")
            self.warn.show()
        self.table.fill(rows)
        self._draw(c, m)

    def _draw(self, c, m):
        if not m.stable:
            self.plot.set_plot(Plot(note="Sem gráfico por direção: o cristal é instável."))
            return
        q, t, ser = self.what.currentData(), np.linspace(0, 2 * np.pi, 361), []
        for slot, (name, (i, j)) in enumerate(PLANES):
            d = np.zeros((len(t), 3))
            d[:, i], d[:, j] = np.cos(t), np.sin(t)
            if q == "E":
                r = [elastic.young(c, d)]
            elif q == "b":
                r = [elastic.compressibility(c, d)]
            else:
                s = elastic.shear(c, d)
                r = s[:2] if q == "G" else s[2:]
            for n, v in enumerate(r):
                ser.append(Series(np.abs(v) * np.cos(t), np.abs(v) * np.sin(t), f"plano {name}" if not n else "", slot=slot, dashed=len(r) == 2 and not n, tips=[f"{fmt(np.degrees(a), 0)}°: {fmt(float(x), 3)}" for a, x in zip(t, v)]))
        top = 1.08 * max(float(np.abs(np.concatenate([s.x, s.y])).max()) for s in ser)
        note = dict(QUANTITIES)[q]
        self.plot.set_plot(Plot(note, f"{UNITS[q]}, 1º eixo do plano", f"{UNITS[q]}, 2º eixo", ser, xlim=(-top, top), ylim=(-top, top), equal=True))


class DiffractionDialog(Dialog):
    """Difratograma de pó de um cristal; espalhamento de raios X e difração de elétrons de moléculas."""
    CRYSTAL = [("powder", "Raios X de pó")]
    MOLECULE = [("electrons", "Elétrons em fase gasosa, sM(s)"), ("radial", "Elétrons, distribuição radial"), ("debye", "Raios X, fórmula de Debye")]

    def __init__(self, win, calc=None):
        super().__init__(win, "Difração", (1080, 680))
        self.setModal(False)
        self.items = [q for q in _names(win) if len(q[2].frames[-1].numbers) > 1]
        self.data = None
        self.timer = QTimer(self, singleShot=True, interval=200)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.which = W.combo([(k, q[0]) for k, q in enumerate(self.items)], lambda _: self._pick())
        self.kind = W.combo([], lambda _: self._mode())
        self.source = W.combo([(v, f"{k} ({fmt(v, 4)} Å)") for k, v in diffraction.WAVELENGTHS.items()] + [(None, "outro")], lambda _: self._source())
        self.wave = W.spin(1.54184, 0.01, 5, up, 0.01, " Å", 5)
        self.lo, self.hi = W.spin(5, 0.1, 170, up, 5, "°", 1), W.spin(90, 1, 179, up, 5, "°", 1)
        self.width_, self.eta = W.spin(0.15, 0.005, 5, up, 0.05, "°", 3), W.spin(0.5, 0, 1, up, 0.1, "", 2)
        self.b = W.spin(0.5, 0, 20, up, 0.1, " Å²", 2)
        self.qmax, self.amp = W.spin(30, 2, 60, up, 1, " Å⁻¹", 1), W.spin(0.05, 0, 0.5, up, 0.005, " Å", 3)
        self.temp = W.spin(298.15, 1, 3000, up, 10, " K", 1)
        self.damp = W.spin(0.003, 0, 0.1, up, 0.001, " Å²", 4)
        self.modes = W.check("Amplitudes a partir das frequências do cálculo", True, up)
        self.powder_box = W.group("Condições", ("Radiação", self.source), ("Comprimento de onda", self.wave), ("2θ de", self.lo), ("até", self.hi), ("Largura (FWHM)", self.width_), ("Fração lorentziana", self.eta), ("Fator térmico B", self.b))
        self.gas_box = W.group("Condições", ("q ou s máximo", self.qmax))
        self.amp_box = W.group("Amplitudes de vibração", self.modes, ("Temperatura", self.temp), ("Amplitude média", self.amp))
        self.damp_box = W.group("Transformada", ("Amortecimento", self.damp))
        self.exp = W.button("Abrir medido…", self._open, tip="Duas colunas, 2θ e intensidade: XY, CSV ou TXT")
        self.drop = W.button("Remover", lambda: (setattr(self, "data", None), up()))
        self.like = W.label("", None, True)
        self.exp_box = W.group("Comparar com o medido", W.row(self.exp, self.drop, None), self.like)
        self.head, self.warn, self.plot = W.label("", "title", True), W.label("", "muted", True), PlotWidget()
        self.table = W.Table(["hkl", "2θ (°)", "d (Å)", "Intensidade", "Mult."], sort=False)
        left = W.column(W.group("Estrutura", ("Cálculo", self.which), ("Tipo", self.kind)), self.powder_box, self.gas_box, self.amp_box, self.damp_box, self.exp_box, margins=(0, 0, 8, 0))
        self.tabs = QTabWidget()
        self.tabs.addTab(W.column(self.plot, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), margins=(0, 6, 0, 0), stretch=False), "Gráfico")
        self.tabs.addTab(self.table, "Reflexões")
        _split(self, left, ((self.head, 0), (self.warn, 0), (self.tabs, 1)), (380, 700))
        self.buttons(None)
        self._ready = True
        k = next((k for k, q in enumerate(self.items) if q[2] is calc), None)
        if k is None:           # sem pedido explícito, o documento que está na frente
            k = next((k for k, q in enumerate(self.items) if q[1] is win.active), 0)
        self.which.setCurrentIndex(k)
        self._pick()

    def _pick(self):
        if not hasattr(self, "_ready"):
            return
        if not self.items:
            self.timer.start()
            return
        c = self.items[self.which.currentData()][2]
        crystal = c.frames[-1].cell is not None
        self.kind.blockSignals(True)
        self.kind.clear()
        for d, t in self.CRYSTAL if crystal else self.MOLECULE:
            self.kind.addItem(t, d)
        self.kind.blockSignals(False)
        self.modes.setEnabled(c.modes is not None and c.modes.vectors is not None and not crystal)
        self._mode()

    def _mode(self):
        k = self.kind.currentData()
        powder = k == "powder"
        self.powder_box.setVisible(powder)
        self.gas_box.setVisible(not powder)
        self.exp_box.setVisible(powder)
        self.tabs.setTabVisible(1, powder)
        self.amp_box.setVisible(k in ("electrons", "radial"))
        self.damp_box.setVisible(k == "radial")
        self.timer.start()

    def _source(self):
        if self.source.currentData() is not None:
            self.wave.setValue(self.source.currentData())
        self.wave.setEnabled(self.source.currentData() is None)

    def _open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Difratograma medido", self.win.settings.value("ui/folder", str(Path.home())), "Difratograma (*.xy *.xye *.csv *.txt *.dat *.asc *.jdx *.dx);;Todos os arquivos (*)")
        if not p:
            return
        try:
            self.set_experiment(spectra.read_experimental(p))
        except (OSError, ValueError) as exc:
            self.win.error("Difratograma não aberto", str(exc))

    def set_experiment(self, data):
        self.data = data
        self.lo.setValue(max(0.1, float(data[0, 0])))
        self.hi.setValue(float(data[-1, 0]))
        self.timer.start()

    def _calc(self):
        self.warn.hide()
        self.like.setText("")
        self.drop.setEnabled(self.data is not None)
        try:
            if not self.items:
                raise ValueError("abra uma estrutura para simular a difração")
            self._powder() if self.kind.currentData() == "powder" else self._gas()
        except ValueError as exc:
            self.head.setText("")
            self.table.fill([])
            self.plot.set_plot(Plot(note=sentence(exc)))

    def _note(self, text):
        self.warn.setText(text)
        self.warn.setVisible(bool(text))

    def _powder(self):
        name, _, c = self.items[self.which.currentData()]
        f = c.frames[-1]
        occ = f.info.get("ocupação")
        occ = occ if occ is not None and len(occ) == len(f.numbers) else None
        p = diffraction.powder(f, self.wave.value(), (self.lo.value(), self.hi.value()), self.b.value(), occ)
        x = np.unique(np.concatenate([np.linspace(self.lo.value(), self.hi.value(), 6000), p.two_theta]))
        y = diffraction.pattern(p, x, self.width_.value(), self.eta.value())
        lab = ["".join(f"{v}" if 0 <= v < 10 else f" {v} " for v in h).strip() for h in p.hkl]
        ser = [Series(p.two_theta, p.intensity, "", "sticks", 1, list(range(len(lab))), [f"({n}): 2θ = {fmt(t, 3)}°; d = {fmt(d, 4)} Å; I = {fmt(i, 1)}" for n, t, d, i in zip(lab, p.two_theta, p.d, p.intensity)], 0.5), Series(x, y, "calculado" if self.data is not None else "")]
        if self.data is not None:
            q = self.data[:, 1] - self.data[:, 1].min()
            ser.append(Series(self.data[:, 0], 100 * q / (q.max() or 1), "medido", slot=7))
            on = (x >= self.data[0, 0]) & (x <= self.data[-1, 0])
            self.like.setText(f"Semelhança entre as curvas: {fmt(spectra.similarity(x[on], np.interp(x[on], self.data[:, 0], q), y[on]), 3)} (1 = iguais). O fundo do medido não é descontado, só o valor mínimo.")
        self.table.fill([[n, (t, 3), (d, 4), (i, 2), str(m)] for n, t, d, i, m in zip(lab, p.two_theta, p.d, p.intensity, p.multiplicity)])
        k = int(np.argmax(p.intensity))
        self.head.setText(f"{len(lab)} reflexões. A mais intensa é ({lab[k]}), em 2θ = {fmt(p.two_theta[k], 2)}°.")
        self._note("Sem dispersão anômala, absorção nem orientação preferencial." + ("" if occ is None or min(occ) > 0.999 else " As ocupações parciais do arquivo foram usadas."))
        self.plot.set_plot(Plot(f"Difratograma de pó de {name}", "2θ (°)", "Intensidade relativa", ser, xlim=(self.lo.value(), self.hi.value()), zero=True), True)

    def _gas(self):
        name, _, c = self.items[self.which.currentData()]
        f, k, top = c.frames[-1], self.kind.currentData(), self.qmax.value()
        if k == "debye":
            q = np.linspace(0.02, top, 1500)
            self.head.setText("Espalhamento elástico de moléculas orientadas ao acaso")
            self._note("")
            self.plot.set_plot(Plot(f"Raios X: {name}", "q (Å⁻¹)", "Intensidade (e²)", [Series(q, diffraction.debye(f, q))], xlim=(0, top), zero=True), True)
            return
        use = self.modes.isEnabled() and self.modes.isChecked()
        self.amp.setEnabled(not use)
        self.temp.setEnabled(use)
        s = np.linspace(0.05, top, 1500)
        sm = diffraction.electrons(f, s, diffraction.mean_amplitudes(c.modes, f, self.temp.value()) if use else self.amp.value())
        self._note("As fases de espalhamento não são incluídas: com átomos pesados, como Br e I, as amplitudes mudam.")
        self.head.setText("Amplitudes de vibração calculadas dos modos normais" if use else "Mesma amplitude de vibração para todos os pares")
        if k == "electrons":
            self.plot.set_plot(Plot(f"Difração de elétrons: {name}", "s (Å⁻¹)", "sM(s)", [Series(s, sm)], xlim=(0, top)), True)
            return
        z, i, j, d = diffraction._pairs(f, 400)
        r = np.linspace(0.4, float(d.max()) + 1, 1500)
        y = diffraction.radial(s, sm, r, self.damp.value())
        h = z[i] * z[j] / d
        self.plot.set_plot(Plot(f"Distribuição radial: {name}", "r (Å)", "P(r)/r", [Series(d, h * y.max() / h.max(), "", "sticks", 1, list(range(len(d))), [f"{SYMBOLS[z[a]]}{a + 1}–{SYMBOLS[z[b]]}{b + 1}: {fmt(v, 4)} Å" for a, b, v in zip(i, j, d)], 0.6), Series(r, y)], xlim=(r[0], r[-1])), True)


V_UNITS = {"Å³": 1.0, "bohr³": BOHR ** 3}
E_UNITS = {"eV": 1.0, "Ry": HARTREE_EV / 2, "Eh": HARTREE_EV, "kJ/mol": HARTREE_EV / HARTREE_KJ, "kcal/mol": HARTREE_EV / HARTREE_KCAL}


class EquationDialog(Dialog):
    """Equação de estado: ajuste de E(V), módulo de compressão e transição entre fases."""

    def __init__(self, win):
        super().__init__(win, "Equação de estado de sólidos", (1080, 720))
        self.setModal(False)
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("diamante ; 2\n36,2 ; −10,741\n38,5 ; −10,808\n40,9 ; −10,826\n…\nβ-estanho ; 2\n24,0 ; −10,402\n…")
        self.text.setMinimumHeight(220)
        self.text.textChanged.connect(up)
        self.model = W.combo(list(eos.MODELS.items()), up)
        self.vu, self.eu = W.combo(list(V_UNITS), up), W.combo(list(E_UNITS), up)
        self.what = W.combo([("e", "Energia e volume"), ("p", "Pressão e volume"), ("h", "Entalpia e pressão")], up)
        self.head, self.warn, self.plot = W.label("", "title", True), W.label("", "warn", True), PlotWidget()
        self.table = W.Table(["Fase", "V₀ (Å³)", "a (Å)", "E₀ (eV)", "B₀ (GPa)", "B₀′", "Desvio (meV)"], sort=False, snug=True, tall=8)
        self.found = self._open_data()
        self.use = W.button("Usar os cálculos abertos", self._load)
        self.use.setEnabled(bool(self.found))
        left = W.column(W.group("Energias e volumes", self.text, W.row(self.use, None), ("Volume", self.vu), ("Energia", self.eu),
                                W.label("Um par por linha, da célula calculada. Para comparar fases, comece cada uma com o nome e o número de fórmulas na célula, separados por ponto e vírgula.", "muted", True)),
                        W.group("Ajuste", ("Equação", self.model)), W.group("Gráfico", ("Mostrar", self.what)), margins=(0, 0, 8, 0))
        _split(self, left, ((self.head, 0), (self.warn, 0), (self.table, 0), (self.plot, 1), (W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)), (400, 680))
        self.buttons(None)
        if self.found:
            self._load()
        self._calc()

    def _open_data(self):
        """[(nome, fórmulas, [(V, E)], cúbica?)] dos documentos abertos: uma série de células num arquivo, ou vários arquivos do mesmo cristal."""
        out, single = [], {}
        for name, _, c in _names(self.win):
            q = [(f, f.energy) for f in c.frames if f.cell is not None and all(f.pbc) and f.energy is not None]
            if not q and c.frames[-1].cell is not None and all(c.frames[-1].pbc) and c.energy is not None:
                q = [(c.frames[-1], c.energy)]
            if not q:
                continue
            z = int(np.gcd.reduce(np.unique(q[-1][0].numbers, return_counts=True)[1]))
            pts = {round(abs(float(np.linalg.det(f.cell))), 6): e * HARTREE_EV for f, e in q}
            if len(pts) >= 5 and c.kind != "otimização":
                out.append((name, z, sorted(pts.items())))
            else:               # numa otimização, só a geometria final
                f, e = q[-1]
                single.setdefault((z, tuple(sorted(f.numbers))), []).append((name, abs(float(np.linalg.det(f.cell))), e * HARTREE_EV))
        for (z, _), q in single.items():
            if len({round(v, 6) for _, v, _ in q}) >= 5:
                out.append((q[0][0].rsplit(".", 1)[0], z, sorted((v, e) for _, v, e in q)))
        return out

    def _load(self):
        self.vu.setCurrentText("Å³")
        self.eu.setCurrentText("eV")
        self.text.setPlainText("\n".join("\n".join([f"{n.replace(';', ',')} ; {z}"] + [f"{v:.6f} ; {e:.8f}" for v, e in q]) for n, z, q in self.found))

    def _calc(self):
        self.warn.hide()
        self.fits, notes = [], []
        try:
            data = eos.parse(self.text.toPlainText())
        except ValueError as exc:
            self.head.setText("")
            self.table.fill([])
            self.plot.set_plot(Plot(note=sentence(exc)))
            return
        fv, fe = V_UNITS[self.vu.currentText()], E_UNITS[self.eu.currentText()]
        for name, z, v, e in data:
            try:
                f = eos.fit(np.array(v) * fv / z, np.array(e) * fe / z, self.model.currentData())
            except ValueError as exc:
                notes.append(f"{name}: {exc}.")
                continue
            self.fits.append((name, z, f))
            if not f.inside:
                notes.append(f"{name}: o mínimo ficou fora dos volumes calculados. Os valores são extrapolados.")
        self.table.fill([[n, (f.v0, 3), (self._edge(n, f, z), 4), (f.e0, 5), (f.bulk, 1), (f.bp, 2), (1000 * f.rms, 2)] for n, z, f in self.fits])
        t = []
        if len(self.fits) == 1:
            f = self.fits[0][2]
            t.append(f"V₀ = {fmt(f.v0, 3)} Å³ e B₀ = {fmt(f.bulk, 1)} GPa, por fórmula" if self.fits[0][1] != 1 else f"V₀ = {fmt(f.v0, 3)} Å³ e B₀ = {fmt(f.bulk, 1)} GPa")
        elif len(self.fits) > 1:
            low = min(self.fits, key=lambda q: q[2].e0)
            for n, z, f in self.fits:
                if f is not low[2]:
                    p = eos.transition(low[2], f)
                    t.append(f"{low[0]} → {n}: " + (f"transição a {fmt(p, 2)} GPa" if p is not None else "sem transição na faixa de pressões comum") + f", ΔE₀ = {fmt(1000 * (f.e0 - low[2].e0), 1)} meV")
        self.head.setText("\n".join(t))
        self.warn.setText("\n".join(notes))
        self.warn.setVisible(bool(notes))
        self._draw()

    def _edge(self, name, f, z):
        """Aresta da célula convencional no volume de equilíbrio, quando a geometria aberta é de uma rede cúbica."""
        for n, _, c in _names(self.win):
            if n != name and n.rsplit(".", 1)[0] != name:
                continue
            g = c.frames[-1]
            if g.cell is None:
                continue
            try:
                import spglib
                d = spglib.get_symmetry_dataset((g.cell, np.linalg.solve(g.cell.T, g.coords.T).T, g.numbers), symprec=1e-3)
            except Exception:
                return None
            if d is not None and d.number >= 195:
                ratio = abs(np.linalg.det(d.std_lattice)) / abs(np.linalg.det(g.cell))
                return float((f.v0 * z * ratio) ** (1 / 3))
        return None

    def _draw(self):
        if not self.fits:
            self.plot.set_plot(Plot(note="Nenhuma fase pôde ser ajustada"))
            return
        what, ser = self.what.currentData(), []
        per = any(z != 1 for _, z, _ in self.fits)
        unit = " por fórmula" if per else ""
        zero = min(f.e0 for *_, f in self.fits)
        for k, (n, _, f) in enumerate(self.fits):
            v = np.linspace(min(f.v.min(), f.v0), max(f.v.max(), f.v0), 300)
            if what == "e":
                ser += [Series(v, f.curve(v) - zero, n, "line", k), Series(f.v, f.e - zero, "", "points", k, tips=[f"{fmt(a, 3)} Å³: {fmt(b, 5)} eV" for a, b in zip(f.v, f.e)])]
            elif what == "p":
                ser.append(Series(v, f.pressure(v), n, "line", k))
            else:
                p = f.pressure(v)
                ser.append(Series(p[::-1], (f.curve(v) + p / eos.GPA * v - zero)[::-1], n, "line", k))
        if what == "h" and len(ser) > 1:            # as entalpias quase se sobrepõem: o gráfico mostra a diferença para a fase de menor energia
            ref = min((q[2] for q in self.fits), key=lambda f: f.e0)
            ser = []
            for k, (n, _, f) in enumerate(self.fits):
                lo, hi = max(f.range[0], ref.range[0]), min(f.range[1], ref.range[1])
                if hi > lo:
                    p = np.linspace(lo, hi, 120)[1:-1]
                    ser.append(Series(p, np.array([1000 * (f.enthalpy(x) - ref.enthalpy(x)) for x in p]), n, "line", k))
            self.plot.set_plot(Plot("Entalpia relativa à fase de menor energia", "P (GPa)", f"ΔH (meV{unit})", ser, zero=True))
            return
        x, y, t = {"e": ("V (Å³" + unit + ")", "E − E₀ (eV)", "Energia e volume"), "p": ("V (Å³" + unit + ")", "P (GPa)", "Pressão e volume"), "h": ("P (GPa)", "H − E₀ (eV)", "Entalpia e pressão")}[what]
        self.plot.set_plot(Plot(t, x, y, ser, zero=what == "p"))
