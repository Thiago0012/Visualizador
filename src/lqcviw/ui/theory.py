"""Janelas de química teórica: bandas vibrônicas, níveis em uma dimensão, contas curtas e diferença de densidade."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ..core import elements as el
from ..core.units import ENERGY, EV_CM, EV_NM, HARTREE_CM, HARTREE_EV, HARTREE_KCAL, KB, C, H, fmt, sci
from ..science import calculators as calc
from ..science import fields, spectra, vibronic, wells
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series


def _names(win):
    """[(nome, vista, cálculo)] dos cálculos abertos."""
    return [(v.doc.name + (f": {c.title}" if len(v.doc.calculations) > 1 else ""), v, c) for v in win.views() if v.session is None for c in v.doc.calculations if c.frames]


def _split(dialog, left, right, widths=(400, 600)):
    q = QScrollArea(widgetResizable=True)
    q.setWidget(left)
    q.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    side = QWidget()
    v = QVBoxLayout(side)
    v.setContentsMargins(8, 0, 0, 0)
    for w, n in right:
        v.addWidget(w, n)
    s = QSplitter()
    s.addWidget(q)
    s.addWidget(side)
    s.setSizes(list(widths))
    dialog.box.addWidget(s, 1)


def sentence(exc):
    t = str(exc)
    return t[:1].upper() + t[1:] + ("" if t.endswith(".") else ".")


class VibronicDialog(Dialog):
    """Estrutura vibracional de uma banda eletrônica, de duas geometrias e das frequências de uma delas."""

    def __init__(self, win):
        super().__init__(win, "Bandas com estrutura vibracional", (1040, 660))
        self.setModal(False)
        self.items = _names(win)
        a = [(k, n) for k, (n, _, c) in enumerate(self.items) if c.modes is not None and c.modes.vectors is not None]
        b = [(k, n) for k, (n, _, c) in enumerate(self.items)]
        up = lambda _: self._calc()
        self.ground = W.combo(a or [(None, "abra um cálculo de frequências")], lambda _: self._pick())
        self.other = W.combo(b or [(None, "nenhuma geometria aberta")], up)
        self.kind = W.combo([("vert", "vertical, na geometria de baixo"), ("zero", "transição 0–0")], up)
        self.energy = W.spin(4.0, 0.01, 100, up, 0.05, " eV", 4)
        self.fwhm = W.spin(300, 10, 5000, up, 50, " cm⁻¹", 0)
        self.T = W.spin(298.15, 0, 3000, up, 10, " K", 2)
        self.axis = W.combo([("nm", "comprimento de onda (nm)"), ("eV", "energia (eV)"), ("cm", "número de onda (cm⁻¹)")], up)
        self.both = W.check("Usar as frequências dos dois estados", True, up)
        self.both.setToolTip("Franck–Condon com efeito Duschinsky: cada estado com os seus modos e frequências. Exige um cálculo de frequências também na outra geometria")
        self._turn = 0
        self.head, self.warn = W.label("", "title", True), W.label("", "warn", True)
        self.table = W.Table(["Modo", "ν̃ (cm⁻¹)", "S", "Δ", "λ (cm⁻¹)"], tall=6)
        self.table.opened.connect(self._mode)
        self.plot = PlotWidget()
        left = W.column(W.group("Estados", ("Estado de baixo", self.ground), ("Estado de cima", self.other), self.both, W.label("O estado de baixo precisa ter frequências; do de cima basta a geometria. Os átomos devem estar na mesma ordem.", "muted", True)),
                        W.group("Energia", ("Valor informado", self.kind), ("Energia", self.energy)), W.group("Banda", ("Largura (FWHM)", self.fwhm), ("Temperatura", self.T), ("Eixo", self.axis)),
                        W.label("Com frequências de um só estado, os osciladores são apenas deslocados. O termo de Herzberg–Teller não entra. Serve para absorção, emissão e fotoionização. A reorganização λ vale também para transferência de elétrons.", "muted", True), margins=(0, 0, 8, 0))
        _split(self, left, ((self.head, 0), (self.warn, 0), (self.plot, 3), (self.table, 2), (W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)))
        self.buttons(None)
        self._ready = True
        if a:                           # com dois cálculos de frequências da mesma molécula, parte do de menor energia
            first = self.items[a[0][0]][2]
            same = [k for k, _ in a if self.items[k][2].energy is not None and sorted(self.items[k][2].frames[-1].numbers) == sorted(first.frames[-1].numbers)]
            if len(same) > 1:
                self.ground.blockSignals(True)
                self.ground.setCurrentIndex(self.ground.findData(min(same, key=lambda k: self.items[k][2].energy)))
                self.ground.blockSignals(False)
        self._pick()

    def _pick(self):
        """Escolhe a outra geometria com os mesmos átomos e a energia vertical, se houver estados excitados abertos."""
        k = self.ground.currentData()
        if k is None:
            self._calc()
            return
        f = self.items[k][2].modes.frame or self.items[k][2].frames[-1]
        for i, (_, _, c) in enumerate(self.items):
            g = c.frames[-1]
            if i != k and len(g.numbers) == len(f.numbers) and (g.numbers == f.numbers).all() and np.abs(g.coords - f.coords).max() > 1e-3:
                self.other.setCurrentIndex(self.other.findData(i))
                break
        t = next((c.transitions for _, _, c in self.items if c.transitions is not None and len(c.transitions.energies) and len(c.frames[-1].numbers) == len(f.numbers)), None)
        if t is not None:
            o = t.osc if t.osc is not None else np.ones(len(t.energies))
            s = np.flatnonzero(np.asarray(o) > 1e-3)
            self.energy.setValue(float(t.energies[s[0] if len(s) else 0]) / EV_CM)
        self._calc()

    def _calc(self):
        if not hasattr(self, "_ready"):
            return
        self.warn.setText("")
        try:
            if self.ground.currentData() is None:
                raise ValueError("abra um cálculo de frequências e a geometria do outro estado")
            one, two = self.items[self.ground.currentData()][2], self.items[self.other.currentData()][2]
            m, n = (vibronic.placed(x) for x in (one, two))
            c = vibronic.coupling(m, two.frames[-1] if n is None else n.frame)
            if c.reorganization < 1e-3:
                raise ValueError("as duas geometrias são iguais: escolha a do outro estado")
            able = n is not None and len(n.freqs) == len(m.freqs)
            self.both.setEnabled(able)
            if able and self.both.isChecked():
                self._full(m, n, c)
                return
            lam = c.reorganization
            origin = self.energy.value() * EV_CM - (lam if self.kind.currentData() == "vert" else 0)
            if origin <= 0:
                raise ValueError("a energia informada é menor que a reorganização: confira o valor e as geometrias")
            b = vibronic.bands(c, origin, self.fwhm.value(), self.T.value())
        except ValueError as exc:
            self._fail(exc)
            return
        self._turn += 1
        self._show(c, lam, origin, b)

    def _fail(self, exc):
        self._turn += 1                 # um cálculo ainda em andamento não deve reaparecer por cima do aviso
        self.head.setText("")
        self.table.fill([])
        self.plot.set_plot(Plot(note=sentence(exc)))

    def _full(self, m, n, c):
        """Franck–Condon com os modos dos dois estados, em segundo plano: moléculas grandes levam alguns segundos."""
        d, back = vibronic.duschinsky(m, n), vibronic.duschinsky(n, m)
        lam = d.reorganization
        origin = self.energy.value() * EV_CM - ((lam - d.zero_point) if self.kind.currentData() == "vert" else 0)
        if origin <= 0:
            raise ValueError("a energia informada é menor que a reorganização: confira o valor e as geometrias")
        self._turn += 1
        turn, fwhm, T = self._turn, self.fwhm.value(), self.T.value()

        def done(b):
            if turn == self._turn and self.isVisible():
                self._show(c, lam, origin, b, d)

        self.win.run("Bandas vibracionais", lambda _: vibronic.bands(d, origin, fwhm, T, back), done, lambda e: self._fail(ValueError(e)) if turn == self._turn else None)

    def _show(self, c, lam, origin, b, d=None):
        self.coupling = c
        s = c.huang_rhys
        extra = "" if d is None else f"; ΔE₀ = {fmt(d.zero_point / EV_CM, 3)} eV de ponto zero"
        self.head.setText(f"λ = {fmt(lam, 0)} cm⁻¹ ({fmt(lam / EV_CM, 3)} eV); 0–0 em {fmt(origin / EV_CM, 3)} eV ({fmt(1e7 / origin, 1)} nm); Σ S = {fmt(float(s.sum()), 2)}" + extra)
        o = np.argsort(-s * c.freqs)
        self.table.fill([[(c.modes[i] + 1.0, 0), (c.freqs[i], 1), (s[i], 3), (c.delta[i], 3), (s[i] * c.freqs[i], 1)] for i in o], [c.modes[i] for i in o])
        w = []
        if c.captured < 0.98:
            w.append(f"os modos descrevem só {fmt(100 * c.captured, 0)}% do deslocamento")
        if d is not None and d.imaginary:
            w.append(f"{d.imaginary} modo(s) imaginário(s) tomado(s) em módulo")
        elif d is None and c.skipped:
            w.append(f"{c.skipped} modo(s) imaginário(s) ignorado(s)")
        if s.max() > 10 or s.sum() > 25:
            w.append("deslocamento grande: rotações internas e modos moles fogem do modelo harmônico")
        self.warn.setText("Atenção: " + "; ".join(w) + "." if w else "")
        u = self.axis.currentData()
        ser = []
        for i, (n, (e, y)) in enumerate(b.items()):
            x = e if u == "cm" else e / EV_CM if u == "eV" else 1e7 / e
            o = np.argsort(x)
            ser.append(Series(x[o], y[o], n.capitalize(), slot=i))
        self.plot.set_plot(Plot("Bandas normalizadas", {"nm": "Comprimento de onda (nm)", "eV": "Energia (eV)", "cm": "Número de onda (cm⁻¹)"}[u], "Intensidade relativa", ser, zero=True))

    def _mode(self, k):
        _, v, c = self.items[self.ground.currentData()]
        self.win.activate(v)
        v.set_calc(c)
        self.win.show_panel("vibrations")


class LevelsDialog(Dialog):
    """Níveis vibracionais de uma varredura de distância ou do rotor impedido de uma varredura de diedro."""

    def __init__(self, win):
        super().__init__(win, "Níveis a partir de uma varredura", (1000, 640))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].path is not None and q[2].path.energies is not None and len(q[2].path.energies) >= 5 and len(q[2].path.frames) == len(q[2].path.energies)]
        self.pick = W.combo([(k, q[0]) for k, q in enumerate(self.items)] or [(None, "nenhuma varredura aberta")], lambda _: self._guess())
        up = lambda _: self._calc()
        self.kind = W.combo([("well", "Distância: poço de potencial"), ("rotor", "Diedro: rotor impedido")], lambda _: self._mass())
        self.atoms = W.line("ex.: 1, 2", lambda _: self._mass())
        self.mass = W.spin(1, 1e-4, 1e6, up, 0.1, " u", 5)
        self.sym = W.spin(1, 1, 12, up)
        self.T = W.spin(298.15, 1, 3000, up, 10, " K", 2)
        self.head, self.sub = W.label("", "title", True), W.label("", None, True)
        self.table = W.Table(["Nível", "E (cm⁻¹)", "ΔE (cm⁻¹)", "População (%)"], sort=False, tall=6)
        self.plot = PlotWidget()
        self.box_ = W.group("Coordenada", ("Tipo", self.kind), ("Átomos", self.atoms), ("Massa reduzida", self.mass), ("Simetria do rotor", self.sym))
        left = W.column(W.group("Varredura", ("Cálculo", self.pick)), self.box_, W.group("Termodinâmica", ("Temperatura", self.T)),
                        W.label("O tratamento é de uma coordenada só, com massa ou inércia constante. Para corrigir G, troque a contribuição harmônica desse modo pela mostrada aqui.", "muted", True), margins=(0, 0, 8, 0))
        _split(self, left, ((self.head, 0), (self.sub, 0), (self.plot, 3), (self.table, 2), (W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)), (380, 620))
        self.buttons(None)
        self._ready = True
        self._guess()

    def _ids(self, frame):
        t = self.atoms.text().replace(";", ",").replace("-", ",").replace("–", ",").replace(" ", ",")
        try:
            ids = [int(q) - 1 for q in t.split(",") if q]
        except ValueError:
            ids = []
        n = 2 if self.kind.currentData() == "well" else 4
        if len(ids) != n or len(set(ids)) != n or min(ids) < 0 or max(ids) >= len(frame.numbers):
            raise ValueError(f"informe os {n} átomos da coordenada, separados por vírgula")
        return ids

    def _guess(self):
        """A coordenada que mais varia ao longo da varredura: distância entre átomos ligados ou diedro."""
        if not hasattr(self, "_ready"):
            return
        k = self.pick.currentData()
        if k is None:
            self._calc()
            return
        import re
        p = self.items[k][2].path
        g = re.search(r"(\d+(?:–\d+)+)", p.x_label or "")
        ids = [int(q) for q in g[1].split("–")] if g else []
        if len(ids) not in (2, 4) and len(p.frames[0].numbers) == 2:
            ids = [1, 2]
        if len(ids) not in (2, 4):
            ids = [i + 1 for i in _scanned(p.frames)]
        for w in (self.kind, self.atoms):
            w.blockSignals(True)
        self.kind.setCurrentIndex(self.kind.findData("rotor" if len(ids) == 4 else "well"))
        self.atoms.setText(", ".join(map(str, ids)))
        for w in (self.kind, self.atoms):
            w.blockSignals(False)
        self._mass()

    def _mass(self):
        if not hasattr(self, "_ready"):
            return
        rot = self.kind.currentData() == "rotor"
        self.box_.layout().labelForField(self.mass).setText("Inércia reduzida" if rot else "Massa reduzida")
        self.mass.setSuffix(" u·Å²" if rot else " u")
        self.box_.layout().setRowVisible(self.sym, rot)
        k = self.pick.currentData()
        if k is not None:
            v, c = self.items[k][1:]
            fr = c.path.frames
            f = fr[int(np.argmin(c.path.energies))]
            try:
                ids = self._ids(f)
                bonds = [b for b in v.bonds_for(f) if b.kind not in ("hbond", "contact")]
                if rot:
                    m = wells.reduced_inertia(f, bonds, ids)
                else:           # os dois fragmentos ligados pela coordenada se movem como corpos rígidos
                    q = np.asarray(el.ISOTOPE_MASSES[f.numbers])
                    try:
                        a, b = wells.tops(f, bonds, (0, ids[0], ids[1], 0))
                    except ValueError:
                        a, b = [ids[0]], [ids[1]]
                    m = q[a].sum() * q[b].sum() / (q[a].sum() + q[b].sum())
                self.mass.blockSignals(True)
                self.mass.setValue(float(m))
                self.mass.blockSignals(False)
            except ValueError:
                pass
        self._calc()

    def _calc(self):
        if not hasattr(self, "_ready"):
            return
        try:
            if self.pick.currentData() is None:
                raise ValueError("abra uma varredura de distância ou de diedro com as energias de cada ponto")
            c = self.items[self.pick.currentData()][2]
            fr, e = c.path.frames, np.asarray(c.path.energies, float)
            ids = self._ids(fr[0])
            from ..core.geometry import measure
            x = np.array([measure(f.coords, ids) for f in fr])
            (self._rotor if self.kind.currentData() == "rotor" else self._well)(x, e)
        except ValueError as exc:
            self.head.setText("")
            self.sub.setText("")
            self.table.fill([])
            self.plot.set_plot(Plot(note=sentence(exc)))

    def _fill(self, e, st):
        t = self.T.value()
        p = np.exp(-(e - e[0]) * spectra.HCK / t)
        self.table.fill([[(float(k), 0), (v, 2), (None if not k else v - e[k - 1], 2), (100 * q, 2)] for k, (v, q) in enumerate(zip(e, p / p.sum()))][:40])
        return f"F = {fmt(st['F'] * HARTREE_KCAL, 2)} kcal/mol; U = {fmt(st['U'] * HARTREE_KCAL, 2)} kcal/mol; S = {fmt(st['S'], 1)} J/(mol K)"

    def _well(self, x, y):
        e, e0, x0, g, V, c = wells.well(x, y, self.mass.value(), 40)
        w = wells.constants(e)
        st = wells.statistics(e, self.T.value())
        self.head.setText(f"Mínimo em {fmt(x0, 4)} Å; ponto zero {fmt(e[0], 1)} cm⁻¹" + (f"; 0→1 em {fmt(e[1] - e[0], 1)} cm⁻¹" if len(e) > 1 else ""))
        self.sub.setText((f"ωe = {fmt(w[0], 1)} cm⁻¹; ωe·xe = {fmt(w[1], 2)} cm⁻¹. " if w else "") + self._fill(e, st) + f". {len(e)} nível(is) abaixo da ponta mais baixa da varredura" + (" (há mais)." if len(e) == 40 else "."))
        top = min(V[0], V[-1]) * 1.05
        lift = 0.5 * (e[1] - e[0]) if len(e) > 1 else e[0]
        ser = [Series(g[V <= top], V[V <= top], "Potencial", slot=0)]
        for k in range(min(len(e), 12)):
            f = c[:, k] / np.abs(c).max() * lift + e[k]
            s = np.abs(c[:, k]) > 1e-3 * np.abs(c[:, k]).max()
            ser.append(Series(g[s], f[s], "", slot=1 + k % 2, tips=[f"v = {k}: {fmt(e[k], 1)} cm⁻¹"] * int(s.sum())))
        self.plot.set_plot(Plot("Níveis e funções de onda", "Distância (Å)", "E (cm⁻¹)", ser))

    def _rotor(self, a, y):
        a = np.degrees(np.unwrap(np.radians(a)))
        e, c, _, rms = wells.rotor(a, y, self.mass.value())
        t = np.linspace(0, 2 * np.pi, 361)
        v = wells.series(c, t)
        lo = v.min()
        st = wells.statistics(e, self.T.value(), int(self.sym.value()))
        barrier = v.max() - lo
        self.head.setText(f"Barreira {fmt(barrier / HARTREE_CM * HARTREE_KCAL, 2)} kcal/mol; ponto zero {fmt(e[0], 1)} cm⁻¹")
        # curvatura no mínimo da série → frequência harmônica equivalente
        k = float(t[int(v.argmin())])
        n = (len(c) - 1) // 2
        curv = -sum(j * j * (c[2 * j - 1] * np.cos(j * k) + c[2 * j] * np.sin(j * k)) for j in range(1, n + 1))
        extra = ""
        if curv > 0:
            nu = float(np.sqrt(2 * wells.B_CM / self.mass.value() * curv))
            q = wells.harmonic(nu, self.T.value())
            extra = f" Oscilador harmônico no mesmo mínimo ({fmt(nu, 1)} cm⁻¹): F = {fmt(q['F'] * HARTREE_KCAL, 2)} kcal/mol e S = {fmt(q['S'], 1)} J/(mol K); a correção de G é {fmt((st['F'] - q['F']) * HARTREE_KCAL, 2)} kcal/mol."
        self.sub.setText(self._fill(e, st) + f".{extra} Ajuste de Fourier com RMS de {fmt(rms, 1)} cm⁻¹.")
        deg = np.degrees(t)
        pts = Series(a % 360, (np.asarray(y) - np.min(y)) * HARTREE_CM + (wells.series(c, np.radians(a[int(np.argmin(y))])) - lo), "Varredura", "points", slot=0)
        lines = [Series(np.array([0, 360.0]), np.array([q, q]), "", muted=True, tips=[f"{fmt(q, 1)} cm⁻¹"] * 2) for q in e[e < barrier * 1.1][:30]]
        self.plot.set_plot(Plot("Rotor impedido", "Diedro (°)", "E (cm⁻¹)", [*lines, Series(deg, v - lo, "Ajuste", slot=1), pts], xlim=(0, 360)))


def _scanned(frames):
    """Diedro ou distância que mais varia entre a primeira geometria e as demais; () se nada se destaca."""
    from ..core.bonding import perceive
    from ..core.geometry import measure
    f = frames[0]
    bonds = [b for b in perceive(f) if b.kind not in ("hbond", "contact")]
    near = {i: set() for i in range(len(f.numbers))}
    for b in bonds:
        near[b.a].add(b.b)
        near[b.b].add(b.a)
    best, out = 60.0, ()
    if len(f.numbers) > 200:
        return ()
    for b in bonds:
        for i in sorted(near[b.a] - {b.b}, key=lambda k: -f.numbers[k])[:1]:
            for j in sorted(near[b.b] - {b.a} - {i}, key=lambda k: -f.numbers[k])[:1]:
                q = np.degrees(np.unwrap(np.radians([measure(g.coords, (i, b.a, b.b, j)) for g in frames])))
                if np.ptp(q) > best:
                    best, out = np.ptp(q), (i, b.a, b.b, j)
    if out:
        return out
    q = [(np.ptp([np.linalg.norm(g.coords[b.a] - g.coords[b.b]) for g in frames]), (b.a, b.b)) for b in bonds]
    return max(q)[1] if q and max(q)[0] > 0.1 else ()


class CalculatorDialog(Dialog):
    """Contas curtas: energia e equilíbrio, potencial de redução, pKa e Marcus."""

    def __init__(self, win):
        super().__init__(win, "Calculadora", (620, 620))
        self.setModal(False)
        self.T = W.spin(298.15, 1, 5000, lambda _: self._all(), 10, " K", 2)
        self.box.addWidget(W.group("Condições", ("Temperatura", self.T)))
        tabs = QTabWidget()
        for t, w in (("Energia", self._energy()), ("Redução", self._redox()), ("pKa", self._acid()), ("Marcus", self._electron())):
            tabs.addTab(w, t)
        self.box.addWidget(tabs, 1)
        self.buttons(None)
        self._ready = True
        self._all()

    def _all(self):
        if hasattr(self, "_ready"):
            for f in (self._e, self._r, self._a, self._m):
                f()

    def _source(self, label):
        """Campo de energia livre em Eh, com a lista dos cálculos abertos que trazem G."""
        x = W.line("Eh", lambda _: self._all())
        have = [(n, c.value("Energia livre G")) for n, _, c in _names(self.win)]
        have = [(None, "digitar")] + [(g, n) for n, g in have if g is not None]
        b = W.combo(have, lambda _: b.currentData() is not None and x.setText(f"{b.currentData():.8f}".replace(".", ",")))
        b.setEnabled(len(have) > 1)
        return x, (label, W.row(x, b))

    @staticmethod
    def _number(w):
        t = w.text().strip().replace("−", "-").replace(",", ".")
        if not t:
            raise ValueError("preencha as energias livres, em Eh")
        try:
            return float(t)
        except ValueError:
            raise ValueError(f"número inválido: {w.text()}") from None

    def _energy(self):
        self.value = W.spin(1, -1e9, 1e9, lambda _: self._e(), 1, "", 6)
        self.unit = W.combo([*ENERGY, "nm", "K"], lambda _: self._e(), "kcal/mol")
        self.et = W.Table(["Grandeza", "Valor"], sort=False, tall=11, snug=True)
        return W.column(W.group("Valor", ("Energia", W.row(self.value, self.unit))), self.et, W.label("K e a razão de populações usam a energia como ΔG da reação; a constante de Eyring, como ΔG‡.", "muted", True))

    def _e(self):
        v, u = self.value.value(), self.unit.currentData()
        try:
            e = 1e7 / v / HARTREE_CM if u == "nm" else v * KB / (H * C * 100) / HARTREE_CM if u == "K" else v / ENERGY[u]
        except ZeroDivisionError:
            self.et.fill([["Comprimento de onda nulo", ""]])
            return
        t = self.T.value()
        from ..science.thermo import eyring
        big = lambda x: "fora da faixa" if not np.isfinite(x) or x == 0 else sci(x, 3) if not 1e-3 < abs(x) < 1e5 else fmt(x, 4)
        rows = [[k, fmt(e * f, 8 if k == "Eh" else 5 if k == "eV" else 4)] for k, f in ENERGY.items()] + [["nm", fmt(EV_NM / (e * HARTREE_EV), 3) if e > 0 else "—"], ["K (E/k_B)", fmt(e * HARTREE_CM * spectra.HCK, 2)]]
        with np.errstate(over="ignore"):
            k = calc.equilibrium(e, t)
            rows += [["Constante de equilíbrio K", big(k)], ["População do estado de menor energia (%)", fmt(100 / (1 + min(k, 1 / k) if k and np.isfinite(k) else 1), 3)], ["k de Eyring (s⁻¹)", big(float(eyring(e, t)))]]
        self.et.fill(rows)

    def _redox(self):
        self.ox, a = self._source("G da forma oxidada (Eh)")
        self.red, b = self._source("G da forma reduzida (Eh)")
        up = lambda _: self._r()
        self.ne, self.nh, self.ph = W.spin(1, 1, 20, up), W.spin(0, 0, 20, up), W.spin(0, -2, 16, up, 0.5, "", 2)
        self.ref = W.combo([(v, "EPH, " + n.replace(".", ",", 1)) for n, v in calc.SHE.items()], up)
        self.eo = W.label("", "title", True)
        return W.column(W.group("Espécies em solução", a, b, ("Elétrons", self.ne), ("Prótons", self.nh), ("pH", self.ph), ("Referência", self.ref)), self.eo,
                        W.label("Ox + n e⁻ + m H⁺ → Red. Energias livres em solução, com estado padrão de 1 mol/L. Com prótons, usa G(H⁺) em água de −270,3 kcal/mol, válido a 298 K.", "muted", True))

    def _r(self):
        try:
            e = calc.reduction_potential(self._number(self.ox), self._number(self.red), int(self.ne.value()), self.ref.currentData(), int(self.nh.value()), self.ph.value(), self.T.value())
            self.eo.setText(f"E = {fmt(e, 3)} V contra o EPH; {fmt(e - 0.241, 3)} V contra o ECS")
        except ValueError as exc:
            self.eo.setText(sentence(exc))

    def _acid(self):
        self.ha, a = self._source("G de HA (Eh)")
        self.a_, b = self._source("G de A⁻ (Eh)")
        self.rh, c = self._source("G do ácido de referência (Eh)")
        self.r_, d = self._source("G da base de referência (Eh)")
        self.pr = W.spin(4.76, -20, 60, lambda _: self._a(), 0.1, "", 2)
        self.pk = W.label("", "title", True)
        return W.column(W.group("Ácido", a, b), W.group("Referência, opcional", c, d, ("pKa experimental", self.pr)), self.pk,
                        W.label("Sem referência, usa G(H⁺) em água de −270,3 kcal/mol; um erro de 1,4 kcal/mol já desloca o pKa em uma unidade. Com um ácido parecido de referência, boa parte do erro se cancela.", "muted", True))

    def _a(self):
        try:
            a, b, t = self._number(self.ha), self._number(self.a_), self.T.value()
            s = f"pKa = {fmt(calc.pka(a, b, t), 2)} (direto)"
            if self.rh.text().strip() and self.r_.text().strip():
                s += f"; {fmt(calc.pka_relative(a, b, self._number(self.rh), self._number(self.r_), self.pr.value(), t), 2)} (por troca de próton)"
            self.pk.setText(s)
        except ValueError as exc:
            self.pk.setText(sentence(exc))

    def _electron(self):
        up = lambda _: self._m()
        self.hab, self.li, self.lo, self.dgo = W.spin(100, 0, 1e5, up, 10, " cm⁻¹", 2), W.spin(0.2, 0, 20, up, 0.05, " eV", 3), W.spin(0.8, 0, 20, up, 0.05, " eV", 3), W.spin(-0.5, -20, 20, up, 0.05, " eV", 3)
        self.r1, self.r2, self.dist = (W.spin(v, 0.1, 500, up, 0.5, " Å", 2) for v in (4, 4, 10))
        self.eop, self.es = W.spin(1.78, 1, 100, up, 0.1, "", 3), W.spin(78.36, 1, 1000, up, 1, "", 2)
        self.mk = W.label("", "title", True)
        return W.column(W.group("Transferência de elétrons", ("Acoplamento |V|", self.hab), ("λ interna", self.li), ("λ externa", self.lo), ("ΔG", self.dgo)), self.mk,
                        W.group("λ externa por duas esferas", ("Raios", W.row(self.r1, self.r2)), ("Distância entre centros", self.dist), ("ε óptico e estático", W.row(self.eop, self.es)), W.row(W.button("Usar esta λ externa", self._outer), None)),
                        W.label("Regime não adiabático e solvente clássico. A λ interna pode vir da janela de bandas com estrutura vibracional.", "muted", True))

    def _outer(self):
        try:
            self.lo.setValue(max(0.0, calc.outer_reorganization(self.r1.value(), self.r2.value(), self.dist.value(), self.eop.value(), self.es.value())))
        except ValueError as exc:
            self.win.notify(sentence(exc))

    def _m(self):
        try:
            lam = self.li.value() + self.lo.value()
            k, b = calc.marcus(self.hab.value(), lam, self.dgo.value(), self.T.value())
            zone = "invertida" if -self.dgo.value() > lam else "normal"
            self.mk.setText(f"k = {sci(k, 2)} s⁻¹; barreira {fmt(b, 3)} eV; região {zone}")
        except ValueError as exc:
            self.mk.setText(sentence(exc))


class DifferenceDialog(Dialog):
    """Densidade deste cálculo menos a de outros documentos na mesma posição: ligação entre fragmentos, ionização ou excitação."""

    def __init__(self, win, view):
        super().__init__(win, "Diferença de densidade", (460, 460))
        self.view = view
        w = view.calc.wavefunction
        self.items = []
        self.list = QListWidget()
        for n, _, c in _names(win):
            o = c.wavefunction
            if o is None or o is w:
                continue
            d = np.linalg.norm(o.coords[:, None] - w.coords, axis=2) * 0.529177
            if d.min(1).max() < 0.05 and (w.numbers[d.argmin(1)] == o.numbers).all():
                i = QListWidgetItem(f"{n} ({len(o.numbers)} átomos)")
                i.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                i.setCheckState(Qt.Unchecked)
                self.list.addItem(i)
                self.items.append((n, o))
        self.iso = W.spin(0.003, 0.00001, 1, None, 0.001, " e/bohr³", 5)
        self.box.addWidget(W.label("Subtrair as densidades de:", None))
        self.box.addWidget(self.list, 1)
        self.box.addWidget(W.group("Superfície", ("Isovalor", self.iso)))
        self.box.addWidget(W.label("Só aparecem os cálculos abertos cujos átomos coincidem com os deste, a menos de 0,05 Å. Para uma ligação, marque os dois fragmentos calculados na geometria do conjunto. Azul: ganho de elétrons; vermelho: perda." if self.items else
                                   "Nenhum outro cálculo aberto tem a função de onda e os átomos nas mesmas posições. Calcule os fragmentos, ou o íon, na geometria deste documento e abra os resultados.", "muted" if self.items else "warn", True))
        self.buttons("Calcular" if self.items else None, self._go)

    def _go(self):
        used = [q for k, q in enumerate(self.items) if self.list.item(k).checkState() == Qt.Checked]
        if not used:
            self.win.notify("Marque ao menos um cálculo para subtrair.")
            return
        w, view, lev = self.view.calc.wavefunction, self.view, self.iso.value()

        def work(k):
            n = len(used) + 1
            v = fields.compute(w, "densidade", None, None, 3.0, lambda f: k.report(f / n), k.is_cancelled)
            for i, (_, o) in enumerate(used, 1):
                v.values -= fields.compute(o, "densidade", like=v, progress=lambda f, i=i: k.report((i + f) / n), cancel=k.is_cancelled).values
            v.quantity, v.comments = "diferença de densidade", ("Diferença de densidade",)
            return v

        def done(v):
            dv = v.voxel
            gain = float(v.values[v.values > 0].sum() * dv)
            net = w.electrons - sum(o.electrons for _, o in used)
            if view is self.win.active:
                self.win.surfaces.current = v
            self.win.surfaces.set_isosurface(view, "diferença", v, lev, (0.16, 0.38, 0.78), (0.86, 0.32, 0.22), 0.6)
            view.show_model()
            self.win.notify(f"Diferença de densidade: {fmt(gain, 3)} e em regiões de ganho; saldo de {fmt(net, 2)} elétrons.")
        self.win.run("Diferença de densidade", work, done)
        self.accept()


