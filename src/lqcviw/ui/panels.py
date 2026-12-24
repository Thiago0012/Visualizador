"""Painéis contextuais de resultados: resumo, geometrias, vibrações, orbitais, superfícies, estados excitados, RMN e populações."""
import logging
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QFileDialog, QMenu, QTableWidgetItem, QWidget, QVBoxLayout

from ..core import elements as el
from ..core.units import ENERGY, EV_CM, HARTREE_EV, HARTREE_KCAL, convert, fmt, sci
from ..science import bader, electrostatics, fields, hirshfeld, irreps, localize, pathmap, qtaim, spectra, spinorbit, thermo
from ..science.molecule import symmetry_number
from ..science.vibrations import displaced, internal_changes, reaction_coordinate, stationary_point
from . import widgets as W
from .pathmap import Curve
from .plot import Plot, Series, number
from .viewer import Surface


class Panel(QWidget):
    key = title = ""

    def __init__(self, win):
        super().__init__()
        self.win, self.view = win, None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.build(v)

    def build(self, layout):
        raise NotImplementedError

    @property
    def calc(self):
        return self.view.calc if self.view else None

    def bind(self, view):
        self.view = view
        self.fill()

    def fill(self):
        pass

    def leave(self):
        """Chamado ao trocar de painel."""

    def plot(self):
        return None

    def chart3d(self, widget):
        """Preenche o mapa tridimensional; falso quando o painel não tem um."""
        return False

    def picked(self, ident):
        """Clique em um ponto do gráfico."""

    def follow(self, k):
        """Marca a geometria ``k`` no gráfico e no mapa, também quando o gráfico ampliado esconde o painel."""
        if self.win.active is self.view and self.win.owner() is self:
            self.win.plot.select(k)
            self.win.map.select((0, k))

    def refresh_plot(self, keep=False):
        self.win.show_plot(self, keep)


def _value(p):
    v = p.value
    if isinstance(v, (bool, str)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if abs(v) < 1e-9:           # zero por simetria, com o ruído da última casa
            return "0"
        return f"{v:.8f}".rstrip("0").rstrip(".").replace(".", ",").replace("-", "−") if abs(v) >= 1e-4 or v == 0 else number(v)
    a = np.asarray(v)
    if a.dtype != object and a.size <= 9 and a.ndim == 1:
        return "(" + "; ".join(fmt(float(q), 4) for q in a) + ")"
    if a.dtype != object and a.shape == (3, 3):
        return "\n".join("(" + "; ".join(fmt(float(q), 3) for q in r) + ")" for r in a)
    return f"matriz {' × '.join(map(str, a.shape))}"


class Summary(Panel):
    key, title = "summary", "Resumo"

    def build(self, v):
        self.head = W.label("", "title", True)
        self.sub = W.label("", "muted", True)
        self.unit = W.combo(list(ENERGY), lambda _: self.fill(), "Eh")
        self.nature = W.label("", "nature", True)
        self.why = W.label("", "muted", True)
        self.see = W.button("Ver o modo imaginário", lambda: self.win.show_panel("vibrations"), "play")
        self.table = W.Table(["Propriedade", "Valor", "Linha"], sort=False, shortest=110)
        self.table.opened.connect(lambda k: self.lines[k][0] and self.view.show_source(*self.lines[k]))
        self.warn = W.label("", "warn", True)
        v.addWidget(W.column(self.head, self.sub, self.nature, self.why, W.row(self.see, None), self.warn, W.row(W.label("Energias em"), self.unit, None), self.table, W.label("Clique duas vezes para ver a linha no arquivo original.", "muted", True)))

    def fill(self):
        c, d = self.calc, self.view.doc
        if c is None:
            return
        f = self.view.frame
        q = self.view.origin
        self.head.setText(c.title)
        self.sub.setText(" · ".join(t for t in (f"{q.program} {q.version}".strip() or q.format, c.level, c.status) if t))
        p = stationary_point(c)
        for w in (self.nature, self.why):
            w.setVisible(p is not None)
        if p is not None:
            W.nature(self.nature, p)
            self.why.setText(p.text)
        self.see.setVisible(c.modes is not None and bool(c.modes.imaginary))
        warn = [*d.warnings, *c.warnings]
        self.warn.setText("\n".join(warn))
        self.warn.setVisible(bool(warn))
        rows, ids = [], []

        def add(n, val, unit="", line=None, file=None):
            rows.append([n, f"{val} {unit}".strip(), str(line) if line else ""])
            ids.append((line, file))
        if f is not None:
            add("Fórmula", f.formula)
            add("Átomos", str(len(f.numbers)))
            add("Massa molar", fmt(float(el.MASSES[f.numbers].sum()), 4), "g/mol")
        add("Carga", "—" if c.charge is None else str(c.charge))
        add("Multiplicidade", "—" if c.multiplicity is None else str(c.multiplicity))
        u = self.unit.currentData()
        for n, p in c.props.items():
            if p.unit == "Eh":
                add(n + (f" ({p.note})" if p.note else ""), f"{convert(p.value, 'Eh', u):.{8 if u == 'Eh' else 4}f}".replace(".", ",").replace("-", "−"), u, p.line, p.file)
            else:
                add(n, _value(p), p.unit, p.line, p.file)
            if p.origin != "arquivo":
                rows[-1][0] += " (derivado)"
        if c.orbitals is not None:
            for b in ((False, True) if c.orbitals.beta is not None else (False,)):
                g = c.orbitals.gap(b)
                if g is not None:
                    add("Gap HOMO–LUMO" + (" β" if b else " α" if c.orbitals.beta is not None else ""), fmt(g * HARTREE_EV, 4), "eV", c.orbitals.line, c.orbitals.file)
        if c.modes is not None and len(c.modes.freqs):
            im = c.modes.imaginary
            add("Frequências imaginárias", str(len(im)), "", c.modes.line, c.modes.file)
            for k in im[:6]:
                add(f"   Modo {k + 1}" + (" (reação)" if k == c.reaction_mode else " (residual)" if k in c.modes.residual else ""), fmt(abs(c.modes.freqs[k]), 2) + "i", "cm⁻¹", c.modes.lines[k] if c.modes.lines else c.modes.line, c.modes.file)
        self.lines = ids
        self.table.fill(rows)

    def plot(self):
        c = self.calc
        if c is None or not c.scf_cycles or not c.scf_cycles[-1] or len(c.scf_cycles[-1]) < 3:
            return None
        s = c.scf_cycles[-1]
        e = np.array([v for _, v in s])
        d = np.abs(np.diff(e))
        return Plot("Convergência do último SCF", "Ciclo", "log₁₀ |ΔE| (Eh)", [Series(np.array([k for k, _ in s[1:]], float), np.log10(np.maximum(d, 1e-14)), ids=[k for k, _ in s[1:]])])


PATHS = {"irc": "Mapa do IRC em três dimensões", "neb": "Mapa do NEB em três dimensões", "scan": "Mapa da varredura em três dimensões", "opt": "Mapa da otimização em três dimensões"}


class Geometries(Panel):
    key, title = "geometries", "Geometrias"

    def build(self, v):
        self.note = W.label("", "muted", True)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV", "Eh"], lambda _: self._unit())
        self.ref = W.combo([("first", "primeira"), ("min", "menor energia"), ("last", "última")], lambda _: self._unit())
        self.table = W.Table(["Nº", "Geometria", "ΔE", "E (Eh)"])
        self.table.picked.connect(lambda k: self.view.go(k))
        self.conv = W.Table(["Critério", "Valor", "Limiar", "Atingido"], sort=False)
        self.conv.setMaximumHeight(170)
        v.addWidget(W.column(self.note, W.row(self.unit, W.label("relativa à"), self.ref), self.table, self.conv))

    def bind(self, view):
        if self.view is not None:
            try:
                self.view.frame_changed.disconnect(self._frame)
            except RuntimeError:
                pass
        view.frame_changed.connect(self._frame)
        super().bind(view)

    def _unit(self):
        self.fill()
        self.refresh_plot(True)

    def energies(self):
        p = self.calc.path
        fr = self.view.frames
        if p is not None and p.energies is not None and len(p.energies) == len(fr):
            return np.asarray(p.energies, float)
        e = np.array([np.nan if f.energy is None else f.energy for f in fr])
        return e

    def relative(self):
        e = self.energies()
        if not np.isfinite(e).any():
            return None
        ok = e[np.isfinite(e)]
        r = {"first": ok[0], "min": ok.min(), "last": ok[-1]}[self.ref.currentData()]
        return (e - r) * ENERGY[self.unit.currentData()]

    def fill(self):
        if self.view is None or not self.view.frames:
            return
        e, r = self.energies(), self.relative()
        u = self.unit.currentData()
        self.table.setHorizontalHeaderItem(2, QTableWidgetItem(f"ΔE ({u})"))
        dig = {"kcal/mol": 3, "kJ/mol": 3, "eV": 4, "Eh": 6}[u]
        n = len(e)
        idx = range(n) if n <= 5000 else np.unique(np.linspace(0, n - 1, 5000).astype(int))
        self.table.fill([[(float(k + 1), 0), self.view.frames[k].label or f"Geometria {k + 1}", (None if r is None else r[k], dig), (e[k], 8)] for k in idx], [int(k) for k in idx])
        p = self.calc.path
        self.note.setText((p.note if p is not None else "") or "")
        self.note.setVisible(bool(self.note.text()))
        self.conv.hide()
        self._frame(self.view.index)

    def _frame(self, k):
        self.follow(k)
        if not self.isVisible():
            return
        self.table.choose(k)
        c = self.calc.convergence
        off = len(self.view.frames) - len(c)
        i = k if 0 <= k < len(c) else None
        row = c[i] if i is not None and off in (0, 1) else None
        self.conv.setVisible(bool(row))
        if row:
            from .panels_data import CRITERIA
            self.conv.fill([[CRITERIA.get(n, n), number(a), number(b), "sim" if ok else "não"] for n, (a, b, ok) in row.items()])

    def plot(self):
        r = self.relative()
        if r is None or len(r) < 2:
            return None
        p = self.calc.path
        x = np.arange(1, len(r) + 1.0) if p is None or p.x is None or len(p.x) != len(r) else np.asarray(p.x, float)
        names = {"irc": "Caminho IRC", "neb": "Caminho NEB", "scan": "Varredura", "opt": "Otimização", "md": "Trajetória", "ensemble": "Ensemble"}
        s = Series(x, r, ids=list(range(len(r))))
        if p is not None and p.kind in ("irc", "neb", "scan"):
            k = int(np.nanargmax(r))
            if 0 < k < len(r) - 1:
                s.marks[k] = number(r[k], 4)
        return Plot(names.get(p.kind, "Energia") if p is not None else "Energia", (p.x_label if p is not None and p.x is not None else "") or "Geometria", f"ΔE ({self.unit.currentData()})", [s])

    def picked(self, k):
        if isinstance(k, tuple):            # do mapa: (caminho, ponto); os caminhos fixados são de outros documentos
            if k[0]:
                self.win.notify("Este caminho é de outro documento: abra-o para percorrer as geometrias dele.")
                return
            k = k[1]
        self.view.show_model()
        self.view.go(k)

    def route(self):
        """O caminho deste documento, para o mapa: (geometrias, energia relativa, marcas, energia em Eh, cálculo), ou None."""
        p, fr, r = self.calc.path, self.view.frames, self.relative()
        if p is None or p.kind not in PATHS or r is None or p.scan and len(p.scan) > 1 or pathmap.reason(fr):
            return None
        n = len(fr)
        top = int(np.nanargmax(r))
        marks = {0: ("início", False), n - 1: ("fim", False)}
        if p.kind == "irc" and p.ts is not None:
            marks[p.ts] = ("TS", True)
        elif p.kind != "opt" and 0 < top < n - 1:
            marks[top] = ("máx.", False)
        return fr, r, [(k, *v) for k, v in sorted(marks.items())], self.energies(), self.calc

    def chart3d(self, m):
        own = self.route()
        if own is None:
            return False
        z, u = own[0][0].numbers, self.unit.currentData()
        others = [(s, q) for s, q in self.win.pinned if len(q[0][0].numbers) == len(z) and (q[0][0].numbers == z).all() and (q[0][0].cell is None) == (own[0][0].cell is None)]
        key = tuple(id(f[0]) for f in [own, *(q for _, q in others)]) + tuple(len(f[0]) for f in [own, *(q for _, q in others)])
        if getattr(m, "source", None) != key:
            m.source, m.placed = key, pathmap.lay([own[0], *(q[0] for _, q in others)])
            m.home()
        pos, share = m.placed
        curves, apart = [], []
        zero = float(np.nanmedian(own[3] - own[1] / ENERGY[u]))             # energia do zero deste gráfico
        for k, (name, slot, (fr, r, marks, e, calc)) in enumerate([(self.view.doc.name, 0, own), *((s.name, s.slot, q) for s, q in others)]):
            if k and not thermo.compatibility([calc, self.calc]):
                r = (e - zero) * ENERGY[u]
            elif k:                         # energias de métodos diferentes não se comparam: cada caminho com o seu zero
                r = (e - e[np.isfinite(e)][0]) * ENERGY[u]
                apart.append(name)
            curves.append(Curve(k, name, slot, pos[k], r, marks, [f"{fr[i].label or f'Geometria {i + 1}'}\nΔE = {number(r[i], 4)} {u}" for i in range(len(fr))]))
        what = "das posições dos átomos na célula" if own[0][0].cell is not None else "das distâncias entre os átomos"
        text = f"O piso mostra {fmt(100 * sum(share), 1 if 0.995 < sum(share) < 0.9995 else 0)}% da variação {what}. Só há traço entre pontos calculados."
        if others:
            text += " A comparação supõe a mesma numeração dos átomos." + (f" {', '.join(apart)}: nível de teoria diferente ou não informado, com energia relativa ao próprio início." if apart else " Energias no mesmo zero.")
        m.set(curves, 0, share, text, PATHS[self.calc.path.kind], f"ΔE ({u})")
        m.select((0, self.view.index))
        return True


class Vibrations(Panel):
    key, title = "vibrations", "Vibrações"

    def build(self, v):
        self.nature = W.label("", "nature", True)
        self.text = W.label("", None, True)
        self.coord = W.label("", None, True)
        self.imag = W.button("Ir ao modo imaginário", self._imaginary)
        self.shift = W.button("Abrir geometrias deslocadas", self._shifted, tip="Duas cópias da estrutura, deslocadas nos dois sentidos do modo selecionado pela amplitude da animação. Servem de partida para otimizar os dois lados de uma sela ou para sair de um modo imaginário indesejado")
        self.limit = W.spin(50, 0, 500, self._limit, 5, " cm⁻¹", 0)
        self.limit.setToolTip("Frequências imaginárias menores que este valor são tratadas como possível ruído numérico e não contam para a ordem da sela")
        self._auto = None
        self.kind = W.combo([("ir", "Infravermelho"), ("raman", "Raman"), ("vcd", "Dicroísmo circular vibracional (VCD)")], lambda _: self.refresh_plot())
        self.scale = W.spin(1.0, 0.5, 1.5, lambda _: self._rescale(), 0.001, decimals=4)
        self.width_ = W.spin(12, 0.5, 200, lambda _: self.refresh_plot(True), 1, " cm⁻¹", 1)
        self.shape = W.combo(list(spectra.PROFILES.items()), lambda _: self.refresh_plot(True))
        self.table = W.Table(["Modo", "ν̃ (cm⁻¹)", "IR (km/mol)", "Raman (Å⁴/u)", "ρ", "VCD (10⁻⁴⁴ esu² cm²)", "μ (u)", "Sim."], tall=14)
        self.table.picked.connect(self._pick)
        self.move = W.Table(["Coordenada", "Átomos", "Valor", "Variação"], shortest=60)
        self.move.picked.connect(lambda ids: self.view.viewer.set_selection(list(ids)))
        self.move.setMaximumHeight(190)
        self.table.opened.connect(lambda k: self.calc.modes.lines and self.view.show_source(self.calc.modes.lines[k], self.calc.modes.file))
        self.play = W.button("Animar", self._play, "play")
        self.play.setCheckable(True)
        self.play.setChecked(True)
        self.arrows = W.arrows(self.win)
        self.amp = W.spin(0.35, 0.05, 2.0, lambda x: setattr(self.view, "amplitude", x), 0.05, " Å", 2)
        self.speed = W.spin(0.8, 0.1, 5, lambda x: setattr(self.view, "speed", x), 0.1, " Hz", 1)
        self.exp = None
        self.exp_btn = W.button("Comparar com experimental…", self._experimental)
        self.export = W.button("Exportar animação…", lambda: self.win.export_animation("vibration"))
        self.thermo = W.button("Termoquímica…", lambda: self.win.show_panel("thermo"))
        self.moves = W.group("O que se move neste modo", self.move,
                             W.label("Maiores variações de distância, ângulo e diedro quando o átomo que mais se move anda 0,05 Å. Descreve o movimento, não a energia.", "muted", True), opened=True)
        v.addWidget(W.column(self.nature, self.text, self.coord, W.row(self.imag, None), W.row(self.play, W.label("Setas"), self.arrows), self.table, self.moves,
                             W.group("Animação", ("Amplitude", self.amp), ("Velocidade", self.speed), W.row(self.export, None), opened=False),
                             W.group("Espectro", ("Tipo", self.kind), ("Fator de escala", self.scale), ("Largura (FWHM)", self.width_), ("Perfil", self.shape), W.row(self.exp_btn, None), opened=True),
                             W.group("Ponto de sela", ("Imaginárias acima de", self.limit), W.row(self.shift, None), opened=False), W.row(self.thermo, None)))

    def bind(self, view):
        if self.view is not view:
            self.exp = None
        super().bind(view)
        m = self.calc.modes if self.calc is not None else None
        if m is not None and m.vectors is not None and m.imaginary and self._auto is not m:
            self._auto = m              # na primeira visita, a sela já mostra o seu modo de reação
            self._imaginary()

    def _imaginary(self):
        """Seleciona a imaginária de maior módulo; de novo, passa às demais."""
        im = self.calc.modes.imaginary
        s = self.table.selected()
        k = im[(im.index(s[0]) + 1) % len(im)] if s and s[0] in im else im[0]
        self.table.choose(k)
        self._pick(k)

    def _limit(self, x):
        if self.calc is not None and self.calc.modes is not None:
            self.calc.modes.limit = x
            self.win.stationary_changed(self.view)
            s = self.table.selected()
            self.fill()
            if s:
                self.table.choose(s[0])

    def _shifted(self):
        s, m = self.table.selected(), self.calc.modes
        k = s[0] if s else m.imaginary[0] if m.imaginary else 0
        f = m.frame or self.calc.frames[-1]
        self.win.new_ensemble(displaced(f, m.vectors[k], self.amp.value()), f"{self.view.doc.stem}, modo {k + 1} deslocado", self.calc, "scan")

    def fill(self):
        m = self.calc.modes
        if m is None:
            return
        irreps.assign(self.calc)
        n = len(m.freqs)

        def col(a, k, d):
            return (None if a is None else a[k], d)
        s = self.scale.value()
        rows = []
        for k in range(n):
            f = m.freqs[k] * s
            rows.append([(k + 1.0, 0), W.NumItem(f, 2, fmt(abs(f), 2) + "i" if f < 0 else None), col(m.ir, k, 2), col(m.raman, k, 2), col(m.depolarization, k, 3), col(m.vcd, k, 3), col(m.reduced_mass, k, 3),
                         m.symmetry[k] if m.symmetry else ""])
            if f < 0:
                W.mark(rows[-1][1], k in m.significant)
        self.table.fill(rows)
        self.table.setColumnHidden(4, m.depolarization is None)
        self.table.setColumnHidden(5, m.vcd is None)
        self.limit.blockSignals(True)
        self.limit.setValue(m.limit)
        self.limit.blockSignals(False)
        p = stationary_point(self.calc)
        W.nature(self.nature, p)
        self.coord.setText("")
        if m.imaginary and m.vectors is not None:
            f = m.frame or self.calc.frames[-1]
            if len(f.numbers) <= 400:
                self.coord.setText(reaction_coordinate(f, m.vectors[m.imaginary[0]], self.view.bonds_for(f))[0])
        self.coord.setVisible(bool(self.coord.text()))
        self.imag.setVisible(bool(m.imaginary) and m.vectors is not None)
        self.imag.setText("Ir ao modo imaginário" if len(m.imaginary) < 2 else f"Percorrer os {len(m.imaginary)} modos imaginários")
        self.shift.setEnabled(m.vectors is not None)
        self.text.setText(p.text + ("" if m.vectors is not None else "\nEste arquivo não traz os vetores de deslocamento: a animação não está disponível."))
        for w in (self.play, self.arrows, self.amp, self.speed, self.export):
            w.setEnabled(m.vectors is not None)
        self.kind.model().item(0).setEnabled(m.ir is not None)
        self.kind.model().item(1).setEnabled(m.raman is not None)
        have = [m.ir is not None, m.raman is not None, m.vcd is not None]
        self.kind.model().item(2).setEnabled(have[2])
        if not have[self.kind.currentIndex()]:
            self.kind.setCurrentIndex(have.index(True) if any(have) else 0)

    def leave(self):
        if self.view is not None:
            self.view.stop_vibration()

    def _pick(self, k):
        self.win.plot.select(k)
        self.view.show_model()
        self.view.start_vibration(k, self.play.isChecked())
        self._motion(k)

    def _motion(self, k):
        m = self.calc.modes
        f = m.frame or self.calc.frames[-1]
        if m.vectors is None or len(f.numbers) > 400:
            self.move.fill([])
            return
        q = internal_changes(f, m.vectors[k], self.view.bonds_for(f))
        rows, ids = [], []
        for kind in ("distância", "ângulo", "diedro"):
            for t, a, v, d in [r for r in q if r[0] == kind][:6]:
                u = " Å" if t == "distância" else "°"
                dig = 3 if t == "distância" else 1
                rows.append([t, "–".join(f"{el.SYMBOLS[f.numbers[i]]}{i + 1}" for i in a), W.NumItem(v, dig, fmt(v, dig) + u), W.NumItem(abs(d), 4, ("+" if d > 0 else "") + fmt(d, dig + 1) + u)])
                ids.append(tuple(a))
        self.move.fill(rows, ids)

    def _restart(self):
        s = self.table.selected()
        if s:
            self._pick(s[0])

    def _play(self):
        if self.play.isChecked():
            self._restart()
        else:
            self.view.vibration.stop()

    def picked(self, k):
        if isinstance(k, int):
            self.table.choose(k)
            self._pick(k)

    def _rescale(self):
        self.fill()
        self.refresh_plot()

    def spectrum(self):
        s = self.scale.value()
        return {"ir": spectra.ir, "raman": spectra.raman, "vcd": spectra.vcd}[self.kind.currentData()](self.calc.modes, s)

    def plot(self):
        sp = self.spectrum() if self.calc is not None and self.calc.modes is not None else None
        if sp is None or not len(sp.x):
            return None
        lim = spectra.limits(sp)
        x = np.linspace(*lim, 3000)
        y = spectra.curve(sp, x, self.width_.value(), self.shape.currentData())
        ser = [Series(sp.x, sp.heights, "Linhas" if self.exp is not None else "", "sticks", 1, sp.ids, [f"Modo {k + 1}: {fmt(v, 1)} cm⁻¹; {fmt(h, 1)}" for k, v, h in zip(sp.ids, sp.x, sp.heights)], 0.45),
               Series(x, y, "Calculado" if self.exp is not None else "", tips=None)]
        if self.exp is not None:
            e = self.exp
            m = (e[:, 0] >= lim[0]) & (e[:, 0] <= lim[1])
            v = e[m, 1] if sp.kind == "vcd" else e[m, 1] - np.min(e[m, 1], initial=np.inf)
            ser.append(Series(e[m, 0], v / (np.abs(v).max(initial=0) or 1) * np.abs(y).max(), "Experimental (normalizado)", slot=2))
        return Plot({"ir": "Espectro de infravermelho", "raman": "Espectro Raman", "vcd": "Dicroísmo circular vibracional"}[sp.kind], sp.x_label, sp.y_label, ser, sp.reverse, lim, zero=True)

    def _experimental(self):
        if self.exp is not None:
            self.exp = None
            self.exp_btn.setText("Comparar com experimental…")
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Espectro experimental", "", "Espectros (*.csv *.txt *.dat *.jdx *.dx *.xy);;Todos (*)")
            if not p:
                return
            try:
                self.exp = spectra.read_experimental(p)
            except (OSError, ValueError) as exc:
                self.win.error("Não foi possível ler o espectro", str(exc))
                return
            self.exp_btn.setText("Remover experimental")
        self.refresh_plot()


class Orbitals(Panel):
    key, title = "orbitals", "Orbitais"

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.basis = W.combo([("canon", "Canônicos"), ("ibo", "Ligações intrínsecas (IBO)"), ("local", "Localizados (Pipek–Mezey)")], lambda _: self._basis())
        self.basis_row = W.row(W.label("Conjunto"), self.basis, stretch=False)
        self.table = W.Table(["Orbital", "Nº", "Ocup.", "E (eV)", "E (Eh)", "Sim."], sort=False)
        self.table.picked.connect(self._pick)
        self.iso = W.spin(0.05, 0.001, 0.5, lambda _: self._level(), 0.005, "", 3)
        self.step = W.combo([(None, "automática"), (0.30, "rascunho"), (0.20, "normal"), (0.12, "alta"), (0.08, "muito alta")], None, None)
        self.pos, self.neg = W.ColorButton((0.16, 0.38, 0.78), "Cor da fase positiva"), W.ColorButton((0.86, 0.32, 0.22), "Cor da fase negativa")
        self.pos.changed.connect(lambda _: self._level())
        self.neg.changed.connect(lambda _: self._level())
        self.alpha = W.spin(60, 5, 100, lambda _: self._level(), 5, " %")
        self.look = W.combo([("sólida", "Superfície"), ("malha", "Malha")], lambda _: self._level())
        self.show_btn = W.button("Mostrar no 3D", self._show, primary=True)
        self.hide_btn = W.button("Ocultar", self._hide)
        self.cube = W.button("Exportar CUBE…", self._cube)
        self.volume, self.shown, self._task = None, None, None
        v.addWidget(W.column(self.info, self.basis_row, self.table, W.row(self.show_btn, self.hide_btn, self.cube, None),
                             W.group("Isosuperfície", ("Isovalor (ua)", self.iso), ("Qualidade", self.step), ("Fases", W.row(self.pos, self.neg, None)), ("Opacidade", self.alpha), ("Aspecto", self.look))))

    def bind(self, view):
        if view is not self.view:
            self.volume = self.shown = None
        super().bind(view)

    def current(self):
        """(orbitais, função de onda, rótulos por spin ou None) do conjunto escolhido."""
        c, loc = self.calc, getattr(self.calc, "_localized", {}).get(self.basis.currentData())
        if loc is not None:
            return loc[1], loc[0], loc[2]
        return c.orbitals, c.wavefunction, None

    def _choose(self, k):
        self.basis.blockSignals(True)
        self.basis.setCurrentIndex(k)
        self.basis.blockSignals(False)

    def _basis(self):
        c, w, view = self.calc, self.calc.wavefunction, self.view
        self.volume = self.shown = None
        self._hide()
        kind = self.basis.currentData()
        if kind != "canon" and kind not in getattr(c, "_localized", {}):
            def done(r):
                c._localized = {**getattr(c, "_localized", {}), kind: r}
                if view is self.view and c is self.calc:
                    self.basis.setCurrentIndex(self.basis.findData(kind))
            self._choose(0)         # volta ao conjunto pedido quando a conta terminar
            self.win.run("Localizando orbitais", lambda k: (localize.ibo if kind == "ibo" else localize.pipek_mezey)(w, k.is_cancelled), done)
            return
        self.fill()
        self.refresh_plot()

    def fill(self):
        self.basis_row.setVisible(self.calc.wavefunction is not None)
        if self.basis.currentData() not in getattr(self.calc, "_localized", {}):
            self._choose(0)
        o, w, names = self.current()
        if o is None:
            return
        if not names:
            irreps.assign(self.calc)
        ok = w is not None
        for b in (self.show_btn, self.hide_btn, self.cube):
            b.setEnabled(ok)
        t = "" if ok else ("Este arquivo só traz as energias. Para desenhar orbitais, abra o Molden ou o FCHK do mesmo cálculo "
                           "(ORCA: orca_2mkl nome -molden; Gaussian: formchk nome.chk). Em GAMESS, Q-Chem, NWChem e Psi4, basta a saída com a base e os coeficientes impressos.")
        if ok and w.convention:
            t = f"Base com {w.nbf} funções; {fmt(w.electrons, 2)} elétrons. Convenção: {w.convention}."
        if names:
            t = "Ocupados localizados: a densidade total não muda. As energias são ⟨φ|F|φ⟩, não autovalores. Os virtuais continuam canônicos."
        self.info.setText(t)
        rows, ids = [], []
        focus = None
        for s in ((0, 1) if o.beta is not None else (0,)):
            e, occ = o.spin(bool(s))
            h = o.homo(bool(s))
            if e is None:
                continue
            sym = o.sym_beta if s else o.sym_alpha
            lo, hi = (0, len(e)) if len(e) <= 400 else (max(0, (h or 0) - 150), min(len(e), (h or 0) + 150))
            for k in range(hi - 1, lo - 1, -1):
                name = "" if h is None else "HOMO" if k == h else "LUMO" if k == h + 1 else f"HOMO−{h - k}" if k < h else f"LUMO+{k - h - 1}"
                if names and names[s][k]:
                    name = names[s][k][:1].upper() + names[s][k][1:]
                elif names:
                    name = "virtual"
                spin = (" β" if s else " α") if o.beta is not None else ""
                rows.append([name + spin, (k + 1.0, 0), (occ[k], 2), (e[k] * HARTREE_EV, 4), (e[k], 6), sym[k] if sym else ""])
                ids.append((s, k))
                if k == h and focus is None:
                    focus = len(rows) - 1
        self.table.fill(rows, ids)
        if focus is not None:
            self._focus = focus
            self._center()
            QTimer.singleShot(0, self.table, self._center)          # na primeira vez a tabela ainda não tem altura

    def _center(self):
        it = self.table.item(self._focus, 0)
        if it is not None:
            self.table.scrollToItem(it, W.Table.PositionAtCenter)

    def _pick(self, ident):
        self.win.plot.select(ident)
        if self.shown is not None and ident != self.shown and self.calc.wavefunction is not None:
            self._show()

    def picked(self, ident):
        self.table.choose(ident)
        self._pick(ident)

    def _show(self):
        sel = self.table.selected()
        if not sel:
            o = self.current()[0]
            sel = [(0, o.homo() or 0)]
            self.table.choose(sel[0])
        ident = sel[0]
        if self._task is not None:
            self._task.cancel()
        w, st, view = self.current()[1], self.step.currentData(), self.view

        def done(vol):
            if view is self.view:
                self.volume, self.shown = vol, ident
                self._level()
                view.show_model()
        self._task = self.win.run(f"Calculando orbital {ident[1] + 1}", lambda k: fields.compute(w, "orbital", ident, st, 3.5, k.report, k.is_cancelled), done)

    def _level(self):
        if self.volume is None:
            return
        self.win.surfaces.set_isosurface(self.view, "orbital", self.volume, self.iso.value(), self.pos.color, self.neg.color, self.alpha.value() / 100, self.look.currentData())

    def _hide(self):
        self.shown = None
        self.view.viewer.surfaces = [s for s in self.view.viewer.surfaces if s.group != "orbital"]
        self.view.viewer.refresh()

    def _cube(self):
        if self.volume is None:
            self.win.notify("Mostre um orbital antes de exportar.")
            return
        self.win.surfaces.export_cube(self.volume, self.view)

    def plot(self):
        o = self.current()[0] if self.calc else None
        if o is None:
            return None
        ser, ticks = [], []
        for s in ((0, 1) if o.beta is not None else (0,)):
            e, occ = o.spin(bool(s))
            if e is None:
                continue
            h = o.homo(bool(s))
            h = 0 if h is None else h
            lo, hi = max(0, h - 11), min(len(e), h + 11)
            ev = e[lo:hi] * HARTREE_EV
            # Degenerados (|ΔE| < 1 meV) lado a lado.
            deg = [[0]]
            for k in range(1, len(ev)):
                deg[-1].append(k) if abs(ev[k] - ev[deg[-1][0]]) < 1e-3 else deg.append([k])
            x, w = np.zeros(len(ev)), 0.38
            for g in deg:
                for j, k in enumerate(g):
                    x[k] = s + (j - (len(g) - 1) / 2) * 0.2
            oc = occ[lo:hi] > 1e-3
            tips = [f"{'β' if s else 'α' if o.beta is not None else 'Orbital'} {lo + k + 1}: {fmt(ev[k], 3)} eV" for k in range(len(ev))]
            for m, name, slot in ((oc, "Ocupados", 0), (~oc, "Virtuais", 1)):
                if m.any():
                    k = np.flatnonzero(m)
                    ser.append(Series(x[k], ev[k], name if s == 0 else "", "levels", slot, [(s, lo + int(i)) for i in k], [tips[i] for i in k], width=0.09 if max(map(len, deg)) > 1 else w * 0.5))
            ticks.append((s, ("β" if s else "α") if o.beta is not None else "Orbitais"))
        # Faixa inicial: valência e primeiros virtuais. O caroço continua acessível pela roda do mouse e na tabela.
        v = np.concatenate([q.y for q in ser])
        ref = [o.spin(bool(s))[0][o.homo(bool(s))] * HARTREE_EV for s in ((0, 1) if o.beta is not None else (0,)) if o.spin(bool(s))[0] is not None and o.homo(bool(s)) is not None]
        near = v[(v > min(ref) - 25) & (v < max(ref) + 25)] if ref else v
        pad = 0.06 * (np.ptp(near) or 1)
        return Plot("Diagrama de níveis", "", "E (eV)", ser, xlim=(-0.6, len(ticks) - 0.4), ylim=(near.min() - pad, near.max() + pad), x_ticks=ticks)


class Surfaces(Panel):
    key, title = "surfaces", "Superfícies"

    def build(self, v):
        self.info = W.label("", "muted", True)
        kinds = [(k, d.title) for k, d in fields.KINDS.items() if k not in ("orbital", "rdg", "lambda2")] + [("nci", "Interações não covalentes (NCI)")]
        self.kind = W.combo(kinds, lambda _: self._defaults())
        self.iso = W.spin(0.02, 0.00001, 50, None, 0.005, "", 5)
        self.step = W.combo([(None, "automática"), (0.30, "rascunho"), (0.20, "normal"), (0.12, "alta"), (0.08, "muito alta")], None, None)
        self.map = W.combo([("", "nenhuma"), ("potencial", "Potencial eletrostático"), ("spin", "Densidade de spin"), ("orbital", "Orbital selecionado")])
        self.range = W.spin(0.05, 0.0001, 10, lambda _: self._recolor(), 0.01, " ua", 4)
        self.cmap = W.combo(list(fields.MAPS), lambda _: self._recolor(), "Arco-íris (vermelho negativo)")
        self.color, self.color2 = W.ColorButton((0.16, 0.38, 0.78)), W.ColorButton((0.86, 0.32, 0.22))
        self.alpha = W.spin(60, 5, 100, lambda _: self._alpha(), 5, " %")
        self.calc_btn = W.button("Calcular", self._compute, primary=True)
        self.list = W.Table(["Superfície", "Isovalor", "Área (Å²)", "Volume (Å³)"], sort=False)
        self.list.setMaximumHeight(150)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.opened.connect(self._toggle)
        self.parts = W.combo([("mol", "cada molécula"), ("sel", "a seleção e o resto")])
        self.dens = W.combo([("wfn", "da função de onda (IGMH)"), ("pro", "dos átomos livres (IGM)")], lambda _: self.dg_iso.setValue(0.005 if self.dens.currentData() == "wfn" else 0.01))
        self.cloud = None
        self.dg_iso = W.spin(0.005, 0.0001, 1, None, 0.001, "", 4)
        self.slice_kind = W.combo([(k, d.title) for k, d in fields.KINDS.items() if k not in ("rdg", "lambda2")])
        self.volumes = {}
        self.current = None
        self.new_group = W.group("Nova superfície", ("Campo", self.kind), ("Isovalor (ua)", self.iso), ("Qualidade", self.step), ("Cores", W.row(self.color, self.color2, None)), ("Opacidade", self.alpha),
                    ("Colorir por", self.map), ("Escala ±", self.range), ("Mapa de cores", self.cmap), W.row(self.calc_btn, None))
        self.topo_group = W.group("Corte e topologia", ("Campo", self.slice_kind), W.row(W.button("Corte 2D pelos 3 átomos", self._slice), None),
                    W.row(W.button("Pontos críticos (QTAIM)", self._qtaim), W.button("Limpar", self._clear_topology), None),
                    W.row(W.button("Diferença de densidade…", self._difference, tip="Subtrai as densidades de fragmentos, do íon ou de outro estado, na mesma geometria"), None),
                    W.row(W.button("Extremos do potencial (σ-hole)", self._extrema, tip="Máximos e mínimos do potencial eletrostático na superfície de densidade 0,001 ua"), None))
        v.addWidget(W.column(
            self.info,
            self.new_group,
            self.list,
            W.row(W.button("Remover", self._remove), W.button("Exportar…", lambda: self.export_cube(self.current, self.view)), W.button("Importar grade…", self._import, tip="Abre um campo de outro programa nesta geometria"), None),
            W.group("Interação entre fragmentos (δg)", ("Fragmentos", self.parts), ("Densidade", self.dens), ("Isovalor (ua)", self.dg_iso), W.row(W.button("Calcular δg", self._igm, tip="Mostra onde dois fragmentos se tocam. Azul: atração forte; verde: dispersão; vermelho: repulsão"), None), opened=True),
            self.topo_group))
        self._defaults()

    def bind(self, view):
        if view is not self.view:
            self.current = None
        super().bind(view)

    def fill(self):
        w, vol = self.calc.wavefunction, self.calc.volume
        t = ""
        if w is None and vol is None:
            t = "Orbitais, densidade e potencial exigem a função de onda (Molden, FCHK, resultado PySCF) ou um arquivo CUBE. A interação entre fragmentos usa só a geometria."
        elif w is None:
            t = "Este documento traz uma grade CUBE: ajuste o isovalor e calcule para exibi-la."
        elif not fields.potential_available():
            t = "O potencial eletrostático requer o PySCF, que não está instalado."
        self.info.setText(t)
        self.info.setVisible(bool(t))
        self.calc_btn.setEnabled(w is not None or vol is not None)
        for g in (self.new_group, self.topo_group):
            g.setVisible(w is not None or vol is not None)
        self.dens.model().item(0).setEnabled(w is not None)
        self.dens.setCurrentIndex(0 if w is not None else 1)
        self._list()
        if vol is not None and w is None and self.current is None:
            self.current = vol
            peak = np.abs(vol.values).max()
            self.iso.setValue({"orbital": 0.05, "densidade": 0.02, "potencial eletrostático": 0.05, "ELF": 0.8}.get(vol.quantity, float(peak) / 10))

    def _defaults(self):
        k = self.kind.currentData()
        nci = k == "nci"
        self.iso.setValue(0.5 if nci else fields.KINDS[k].iso)
        for x in (self.map, self.range, self.color, self.color2):
            x.setEnabled(not nci)

    def _compute(self):
        w, vol, view = self.calc.wavefunction, self.calc.volume, self.view
        kind, lev, st, mp = self.kind.currentData(), self.iso.value(), self.step.currentData(), self.map.currentData()
        if w is None:
            self.current = vol
            self.set_isosurface(view, "cube", vol, lev, self.color.color, self.color2.color, self.alpha.value() / 100)
            return
        if kind == "spin" and not w.unrestricted or mp == "spin" and not w.unrestricted:
            self.win.notify("Camada fechada: a densidade de spin é nula neste cálculo.")
            return
        orb = self.win.orbitals.table.selected()
        wave = self.win.orbitals.current()[1] if self.win.orbitals.view is view else w
        if mp == "orbital" and not orb:
            self.win.notify("Selecione antes um orbital no painel Orbitais.")
            return

        def work(k):
            if kind == "nci":
                s, l2 = fields.nci(w, min(st or 0.15, 0.15), 1.5, 0.05, k.report, k.is_cancelled)
                iso = fields.isosurface(s, lev)
                return s, [("+", iso, None if iso is None else l2.sample(iso[0]))], ("rdg", *fields.scatter(l2.values, s.values, (-0.05, 0.05), (0, 2)), lev)
            q = fields.compute(w, kind, None, st, 3.0 if kind != "potencial" else 4.0, lambda x: k.report(x * (0.7 if mp else 1)), k.is_cancelled)
            out = []
            for sg in ((1, -1) if fields.KINDS[kind].signed else (1,)):
                iso = fields.isosurface(q, sg * lev)
                val = None
                if iso is not None and mp:
                    from ..core.units import BOHR
                    val = fields.potential(w, iso[0].astype(float) / BOHR, k.is_cancelled) if mp == "potencial" else fields.evaluate(wave if mp == "orbital" else w, mp, iso[0], orb[0] if orb else None)
                out.append(("+" if sg > 0 else "−", iso, val))
            return q, out, None

        def done(r):
            q, parts, cloud = r
            if view is not self.view:
                return
            if cloud is not None:
                self._diagram(cloud)
            self.current = q
            name = "NCI (RDG)" if kind == "nci" else fields.KINDS[kind].title
            if all(iso is None for _, iso, _ in parts):
                self.win.notify(f"O isovalor {number(lev)} não é atingido na grade: mínimo {number(float(q.values.min()))}, máximo {number(float(q.values.max()))}.")
                return
            view.viewer.surfaces = [s for s in view.viewer.surfaces if s.group != kind]
            for sg, iso, val in parts:
                if iso is None:
                    continue
                s = Surface(name + (f" {sg}" if len(parts) > 1 else ""), *iso, self.color.color if sg == "+" else self.color2.color, self.alpha.value() / 100, group=kind, level=lev if sg == "+" else -lev)
                s.stats = fields.surface_statistics(q, iso, s.level)
                s.values, s.map = val, ("nci" if kind == "nci" else mp)
                view.viewer.surfaces.append(s)
            if parts[0][2] is not None and kind != "nci":
                m = np.nanmax(np.abs(np.concatenate([p[2] for p in parts if p[2] is not None])))
                self.range.setValue(float(f"{m:.2g}"))
            self._recolor()
            self._list()
            view.show_model()
            if view.viewer._auto:           # quem já ajustou a câmera não a perde
                view.viewer.fit()
        self.win.run("Calculando " + ("NCI" if kind == "nci" else fields.KINDS[kind].title.lower()), work, done)

    def _diagram(self, cloud):
        """Guarda e mostra o diagrama que acompanha a superfície NCI ou δg do documento aberto."""
        self.cloud = (self.calc, *cloud)
        self.refresh_plot()

    def plot(self):
        if self.calc is None or self.cloud is None or self.cloud[0] is not self.calc:
            return None
        _, kind, x, y, lev = self.cloud
        r = np.array([-0.05, 0.05])
        name = "Gradiente reduzido" if kind == "rdg" else "δg entre fragmentos (ua)"
        return Plot("NCI: gradiente reduzido e sinal(λ₂)ρ" if kind == "rdg" else "Interação entre fragmentos: δg e sinal(λ₂)ρ", "sinal(λ₂)ρ (ua)", name,
                    [Series(x, y, "", "points"), Series(r, [lev, lev], "isovalor da superfície", slot=1, dashed=True)], xlim=tuple(r), zero=True)

    def _igm(self):
        from ..core.bonding import molecules
        from ..science import igm
        view, w = self.view, self.calc.wavefunction if self.dens.currentData() == "wfn" else None
        f = view.frame if w is None else self.calc.frames[-1]
        if f is None or f.cell is not None:
            self.win.notify("A interação entre fragmentos vale para moléculas, sem célula periódica.")
            return
        n = len(f.numbers)
        if self.parts.currentData() == "sel":
            s = sorted(i for i in view.viewer.selection if i < n)
            if not 0 < len(s) < n:
                self.win.notify("Selecione no 3D os átomos de um dos fragmentos.")
                return
            parts = [s, [i for i in range(n) if i not in set(s)]]
        else:
            parts = molecules(n, view.bonds_for(f))
            if len(parts) < 2:
                self.win.notify("Há uma só molécula. Selecione os átomos de um fragmento e escolha “a seleção e o resto”.")
                return
        lev, step = self.dg_iso.value(), self.step.currentData()

        def work(k):
            d, l2 = igm.interaction(f, parts, w, step, k.report, k.is_cancelled)
            iso = fields.isosurface(d, lev)
            return d, iso, None if iso is None else l2.sample(iso[0]), ("igm", *fields.scatter(l2.values, d.values, (-0.05, 0.05), (1e-5, max(1e-3, 1.05 * float(d.values.max())))), lev)

        def done(r):
            d, iso, val, cloud = r
            if view is not self.view:
                return
            self._diagram(cloud)
            if iso is None:
                self.win.notify(f"O isovalor não é atingido: o maior δg entre os fragmentos é {number(float(d.values.max()))}.")
                return
            self.current = d
            view.viewer.surfaces = [s for s in view.viewer.surfaces if s.group != "igm"]
            s = Surface("δg entre fragmentos" + (" (IGMH)" if w is not None else " (IGM)"), *iso, (0.2, 0.7, 0.3), 1.0, group="igm", level=lev)
            s.stats, s.values, s.map = fields.surface_statistics(d, iso, lev), val, "nci"
            view.viewer.surfaces.append(s)
            self._recolor()
            self._list()
            view.show_model()
        self.win.run("Interação entre fragmentos", work, done)

    def _recolor(self):
        if self.view is None:
            return
        v, bar = self.view.viewer, None
        for s in v.surfaces:
            val = getattr(s, "values", None)
            if val is None:
                continue
            r, name = (0.04, "Azul–verde–vermelho (NCI)") if s.map == "nci" else (self.range.value(), self.cmap.currentData())
            s.color = fields.colormap(val, -r, r, name)
            if s.map == "nci":
                s.alpha = 1.0
            bar = (fields.MAPS[name], -r, r, {"nci": "sinal(λ₂)ρ (ua)", "potencial": "V (Eh/e)", "spin": "ρ spin", "orbital": "ψ"}[s.map])
        v.colorbar = bar
        v.refresh()

    def _alpha(self):
        if self.view is None:
            return
        for s in self.view.viewer.surfaces:
            if s.group != "orbital" and getattr(s, "map", "") != "nci":
                s.alpha = self.alpha.value() / 100
        self.view.viewer.refresh()

    def set_isosurface(self, view, group, vol, level, c1, c2, alpha, look="sólida"):
        """Isosuperfície de um volume já calculado; as duas fases quando o campo tem sinal."""
        view.viewer.surfaces = [s for s in view.viewer.surfaces if s.group != group]
        made = 0
        for sg, c in ((1, c1), (-1, c2)):
            if sg < 0 and not vol.signed:
                continue
            iso = fields.isosurface(vol, sg * level)
            if iso is None:
                continue
            name = (vol.comments[0] if group == "orbital" and vol.comments else vol.quantity.capitalize()) + (" +" if sg > 0 else " −" if vol.signed else "")
            s = Surface(name, *iso, c, alpha, group=group, level=sg * level, style=look)
            s.stats = fields.surface_statistics(vol, iso, s.level)
            view.viewer.surfaces.append(s)
            made += 1
        if not made:
            self.win.notify(f"O isovalor não é atingido na grade (máximo {number(float(np.abs(vol.values).max()))}).")
        view.viewer.refresh()
        self._list()

    def _list(self):
        if self.view is None:
            return
        s = self.view.viewer.surfaces
        self.list.fill([[("" if g.visible else "(oculta) ") + g.name, (g.level, 4), (getattr(g, "stats", (None,) * 2)[0], 1), (getattr(g, "stats", (None,) * 2)[1], 1)] for g in s])
        self.list.setVisible(bool(s))

    def _toggle(self, k):
        s = self.view.viewer.surfaces[k]
        s.visible = not s.visible
        self.view.viewer.refresh()
        self._list()

    def _menu(self, pos):
        r = self.list.rowAt(pos.y())
        if r < 0:
            return
        s, m = self.view.viewer.surfaces[r], QMenu(self)
        m.addAction("Ocultar" if s.visible else "Mostrar", lambda: self._toggle(r))
        m.addAction("Malha" if s.style == "sólida" else "Sólida", lambda: (setattr(s, "style", "malha" if s.style == "sólida" else "sólida"), self.view.viewer.refresh()))
        m.addAction("Remover", lambda: self._remove(r))
        m.exec(self.list.viewport().mapToGlobal(pos))

    def _remove(self, r=None):
        sel = [r] if r is not None else self.list.selected()
        v = self.view.viewer
        v.surfaces = [s for k, s in enumerate(v.surfaces) if k not in sel] if sel else []
        if not any(getattr(s, "values", None) is not None for s in v.surfaces):
            v.colorbar = None
        v.refresh()
        self._list()

    def export_cube(self, vol, view):
        if vol is None:
            self.win.notify("Calcule ou abra um campo antes de exportar.")
            return
        from ..io.volume import write_cube
        p = self.win.save_name("Exportar CUBE", "campo.cube", "Gaussian CUBE (*.cube)")
        if p:
            f = view.calc.frames[-1] if view.calc.frames else view.frame
            self.win.run("Gravando CUBE", lambda k: write_cube(p, vol, f), lambda _: self.win.notify(f"CUBE gravado em {p}"))

    def _import(self):
        from ..io.volume import read_grid
        p, _ = QFileDialog.getOpenFileName(self, "Importar grade", "", "Grades (*.cube *.cub *.dx *.xsf *CHGCAR* *LOCPOT* *ELFCAR* *PARCHG*);;Todos os arquivos (*)")
        if not p:
            return
        view = self.view

        def done(r):
            (q, f), g = r, view.frame
            if f is not None and (len(f.numbers) != len(g.numbers) or (f.numbers != g.numbers).any() or np.abs(f.coords - g.coords).max() > 0.02):
                self.win.error("Geometrias diferentes", "A grade não corresponde à geometria exibida. Abra o arquivo como um documento próprio.")
                return
            if f is None:       # OpenDX não guarda átomos: ao menos a grade precisa envolver a molécula
                ijk = np.linalg.solve(q.axes.T, (g.coords - q.origin).T).T
                if ((ijk < 0) | (ijk > np.array(q.shape) - 1)).any(1).mean() > 0.5:
                    self.win.error("Grade fora da molécula", "Mais da metade dos átomos fica fora desta grade: ela é de outra estrutura ou de outra orientação.")
                    return
                self.win.notify("OpenDX não guarda os átomos: confira se a grade é desta mesma geometria e orientação.")
            self.current = q
            self.set_isosurface(view, "importado", q, self.iso.value(), self.color.color, self.color2.color, self.alpha.value() / 100)
        from pathlib import Path
        self.win.run("Lendo grade", lambda k: read_grid(Path(p), k.report), done)

    def _slice(self):
        s = self.view.viewer.selection
        src = self.calc.wavefunction or self.calc.volume
        if len(s) != 3 or src is None:
            self.win.notify("Selecione três átomos não colineares para definir o plano.")
            return
        kind, orb = self.slice_kind.currentData(), self.win.orbitals.table.selected()
        if kind == "orbital" and src is self.calc.wavefunction and self.win.orbitals.view is self.view:
            src = self.win.orbitals.current()[1]
        if self.calc.wavefunction is not None and kind == "orbital" and not orb:
            self.win.notify("Selecione antes um orbital no painel Orbitais.")
            return
        if src is self.calc.wavefunction and kind == "spin" and not src.unrestricted:
            self.win.notify("Camada fechada: a densidade de spin é nula neste cálculo.")
            return
        fr = self.view.viewer.frame         # num cristal, os átomos exibidos incluem cópias
        try:
            pl = fields.plane(fr.coords[s])
        except ValueError as exc:
            self.win.notify(str(exc).capitalize())
            return

        def done(z):
            from .dialogs import SliceDialog
            name = fields.KINDS[kind].title if src is self.calc.wavefunction else src.quantity.capitalize()
            SliceDialog(self.win, z, pl, fr, name, self.view).show()
        self.win.run("Calculando corte", lambda k: fields.slice_values(src, pl[4], kind, orb[0] if orb else None), done)

    def _qtaim(self):
        w, view = self.calc.wavefunction, self.view
        if w is None:
            self.win.notify("A análise topológica exige a função de onda.")
            return

        def done(t):
            col = {"BCP": (0.95, 0.55, 0.10, 1), "RCP": (0.90, 0.80, 0.10, 1), "CCP": (0.25, 0.70, 0.30, 1)}
            v = view.viewer
            v.spheres = [(p.position, 0.10, col[p.kind]) for p in t.points if p.kind != "NCP"]
            v.tubes = [(p.path, 0.022, (0.95, 0.55, 0.10, 1)) for p in t.of("BCP") if p.path is not None]
            v.refresh()
            from .dialogs import TopologyDialog
            TopologyDialog(self.win, t, view).show()
        self.win.run("Localizando pontos críticos", lambda k: qtaim.analyse(w, k.report, k.is_cancelled), done)

    def _difference(self):
        if self.calc.wavefunction is None:
            self.win.notify("A diferença de densidade exige a função de onda.")
            return
        from .theory import DifferenceDialog
        DifferenceDialog(self.win, self.view).exec()

    def _extrema(self):
        w, view = self.calc.wavefunction, self.view
        if w is None or not fields.potential_available():
            self.win.notify("Os extremos do potencial exigem a função de onda e o PySCF.")
            return
        f = self.calc.frames[-1]

        def done(r):
            v = view.viewer
            s = Surface("Potencial em ρ = 0,001", *r.mesh, self.color.color, self.alpha.value() / 100, group="extremos", level=0.001)
            s.stats, s.values, s.map = (r.stats["area"], None), r.values, "potencial"
            v.surfaces = [q for q in v.surfaces if q.group not in ("extremos", "densidade")] + [s]
            v.spheres = [(p, 0.10, c) for q, c in ((r.maxima, (0.10, 0.20, 0.75, 1)), (r.minima, (0.80, 0.07, 0.10, 1))) for p, _, _ in q]
            v.notes = [(p, fmt(e * HARTREE_KCAL, 1), None) for q in (r.maxima, r.minima) for p, e, _ in q]
            self.cmap.setCurrentIndex(self.cmap.findText("Arco-íris (vermelho negativo)"))
            self.range.setValue(float(f"{np.abs(r.values).max():.2g}"))
            self._recolor()
            self._list()
            view.show_model()
            if view.viewer._auto:           # quem já ajustou a câmera não a perde
                view.viewer.fit()
            from .dialogs import PotentialDialog
            PotentialDialog(self.win, r, f, view).show()
        self.win.run("Potencial na superfície molecular", lambda k: electrostatics.surface_potential(w, f, progress=k.report, cancel=k.is_cancelled), done)

    def _clear_topology(self):
        v = self.view.viewer
        v.spheres, v.tubes, v.notes, v.planes = [], [], [], []
        v.surfaces = [s for s in v.surfaces if s.group != "extremos"]
        self._recolor()
        self._list()


class Excited(Panel):
    key, title = "excited", "Estados excitados"

    def build(self, v):
        self.kind = W.combo([("uvvis", "UV-Vis"), ("ecd", "Dicroísmo circular (ECD)"), ("xas", "Absorção de raios X (XAS)")], lambda _: self._kind())
        self.axis = W.combo([("nm", "Comprimento de onda (nm)"), ("eV", "Energia (eV)"), ("cm", "Número de onda (cm⁻¹)")], lambda _: self.refresh_plot())
        self.width_ = W.spin(0.33, 0.02, 2, lambda _: self.refresh_plot(True), 0.02, " eV", 3)
        self.shape = W.combo(list(spectra.PROFILES.items()), lambda _: self.refresh_plot(True))
        self.shift = W.spin(0, -3, 3, lambda _: self.refresh_plot(), 0.05, " eV", 3)
        self.table = W.Table(["Estado", "E (eV)", "λ (nm)", "f", "R", "Rótulo"], tall=10)
        self.table.picked.connect(self._state)
        self.parts = W.Table(["De", "Para", "Peso (%)"], tall=7, snug=True)
        self.parts_box = W.group("Excitações deste estado", self.parts, W.label("Orbitais numerados a partir de 1, como em Orbitais. Só aparecem as excitações que o programa imprimiu.", "muted", True), opened=True)
        self.table.opened.connect(lambda _: self.view.show_source(self._t().line, self._t().file))
        self.nto = W.Table(["Par", "Peso (%)"], sort=False, tall=4, snug=True)
        self.nto_box = W.group("Orbitais naturais de transição", self.nto, W.row(W.button("Buraco (de onde sai)", lambda: self._nto(0)), W.button("Partícula (para onde vai)", lambda: self._nto(1)), None),
                               W.label("Descrevem a transição inteira com poucos pares, mesmo quando muitas excitações se misturam.", "muted", True), opened=True)
        self.atoms = W.Table(["Átomo", "Buraco %", "Elétron %", "Ganho %"], tall=6, snug=True)
        self.atoms.picked.connect(lambda a: self.view.viewer.set_selection([a]))
        self.flow, self.moved = W.label("", "", True), W.label("", "muted", True)
        self.flow_box = W.group("Buraco e elétron", self.flow, W.row(W.button("Buraco", lambda: self._density("buraco"), tip="Densidade de onde o elétron sai"), W.button("Elétron", lambda: self._density("elétron"), tip="Densidade para onde o elétron vai"),
                                                                     W.button("Diferença", lambda: self._density("diferença"), tip="Elétron menos buraco: azul onde a densidade aumenta, vermelho onde diminui"), None), self.atoms,
                                W.row(W.button("Transferência a partir da seleção", self._transfer, tip="Selecione no 3D os átomos do fragmento doador"), None), self.moved, opened=True)
        self.state, self.pairs, self._state_of = 0, {}, None
        self.level = W.combo([("", "sem spin–órbita"), ("soc", "com spin–órbita")], lambda _: (self.fill(), self.refresh_plot()))
        self.level_box = W.group("Estados", ("Mostrar", self.level))
        self.mix = W.Table(["Raiz", "Spin", "Ms", "Peso (%)"], tall=5, snug=True)
        self.mix_box = W.group("Composição deste estado", self.mix, W.label("Raízes do cálculo sem spin–órbita; 0 é o estado fundamental.", "muted", True))
        self.cross = W.Table(["Passagem", "|V| (cm⁻¹)", "ΔE (eV)", "k (s⁻¹)"], tall=7, snug=True)
        self.cross.setToolTip("ΔE: energia do estado final menos a do inicial, na geometria do cálculo")
        self.lam = W.spin(0.3, 0.01, 5, lambda _: self._crossings(), 0.05, " eV", 2)
        self.temp = W.spin(298.15, 10, 2000, lambda _: self._crossings(), 10, " K", 2)
        self.cross_box = W.group("Cruzamento entre sistemas", ("Reorganização λ", self.lam), ("Temperatura", self.temp), self.cross,
                                 W.label("|V| vem do arquivo; λ é sua: 0,3 eV é só um ponto de partida. A teoria de Marcus subestima T₁ → S₀, com ΔE muito maior que λ.", "muted", True))
        v.addWidget(W.column(self.level_box, self.table, self.mix_box, self.parts_box, self.flow_box, self.nto_box, self.cross_box, W.group("Espectro", ("Tipo", self.kind), ("Eixo", self.axis), ("Largura (FWHM)", self.width_), ("Perfil", self.shape), ("Deslocamento", self.shift))))

    def _t(self):
        """Estados mostrados: do cálculo, ou depois do acoplamento spin–órbita."""
        t = self.calc.transitions if self.calc else None
        return t.soc if t is not None and t.soc is not None and self.level.currentData() else t

    def _crossings(self):
        t = self.calc.transitions
        name = lambda a, b: f"S{b} → T{a}" if b else f"T{a} → S0"
        rows = spinorbit.crossings(t, self.lam.value(), self.temp.value())
        self.cross.fill([[name(x.triplet, x.singlet), (x.coupling, 2), (None if x.gap is None else x.gap if x.singlet else -x.gap, 3), "—" if x.rate is None else sci(x.rate, 2)] for x in rows])

    def fill(self):
        t = self._t()
        if t is None:
            return
        self.level_box.setVisible(self.calc.transitions.soc is not None)
        self.cross_box.setVisible(bool(self.calc.transitions.couplings))
        if self.calc.transitions.couplings:
            self._crossings()
        self.table.fill([[(k + 1.0, 0), (e / EV_CM, 4), (1e7 / e if e > 0 else None, 1), (None if t.osc is None else t.osc[k], 5), (None if t.rot is None else t.rot[k], 3),
                          t.labels[k] if t.labels else ""] for k, e in enumerate(t.energies)])
        self.parts_box.setVisible(bool(t.parts))
        self._state(0)
        core = t.energies > spectra.CORE
        have = [t.osc is not None and not core.all(), t.rot is not None and not core.all(), t.osc is not None and bool(core.any())]
        for k, ok in enumerate(have):
            self.kind.model().item(k).setEnabled(ok)
        if not have[self.kind.currentIndex()] and any(have):
            self.kind.setCurrentIndex(have.index(True))

    def _kind(self):
        """Raios X pedem linhas mais largas e correções de energia bem maiores que o UV-Vis."""
        x = self.kind.currentData() == "xas"
        self.axis.setEnabled(not x)
        for w, top, step, v in ((self.width_, 10 if x else 2, 0.1 if x else 0.02, 1.0 if x else 0.33), (self.shift, 60 if x else 3, 0.5 if x else 0.05, 0.0)):
            w.blockSignals(True)
            w.setRange(0.02 if w is self.width_ else -top, top)
            w.setSingleStep(step)
            w.setValue(v)
            w.blockSignals(False)
        self.refresh_plot()

    def _state(self, k):
        self.win.plot.select(k)
        t, o = self._t(), self.calc.orbitals
        self.state = k
        m = t.mix[k] if t.mix and k < len(t.mix) else []
        self.mix_box.setVisible(bool(m))
        self.mix.fill([[(float(n), 0), f"{s:g}".replace(".", ","), f"{ms:+g}".replace(".", ",").replace("-", "−"), (100 * w, 1)] for n, s, ms, w in m])
        x = self._excitation()
        self.flow_box.setVisible(x is not None)
        if x is not None:
            self._flow(x)
        w = self._natural()
        self.nto_box.setVisible(w is not None or bool(t.nto and any(t.nto)))
        self.nto.fill([])
        if w is not None:
            pairs = sorted((-float(w.occ[s][2 * i]), s, i) for s in range(len(w.coefs)) for i in range(len(w.coefs[s]) // 2))
            pairs = [q for n, q in enumerate(pairs) if n == 0 or q[0] < -0.02]
            self.nto.fill([[f"{i + 1}" + (f" {'αβ'[s]}" if w.unrestricted else ""), (-100 * p, 1)] for p, s, i in pairs], [(s, i) for _, s, i in pairs])
        if not t.parts or k >= len(t.parts):
            self.parts.fill([])
            return

        def name(s, i):
            two = any(q[0] for p in t.parts for q in p)
            n = f"{i + 1}{'αβ'[s] if two else ''}"
            h = None if o is None else o.homo(bool(s) and o.beta is not None)
            if h is None:
                return n
            return f"{n}  HOMO" + (f"−{h - i}" if i < h else "") if i <= h else f"{n}  LUMO" + (f"+{i - h - 1}" if i > h + 1 else "")
        self.parts.fill([[name(s, i), name(s, a), (100 * w, 1)] for s, i, a, w in sorted(t.parts[k], key=lambda q: -q[3])])

    def _excitation(self):
        """Análise do estado escolhido, quando o arquivo traz os coeficientes com sinal e a função de onda."""
        t, w = self._t(), self.calc.wavefunction
        if w is None or not t.amps or self.state >= len(t.amps) or not t.amps[self.state]:
            return None
        key = (id(t), id(w), self.state)
        if self._state_of is None or self._state_of[0] != key:
            from ..science import excitation
            try:
                self._state_of = key, excitation.analyse(w, t.amps[self.state])
            except ValueError as exc:
                self._state_of = key, None
                self.win.notify(f"Estado {self.state + 1}: {exc}.")
        return self._state_of[1]

    def _natural(self):
        """Pares naturais de transição do estado: do arquivo gravado pelo cálculo ou da análise."""
        t = self._t()
        if t.nto and self.state < len(t.nto) and t.nto[self.state] is not None:
            return self._pairs(t.nto[self.state])
        x = self._excitation()
        return None if x is None else x.pairs

    def _flow(self, x):
        z = self.calc.frames[-1].numbers
        self.moved.setVisible(False)
        self.flow.setText(f"Centróides do buraco e do elétron a {fmt(x.distance, 2)} Å. Em {fmt(100 * x.charge_transfer(), 0)}% da excitação, os dois estão em átomos diferentes. "
                          f"Pares naturais efetivos: {fmt(x.participation, 2)}.")
        self.atoms.fill([[f"{el.SYMBOLS[z[a]]}{a + 1}", (100 * h, 1), (100 * e, 1), (100 * (e - h), 1)] for a, (h, e) in enumerate(zip(x.hole, x.electron))], list(range(len(z))))

    def _transfer(self):
        x, s = self._excitation(), self.view.viewer.selection
        n = len(self.calc.frames[-1].numbers)
        s = [a for a in s if a < n]
        if x is None or not s or len(s) == n:
            self.win.notify("Selecione no 3D os átomos do fragmento de onde o elétron sai.")
            return
        g = np.zeros(n, bool)
        g[s] = True
        o = x.transfer
        go, back = float(o[g][:, ~g].sum()), float(o[~g][:, g].sum())
        self.moved.setText(f"Da seleção para o restante: {fmt(100 * go, 1)}%. Do restante para a seleção: {fmt(100 * back, 1)}%. Local na seleção: {fmt(100 * float(o[g][:, g].sum()), 1)}%; "
                           f"no restante: {fmt(100 * float(o[~g][:, ~g].sum()), 1)}%. Carga transferida: {fmt(go - back, 3)} e.")
        self.moved.setVisible(True)

    def _density(self, what):
        x, view, state = self._excitation(), self.view, self.state
        if x is None:
            return

        def work(k):
            if what != "diferença":
                return fields.compute(x.density[what == "elétron"], "densidade", None, None, 3.5, k.report, k.is_cancelled)
            a = fields.compute(x.density[1], "densidade", None, None, 3.5, lambda v: k.report(v / 2), k.is_cancelled)
            b = fields.compute(x.density[0], "densidade", None, None, 3.5, lambda v: k.report(0.5 + v / 2), k.is_cancelled, like=a)
            a.values = a.values - b.values
            a.quantity, a.comments = "elétron menos buraco", ("Elétron menos buraco",)
            return a

        def done(vol):
            if view is self.view:
                vol.quantity = {"buraco": "buraco", "elétron": "elétron"}.get(what, vol.quantity)
                peak = float(np.abs(vol.values).max())
                self.win.surfaces.set_isosurface(view, "nto", vol, min(0.002, peak / 3), (0.86, 0.32, 0.22) if what == "buraco" else (0.16, 0.38, 0.78), (0.86, 0.32, 0.22), 0.6)
                view.show_model()
        self.win.run(f"Estado {state + 1}: {what}", work, done)

    def _pairs(self, path):
        if path not in self.pairs:
            from ..io.wfn import read_molden
            self.pairs[path] = read_molden(path, lambda _: None).calculations[0].wavefunction
        return self.pairs[path]

    def _nto(self, side):
        view, w = self.view, self._natural()
        if w is None:
            return
        s, i = (self.nto.selected() or [self.nto.ident(0)])[0]

        def done(vol):
            if view is self.view:
                self.win.surfaces.set_isosurface(view, "nto", vol, 0.05, (0.16, 0.38, 0.78), (0.86, 0.32, 0.22), 0.6)
                view.show_model()
        self.win.run(f"Estado {self.state + 1}: {'partícula' if side else 'buraco'}", lambda k: fields.compute(w, "orbital", (s, 2 * i + side), None, 3.5, k.report, k.is_cancelled), done)

    def picked(self, k):
        self.table.choose(k)
        self._state(k)

    def plot(self):
        t = self._t()
        sp = None if t is None else {"uvvis": spectra.uvvis, "ecd": spectra.ecd, "xas": spectra.xas}[self.kind.currentData()](t)
        if sp is None or not len(sp.x):
            return None
        xas = sp.kind == "xas"
        k = 1.0 if xas else EV_CM
        sp.x = sp.x + self.shift.value() * k
        lim, u, label = spectra.limits(sp), "eV" if xas else self.axis.currentData(), sp.x_label
        if xas:
            x = np.linspace(*lim, 3000)
            y, at = spectra.curve(sp, x, self.width_.value(), self.shape.currentData()), sp.x
        else:
            ok = sp.x > 0
            x, at = np.linspace(*lim, 1500), np.where(ok, 1e7 / np.where(ok, sp.x, 1), np.nan)
            if u != "nm":               # mesma curva, calculada em pontos igualmente espaçados em energia
                q = EV_CM if u == "eV" else 1.0
                lim = max(0.0, 1e7 / lim[1] / q), 1e7 / lim[0] / q
                x, at, label = np.linspace(max(lim[0], 1e-6), lim[1], 1500), sp.x / q, self.axis.currentText()
            y = spectra.curve(sp, x if u == "nm" else 1e7 / (x * q), self.width_.value() * EV_CM, self.shape.currentData())
        tips = [f"Estado {k + 1}: {fmt(v, {'nm': 1, 'eV': 3, 'cm': 0}[u])} {'cm⁻¹' if u == 'cm' else u}; {sp.stick_label.lower()} {number(h, 4)}" for k, v, h in zip(sp.ids, at, sp.heights)]
        return Plot({"uvvis": "Espectro UV-Vis simulado", "ecd": "ECD simulado", "xas": "Absorção de raios X simulada"}[sp.kind], label, sp.y_label,
                    [Series(at, sp.heights, "", "sticks", 1, sp.ids, tips, 0.42 if sp.kind == "ecd" else 0.6), Series(x, y)], xlim=lim, zero=True)


class Nmr(Panel):
    key, title = "nmr", "RMN"

    def build(self, v):
        self.element = W.combo([(1, "H")], lambda _: self._element())
        self.ref = W.spin(31.7, -10000, 100000, lambda _: self._changed(), 0.1, " ppm", 2)
        self.width_ = W.spin(0.02, 0.001, 20, lambda _: self.refresh_plot(True), 0.01, " ppm", 3)
        self.avg = W.check("Média nos H de CH₃ (rotação rápida)", True, lambda _: self._changed())
        self.table = W.Table(["Átomo", "σ iso (ppm)", "Anisotropia", "δ (ppm)"], multi=True)
        self.table.picked.connect(lambda k: (self.view.viewer.set_selection(k), self.win.plot.select(k[0])))
        self.tms, self._last = W.label("", "muted", True), None
        v.addWidget(W.column(self.table, W.group("Deslocamento químico", ("Núcleo", self.element), ("σ de referência", self.ref), ("Largura", self.width_), self.avg), self.tms))

    def fill(self):
        p, f = self.calc.shieldings, self.view.frame
        if p is None:
            return
        have = sorted({int(f.numbers[a]) for a, *_ in p.value})
        cur = self.element.currentData()
        self.element.blockSignals(True)
        self.element.clear()
        for z in have:
            self.element.addItem(el.SYMBOLS[z], z)
        k = self.element.findData(cur if cur in have else (1 if 1 in have else have[0]))
        self.element.setCurrentIndex(max(0, k))
        self.element.blockSignals(False)
        if self.calc is not self._last:
            self._last = self.calc
            self._reference()
        self._changed(False)

    def _reference(self):
        z, own = self.element.currentData(), self.calc.references or {}
        self.ref.blockSignals(True)
        self.ref.setValue(own.get(z, {1: 31.7, 6: 184.0}.get(z, 0.0)))
        self.ref.blockSignals(False)
        self.tms.setText("Referência: TMS calculado neste mesmo nível de teoria, junto com a molécula." if z in own else
                         "δ = σ(referência) − σ. Informe a blindagem do TMS (ou outra referência) calculada no mesmo nível de teoria; sem isso, os deslocamentos não têm significado absoluto.")

    def _element(self):
        self._reference()
        self.ref.blockSignals(True)
        self.width_.setValue(0.02 if self.element.currentData() == 1 else 0.5)
        self.ref.blockSignals(False)
        self._changed()

    def spectrum(self):
        f = self.view.frame
        groups = []
        if self.avg.isChecked() and self.element.currentData() == 1:
            near = {}
            for b in self.view.viewer.bonds:
                for i, j in ((b.a, b.b), (b.b, b.a)):
                    if b.kind == "covalent" and f.numbers[i] == 6 and f.numbers[j] == 1:
                        near.setdefault(i, []).append(j)
            groups = [g for g in near.values() if len(g) == 3]
        return spectra.nmr(self.calc.shieldings.value, f.numbers, self.element.currentData(), self.ref.value(), groups)

    def _changed(self, plot=True):
        if self.calc is None or self.calc.shieldings is None:
            return
        sp = self.spectrum()
        d = dict(zip(sp.ids, sp.x))
        z = self.view.frame.numbers
        rows = [(a, s, an) for a, s, an, *_ in self.calc.shieldings.value if a in d]
        self.table.fill([[f"{el.SYMBOLS[z[a]]}{a + 1}", (s, 3), (an, 3), (d[a], 2)] for a, s, an in rows], [a for a, *_ in rows])
        if plot:
            self.refresh_plot()

    def picked(self, a):
        self.table.choose([a])
        self.view.viewer.set_selection([a])

    def plot(self):
        if self.calc is None or self.calc.shieldings is None:
            return None
        sp = self.spectrum()
        if not len(sp.x):
            return None
        lim = spectra.limits(sp)
        x = np.unique(np.concatenate([np.linspace(*lim, 2000), *(p + np.linspace(-3, 3, 41) * self.width_.value() for p in sp.x)]))
        x = x[(x >= lim[0]) & (x <= lim[1])]
        z = self.view.frame.numbers
        y = spectra.curve(sp, x, self.width_.value(), "lorentz")
        return Plot(f"RMN de {el.SYMBOLS[self.element.currentData()]} (só deslocamentos, sem acoplamento)", sp.x_label, "", [
            Series(x, y), Series(sp.x, sp.heights, "", "sticks", 1, sp.ids, [f"{el.SYMBOLS[z[a]]}{a + 1}: {fmt(v, 2)} ppm" for a, v in zip(sp.ids, sp.x)], 0.25)], True, lim, zero=True, hide_y=True)


class Populations(Panel):
    key, title = "charges", "Cargas e ordens de ligação"

    def build(self, v):
        self.scheme = W.combo([], lambda _: self._scheme())
        self.color = W.check("Colorir átomos", False, lambda _: self._apply())
        self.labels = W.check("Rótulos no 3D", True, lambda _: self._apply())
        self.table = W.Table(["Átomo", "Valor"], multi=True)
        self.table.picked.connect(lambda k: self.view.viewer.set_selection(k))
        self.bo = W.combo([], lambda _: self._orders())
        self.bo_labels = W.check("Rótulos no 3D", False, lambda _: self._apply())
        self.min = W.spin(0.10, 0, 3, lambda _: self._orders(), 0.05, "", 2)
        self.orders = W.Table(["Ligação", "Índice", "d (Å)"])
        self.orders.picked.connect(lambda p: self.view.viewer.set_selection(p))
        self.dip = W.check("Vetor dipolo (do negativo ao positivo)", False, lambda _: self._apply())
        self.derive = W.button("Calcular Mulliken, Löwdin, IAO, Mayer e Wiberg", self._derive, tip="A partir da função de onda")
        self.bader = W.button("Calcular cargas de Bader", self._bader, tip="Integra a densidade nas bacias atômicas (QTAIM), a partir da função de onda ou de uma grade de densidade")
        self.hirsh = W.button("Calcular cargas de Hirshfeld", self._hirshfeld, tip="Divide a densidade na proporção dos átomos livres. Varia pouco com a base, ao contrário de Mulliken")
        self.esp = W.combo(list(electrostatics.SCHEMES.items()))
        self.esp_go = W.button("Ajustar", self._esp, tip="Cargas que reproduzem o potencial eletrostático em volta da molécula, a partir da função de onda. RESP segue o protocolo do AMBER, pensado para HF/6-31G(d)")
        self.esp_row = W.row(self.esp, self.esp_go, None)
        self.sum = W.label("", "muted", True)
        self.bo_box = W.group("Ordens de ligação", ("Esquema", self.bo), ("Mínimo", self.min), self.bo_labels)
        v.addWidget(W.column(self.scheme, W.row(self.derive, None), W.row(self.hirsh, None), W.row(self.bader, None), self.esp_row, self.table, self.sum, W.row(self.labels, self.color, None), self.dip,
                             self.bo_box, self.orders))

    def schemes(self):
        c = self.calc
        out = [(("q", k), k) for k in c.charges] + [(("s", k), f"{k} (spin)") for k in c.spins]
        return out

    def fill(self):
        c = self.calc
        for w, items in ((self.scheme, self.schemes()), (self.bo, [(k, k) for k in c.bond_orders])):
            cur = w.currentData()
            w.blockSignals(True)
            w.clear()
            for d, t in items:
                w.addItem(t, d)
            w.setCurrentIndex(max(0, w.findData(cur)))
            w.blockSignals(False)
            w.setEnabled(bool(items))
        for w in (self.bo_box, self.orders):
            w.setVisible(bool(c.bond_orders))
        self.derive.setVisible(c.wavefunction is not None)
        self.hirsh.setVisible(c.wavefunction is not None)
        self.esp_row.setVisible(c.wavefunction is not None and fields.potential_available())
        self.bader.setVisible(c.wavefunction is not None or density_grid(c) is not None)
        self.dip.setEnabled(c.value("Vetor dipolo") is not None or c.wavefunction is not None and not c.charge)
        self._scheme()
        self._orders()

    def leave(self):
        if self.view is not None:
            v = self.view.viewer
            if self.color.isChecked():
                v.colors = v.colorbar = None
                v.refresh()

    def values(self):
        d = self.scheme.currentData()
        if d is None:
            return None
        v = np.asarray((self.calc.charges if d[0] == "q" else self.calc.spins)[d[1]].value, float)
        return v if len(v) == len(self.view.frame.numbers) else None

    def _scheme(self):
        v, z = self.values(), self.view.frame.numbers
        self.table.fill([] if v is None else [[f"{el.SYMBOLS[z[i]]}{i + 1}", (q, 4)] for i, q in enumerate(v)])
        d = self.scheme.currentData()
        note = "" if v is None else (self.calc.charges if d[0] == "q" else self.calc.spins)[d[1]].note
        self.sum.setText("" if v is None else f"Soma: {fmt(float(v.sum()), 4)}" + (f". {note}" if note else ""))
        self._apply()

    def pairs(self):
        k = self.bo.currentData()
        if k is None:
            return []
        n = len(self.view.frame.numbers)
        return sorted(((p, v) for p, v in self.calc.bond_orders[k].value.items() if v >= self.min.value() and max(p) < n), key=lambda t: -t[1])

    def _orders(self):
        x, z = self.view.frame.coords, self.view.frame.numbers
        p = self.pairs()
        self.orders.fill([[f"{el.SYMBOLS[z[a]]}{a + 1}–{el.SYMBOLS[z[b]]}{b + 1}", (v, 3), (float(np.linalg.norm(x[a] - x[b])), 3)] for (a, b), v in p], [k for k, _ in p])
        self._apply()

    def _apply(self):
        if self.view is None or not self.isVisible():
            return
        v, q = self.view.viewer, self.values()
        same = v.frame is not None and len(v.frame.numbers) == len(self.view.frame.numbers)
        v.values = q if same else None
        if self.labels.isChecked() and q is not None:
            v.labels = "propriedade"
        elif v.labels == "propriedade":
            v.labels = ""
        v.colors = v.colorbar = None
        if self.color.isChecked() and q is not None and same:
            m = max(1e-3, float(np.abs(q).max()))
            name = "Azul–branco–vermelho"
            v.colors = fields.colormap(q, -m, m, name)
            v.colorbar = (fields.MAPS[name], -m, m, "carga (e)" if self.scheme.currentData()[0] == "q" else "spin")
        v.bond_labels = [(a, b, fmt(o, 2)) for (a, b), o in self.pairs()] if self.bo_labels.isChecked() and same else []
        v.arrows = [a for a in v.arrows if a[3] != 0.0701]
        if self.dip.isChecked():
            from ..science.molecule import dipole
            vec = dipole(self.calc)
            if vec is not None:
                f = self.view.frame
                m = el.MASSES[f.numbers]
                com = m @ f.coords / m.sum()
                v.arrows.append((com, vec, (0.10, 0.45, 0.62), 0.0701))
        v.refresh()

    def _derive(self):
        w, c, view = self.calc.wavefunction, self.calc, self.view

        def work(_):
            from ..core.model import Property
            n = len(w.numbers)
            may, wib = w.mayer(), w.wiberg_lowdin()
            iu = [(i, j) for i in range(n) for j in range(i + 1, n)]
            q = {"Mulliken": Property(w.mulliken(), "e", None, "derivado"), "Löwdin": Property(w.lowdin(), "e", None, "derivado")}
            o = {"Mayer": Property({p: float(may[p]) for p in iu if may[p] > 0.02}, "", None, "derivado"), "Wiberg (Löwdin)": Property({p: float(wib[p]) for p in iu if wib[p] > 0.02}, "", None, "derivado")}
            s = {}
            if w.unrestricted:
                pop = np.einsum("ij,ji->i", w.dm("spin"), w.overlap())
                s["Mulliken"] = Property(np.bincount(w.atom_of_ao, pop, n), "", None, "derivado")
            try:
                a, b = localize.iao_charges(w)
            except ValueError as exc:           # elemento fora da base mínima: as demais cargas não dependem dela
                logging.getLogger("lqcviw").info("cargas IAO: %s", exc)
            else:
                q["IAO"] = Property(a, "e", None, "derivado")
                if b is not None:
                    s["IAO"] = Property(b, "", None, "derivado")
            return q, o, s

        def done(r):
            c.charges.update(r[0])
            c.bond_orders.update(r[1])
            c.spins.update(r[2])
            if view is self.view:
                self.fill()
        self.win.run("Análise populacional", work, done)

    def _hirshfeld(self):
        c, w, view = self.calc, self.calc.wavefunction, self.view

        def done(r):
            c.charges["Hirshfeld"], s = hirshfeld.properties(r)
            if s is not None:
                c.spins["Hirshfeld"] = s
            if view is self.view:
                self.fill()
                self.scheme.setCurrentIndex(self.scheme.findText("Hirshfeld"))
        self.win.run("Cargas de Hirshfeld", lambda k: hirshfeld.charges(w, progress=k.report, cancel=k.is_cancelled), done)

    def _esp(self):
        c, w, view, k = self.calc, self.calc.wavefunction, self.view, self.esp.currentData()
        f = c.frames[-1]
        q = round(float(w.nuclear.sum() - w.electrons))
        bonds = view.bonds_for(f)

        def done(p):
            name = {"MK": "Merz–Kollman"}.get(k, k)
            c.charges[name] = p
            if view is self.view:
                self.fill()
                self.scheme.setCurrentIndex(self.scheme.findText(name))
        self.win.run(f"Cargas {self.esp.currentText()}", lambda t: electrostatics.fit(w, k, q, f, bonds, t.report, t.is_cancelled), done)

    def _bader(self):
        c, view = self.calc, self.view
        w, vol = c.wavefunction, density_grid(c)
        frame = view.frame

        def done(b):
            from ..core.model import Property
            what = b.charges if b.charges is not None else b.electrons
            key = BADER if b.charges is not None else "Bader: elétrons por átomo"
            note = f"Elétrons integrados: {fmt(b.total, 4)}"
            if abs(b.unassigned) > 5e-3:
                note += f"; {fmt(b.unassigned, 4)} em máximos que não são átomos (atratores não nucleares)"
            c.charges[key] = Property(what, "e", None, "derivado", note + (f". {b.note}" if b.note else ""))
            c.props["Volumes de Bader (ρ > 0,001)"] = Property(b.volumes, "bohr³", None, "derivado")
            if b.spins is not None:
                c.spins[BADER] = Property(b.spins, "", None, "derivado")
            if view is self.view:
                self.fill()
                self.scheme.setCurrentIndex(self.scheme.findText(key))
        if w is not None:
            self.win.run("Integrando as bacias de Bader", lambda k: bader.from_wavefunction(w, progress=k.report, cancel=k.is_cancelled), done)
        elif vol is not None:
            self.win.run("Integrando as bacias de Bader", lambda k: bader.from_grid(vol, frame, k.report, k.is_cancelled), done)


BADER = "Bader (QTAIM)"


def density_grid(calc):
    """Densidade eletrônica total em grade contida no arquivo, ou None."""
    v = calc.volume
    return v if v is not None and v.quantity == "densidade" else None


class Thermo(Panel):
    key, title = "thermo", "Termoquímica"

    def build(self, v):
        self.T = W.spin(298.15, 1, 5000, lambda _: self.fill(), 10, " K", 2)
        self.P = W.spin(1.0, 1e-6, 1e6, lambda _: self.fill(), 1, " atm", 4)
        self.state = W.combo([("gas", "gás ideal, pressão indicada"), ("sol", "1 mol/L")], lambda _: self.fill())
        self.sigma = W.spin(1, 1, 120, lambda _: self.fill())
        self.method = W.combo(list(thermo.METHODS.items()), lambda _: self.fill())
        self.cut = W.spin(100, 1, 500, lambda _: self.fill(), 10, " cm⁻¹", 0)
        self.scale = W.spin(1.0, 0.5, 1.5, lambda _: self.fill(), 0.001, "", 4)
        self.unit = W.combo(["Eh", "kcal/mol", "kJ/mol", "eV"], lambda _: self.fill())
        self.table = W.Table(["Grandeza", "Recalculada", "No arquivo", "Unidade"], sort=False)
        self.note = W.label("", "muted", True)
        v.addWidget(W.column(self.table, W.group("Condições", ("Temperatura", self.T), ("Estado padrão", self.state), ("Pressão", self.P), ("Nº de simetria σ", W.row(self.sigma, W.button("Detectar", self._sigma, tip="Conta as rotações que levam a geometria nela mesma, com tolerância de 0,05 Å"), None)),
                                                 ("Tratamento", self.method), ("Corte ω₀", self.cut), ("Escala de frequências", self.scale), ("Unidade", self.unit)), self.note))

    def _sigma(self):
        c = self.calc
        s = symmetry_number(c.modes.frame or c.frames[-1])
        self.sigma.setValue(s)
        self.win.notify(f"Número de simetria rotacional: {s}")

    def bind(self, view):
        new = view is not self.view
        self.view = view
        c = self.calc
        if new and c is not None:
            for w, k in ((self.T, "Temperatura"), (self.P, "Pressão")):
                if c.value(k):
                    w.blockSignals(True)
                    w.setValue(c.value(k))
                    w.blockSignals(False)
            self.method.setCurrentIndex(1 if view.origin.program.startswith("ORCA") else 0)
        self.fill()

    def fill(self):
        c = self.calc
        if c is None or c.modes is None:
            return
        self.P.setEnabled(self.state.currentData() == "gas")
        self.cut.setEnabled(self.method.currentData() != "rrho")
        f = c.modes.frame or c.frames[-1]
        try:
            t = thermo.ideal_gas(f, c.modes.freqs, c.multiplicity or 1, self.T.value(), self.P.value(), self.sigma.value(), self.method.currentData(), self.cut.value(),
                                 scale=self.scale.value(), concentration=1.0 if self.state.currentData() == "sol" else None)
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        u, e = self.unit.currentData(), c.energy
        k, d = ENERGY[u], 6 if self.unit.currentData() == "Eh" else 3

        def file(n):
            v = c.value(n)
            return (None if v is None else v * k, d)
        rows = [["Energia eletrônica", (None if e is None else e * k, d), file("Energia eletrônica"), u], ["Ponto zero", (t.zpe * k, d), file("Energia de ponto zero"), u]]
        for n, corr, key in (("U", t.e_therm, "Energia interna U"), ("H", t.h_corr, "Entalpia H"), ("G", t.g_corr, "Energia livre G")):
            v = c.value(key)
            rows.append([f"Correção para {n}", (corr * k, d), (None if v is None or e is None else (v - e) * k, d), u])
            rows.append([n, (None if e is None else (e + corr) * k, d), file(key), u])
        for n, v in (("S translacional", t.s_trans), ("S rotacional", t.s_rot), ("S vibracional", t.s_vib), ("S eletrônica", t.s_elec), ("S total", t.s)):
            rows.append([n, (v, 3), "", "J/(mol K)"])
        self.table.fill(rows)
        txt = f"{thermo.METHODS[t.method]}, {t.note}, σ = {t.sigma}, massas isotópicas. Nível: {c.level or 'não identificado'}."
        if t.skipped:
            txt += f" {t.skipped} frequência(s) imaginária(s) excluída(s) das somas."
            nu = min(c.modes.freqs)
            if c.is_ts:
                txt += f" Transmissão de Wigner para {fmt(abs(nu), 0)}i cm⁻¹: κ = {fmt(thermo.wigner(nu, t.temperature), 3)}."
        self.note.setText(txt + " Compare energias livres só entre cálculos no mesmo nível, temperatura e estado padrão.")
