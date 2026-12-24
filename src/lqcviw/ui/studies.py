"""Janelas de estudo: cinética, microcinética e material suplementar."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem, QPlainTextEdit, QScrollArea, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from ..core.units import ENERGY, fmt, sci
from ..science import kinetics, microkinetics, supporting, thermo
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series, number


class KineticsDialog(Dialog):
    """Constantes de velocidade: de uma barreira digitada ou dos cálculos abertos, com túnel, Arrhenius e efeito isotópico."""

    def __init__(self, win):
        super().__init__(win, "Cinética", (1000, 660))
        self.setModal(False)
        self.dg = W.spin(20, 0, 500, lambda _: self._simple(), 0.5, "", 3)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV"], lambda _: (self._simple(), self._calc()))
        self.T = W.spin(298.15, 1, 5000, lambda _: (self._simple(), self._calc()), 10, " K", 2)
        self.nu = W.spin(0, 0, 5000, lambda _: self._simple(), 50, "i cm⁻¹", 0)
        self.nu.setSpecialValueText("sem túnel")
        self.quick = W.label("", None, True)
        items = [(v, c) for v in win.views() for c in v.doc.calculations if c.energy is not None and c.frames and (c.modes is not None or len(c.frames[-1].numbers) == 1)]
        self.items = items
        names = [(k, f"{v.doc.name}: {c.title}") for k, (v, c) in enumerate(items)]
        ts = [n for n in names if items[n[0]][1].is_ts]
        rest = [(None, "nenhum")] + [n for n in names if not items[n[0]][1].is_ts]
        self.ts = W.combo(ts or [(None, "nenhuma sela aberta")], lambda _: self._calc())
        self.r = [W.combo(rest, lambda _: self._calc()) for _ in range(2)]
        self.p = [W.combo(rest, lambda _: self._calc()) for _ in range(2)]
        if ts:
            self._guess(rest)
        self.tunnel = W.combo(list(kinetics.TUNNEL.items()), lambda _: self._calc(), "eckart" if self.p[0].currentData() is not None else "wigner")
        self.method = W.combo(list(thermo.METHODS.items()), lambda _: self._calc())
        self.scale = W.spin(1.0, 0.5, 1.5, lambda _: self._calc(), 0.001, "", 4)
        self.sym = W.check("Dividir pela simetria (σ da geometria)", True, lambda _: self._calc(), "Usa o número de simetria rotacional detectado em cada espécie. Enantiômeros do estado de transição não são contados")
        self.t0, self.t1 = W.spin(250, 1, 5000, lambda _: self._calc(), 10, " K", 0), W.spin(500, 2, 5000, lambda _: self._calc(), 10, " K", 0)
        self.iso = W.combo(list(kinetics.ISOTOPES), lambda _: self._calc())
        self.atoms = {k: W.line("átomos, ex.: 3", lambda _: self._calc()) for k in ("r0", "r1", "ts", "p0", "p1")}
        self.head, self.warn = W.label("", "title", True), W.label("", "warn", True)
        self.table = W.Table(["T (K)", "ΔG‡", "κ", "k"], tall=8)
        self.plot = PlotWidget()
        cond = W.group("Condições", ("Temperatura", self.T), ("Unidade", self.unit))
        a = W.column(W.group("Espécies", ("Reagente 1", self.r[0]), ("Reagente 2", self.r[1]), ("Estado de transição", self.ts), ("Produto 1", self.p[0]), ("Produto 2", self.p[1])),
                     W.group("Tratamento", ("Túnel", self.tunnel), ("Termoquímica", self.method), ("Escala de frequências", self.scale), self.sym, ("Gráfico", W.row(self.t0, self.t1))),
                     W.group("Efeito isotópico", ("Isótopo", self.iso), ("No reagente 1", self.atoms["r0"]), ("No reagente 2", self.atoms["r1"]), ("No estado de transição", self.atoms["ts"]), ("No produto 1", self.atoms["p0"]), ("No produto 2", self.atoms["p1"]),
                             W.label("Número dos átomos trocados em cada estrutura, separados por vírgula.", "muted", True), opened=False), margins=(0, 8, 8, 0))
        b = W.column(W.group("Barreira", ("ΔG‡", self.dg), ("Frequência imaginária (Wigner)", self.nu)), self.quick,
                     W.label("k = κ (k_B T/h) exp(−ΔG‡/RT). Para reações bimoleculares, k está em L mol⁻¹ s⁻¹ somente se ΔG‡ foi referida a 1 mol/L.", "muted", True), margins=(0, 8, 8, 0))
        self.tabs = QTabWidget()
        for w, t in ((a, "Dos cálculos abertos"), (b, "Barreira digitada")):
            q = QScrollArea(widgetResizable=True)
            q.setWidget(w)
            self.tabs.addTab(q, t)
        self.tabs.setCurrentIndex(0 if ts and len(rest) > 1 else 1)
        left, right = W.column(cond, margins=(0, 0, 8, 0), stretch=False), QWidget()
        left.layout().addWidget(self.tabs, 1)
        v = QVBoxLayout(right)
        v.setContentsMargins(8, 0, 0, 0)
        for w, n in ((self.head, 0), (self.warn, 0), (self.plot, 3), (self.table, 2), (W.row(W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot)), None), 0)):
            v.addWidget(w, n)
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(right)
        s.setSizes([430, 570])
        self.box.addWidget(s, 1)
        self.buttons(None)
        self._ready = True
        self._simple()
        self._calc()

    def _guess(self, rest):
        """Reagente e produto iniciais: mínimos abertos com a mesma fórmula do estado de transição, do menos para o mais estável."""
        f = self.items[self.ts.currentData()][1].frames[-1].formula
        same = [k for k, _ in rest[1:] if self.items[k][1].frames[-1].formula == f]
        for w, k in zip((self.r[0], self.p[0]), same):
            w.setCurrentIndex(w.findData(k))

    def _simple(self):
        if not hasattr(self, "_ready"):
            return
        g = self.dg.value() / ENERGY[self.unit.currentData()]
        k = thermo.wigner(self.nu.value(), self.T.value()) if self.nu.value() else 1.0
        r = thermo.eyring(g, self.T.value(), k)
        self.quick.setText(f"k = {number(r, 4)} s⁻¹\nMeia-vida: {number(np.log(2) / r if r > 0 else float("inf"), 4)} s" + (f"\nκ = {fmt(k, 3)}" + (", acima de 2: fora da validade de Wigner" if k > 2 else "") if k != 1 else ""))

    def _labels(self, key):
        t = self.atoms[key].text().replace(";", ",").replace(" ", ",")
        try:
            return sorted({int(p) - 1 for p in t.split(",") if p})
        except ValueError:
            raise ValueError("os átomos trocados devem ser números separados por vírgula") from None

    def _calc(self):
        if not hasattr(self, "_ready"):
            return
        try:
            self._rates()
        except ValueError as exc:
            t = str(exc)
            self.head.setText("")
            self.warn.setText("")
            self.table.fill([])
            self.plot.set_plot(Plot(note=t[:1].upper() + t[1:] + "."))

    def _rates(self):
        if self.ts.currentData() is None:
            raise ValueError("abra um estado de transição com frequências para calcular a constante a partir dos arquivos")
        keys = {"r0": self.r[0], "r1": self.r[1], "p0": self.p[0], "p1": self.p[1]}
        used = {k: self.items[w.currentData()][1] for k, w in keys.items() if w.currentData() is not None}
        rk, pk = [k for k in ("r0", "r1") if k in used], [k for k in ("p0", "p1") if k in used]
        if not rk:
            raise ValueError("escolha ao menos um reagente")
        sym = self.sym.isChecked()
        sp = {k: kinetics.Species.of(c, symmetry=sym) for k, c in used.items()}
        c_ts = self.items[self.ts.currentData()][1]
        ts = kinetics.Species.of(c_ts, symmetry=sym)
        R_, P_ = [sp[k] for k in rk], [sp[k] for k in pk]
        kind, scale, method, u = self.tunnel.currentData(), self.scale.value(), self.method.currentData(), self.unit.currentData()
        one = lambda t, q=kind: kinetics.rate(R_, ts, t, P_, q, scale, method)
        now = one(self.T.value())
        t0, t1 = sorted((self.t0.value(), self.t1.value()))
        T = np.linspace(t0, max(t1, t0 + 10), 26)
        curve = [one(t) for t in T]
        unit = "s⁻¹" if len(R_) == 1 else "L mol⁻¹ s⁻¹"
        e = ENERGY[u]
        self.table.setHorizontalHeaderLabels(["T (K)", f"ΔG‡ ({u})", "κ", f"k ({unit})"])
        self.table.fill([[(q.temperature, 1), (q.dg * e, 3), (q.kappa, 3), W.NumItem(q.k, 4, sci(q.k, 3))] for q in curve])
        ea, la, r2 = kinetics.arrhenius(T, [q.k for q in curve])
        lines = [f"k({fmt(self.T.value(), 2)} K) = {sci(now.k, 3)} {unit}",
                 f"ΔG‡ = {fmt(now.dg * e, 2)} {u}; ΔH‡ = {fmt(now.dh * e, 2)} {u}; ΔS‡ = {fmt(now.ds, 1)} J/(mol K); κ = {fmt(now.kappa, 3)}",
                 f"Arrhenius ({fmt(T[0], 0)} a {fmt(T[-1], 0)} K): Ea = {fmt(ea * e, 2)} {u}; A = {sci(np.exp(la), 2)} {unit}; R² = {fmt(r2, 4)}"]
        if len(R_) == 1:
            lines.append(f"Meia-vida: {sci(np.log(2) / now.k, 2)} s")
        ser = [Series(1000 / T, np.log10([q.k for q in curve]), dict(kinetics.TUNNEL)[kind].capitalize() if kind != "none" else "Sem túnel", tips=[f"{fmt(q.temperature, 1)} K: k = {sci(q.k, 2)} {unit}" for q in curve])]
        if kind != "none":
            ser.append(Series(1000 / T, np.log10([one(t, "none").k for t in T]), "Sem túnel", dashed=True, slot=1))
        warn = thermo.compatibility([*used.values(), c_ts])
        if kind == "wigner" and now.kappa > 2:
            warn.append("κ de Wigner acima de 2 está fora da validade; prefira Eckart")
        if not c_ts.is_ts:
            warn.append("a estrutura escolhida não é uma sela de primeira ordem")
        if sym and any(s.sigma > 1 for s in [*R_, ts]):
            lines.append("σ: " + ", ".join(f"{n} {s.sigma}" for n, s in [(f"reagente {k + 1}", s) for k, s in enumerate(R_)] + [("TS", ts)]))
        if self.atoms["ts"].text().strip():
            ids = [self._labels(k) for k in (*rk, "ts", *pk)]
            z, m = kinetics.ISOTOPES[self.iso.currentData()]
            for s, a in zip([*R_, ts, *P_], ids):
                if any(0 <= i < len(s.frame.numbers) and s.frame.numbers[i] != z for i in a):
                    raise ValueError(f"o isótopo {self.iso.currentText()} não corresponde ao elemento dos átomos indicados em {s.name}")
            if kind != "eckart" and not any(ids[len(rk) + 1:]):
                ids, P2 = ids[:len(rk) + 1], []
            else:
                P2 = P_
            v, tun = kinetics.isotope_effect(R_, ts, ids, m, self.T.value(), P2, kind, scale)
            lines.insert(1, f"Efeito isotópico cinético, {self.iso.currentText()}: k(leve)/k(pesado) = {fmt(v, 3)}" + (f", dos quais {fmt(tun, 3)} vêm do túnel" if kind != "none" else ""))
        self.head.setText(lines[0])
        self.warn.setText("\n".join(lines[1:]) + ("\nAtenção: " + "; ".join(warn) + "." if warn else ""))
        self.warn.setProperty("role", "warn" if warn else "")
        self.warn.style().unpolish(self.warn)
        self.warn.style().polish(self.warn)
        self.plot.set_plot(Plot("Gráfico de Arrhenius", "1000/T (K⁻¹)", f"log₁₀ k ({unit})", ser))


class MicrokineticsDialog(Dialog):
    """Concentrações ao longo do tempo a partir de etapas elementares com ΔG‡ e ΔG."""

    HINT = "# equação ; ΔG‡ ; ΔG da etapa\nA + B = I ; 18,0 ; 2,0\nI = P ; 20,0 ; -12,0"

    def __init__(self, win, steps=None, start=None, note=""):
        super().__init__(win, "Microcinética", (1000, 640))
        self.setModal(False)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV"], self._unit)
        self._last = "kcal/mol"
        self.text = QPlainTextEdit(microkinetics.write(steps, ENERGY["kcal/mol"]) if steps else self.HINT)
        self.text.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; padding: 4px;")
        self.text.setMinimumHeight(150)
        first = microkinetics.species(steps)[:1] if steps else []
        self.start = W.line("A = 0,1; B = 0,1", text="; ".join(f"{n} = 0,1" for n in start or first) if steps else "A = 0,1; B = 0,1")
        self.fixed = W.line("ex.: H2O")
        self.T = W.spin(298.15, 1, 5000, None, 10, " K", 2)
        self.end, self.tunit = W.spin(0, 0, 1e15, None, 1, "", 3), W.combo([(1.0, "s"), (60.0, "min"), (3600.0, "h"), (86400.0, "d"), (1e-3, "ms"), (1e-6, "µs")])
        self.end.setSpecialValueText("automático")
        self.cap = W.check("Limitar etapas bimoleculares pela difusão", True, None, "Teto de 10¹⁰ L mol⁻¹ s⁻¹ nas constantes de segunda ordem, sem mudar o equilíbrio")
        self.log = W.check("Tempo em escala logarítmica", True, lambda _: self._draw())
        self.table = W.Table(["Espécie", "Final (mol/L)", "Máximo (mol/L)", "Meia-vida (s)"], tall=5)
        self.rates = W.Table(["Etapa", "k direta", "k inversa"], sort=False, tall=4)
        self.plot, self.warn = PlotWidget(), W.label("", "warn", True)
        self.warn.setText(note)
        self.note, self.result = note, None
        left = W.column(W.group("Etapas elementares", self.text, W.label("Uma por linha: equação; ΔG‡; ΔG da etapa, com estado padrão de 1 mol/L.", "muted", True), ("Unidade", self.unit)),
                        W.group("Condições", ("Iniciais (mol/L)", self.start), ("Concentração constante", self.fixed), ("Temperatura", self.T), ("Tempo final", W.row(self.end, self.tunit)), self.cap),
                        W.row(W.button("Simular", self._run, primary=True), None), self.rates, margins=(0, 0, 8, 0))
        q = QScrollArea(widgetResizable=True)
        q.setWidget(left)
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(8, 0, 0, 0)
        for w, n in ((self.warn, 0), (self.plot, 3), (self.table, 2), (W.row(self.log, None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)):
            v.addWidget(w, n)
        s = QSplitter()
        s.addWidget(q)
        s.addWidget(right)
        s.setSizes([430, 570])
        self.box.addWidget(s, 1)
        self.buttons(None)
        self._run()

    def _unit(self, _):
        """Converte os números já escritos para a nova unidade; um texto incompleto fica como está."""
        old, self._last = self._last, self.unit.currentData()
        try:
            self.text.setPlainText(microkinetics.write(microkinetics.parse(self.text.toPlainText(), ENERGY[old]), ENERGY[self._last]))
        except ValueError:
            pass

    def _run(self):
        try:
            steps = microkinetics.parse(self.text.toPlainText(), ENERGY[self.unit.currentData()])
            names = microkinetics.species(steps)
            start = microkinetics.concentrations(self.start.text(), names)
            fixed = [t.strip() for t in self.fixed.text().replace(";", ",").split(",") if t.strip()]
            for t in fixed:
                if t not in names:
                    raise ValueError(f"'{t}' não aparece nas etapas")
            end = self.end.value() * self.tunit.currentData()
            t, cap = self.T.value(), self.cap.isChecked()
            r = microkinetics.simulate(steps, start, t, end, fixed, cap) if end else microkinetics.settle(steps, start, t, fixed, cap)
        except ValueError as exc:
            t = str(exc)
            self.result = None
            self.table.fill([])
            self.rates.fill([])
            self.warn.setText("")
            self.plot.set_plot(Plot(note=t[:1].upper() + t[1:] + "."))
            return
        self.result = r
        half = [microkinetics.half_life(r, n) for n in r.names]
        self.table.fill([[n, W.NumItem(r.conc[-1, i], 4, sci(r.conc[-1, i], 2)), W.NumItem(r.conc[:, i].max(), 4, sci(r.conc[:, i].max(), 2)), None if half[i] is None else W.NumItem(half[i], 4, sci(half[i], 2))] for i, n in enumerate(r.names)])
        self.rates.fill([[s.label, W.NumItem(a, 4, sci(a, 2)), W.NumItem(b, 4, sci(b, 2))] for s, (a, b) in zip(steps, r.k)])
        self.warn.setText("\n".join(t for t in (self.note, *dict.fromkeys(r.notes)) if t))
        self._draw()

    def _draw(self):
        r = self.result
        if r is None:
            return
        log = self.log.isChecked()
        f, u = next(((f, u) for f, u in ((86400.0, "d"), (3600.0, "h"), (60.0, "min"), (1.0, "s"), (1e-3, "ms"), (1e-6, "µs")) if r.times[-1] >= 2 * f), (1e-9, "ns"))
        if log:
            c, x = r.conc[1:], np.log10(r.times[1:])
        else:
            x = np.linspace(0, r.times[-1], 400)
            c = np.column_stack([np.interp(x, r.times, r.conc[:, i]) for i in range(len(r.names))])
            x = x / f
        top = np.argsort(-r.conc.max(0))[:8]
        self.plot.set_plot(Plot("Concentrações", "log₁₀ t (s)" if log else f"Tempo ({u})", "Concentração (mol/L)", [Series(x, c[:, i], r.names[i], slot=int(n)) for n, i in enumerate(sorted(top))], zero=True))


class SupportingDialog(Dialog):
    """Material suplementar a partir dos cálculos abertos, com energias compostas quando há um nível alto na mesma geometria."""

    def __init__(self, win):
        super().__init__(win, "Material suplementar", (1040, 680))
        self.setModal(False)
        items = []
        for v in win.views():
            for c in v.doc.calculations:
                if v.session is None and c.energy is not None and c.frames:
                    generic = v.doc.stem in ("calc", "resultado")
                    name = v.doc.path.parent.name if generic and v.doc.path is not None else v.doc.stem
                    items.append((name + (f", {c.title}" if len(v.doc.calculations) > 1 else ""), f"{v.doc.origin(c).program} {v.doc.origin(c).version}".strip(), c))
        self.entries = supporting.pair(items)
        up = lambda _: self._draw()
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.blockSignals(True)
        for k, e in enumerate(self.entries):
            i = QListWidgetItem(e.name)
            i.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsEditable | Qt.ItemIsDragEnabled)
            i.setCheckState(Qt.Checked if k < 40 else Qt.Unchecked)
            i.setData(Qt.UserRole, k)
            i.setToolTip(f"{e.calc.level or 'nível não identificado'}" + (f"\nEnergia: {e.single.level}" if e.single is not None else ""))
            self.list.addItem(i)
        self.list.blockSignals(False)
        self.list.itemChanged.connect(up)
        self.list.model().rowsMoved.connect(lambda *_: self._draw())
        self.lang = W.combo([("en", "inglês"), ("pt", "português")], up)
        self.T = W.spin(298.15, 1, 5000, up, 10, " K", 2)
        self.method = W.combo(list(thermo.METHODS.items()), up)
        self.cut = W.spin(100, 1, 500, up, 10, " cm⁻¹", 0)
        self.scale = W.spin(1.0, 0.5, 1.5, up, 0.001, "", 4)
        self.std = W.combo([(False, "gás a 1 atm"), (True, "solução, 1 mol/L")], up)
        self.sym = W.check("Dividir pela simetria (σ da geometria)", True, up)
        self.freq = W.check("Listar todas as frequências", True, up)
        n = sum(e.single is not None for e in self.entries)
        info = f"{n} energia(s) de nível alto combinada(s) com a geometria correspondente." if n else "Para energias compostas, abra também o cálculo de energia de nível alto feito na mesma geometria."
        self.view = QTextBrowser()
        left = W.column(W.label("Espécies: arraste para ordenar e clique duas vezes para renomear. A primeira marcada é a referência das energias relativas.", "muted", True), self.list, W.label(info, "muted", True),
                        W.group("Termoquímica", ("Temperatura", self.T), ("Método", self.method), ("Corte", self.cut), ("Escala de frequências", self.scale), ("Estado padrão", self.std), self.sym),
                        W.group("Documento", ("Idioma", self.lang), self.freq), margins=(0, 0, 8, 0))
        left.setMaximumWidth(400)
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(self.view)
        s.setStretchFactor(1, 1)
        self.box.addWidget(s, 1)
        from PySide6.QtWidgets import QDialogButtonBox
        b = self.buttons(None)
        for t, f in (("Exportar documento…", self._save), ("Exportar estruturas (XYZ)…", self._xyz)):
            b.addButton(t, QDialogButtonBox.ActionRole).clicked.connect(f)
        self._draw()

    def chosen(self):
        out = []
        for i in (self.list.item(k) for k in range(self.list.count())):
            if i.checkState() == Qt.Checked:
                e = self.entries[i.data(Qt.UserRole)]
                e.name = i.text().strip() or e.name
                out.append(e)
        return out

    def _draw(self):
        e = self.chosen()
        self.cut.setEnabled(self.method.currentData() != "rrho")
        self.text = ""
        if not e:
            self.view.setPlainText("Abra cálculos com energia e marque ao menos um." if not self.entries else "Marque ao menos uma espécie.")
            return
        bar = self.view.verticalScrollBar().value()
        try:
            self.text = supporting.html(e, self.lang.currentData(), self.T.value(), self.method.currentData(), self.cut.value(), self.scale.value(), self.std.currentData(), self.sym.isChecked(), 0, self.freq.isChecked())
        except ValueError as exc:
            self.view.setPlainText(str(exc))
            return
        self.view.setHtml(self.text)
        self.view.verticalScrollBar().setValue(bar)

    def _save(self):
        if not self.text:
            self.win.notify("Marque ao menos uma espécie antes de exportar.")
            return
        p = self.win.save_name("Exportar documento", "material_suplementar.odt", "Documento ODT, abre no Word e no LibreOffice (*.odt);;PDF (*.pdf);;HTML (*.html)")
        if p:
            self.write(p)
            self.win.notify(f"Documento gravado em {p}")

    def write(self, path):
        from pathlib import Path

        from PySide6.QtGui import QPageSize, QPdfWriter, QTextDocument, QTextDocumentWriter

        from ..io.writers import atomic_write
        ext = Path(path).suffix.lower()
        if ext == ".html":
            atomic_write(path, self.text)
            return
        d = QTextDocument()
        d.setDefaultFont(self.view.font())
        d.setHtml(self.text)
        if ext == ".pdf":
            w = QPdfWriter(str(path))
            w.setPageSize(QPageSize(QPageSize.A4))
            w.setTitle("LQCViw")
            d.print_(w)
        elif not QTextDocumentWriter(str(path), b"odf").write(d):
            self.win.error("Documento não gravado", f"Não foi possível gravar {path}")

    def _xyz(self):
        e = self.chosen()
        p = e and self.win.save_name("Exportar estruturas", "estruturas.xyz", "XYZ (*.xyz)")
        if p:
            from ..io.writers import atomic_write
            atomic_write(p, supporting.xyz(e))
            self.win.notify(f"{len(e)} estruturas gravadas em {p}")
