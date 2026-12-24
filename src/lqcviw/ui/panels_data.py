"""Painéis de leitura aprofundada: diagnóstico do cálculo, tabelas do arquivo, densidade de estados e mapa de energia."""
import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QTimer
from PySide6.QtGui import QGuiApplication

from ..core import elements as el
from ..core.units import ENERGY, HARTREE_EV, fmt
from ..io import report as rp
from ..science import dos, dynamics, landscape
from . import widgets as W
from .i18n import t as tr
from .panels import Panel
from .pathmap import Sheet
from .plot import HeatMap, Plot, Series, number

CRITERIA = {"Energy change": "Variação da energia", "RMS gradient": "Gradiente RMS", "MAX gradient": "Gradiente máximo", "RMS step": "Passo RMS", "MAX step": "Passo máximo", "Maximum Force": "Força máxima", "RMS Force": "Força RMS",
            "RMS     Force": "Força RMS", "Maximum Displacement": "Deslocamento máximo", "RMS Displacement": "Deslocamento RMS"}
SIGN = {rp.ERROR: "Erro", rp.WARN: "Aviso", rp.INFO: "Nota"}


class Diagnosis(Panel):
    """O que aconteceu no cálculo: erros com explicação, convergência, tempos, entrada e sumário do arquivo."""
    key, title = "report", "Diagnóstico"

    def build(self, v):
        self.head = W.label("", "title", True)
        self.sub = W.label("", "muted", True)
        self.table = W.Table(["", "Ocorrência", "Linha"], sort=False)
        self.table.picked.connect(self._detail)
        self.table.opened.connect(lambda k: self._line(self.rep.messages[k].line))
        self.detail = W.label("", None, True)
        self.what = W.combo([("crit", "Critérios de otimização"), ("scf", "Energia do SCF"), ("cycles", "Ciclos de SCF por passo"), ("time", "Tempo por etapa")], lambda _: self.refresh_plot())
        self.find = W.line("Filtrar seções", lambda _: self._outline())
        self.toc = W.Table(["Seção do arquivo", "Linha"], sort=False)
        self.toc.picked.connect(self._line)
        self.follow = W.check("Acompanhar o arquivo enquanto o cálculo roda", False, self._follow, "Recarrega quando o arquivo cresce")
        self.input = W.button("Copiar entrada", self._copy)
        self.rep = rp.Report()
        self.watch = QFileSystemWatcher(self)
        self.wait = QTimer(self, singleShot=True, interval=1500)
        self.watch.fileChanged.connect(lambda _: self.wait.start())
        self.wait.timeout.connect(self._changed)
        self.toc.setMinimumHeight(150)
        v.addWidget(W.column(self.head, self.sub, self.table, self.detail, W.row(W.label("Gráfico"), self.what), self.find, self.toc, W.row(self.follow, None), W.row(self.input, None)))

    def fill(self):
        d = self.view.origin
        if d.report is None and d.path is not None and d.text and d.path.is_file() and d.path.stat().st_size > 20_000_000:
            self.head.setText("Lendo o arquivo…")
            view = self.view
            self.win.run(f"Diagnóstico de {d.name}", lambda _: rp.attach(d), lambda _: view is self.view and (self._show(), self.refresh_plot()))
            return
        rp.attach(d)
        self._show()

    def _show(self):
        r = self.rep = self.view.origin.report
        c = self.calc
        n = {s: sum(m.severity == s for m in r.messages) for s in SIGN}
        self.head.setText("O cálculo falhou" if n[rp.ERROR] else "Concluído com avisos" if n[rp.WARN] and c.status == "concluído" else "Há avisos" if n[rp.WARN] else
                          "Concluído sem problemas" if c.status == "concluído" else "Nenhum problema reconhecido")
        self.head.setProperty("role", "bad" if n[rp.ERROR] else "title")
        self.head.style().polish(self.head)
        t = [f"Tempo de parede: {rp.duration(r.wall)}" if r.wall is not None else "", f"CPU: {rp.duration(r.cpu)}" if r.cpu is not None else "", f"{r.cores} núcleo(s)" if r.cores else "", f"memória: {r.memory}" if r.memory else ""]
        self.sub.setText(" · ".join(q for q in t if q))
        self.sub.setVisible(bool(self.sub.text()))
        self.table.fill([[SIGN[m.severity], m.title, str(m.line or "")] for m in r.messages], list(range(len(r.messages))))
        self.table.setVisible(bool(r.messages))
        self.table.setMinimumHeight(0)
        self.table.setFixedHeight(32 + 24 * min(6, len(r.messages)))
        self.detail.setText("")
        self.detail.setVisible(False)
        if r.messages:
            self.table.choose(0)
            self._detail(0)
        ok = {"crit": bool(c.convergence), "scf": bool(c.scf_cycles and max(map(len, c.scf_cycles)) > 2), "cycles": len(c.scf_cycles) > 1, "time": bool(r.timings)}
        for i, k in enumerate(ok):
            self.what.model().item(i).setEnabled(ok[k])
        if not ok[self.what.currentData()]:
            self.what.blockSignals(True)
            self.what.setCurrentIndex(next((i for i, k in enumerate(ok) if ok[k]), 0))
            self.what.blockSignals(False)
        self.what.setEnabled(any(ok.values()))
        self.input.setEnabled(bool(r.input))
        on = self.view.origin.path is not None and self.view.origin.path.is_file()
        self.follow.setEnabled(on)
        self.follow.blockSignals(True)
        self.follow.setChecked(on and str(self.view.origin.path) in self.watch.files())
        self.follow.blockSignals(False)
        self._outline()

    def _outline(self):
        t = self.find.text().lower()
        s = [q for q in self.rep.sections if t in q[0].lower()][:3000]
        self.toc.fill([[a, str(b)] for a, b in s], [b for _, b in s])
        self.toc.setVisible(bool(self.rep.sections))
        self.find.setVisible(bool(self.rep.sections))

    def _detail(self, k):
        m = self.rep.messages[k]
        self.detail.setText(m.detail or "Sem mais informações no arquivo.")
        self.detail.setVisible(True)

    def _line(self, n):
        if n:
            self.view.show_source(n)

    def _copy(self):
        QGuiApplication.clipboard().setText(self.rep.input)
        self.win.notify("Entrada do cálculo copiada.")

    def _follow(self, on):
        f = str(self.view.origin.path)
        (self.watch.addPath if on else self.watch.removePath)(f)
        self.win.notify("O documento será recarregado quando o arquivo mudar." if on else "Acompanhamento desligado.")

    def _changed(self):
        """O arquivo cresceu: recarrega os documentos acompanhados, sem mudar o documento ativo."""
        for v in self.win.views():
            if any(str(p) in self.watch.files() for p in v.doc.sources()):
                self.win.reload(v)

    def picked(self, k):
        if self.what.currentData() == "crit" and 0 <= k < len(self.view.frames):
            self.view.show_model()
            self.view.go(k)
        elif self.what.currentData() == "time":
            self._line(self.rep.timings[k][2])

    def plot(self):
        c = self.calc
        if c is None:
            return None
        k = self.what.currentData()
        if k == "crit" and c.convergence:
            names = list(dict.fromkeys(n for r in c.convergence for n in r))[:7]
            x = np.arange(1, len(c.convergence) + 1.0)
            ser = []
            for j, n in enumerate(names):
                y, tips = np.full(len(x), np.nan), []
                for i, r in enumerate(c.convergence):
                    q = r.get(n)
                    if q and q[0] is not None and q[1]:
                        y[i] = np.log10(max(abs(q[0] / q[1]), 1e-6))
                    tips.append(f"Passo {i + 1}, {CRITERIA.get(n, n).lower()}: {number(q[0], 4)} (limiar {number(q[1], 4)})" if q else "")
                ser.append(Series(x, y, CRITERIA.get(n, n), slot=j, ids=list(range(len(x))), tips=tips))
            ser.append(Series(np.array([1.0, len(x) + 1e-9]), np.zeros(2), "Limiar", muted=True, dashed=True))
            return Plot("Convergência da otimização", "Passo", "log₁₀ (valor / limiar)", ser)
        if k == "scf" and c.scf_cycles:
            s = c.scf_cycles[-1]
            if len(s) < 3:
                return None
            e = np.array([v for _, v in s])
            return Plot("Convergência do último SCF", "Ciclo", "log₁₀ |ΔE| (Eh)", [Series(np.array([q for q, _ in s[1:]], float), np.log10(np.maximum(np.abs(np.diff(e)), 1e-14)))])
        if k == "cycles" and len(c.scf_cycles) > 1:
            n = np.array([len(s) for s in c.scf_cycles], float)
            return Plot("Ciclos de SCF em cada passo", "Passo", "Ciclos", [Series(np.arange(1, len(n) + 1.0), n, kind="bars", width=0.42)], zero=True)
        if k == "time" and self.rep.timings:
            t = self.rep.timings[:12]
            top = t[0][1]
            div, u = (3600, "h") if top > 7200 else (60, "min") if top > 180 else (1, "s")
            return Plot("Tempo por etapa", "", f"Tempo ({u})", [Series(np.arange(len(t)) + 0.0, np.array([v / div for _, v, _ in t]), kind="bars", width=0.4, ids=list(range(len(t))), tips=[f"{n}: {rp.duration(v)}" for n, v, _ in t])],
                        zero=True, x_ticks=[(i, n if len(n) < 22 else n[:20] + "…") for i, (n, *_) in enumerate(t)])
        return None


class FileTables(Panel):
    """Tabelas do arquivo que ligam números a átomos: NBO, acoplamentos, RPE, coordenadas internas, componentes de energia."""
    key, title = "tables", "Tabelas do arquivo"

    def build(self, v):
        self.kind = W.combo([], lambda _: self._table())
        self.kind.setMinimumContentsLength(22)
        self.note = W.label("", "muted", True)
        self.find = W.line("Filtrar linhas", lambda _: self._table())
        self.sel = W.check("Só átomos selecionados no 3D", False, lambda _: self._table())
        self.holder = W.column(margins=(0, 0, 0, 0), stretch=False)
        self.table = None
        v.addWidget(W.column(self.kind, self.note, self.find, self.sel, self.holder, W.row(W.button("Exportar CSV…", self._csv), W.button("Ver no arquivo", self._source), None), stretch=False))

    def fill(self):
        rp.attach(self.view.origin)
        t = self.view.origin.report.tables
        old = self.kind.currentData()
        self.kind.blockSignals(True)
        self.kind.clear()
        for x in t:
            self.kind.addItem(f"{x.title} ({len(x.rows)})", x.key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(old)))
        self.kind.blockSignals(False)
        self._table()

    def current(self):
        return next((t for t in self.view.origin.report.tables if t.key == self.kind.currentData()), None) if self.view else None

    def _table(self):
        t = self.current()
        if self.table is not None:
            self.table.hide()
            self.table.deleteLater()
            self.table = None
        if t is None:
            return
        self.note.setText(t.note)
        self.note.setVisible(bool(t.note))
        has = any(t.atoms)
        self.sel.setVisible(has)
        q, chosen = self.find.text().lower(), set(self.view.chosen()) if has and self.sel.isChecked() else None
        k = [i for i, r in enumerate(t.rows) if (not q or q in " ".join(map(str, r)).lower()) and (chosen is None or chosen & set(t.atoms[i]))]
        dig = {}
        for c in range(len(t.headers)):
            v = [abs(t.rows[i][c]) for i in k if isinstance(t.rows[i][c], float)]
            dig[c] = 6 if t.key == "energia" else 2 if v and max(v) >= 100 else 3 if v and max(v) >= 1 else 4
        w = self.table = W.Table(t.headers, multi=True)
        w.fill([[(x, dig[c]) if isinstance(x, float) else (float(x), 0) if isinstance(x, int) else x for c, x in enumerate(t.rows[i])] for i in k], k)
        w.setMinimumHeight(320)
        w.picked.connect(self._pick)
        w.opened.connect(lambda i: self.view.show_source(t.lines[i]))
        self.holder.layout().addWidget(w, 1)
        self.refresh_plot()

    def plot(self):
        t = self.current()
        if t is None or not t.bars:
            return None
        v = np.array([b for _, b in t.bars])
        return Plot(t.title, "", "Energia (kcal/mol)", [Series(np.arange(len(v)) + 0.0, v, kind="bars", width=0.36, tips=[f"{n}: {fmt(b, 2)} kcal/mol" for n, b in t.bars], marks={i: fmt(b, 1) for i, b in enumerate(v)})],
                    zero=True, ylim=(1.4 * min(0.0, v.min()), 1.3 * max(0.0, v.max())), x_ticks=[(i, n) for i, (n, _) in enumerate(t.bars)])

    def _pick(self, rows):
        t = self.current()
        n = len(self.view.viewer.frame.numbers) if self.view.viewer.frame is not None else 0
        ids = [a for a in dict.fromkeys(a for i in rows for a in t.atoms[i]) if 0 <= a < n]
        if ids and not self.sel.isChecked():
            self.view.viewer.set_selection(ids)

    def _source(self):
        s = self.table.selected() if self.table else []
        t = self.current()
        if t:
            self.view.show_source(t.lines[s[0]] if s else t.lines[0])

    def _csv(self):
        t = self.current()
        p = t and self.win.save_name("Exportar tabela", f"{t.key}.csv", "CSV (*.csv)")
        if p:
            from ..io.writers import atomic_write
            atomic_write(p, "\ufeff" + t.csv())
            self.win.notify(f"Tabela gravada em {p}")


class States(Panel):
    """DOS, PDOS e OPDOS a partir das energias e, quando há função de onda, dos coeficientes."""
    key, title = "dos", "Densidade de estados"
    _shown = None

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.by = W.combo([("element", "Por elemento"), ("shell", "Por elemento e camada"), ("selection", "Seleção e restante"), ("atom", "Átomos selecionados"), ("overlap", "Sobreposição (OPDOS)"), ("total", "Somente total")], lambda _: self.refresh_plot())
        self._want = "element"          # a escolha da pessoa: volta quando o arquivo seguinte permite projetar
        self.by.activated.connect(lambda _: setattr(self, "_want", self.by.currentData()))
        self.method = W.combo([("lowdin", "Löwdin"), ("mulliken", "Mulliken")], lambda _: self._recompute())
        self.fwhm = W.spin(0.5, 0.02, 5, lambda _: self.refresh_plot(True), 0.05, " eV", 2)
        self.shape = W.combo([("gauss", "Gaussiana"), ("lorentz", "Lorentziana")], lambda _: self.refresh_plot(True))
        self.zero = W.combo([("abs", "absoluta"), ("homo", "relativa ao HOMO"), ("mid", "relativa ao meio do gap")], lambda _: self.refresh_plot())
        self.lo, self.hi = W.spin(-25, -1000, 500, lambda _: self.refresh_plot(), 1, " eV", 1), W.spin(10, -500, 1000, lambda _: self.refresh_plot(), 1, " eV", 1)
        self.levels = W.check("Marcar os níveis", True, lambda _: self.refresh_plot(True))
        self.table = W.Table(["Átomo", "Camada", "Contribuição (%)"])
        self.table.picked.connect(lambda a: self.view.viewer.set_selection([a]))
        self.orb = W.label("", "title", True)
        self._cache = {}
        v.addWidget(W.column(self.info, W.group("Projeção", ("Dividir", self.by), ("Partição", self.method)), W.group("Curva", ("Largura (FWHM)", self.fwhm), ("Perfil", self.shape), ("Energia", self.zero), ("De", self.lo), ("Até", self.hi), self.levels),
                             self.orb, self.table))

    def _recompute(self):
        self.refresh_plot(True)
        self._composition()

    def bind(self, view):
        if self.view is not None:
            try:
                self.view.viewer.selection_changed.disconnect(self._selected)
            except (RuntimeError, TypeError):
                pass
        view.viewer.selection_changed.connect(self._selected)
        super().bind(view)

    def _selected(self):
        if self.isVisible() and self.by.currentData() in ("selection", "atom", "overlap"):
            self.refresh_plot(True)

    def _choose(self):
        """Projeção pedida, ou só o total quando este arquivo não a permite."""
        k = self.by.findData(self._want)
        self.by.blockSignals(True)
        self.by.setCurrentIndex(k if self.by.model().item(k).isEnabled() else self.by.count() - 1)
        self.by.blockSignals(False)

    def _file(self):
        """DOS escrita pelo próprio programa (VASP e Quantum ESPRESSO)."""
        d = self.calc.dos
        where = {"Quantum ESPRESSO": "nos orbitais atômicos do pseudopotencial: a soma fica abaixo da total nos estados vazios altos.", "VASP": "nas esferas PAW de cada átomo: a soma das projeções fica abaixo da total.",
                 "Elk": "nas esferas muffin-tin de cada átomo: a soma das projeções fica abaixo da total.", "CP2K": "nos orbitais da base, por espécie."}.get(self.view.origin.program, "por átomo.")
        self.info.setText("DOS do arquivo, projetada " + where if d.partial else "DOS total do arquivo. Para a projetada, " + ("rode o projwfc.x e deixe os arquivos pdos na mesma pasta." if self.view.origin.program == "Quantum ESPRESSO" else "rode o VASP com LORBIT = 10 ou 11."))
        for i in range(self.by.count()):
            self.by.model().item(i).setEnabled(self.by.itemData(i) == "total" or bool(d.partial) and self.by.itemData(i) != "overlap")
        self._choose()
        self.zero.setItemText(1, "relativa ao nível de Fermi")
        self.zero.model().item(1).setEnabled(d.fermi is not None)
        self.zero.model().item(2).setEnabled(False)
        if d is not self._shown:
            self._shown = d
            self.zero.blockSignals(True)
            self.zero.setCurrentIndex(0 if d.fermi is None else 1)
            self.zero.blockSignals(False)
        for w in (self.method, self.fwhm, self.shape, self.levels):
            w.setEnabled(False)
        self.table.setVisible(False)
        self.orb.setText("" if d.fermi is None else f"Nível de Fermi: {fmt(d.fermi, 4)} eV")

    def _file_plot(self):
        d, f = self.calc.dos, self.view.frame
        ref = d.fermi if d.fermi is not None and self.zero.currentData() != "abs" else 0.0
        lo, hi = sorted((self.lo.value(), self.hi.value()))
        x = d.energies - ref
        m = (x >= lo) & (x <= hi)
        if m.sum() < 2:
            return Plot("Nenhum estado nesta faixa de energia", "E (eV)", "", [])
        two, by = len(d.total) == 2, self.by.currentData()
        sel, ser = set(self.view.chosen()), []
        for s in range(len(d.total)):
            sg, tag = (-1 if s else 1), (" β" if s else " α") if two else ""
            ser.append(Series(x[m], sg * d.total[s][m], "Total" + tag, muted=True))
            g = {}
            for (a, l), v in d.partial.items():
                if by == "total" or by == "atom" and a not in sel or a >= len(f.numbers):
                    continue
                sy = el.SYMBOLS[f.numbers[a]]
                n = {"element": sy, "shell": f"{sy} {l}", "atom": f"{sy}{a + 1}", "selection": "Seleção" if a in sel else "Restante"}[by]
                g[n] = g.get(n, 0) + v[s]
            rank = sorted(g.items(), key=lambda t: -np.trapezoid(t[1], d.energies)) if len(g) > 7 else list(g.items())
            for j, (n, v) in enumerate(rank[:7]):
                ser.append(Series(x[m], sg * v[m], n + tag if len(g) < 4 else n if s == 0 else "", slot=j, dashed=bool(s)))
        return Plot("Densidade de estados" + (" (α acima, β abaixo)" if two else ""), "E − E(Fermi) (eV)" if d.fermi is not None and self.zero.currentData() != "abs" else "E (eV)", "DOS (estados/eV)", ser, xlim=(lo, hi), zero=True)

    def fill(self):
        if self.calc.orbitals is None:
            if self.calc.dos is not None:
                self._file()
            return
        self.zero.setItemText(1, "relativa ao HOMO")
        for i in (1, 2):
            self.zero.model().item(i).setEnabled(True)
        for q in (self.fwhm, self.shape, self.levels):
            q.setEnabled(True)
        w = self.calc.wavefunction
        self.info.setText("Níveis moleculares discretos alargados por uma função de linha. Clique em um nível para ver a composição do orbital." if w is not None else
                          "Este arquivo só traz as energias: a DOS total está disponível. Para projetar por átomo ou camada, abra o Molden ou o FCHK do mesmo cálculo.")
        for i in range(self.by.count() - 1):
            self.by.model().item(i).setEnabled(w is not None)
        self._choose()
        o = self.calc.orbitals
        if w is not None and any(len(c) < len(q) for c, q in zip(w.coefs, (o.alpha, o.beta)) if q is not None):
            self.info.setText(self.info.text() + f" O arquivo só traz os coeficientes de {min(len(c) for c in w.coefs)} dos {len(o.alpha)} orbitais: acima deles a projeção fica vazia, embora a DOS total continue.")
        self.method.setEnabled(w is not None)
        self.table.setVisible(w is not None)
        self.mo = None
        self._composition()

    def _composition(self):
        w = self.calc.wavefunction
        if w is None:
            self.orb.setText("")
            return
        s, k = self.mo or (0, self.calc.orbitals.homo() or 0)
        name = f"orbital {k + 1}" + (f" {'αβ'[s]}" if w.unrestricted else "")
        if k >= len(w.coefs[s]):
            self.orb.setText(f"O arquivo não traz os coeficientes do {name}")
            self.table.fill([])
            return
        self.orb.setText(f"Composição do {name} ({fmt(w.energies[s][k] * HARTREE_EV, 3)} eV)")
        q = dos.composition(w, s, k, self.method.currentData())
        self.table.fill([[f"{el.SYMBOLS[w.numbers[a]]}{a + 1}", l, (100 * v, 1)] for a, l, v in q], [a for a, *_ in q])

    def picked(self, ident):
        self.mo = ident
        self._composition()

    def _weights(self, spin):
        w, m = self.calc.wavefunction, self.method.currentData()
        key = (id(w), spin, m)
        if key not in self._cache:
            if len(self._cache) > 6:
                self._cache.clear()
            self._cache[key] = (w, dos.ao_contributions(w, spin, m))
        return self._cache[key][1]

    def plot(self):
        c = self.calc
        o = c.orbitals if c else None
        if o is None:
            return self._file_plot() if c is not None and c.dos is not None else None
        w, by = c.wavefunction, self.by.currentData()
        h = o.homo()
        ref = 0.0 if h is None or self.zero.currentData() == "abs" else o.alpha[h] if self.zero.currentData() == "homo" or h + 1 >= len(o.alpha) else (o.alpha[h] + o.alpha[h + 1]) / 2
        lo, hi = sorted((self.lo.value(), self.hi.value()))
        if hi - lo < 0.5:
            return None
        x = np.linspace(lo, hi, 1600)
        two = o.beta is not None
        ser, note = [], ""
        sel = [a for a in self.view.viewer.selection if w is not None and a < len(w.numbers)]
        for s in ((0, 1) if two else (0,)):
            e = (o.beta if s else o.alpha) - ref
            sg, tag = (-1 if s else 1), (" β" if s else " α") if two else ""
            deg = 1 if two else 2
            if by == "overlap":
                a = np.isin(w.atom_of_ao, sel)
                if not a.any() or a.all():
                    note = "Selecione no 3D os átomos de um dos fragmentos"
                    break
                q = dos.overlap_population(w, s, a, ~a)
                ser.append(Series(x, dos.curve(e[:len(q)], q, x, self.fwhm.value(), self.shape.currentData()) * deg, "Seleção com o restante" + tag, "area", s))
                continue
            ser.append(Series(x, sg * deg * dos.curve(e, np.ones(len(e)), x, self.fwhm.value(), self.shape.currentData()), "Total" + tag, muted=True))
            if by != "total" and w is not None:
                if by in ("selection", "atom") and not sel:
                    note = "Selecione átomos no 3D"
                    continue
                g = dos.groups(w, by, sel)
                p = self._weights(s)
                rank = sorted(g.items(), key=lambda t: -np.abs(p[:, t[1]]).sum()) if len(g) > 7 else list(g.items())
                for j, (n, m) in enumerate(rank[:7]):
                    ser.append(Series(x, sg * deg * dos.curve(e[:len(p)], p[:, m].sum(1), x, self.fwhm.value(), self.shape.currentData()), n + (tag if s == 0 or len(g) < 4 else ""), slot=j, dashed=bool(s)))
        if not ser:
            return Plot(note, "E (eV)", "", [])
        if self.levels.isChecked() and by != "overlap":
            for s in ((0, 1) if two else (0,)):
                e, occ = o.spin(bool(s))
                ev = (e - ref) * HARTREE_EV
                k = np.flatnonzero((ev >= lo) & (ev <= hi))
                if len(k):
                    ser.insert(0, Series(ev[k], np.full(len(k), -1.0 if s else 1.0), "", "sticks", 0, [(s, int(i)) for i in k], [f"Orbital {i + 1}: {fmt(ev[i], 3)} eV, ocupação {fmt(occ[i], 2)}" for i in k], 0.06, muted=True))
        lab = {"abs": "E (eV)", "homo": "E − E(HOMO) (eV)", "mid": "E − E(meio do gap) (eV)"}[self.zero.currentData()]
        title = "OPDOS: ligante acima de zero, antiligante abaixo" if by == "overlap" else "Densidade de estados" + (f" ({note.lower()})" if note else "")
        return Plot(title, lab, "OPDOS (1/eV)" if by == "overlap" else "DOS (elétrons/eV)", ser, xlim=(lo, hi), zero=True)


class Bands(Panel):
    """Bandas eletrônicas (VASP, Quantum ESPRESSO) e dispersão de fônons (phonopy)."""
    key, title = "bands", "Bandas"
    _shown = None

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.head = W.label("", "title", True)
        self.zero = W.combo([("fermi", "relativa ao nível de Fermi ou ao topo da valência"), ("abs", "absoluta")], lambda _: self.refresh_plot())
        self.lo, self.hi = W.spin(-10, -1000, 500, lambda _: self.refresh_plot(), 1, " eV", 1), W.spin(10, -500, 1000, lambda _: self.refresh_plot(), 1, " eV", 1)
        self.table = W.Table(["k", "Coordenadas", "Topo (eV)", "Fundo (eV)"])
        self.mass = W.Table(["Portador", "Em", "Direção", "Banda", "m*/mₑ"], sort=False, snug=True, tall=10)
        self.masses = W.group("Massa efetiva", self.mass, W.label("Curvatura da banda no topo da valência e no fundo da condução, ao longo do caminho calculado. Precisa de pontos k próximos entre si.", "muted", True))
        v.addWidget(W.column(self.head, self.info, W.group("Gráfico", ("Energia", self.zero), ("De", self.lo), ("Até", self.hi)), self.masses, self.table))

    def fill(self):
        b = self.calc.bands
        if b is None:
            return
        ph, e = b.unit != "eV", b.edges()
        self.zero.setEnabled(not ph)
        if b is not self._shown:
            self._shown = b
            top = float(b.energies.max())
            for w, x in ((self.lo, min(0.0, 1.05 * float(b.energies.min()))), (self.hi, 1.05 * top)) if ph else ((self.lo, -10.0), (self.hi, 10.0)):
                w.blockSignals(True)
                w.setRange(*(-1e5, 1e5) if ph else (-1000, 1000))
                w.setSuffix(f" {b.unit}")
                w.setValue(x)
                w.blockSignals(False)
        m = b.masses()
        self.masses.setVisible(bool(m))
        self.mass.fill([[t, at, to, (float(j + 1), 0), (v, 3)] for t, at, to, j, v in m])
        self.table.setHorizontalHeaderLabels([tr(h) for h in (["q", "Coordenadas", "Menor", "Maior"] if ph else ["k", "Coordenadas", "Topo (eV)", "Fundo (eV)"])])
        if ph:
            low = float(b.energies.min())
            self.head.setText(f"Fônons de {fmt(low, 1)} a {fmt(float(b.energies.max()), 1)} cm⁻¹")
            self.info.setText((f"{len(b.k)} pontos q ao longo de um caminho." if b.is_path else f"{len(b.k)} pontos q de uma malha, sem caminho contínuo.") +
                              (" Valores negativos são frequências imaginárias." if low < -0.5 else "") + " A tabela traz a menor e a maior frequência em cada ponto, em cm⁻¹.")
            self.table.fill([[(i + 1.0, 0), "; ".join(fmt(float(v) + 0.0, 3) for v in k), (float(b.energies[0, i].min()), 1), (float(b.energies[0, i].max()), 1)] for i, k in enumerate(b.k)])
            return
        self.head.setText(f"Gap {'direto' if e[2] else 'indireto'}: {fmt(e[1] - e[0], 4)} eV" if e else "Metal ou ocupações parciais: sem gap definido" if b.occupations is not None else "Ocupações ausentes no arquivo")
        self.info.setText((f"{len(b.k)} pontos k ao longo de um caminho." if b.is_path else f"{len(b.k)} pontos k de uma malha de integração, sem caminho contínuo: o gráfico mostra os autovalores em cada ponto, na ordem do arquivo.") +
                          (" O gap vale para os pontos k calculados; o real pode ser menor." if e else ""))
        rows = []
        for i, k in enumerate(b.k):
            t = u = None
            if b.occupations is not None:
                full = b.occupations[:, i] > 0.5 * b.occupations.max()
                t, u = (b.energies[:, i][full].max() if full.any() else None), (b.energies[:, i][~full].min() if (~full).any() else None)
            rows.append([(i + 1.0, 0), "; ".join(fmt(float(v) + 0.0, 3) for v in k) if np.isfinite(k).all() else "—", (t, 3), (u, 3)])
        self.table.fill(rows)

    def plot(self):
        b = self.calc.bands if self.calc else None
        if b is None:
            return None
        e = b.edges()
        ph = b.unit != "eV"
        ref = 0.0 if ph or self.zero.currentData() == "abs" else e[0] if e else b.fermi or 0.0
        lo, hi = sorted((self.lo.value(), self.hi.value()))
        two = len(b.energies) == 2
        ser = []
        parts = [(0, len(b.k))]
        if b.is_path:           # um traço por trecho: nada liga os dois lados de um salto do caminho
            cut = [0] + [i + 1 for i in np.flatnonzero(np.diff(b.path) < 1e-9)] + [len(b.k)]
            parts = [(p, q) for p, q in zip(cut[:-1], cut[1:]) if q - p > 1]
        for s, m in enumerate(b.energies):
            m = m - ref
            keep = [j for j in range(m.shape[1]) if m[:, j].max() >= lo and m[:, j].min() <= hi]
            for n, j in enumerate(keep):
                name = ("Spin " + "αβ"[s]) if two and n == 0 else ""
                if b.is_path:
                    for p, q in parts:
                        ser.append(Series(b.path[p:q], m[p:q, j], name if p == 0 else "", "line", s, dashed=bool(s),
                                          tips=[f"{'Ramo' if ph else 'Banda'} {j + 1}, {'q' if ph else 'k'} {i + p + 1}: {fmt(v, 1 if ph else 3)} {b.unit}" for i, v in enumerate(m[p:q, j])]))
                else:
                    ser.append(Series(np.arange(1, len(m) + 1.0) + (0.12 if s else -0.12 if two else 0), m[:, j], name, "levels", s, tips=[f"{'Ramo' if ph else 'Banda'} {j + 1}, {'q' if ph else 'k'} {i + 1}: {fmt(v, 1 if ph else 3)} {b.unit}" for i, v in enumerate(m[:, j])], width=0.1 if two else 0.3))
        lab = "Frequência (cm⁻¹)" if ph else "E (eV)" if self.zero.currentData() == "abs" or e is None and b.fermi is None else "E − E(valência) (eV)" if e else "E − E(Fermi) (eV)"
        if b.is_path:
            return Plot("Dispersão de fônons" if ph else "Estrutura de bandas", "", lab, ser, x_ticks=[(float(b.path[i]), n) for i, n in b.ticks], xlim=(float(b.path[0]), float(b.path[-1])), ylim=(lo, hi))
        return Plot("Frequências por ponto q" if ph else "Autovalores por ponto k", "Ponto q" if ph else "Ponto k", lab, ser, ylim=(lo, hi))


class Cohp(Panel):
    """Ligação em sólidos a partir do LOBSTER: COHP, COOP e COBI de cada par de átomos e os valores integrados."""
    key, title = "cohp", "Ligações do sólido (COHP)"
    _shown = None

    def build(self, v):
        self.head, self.info = W.label("", "title", True), W.label("", "muted", True)
        self.by = W.combo([("picked", "Interações marcadas na tabela"), ("kinds", "Média por par de elementos"), ("sum", "Soma de todas"), ("orbitals", "Por orbital, da interação marcada")], lambda _: self.refresh_plot())
        self.integral = W.check("Mostrar a curva integrada", False, lambda _: self.refresh_plot())
        self.lo, self.hi = W.spin(-15, -1000, 500, lambda _: self.refresh_plot(), 1, " eV", 1), W.spin(5, -500, 1000, lambda _: self.refresh_plot(), 1, " eV", 1)
        self.table = W.Table(["Par", "d (Å)", "Integral", "%"], multi=True, tall=14)
        self.table.itemSelectionChanged.connect(self._choose)
        self.curves = W.group("Gráfico", ("Curvas", self.by), ("De", self.lo), ("Até", self.hi), self.integral)
        v.addWidget(W.column(self.head, self.info, self.curves, self.table))

    def _name(self, k):
        i, j, _ = self.calc.cohp.pairs[k]
        n = self.view.origin.calculations[0].frames[0].numbers
        return f"{el.SYMBOLS[n[i]]}{i + 1}–{el.SYMBOLS[n[j]]}{j + 1}"

    def _kinds(self):
        """Par de elementos → interações dele, na ordem do arquivo."""
        n, g = self.view.origin.calculations[0].frames[0].numbers, {}
        for k, (i, j, _) in enumerate(self.calc.cohp.pairs):
            g.setdefault("–".join(sorted((el.SYMBOLS[n[i]], el.SYMBOLS[n[j]]), key=lambda t: el.electronegativity(el.atomic_number(t)) or 9)), []).append(k)
        return g

    def fill(self):
        b = self.calc.cohp
        if b is None or b is self._shown:
            return
        self._shown = b
        two = len(b.totals) == 2
        tot = b.totals.sum(0)
        best = np.nanmin(tot) if b.kind == "COHP" else np.nanmax(tot)
        self.head.setText(f"{len(b.pairs)} " + ("interação" if len(b.pairs) == 1 else "interações") + f", {b.kind}" + (" com spin" if two else ""))
        self.info.setText({"COHP": "Reparte a energia das bandas entre os pares de átomos. Como de costume, o gráfico mostra −COHP: acima de zero é ligante, abaixo é antiligante. O valor integrado até o nível de Fermi (ICOHP) é mais negativo na ligação mais forte.",
                           "COOP": "Reparte os elétrons entre os pares de átomos. Acima de zero é ligante, abaixo é antiligante. O valor integrado até o nível de Fermi (ICOOP) é a população de sobreposição.",
                           "COBI": "Índice de ligação em sólidos. O valor integrado até o nível de Fermi (ICOBI) equivale à ordem de ligação."}[b.kind] +
                          (" O valor é a soma dos dois spins." if two else "") + ("" if b.curves is not None else " Esta lista só traz os valores integrados: abra o COHPCAR para ver as curvas."))
        self.table.setHorizontalHeaderLabels([tr("Par"), "d (Å)", {"COHP": "ICOHP (eV)", "COOP": "ICOOP (e)", "COBI": "ICOBI"}[b.kind], tr("% da maior")])
        self.curves.setVisible(b.curves is not None)
        self.by.model().item(3).setEnabled(bool(b.orbitals))
        if not b.orbitals and self.by.currentData() == "orbitals":
            self.by.setCurrentIndex(0)
        order = sorted(range(len(b.pairs)), key=lambda k: (np.nan_to_num(tot[k]) * (1 if b.kind == "COHP" else -1), b.pairs[k][2]))
        show = lambda v, n: (None if not np.isfinite(v) else float(v), n)
        self.table.blockSignals(True)
        self.table.fill([[self._name(k), (b.pairs[k][2], 3), show(tot[k], 4), show(100 * tot[k] / best if best else np.nan, 0)] for k in order], order)
        self.table.selectRow(0)
        self.table.blockSignals(False)
        if b.energies is not None:
            for w, x in ((self.lo, max(-15.0, float(np.floor(b.energies[0])))), (self.hi, min(5.0, float(np.ceil(b.energies[-1]))))):
                w.blockSignals(True)
                w.setValue(x)
                w.blockSignals(False)

    def _rows(self):
        return [self.table.ident(q.row()) for q in self.table.selectionModel().selectedRows()]

    def _choose(self):
        if self.view is None or self.calc is None or self.calc.cohp is None:
            return
        ids = [q for k in self._rows() for q in self.calc.cohp.pairs[k][:2]]
        self.view.viewer.set_selection(list(dict.fromkeys(ids)))
        self.refresh_plot()

    def plot(self):
        b = self.calc.cohp if self.calc else None
        if b is None:
            return None
        if b.curves is None:
            y = b.totals.sum(0)
            return Plot(f"Força da ligação e distância ({b.kind})", "d (Å)", {"COHP": "−ICOHP (eV)", "COOP": "ICOOP (e)", "COBI": "ICOBI"}[b.kind],
                        [Series(np.array([b.pairs[k][2] for k in v]), (-1 if b.kind == "COHP" else 1) * y[v], n, "points", s, v, [f"{self._name(k)}: {fmt(float(y[k]), 4)}" for k in v]) for s, (n, v) in enumerate(self._kinds().items())], zero=True)
        lo, hi = sorted((self.lo.value(), self.hi.value()))
        m = (b.energies >= lo) & (b.energies <= hi)
        if m.sum() < 2:
            return Plot(note="Nenhum ponto nesta faixa de energia")
        x, sg, by, two = b.energies[m], -1 if b.kind == "COHP" else 1, self.by.currentData(), len(b.curves) == 2
        full = self.integral.isChecked()
        src, rows = b.integrals if full else b.curves, self._rows()
        if by == "kinds":
            sets = [(n, src[:, v].mean(1)) for n, v in self._kinds().items()]
        elif by == "sum":
            sets = [("Todas as interações", src.sum(1))]
        elif by == "orbitals":
            q = sorted((b.orbitals.get(rows[0], []) if rows else []), key=lambda t: -np.abs(np.nan_to_num(t[2])).sum())
            if not q:
                return Plot(note="Marque na tabela uma interação que tenha os orbitais no arquivo")
            sets, full = [(t[0], t[1]) for t in q[:8]], False
        else:
            if not rows:
                return Plot(note="Marque uma ou mais interações na tabela")
            sets = [(self._name(k), src[:, k]) for k in rows[:8]]
        ser = []
        for k, (n, y) in enumerate(sets):
            for s in range(len(y)):
                ser.append(Series(x, sg * y[s][m], n + (f" {'αβ'[s]}" if two else ""), "area" if len(sets) == 1 and not two else "line", k, dashed=bool(s)))
        lab = ("−" if sg < 0 else "") + ("I" if full else "") + b.kind
        unit = {"COHP": " (eV)" if full else "", "COOP": " (e)" if full else " (1/eV)", "COBI": "" if full else " (1/eV)"}[b.kind]
        return Plot(f"{lab}: ligante acima de zero, antiligante abaixo", "E − E(Fermi) (eV)", lab + unit, ser, xlim=(lo, hi), zero=True)

    def picked(self, ident):
        """Clique em um ponto do gráfico de força e distância."""
        r = next((r for r in range(self.table.rowCount()) if self.table.ident(r) == ident), None)
        if r is not None:
            self.table.selectRow(r)


class Landscape(Panel):
    """Energia em função de duas coordenadas, da tabela da varredura ou medidas nas próprias geometrias."""
    key, title = "landscape", "Mapa de energia"

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV", "Eh"], lambda _: self.refresh_plot())
        self.a, self.b, self.mesh = [], [], None
        self.la, self.lb = W.label("não definida"), W.label("não definida")
        self.count = W.spin(8, 0, 30, lambda _: self.refresh_plot())
        self.saddle = W.check("Marcar selas da malha", False, lambda _: self.refresh_plot(), "Pontos em que a energia sobe em duas direções e desce em duas, na vizinhança imediata")
        self.table = W.Table(["Ponto", "x", "y", "ΔE"])
        self.table.picked.connect(lambda k: self.view.go(k))
        v.addWidget(W.column(self.info, W.group("Coordenadas", ("Eixo x", self.la), W.row(W.button("Usar seleção em x", lambda: self._use("a")), None), ("Eixo y", self.lb), W.row(W.button("Usar seleção em y", lambda: self._use("b")), None)),
                             W.group("Mapa", ("Energia", self.unit), ("Curvas de nível", self.count), self.saddle), self.table))

    def bind(self, view):
        if view is not self.view:
            self.a, self.b, self._auto = [], [], False
            if self.view is not None:
                try:
                    self.view.frame_changed.disconnect(self._frame)
                except RuntimeError:            # documento já fechado
                    pass
            view.frame_changed.connect(self._frame)
        super().bind(view)

    def _frame(self, k):
        self.follow(k)
        if self.isVisible():
            self.table.choose(k)

    def _use(self, k):
        s = self.view.chosen(True)
        if not 2 <= len(s) <= 4:
            self.win.notify("Selecione 2 átomos (distância), 3 (ângulo) ou 4 (diedro), na ordem.")
            return
        setattr(self, k, s)
        self.fill()
        self.refresh_plot()

    def data(self):
        p, fr = self.calc.path, self.view.frames
        e = p.energies if p is not None and p.energies is not None and len(p.energies) == len(fr) else [np.nan if f.energy is None else f.energy for f in fr]
        e = np.asarray(e, float)
        ax = []
        for k, ids in ((0, self.a), (1, self.b)):
            if ids:
                kind, u = {2: ("d", "Å"), 3: ("∠", "°"), 4: ("φ", "°")}[len(ids)]
                q = dynamics.series(fr, ids)
                if len(ids) == 4:
                    q = landscape._wrapped(q)
                ax.append((f"{kind}({'–'.join(f'{el.SYMBOLS[fr[0].numbers[i]]}{i + 1}' for i in ids)}) ({u})", q))
            elif p is not None and p.scan and len(p.scan) == 2 and len(p.scan[k][1]) == len(fr):
                ax.append((p.scan[k][0], np.asarray(p.scan[k][1])))
            else:
                ax.append(None)
        return ax, e

    def fill(self):
        if len(self.view.frames) < 2:
            return
        ax, e = self.data()
        if None in ax and not self._auto and not self.a and not self.b:
            self._auto = True
            found = landscape.detect(self.view.frames, self.view.bonds_for(self.view.frames[0]))
            if found:
                self.a, self.b = map(list, found)
                ax, e = self.data()
        for w, q in zip((self.la, self.lb), ax):
            w.setText(q[0] if q else "não definida")
        if not np.isfinite(e).any():
            t = "As geometrias deste documento não têm energia."
        elif None in ax:
            t = "Selecione no 3D os átomos de cada coordenada, na ordem, e use os botões abaixo."
        elif landscape.regular(ax[0][1], ax[1][1], e) is None:
            t = "Os pontos não formam uma malha regular: o gráfico mostra cada geometria, colorida pela energia."
        else:
            t = "Malha regular reconhecida. Células sem cálculo ficam vazias; nada é interpolado. Clique em uma célula para ver a geometria."
        self.info.setText(t)
        u = self.unit.currentData()
        if None not in ax and np.isfinite(e).any():
            r = (e - np.nanmin(e)) * ENERGY[u]
            self.table.fill([[(k + 1.0, 0), (float(ax[0][1][k]), 3), (float(ax[1][1][k]), 3), (float(r[k]), 3)] for k in range(len(e))][:5000], list(range(min(5000, len(e)))))
        else:
            self.table.fill([])

    def picked(self, k):
        self.view.show_model()
        self.view.go(k[1] if isinstance(k, tuple) else k)        # tupla: clique no mapa tridimensional

    def chart3d(self, m):
        """A mesma malha, com a energia na altura."""
        if self.mesh is None:
            return False
        X, Y, Z, K, labels, mins, sad = self.mesh
        u = self.unit.currentData()
        tips = [""] * len(self.view.frames)
        for j, i in zip(*np.nonzero(np.isfinite(Z))):
            tips[K[j, i]] = f"{labels[0]} = {number(X[i], 4)}\n{labels[1]} = {number(Y[j], 4)}\nΔE = {number(Z[j, i], 4)} {u}"
        marks = [(q, "mín.", False) for q in mins] + [(q, "sela", True) for q in (sad if self.saddle.isChecked() else [])]
        if getattr(m, "source", None) != (id(self.view), labels):
            m.source = (id(self.view), labels)
            m.home()
        m.set_sheet(Sheet(X, Y, Z, K, labels, tips, marks), "Cada vértice é um ponto calculado; só há face entre quatro vértices vizinhos.", unit=f"ΔE ({u})")
        m.select((0, self.view.index))
        return True

    def plot(self):
        self.mesh = None
        if self.view is None or len(self.view.frames) < 2:
            return None
        ax, e = self.data()
        if None in ax or not np.isfinite(e).any():
            return None
        u = self.unit.currentData()
        z = (e - np.nanmin(e)) * ENERGY[u]
        (la, x), (lb, y) = ax
        g = landscape.regular(x, y, z)
        if g is None:
            return Plot("Geometrias no plano das duas coordenadas", la, lb, _binned(x, y, z, u))
        X, Y, Z, K = g
        n = self.count.value()
        lev = np.linspace(np.nanmin(Z), np.nanmax(Z), n + 2)[1:-1] if n else []
        mins, sad = landscape.extrema(X, Y, Z)
        self.mesh = X, Y, Z, K, (la, lb), mins, sad
        marks = [Series(np.array([X[i] for _, i in q]), np.array([Y[j] for j, _ in q]), t, "points", s, [int(K[j, i]) for j, i in q], [f"{t} na malha: {number(Z[j, i], 4)} {u}" for j, i in q]) for q, t, s in ((mins, "Mínimo", 2), (sad if self.saddle.isChecked() else [], "Sela", 1)) if q]
        return Plot("Mapa de energia", la, lb, marks, heat=HeatMap(X, Y, Z, K, f"ΔE ({u})", landscape.contours(X, Y, Z, lev)))


def _binned(x, y, z, u):
    """Dispersão em até quatro faixas de energia, da rampa sequencial categórica para leitura direta."""
    ok = np.isfinite(z)
    if not ok.any():
        return []
    q = np.quantile(z[ok], [0, 0.25, 0.5, 0.75, 1]) if ok.sum() >= 8 else [z[ok].min(), z[ok].max()]
    out = []
    for k in range(len(q) - 1):
        m = np.flatnonzero(ok & (z >= q[k]) & ((z < q[k + 1]) if k < len(q) - 2 else (z <= q[k + 1])))
        if len(m):
            out.append(Series(x[m], y[m], f"{number(q[k], 3)} a {number(q[k + 1], 3)} {u}", "points", k, m.tolist(), [f"Geometria {i + 1}: {number(z[i], 4)} {u}" for i in m]))
    return out
