"""Comparação dos deslocamentos de RMN calculados com os experimentais, para um ou vários candidatos."""
import numpy as np
from PySide6.QtWidgets import QPlainTextEdit

from ..core import elements as el
from ..core.bonding import perceive
from ..core.units import fmt
from ..science import assignment, thermo
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series
from .theory import _names, _split, sentence

USUAL = {1: 31.7, 6: 184.0}


class ShiftDialog(Dialog):
    """Regressão com o experimento, erros por átomo e probabilidade DP4."""

    def __init__(self, win):
        super().__init__(win, "RMN: comparação com o experimento", (1160, 720))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].shieldings is not None]
        up = lambda *_: self._calc()
        self.cands = W.Table(["Cálculo", "Candidato"], sort=False, tall=5)
        self.group = W.line("nome do candidato", self._rename)
        self.cands.picked.connect(self._chosen)
        n = [q[0] for q in self.items]
        self.names = [chr(65 + k) if k < 26 else str(k + 1) for k in range(len(n))]
        self.exp = QPlainTextEdit()
        self.exp.setPlaceholderText("C1 ; 128,5\nC2, C6 ; 126,4\nH7-9 ; 2,35")
        self.exp.textChanged.connect(up)
        self.fill_ = W.button("Listar os átomos", self._template, tip="Escreve uma linha por átomo de H e C, com o valor calculado ao lado, para completar com o experimental. Os três H de cada CH₃ vêm juntos")
        self.T = W.spin(298.15, 1, 3000, up, 10, " K", 2)
        self.sc, self.sh = W.spin(assignment.SIGMA[6], 0.1, 20, up, 0.1, " ppm", 3), W.spin(assignment.SIGMA[1], 0.01, 5, up, 0.01, " ppm", 3)
        self.element = W.combo([(6, "C"), (1, "H")], up)
        self.head = W.label("", "title", True)
        self.table = W.Table(["Candidato", "Inclin.", "R²", "MAE", "RMSD", "Máx.", "DP4 (%)", "C + H (%)"], sort=False, tall=6, snug=True)
        self.table.picked.connect(lambda k: self._show(k))
        self.errors = W.Table(["Átomos", "δ exp.", "δ calc.", "δ corrigido", "Erro"], tall=7)
        self.errors.picked.connect(self._select)
        self.plot = PlotWidget()
        left = W.column(W.group("Cálculos abertos com RMN", self.cands, ("Candidato", self.group), W.label("Dê o mesmo nome aos confôrmeros de um mesmo candidato: as blindagens são ponderadas por Boltzmann.", "muted", True), ("Temperatura", self.T)),
                        W.group("Deslocamentos experimentais", self.exp, W.row(self.fill_, None)), W.group("DP4", ("σ de C", self.sc), ("σ de H", self.sh)),
                        W.label("Os erros são os dos deslocamentos corrigidos pela regressão, e não dependem da blindagem de referência. O DP4 só compara os candidatos abertos: se o composto verdadeiro não estiver entre eles, a probabilidade não diz nada.", "muted", True), margins=(0, 0, 8, 0))
        _split(self, left, ((W.row(W.label("Elemento"), self.element, None), 0), (self.head, 0), (self.table, 0), (self.plot, 3), (self.errors, 2), (W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), 0)), (400, 740))
        self.buttons(None)
        self._ready = True
        self._list()
        self._calc()

    def _list(self):
        self.cands.fill([[q[0], n] for q, n in zip(self.items, self.names)], list(range(len(self.items))))

    def _chosen(self, k):
        self.group.blockSignals(True)
        self.group.setText(self.names[k])
        self.group.blockSignals(False)

    def _rename(self, _=None):
        s, t = self.cands.selected(), self.group.text().strip()
        if s and t:
            self.names[s[0]] = t
            self._list()
            self.cands.choose(s[0])
            self._calc()

    def _template(self):
        if not self.items:
            return
        _, _, c = self.items[(self.cands.selected() or [0])[0]]
        z, ref = c.frames[-1].numbers, {**USUAL, **(c.references or {})}
        d = {a: ref[int(z[a])] - s for a, s, *_ in c.shieldings.value if int(z[a]) in USUAL}
        near = [[] for _ in z]
        for b in perceive(c.frames[-1], charge=c.charge):
            near[b.a].append(b.b)
            near[b.b].append(b.a)
        methyl = [sorted(h) for i in range(len(z)) if z[i] == 6 for h in [[j for j in near[i] if z[j] == 1 and j in d]] if len(h) == 3 and len(near[i]) == 4]       # rotação rápida: um só sinal
        rows = sorted(methyl + [[a] for a in d if not any(a in h for h in methyl)], key=lambda r: (-z[r[0]], r))
        self.exp.setPlainText("# escreva o valor medido depois de “;”; as linhas sem valor não contam\n" + "\n".join(", ".join(f"{el.SYMBOLS[int(z[a])]}{a + 1}" for a in r) + f" ;      # calculado: {fmt(float(np.mean([d[a] for a in r])), 2)}" for r in rows))

    def _candidates(self):
        """[(nome, {átomo: blindagem média}, referências, índice do primeiro cálculo)]."""
        out = {}
        for k, n in enumerate(self.names):
            out.setdefault(n, []).append(k)
        res = []
        z = self.items[0][2].frames[-1].numbers
        for n, ks in out.items():
            cs = [self.items[k][2] for k in ks]
            if any(len(c.frames[-1].numbers) != len(z) or (c.frames[-1].numbers != z).any() for c in cs):
                raise ValueError("todos os cálculos precisam ter os mesmos átomos, na mesma ordem")
            w = np.ones(1)
            if len(cs) > 1:
                e = [c.value("Energia livre G") for c in cs]
                e = [c.energy for c in cs] if None in e else e
                if None in e or len({c.level for c in cs}) > 1:
                    raise ValueError(f"os confôrmeros do candidato {n} precisam ter energia no mesmo nível de cálculo")
                w = thermo.boltzmann(np.array(e), self.T.value())
            s = {}
            for c, p in zip(cs, w):
                for a, v, *_ in c.shieldings.value:
                    s[a] = s.get(a, 0) + p * v
            res.append((n, list(s.items()), {**USUAL, **(cs[0].references or {})}, ks[0]))
        return res

    def _calc(self):
        if not hasattr(self, "_ready"):
            return
        self.result, self.rows = [], []
        try:
            if not self.items:
                raise ValueError("abra um cálculo de RMN (PySCF, ORCA ou Gaussian)")
            cand = self._candidates()
            self.rows = assignment.parse(self.exp.toPlainText(), self.items[0][2].frames[-1].numbers)
            if not self.rows:
                raise ValueError("escreva os deslocamentos experimentais, uma linha por sinal")
            for n, s, ref, k in cand:
                d = assignment.calculated(s, self.rows, ref)
                fits = {}
                for z in {r[0] for r in self.rows}:
                    i = [j for j, r in enumerate(self.rows) if r[0] == z]
                    if len(i) >= 3:
                        fits[z] = (i, d[i], assignment.fit(d[i], [self.rows[j][2] for j in i]))
                self.result.append((n, fits, k))
            if not self.result[0][1]:
                raise ValueError("são necessários pelo menos três deslocamentos do mesmo elemento")
            z = self.element.currentData()
            if z not in self.result[0][1]:
                z = next(iter(self.result[0][1]))
                self.element.blockSignals(True)
                self.element.setCurrentIndex(max(0, self.element.findData(z)))
                self.element.blockSignals(False)
        except ValueError as exc:
            self.head.setText("")
            self.table.fill([])
            self.errors.fill([])
            self.result = []
            self.plot.set_plot(Plot(note=sentence(exc)))
            return
        p = assignment.dp4([{q: f[2].errors for q, f in fits.items()} for _, fits, _ in self.result], {6: self.sc.value(), 1: self.sh.value()})
        many = len(self.result) > 1
        self.table.fill([[n, (f[z][2].slope, 4), (f[z][2].r2, 5), (f[z][2].mae, 3), (f[z][2].rmsd, 3), (f[z][2].worst, 3), (100 * p[z][k] if many and z in p else None, 1), (100 * p[None][k] if many else None, 1)] for k, (n, f, _) in enumerate(self.result)], list(range(len(self.result))))
        best = int(np.argmax(p[None])) if many else 0
        self.head.setText(f"Candidato mais provável: {self.result[best][0]}, com {fmt(100 * p[None][best], 1)}%" if many else f"MAE de {fmt(self.result[0][1][z][2].mae, 2)} ppm em {len(self.result[0][1][z][0])} sinais de {el.SYMBOLS[z]}")
        self.table.choose(best)
        self._show(best)

    def _show(self, k):
        if not self.result:
            return
        z = self.element.currentData()
        n, fits, _ = self.result[k]
        i, d, f = fits[z]
        exp = np.array([self.rows[j][2] for j in i])
        label = [", ".join(f"{el.SYMBOLS[z]}{a + 1}" for a in self.rows[j][1]) for j in i]
        self.errors.fill([[t, (e, 2), (c, 2), (s, 2), (r, 2)] for t, e, c, s, r in zip(label, exp, d, f.scaled, f.errors)], i)
        lim = np.array([exp.min(), exp.max()])
        self.plot.set_plot(Plot(f"{n}: δ calculado e experimental de {el.SYMBOLS[z]}", "δ experimental (ppm)", "δ calculado (ppm)",
                                [Series(exp, d, "Sinais", "points", ids=i, tips=[f"{t}: exp. {fmt(e, 2)}, corrigido {fmt(s, 2)} ppm" for t, e, s in zip(label, exp, f.scaled)]),
                                 Series(lim, f.slope * lim + f.intercept, "Regressão", slot=1)]))

    def _select(self, j):
        s = self.table.selected()
        v = self.items[self.result[s[0] if s else 0][2]][1]
        self.win.activate(v)
        v.viewer.set_selection(self.rows[j][1])
