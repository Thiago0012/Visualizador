"""Painéis de química teórica: reatividade, esfera de coordenação e aromaticidade."""
import numpy as np

from ..core import elements as el
from ..core.bonding import perceive
from ..core.model import Frame
from ..core.units import ENERGY, HARTREE_CM, HARTREE_EV, HARTREE_KCAL, fmt
from ..science import aromaticity, coordination, fields, landscape, magnetism, protein, reactivity
from . import widgets as W
from .panels import Panel
from .plot import HeatMap, Plot, Series

NOBLE_OR_LIGHT = frozenset((0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 17, 18, 19, 35, 36, 37, 53, 54, 55))


def centers(frame):
    """Átomos que costumam ser centros de coordenação: metais e, na falta deles, elementos pesados do bloco p."""
    z = frame.numbers
    m = [i for i in range(len(z)) if z[i] in el.METALS and z[i] not in el.ALKALI]
    return m or [i for i in range(len(z)) if z[i] not in NOBLE_OR_LIGHT]


def rings_of(calc, frame, bonds=None):
    """Anéis da estrutura, guardados até a geometria mudar."""
    key = frame.coords.tobytes()
    if getattr(calc, "_rings", (None,))[0] != key:
        calc._rings = (key, aromaticity.rings(frame, perceive(frame) if bonds is None else bonds))
    return calc._rings[1]


class Reactivity(Panel):
    key, title = "reactivity", "Reatividade"

    def build(self, v):
        self.source = W.combo([], lambda _: self._source())
        self.unit = W.combo([("eV", "eV"), ("kcal/mol", "kcal/mol"), ("Eh", "Eh")], lambda _: self._indices())
        self.table = W.Table(["Índice", "Símbolo", "Valor"], sort=False, tall=11, snug=True)
        self.note = W.label("", "muted", True)
        self.go = W.button("Calcular Fukui por átomo", self._compute, primary=True, tip="Divide |HOMO|² e |LUMO|² entre os átomos pela partição de Hirshfeld")
        self.run = W.button("Calcular N, N + 1 e N − 1…", lambda: self.win.prepare("pyscf", "react"), tip="Três cálculos na mesma geometria com o PySCF: energias de ionização e afinidade sem o teorema de Koopmans")
        self.fukui = W.Table(["Átomo", "f⁺", "f⁻", "f⁰", "Δf"], multi=True, tall=9)
        self.fukui.picked.connect(lambda k: self.view.viewer.set_selection(k))
        self.color = W.combo([("", "não"), (0, "f⁺: sítio que recebe elétrons"), (1, "f⁻: sítio que doa elétrons"), (2, "f⁰: radicais"), (3, "Δf: descritor dual")], lambda _: self._apply())
        self.surface = W.combo([("fukui+", "f⁺"), ("fukui-", "f⁻"), ("dual", "Δf")])
        self.show = W.button("Mostrar", self._surface)
        self.fnote = W.label("", "muted", True)
        self.box = W.group("Funções de Fukui", W.row(self.go, None), self.fukui, self.fnote, ("Colorir átomos", self.color), ("Superfície", W.row(self.surface, self.show, None)))
        v.addWidget(W.column(W.group("Índices globais", ("Origem", self.source), ("Unidade", self.unit), self.table, self.note, W.row(self.run, None)), self.box))

    def fill(self):
        c = self.calc
        items = ([("delta", "Diferenças de energia (N, N + 1, N − 1)")] if c.reactivity is not None else []) + ([("koopmans", "Energias dos orbitais de fronteira")] if c.orbitals is not None and reactivity.koopmans(c.orbitals) else [])
        cur = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for d, t in items:
            self.source.addItem(t, d)
        self.source.setCurrentIndex(max(0, self.source.findData(cur)))
        self.source.blockSignals(False)
        self.run.setVisible(c.reactivity is None)
        self.box.setVisible(c.wavefunction is not None or c.reactivity is not None)
        self._source()

    def _source(self):
        self._indices()
        self._table()

    def values(self):
        """(átomos, 4): f⁺, f⁻, f⁰ e Δf da origem escolhida, ou None."""
        c = self.calc
        f = c.reactivity.fukui if self.source.currentData() == "delta" else getattr(c, "_fukui", None)
        return None if f is None or len(f) != len(self.view.frame.numbers) else np.c_[f, f.mean(1), f[:, 0] - f[:, 1]]

    def _indices(self):
        c, k, u = self.calc, self.source.currentData(), self.unit.currentData()
        self.table.fill([])
        if k is None:
            return
        i, a = (c.reactivity.ionization, c.reactivity.affinity) if k == "delta" else reactivity.koopmans(c.orbitals)
        s, d = ENERGY[u], {"eV": 3, "kcal/mol": 2, "Eh": 5}[u]
        try:
            r = reactivity.indices(i, a)
        except ValueError as exc:
            self.note.setText(str(exc)[:1].upper() + str(exc)[1:] + ".")
            return
        self.table.fill([[n, t, f"{fmt(v * s if q == 1 else v / s if q == -1 else v, d if q == 1 else 4)} {u if q == 1 else u + '⁻¹' if q == -1 else ''}".strip()] for n, (v, t, q) in r.items()])
        self.note.setText("Energias verticais: as três espécies têm a mesma geometria." if k == "delta" else
                          "I ≈ −E(HOMO) e A ≈ −E(LUMO). Com funcionais aproximados, essa estimativa desvia bastante dos valores medidos: compare apenas moléculas calculadas no mesmo nível.")

    def _table(self):
        f, z, delta = self.values(), self.view.frame.numbers, self.source.currentData() == "delta"
        self.fukui.fill([] if f is None else [[f"{el.SYMBOLS[z[i]]}{i + 1}", *((float(x), 4) for x in r)] for i, r in enumerate(f)])
        for w in (self.fukui, self.color):
            w.setEnabled(f is not None)
        self.go.setVisible(not delta and self.calc.wavefunction is not None)
        self.surface.setEnabled(self.calc.wavefunction is not None)
        self.show.setEnabled(self.calc.wavefunction is not None)
        self.fnote.setText("" if f is None else ("Cargas de Hirshfeld das três espécies. " if delta else "Aproximação dos orbitais de fronteira, sem relaxação. ") +
                           "f⁺ alto: ataque de nucleófilos. f⁻ alto: ataque de eletrófilos. Δf > 0: sítio eletrofílico; Δf < 0: sítio nucleofílico." +
                           (f" {self.calc.reactivity.note}" if delta and self.calc.reactivity.note else ""))
        self._apply()

    def _compute(self):
        c, w, view = self.calc, self.calc.wavefunction, self.view

        def done(f):
            c._fukui = f
            if view is self.view:
                self._table()
        self.win.run("Funções de Fukui por átomo", lambda k: reactivity.fukui_frontier(w, k.report, k.is_cancelled), done)

    def _apply(self):
        if self.view is None or not self.isVisible():
            return
        v, f, k = self.view.viewer, self.values(), self.color.currentData()
        v.colors = v.colorbar = None
        if f is not None and k != "" and len(v.frame.numbers) == len(f):
            q, name = f[:, k], "Azul–branco–vermelho"
            m = max(1e-3, float(np.abs(q).max()))
            v.colors = fields.colormap(q, -m, m, name)
            v.colorbar = (fields.MAPS[name], -m, m, ("f⁺", "f⁻", "f⁰", "Δf")[k])
        v.refresh()

    def leave(self):
        if self.view is not None and self.color.currentData() != "":
            v = self.view.viewer
            v.colors = v.colorbar = None
            v.refresh()

    def _surface(self):
        w, kind, view = self.calc.wavefunction, self.surface.currentData(), self.view

        def done(vol):
            if view is self.view:
                self.win.surfaces.set_isosurface(view, "fukui", vol, fields.KINDS[kind].iso, (0.80, 0.20, 0.18), (0.16, 0.38, 0.78), 0.6)      # como na escala dos átomos: vermelho é positivo
                view.show_model()
        self.win.run(f"Calculando {self.surface.currentText()}", lambda k: fields.compute(w, kind, None, None, 3.0, k.report, k.is_cancelled), done)


class Protein(Panel):
    """Ângulos da cadeia principal, diagrama de Ramachandran e estrutura secundária."""
    key, title = "protein", "Proteína"

    def build(self, v):
        self.head, self.note = W.label("", "title", True), W.label("", "muted", True)
        self.what = W.combo([("rama", "Ramachandran"), ("time", "Estrutura secundária na trajetória")], lambda _: self._what())
        self.ribbon = W.check("Desenhar a fita", False, self._ribbon)
        self.table = W.Table(["Resíduo", "φ (°)", "ψ (°)", "ω (°)", "Estrutura"], tall=14, multi=True)
        self.table.setToolTip("ω é o da ligação peptídica antes do resíduo. Clique para selecionar o resíduo no 3D")
        self.table.picked.connect(self._pick)
        v.addWidget(W.column(self.head, self.note, W.group("Exibição", ("Gráfico", self.what), self.ribbon), self.table, W.row(W.button("Exportar tabela…", self._export), None)))
        self.bb = self.ang = self.sec = None
        self._watched, self._series, self._series_of = None, None, None

    def bind(self, view):
        if self._watched is not None and self._watched is not view:
            try:
                self._watched.frame_changed.disconnect(self._moved)
            except RuntimeError:            # documento já fechado
                pass
        if view is not None and self._watched is not view:
            view.frame_changed.connect(self._moved)
        self._watched = view
        super().bind(view)

    def _moved(self, _):
        if self.view is self._watched and self.view is not None and self.isVisible():
            self.fill()
            if self.what.currentData() == "rama":
                self.refresh_plot(True)

    def fill(self):
        f = self.view.frame
        self.bb = protein.backbone(f) if f is not None else None
        if self.bb is None:
            self.head.setText("")
            self.note.setText("A cadeia principal não está completa nesta geometria.")
            self.table.fill([])
            return
        self.ang, self.sec = protein.angles(f, self.bb), protein.secondary(f, self.bb)
        phi, psi, omega = self.ang
        n = len(self.sec)
        share = lambda q: fmt(100 * sum(x in q for x in self.sec) / n, 0)
        self.head.setText(f"{n} resíduos: {share('HGI')}% em hélice, {share('E')}% em folha")
        cis = [k for k in np.flatnonzero(np.abs(omega) < 30)]
        odd = [k for k in np.flatnonzero(phi > 0) if self.bb.names[k][0] not in ("GLY", "ASN", "ASP")]
        t = []
        if cis:
            t.append("Ligação peptídica cis antes de " + ", ".join(self._name(k) for k in cis[:6]) + ("…" if len(cis) > 6 else "") + ".")
        if odd:
            t.append("φ positivo, incomum fora de Gly, Asn e Asp: " + ", ".join(self._name(k) for k in odd[:6]) + ("…" if len(odd) > 6 else "") + ".")
        if (cuts := int(self.bb.start.sum()) - len({q[1] for q in self.bb.names})) > 0:
            t.append(f"{cuts} interrupção(ões) na cadeia, onde faltam resíduos.")
        self.note.setText(" ".join(t))
        self.note.setVisible(bool(t))
        num = lambda x: None if np.isnan(x) else (float(x), 1)
        self.table.fill([[self._name(k), num(phi[k]), num(psi[k]), num(omega[k]), protein.NAMES[self.sec[k]]] for k in range(n)], list(range(n)))
        many = len(self.view.frames) > 1
        self.what.model().item(1).setEnabled(many)
        if not many and self.what.currentIndex() == 1:
            self.what.setCurrentIndex(0)
        self.ribbon.blockSignals(True)
        self.ribbon.setChecked(self.view.viewer.style_.ribbon)
        self.ribbon.blockSignals(False)

    def _name(self, k):
        r, c, i = self.bb.names[k]
        return f"{r.capitalize()}{i}" + (f" {c}" if c else "")

    def _pick(self, ks):
        ks = ks if isinstance(ks, (list, tuple)) else [ks]
        res, keys = self.view.frame.info["resíduos"], {self.bb.names[k] for k in ks}
        if self.view.viewer.frame is not None and len(self.view.viewer.frame.numbers) >= len(res):
            self.view.viewer.set_selection([i for i, (_, r, c, n, *_) in enumerate(res) if (r, c, n) in keys])
        if self.what.currentData() == "rama" and ks:
            self.win.plot.select(ks[0])

    def picked(self, k):
        if self.what.currentData() == "time":
            self.view.go(k)
            return
        self.table.choose(k)
        self._pick([k])

    def _ribbon(self, on):
        self.view.viewer.style_.ribbon = on
        self.view.viewer.refresh()

    def _what(self):
        fr = self.view.frames
        if self.what.currentData() == "time" and (self._series_of is None or self._series_of[0] is not fr[0] or self._series_of[1] != len(fr)):
            view, step = self.view, max(1, len(fr) // 1000)

            def work(q):
                out = []
                for i in range(0, len(fr), step):
                    if q.is_cancelled():
                        return None
                    q.report(i / len(fr))
                    b = protein.backbone(fr[i])
                    s = protein.secondary(fr[i], b) if b is not None else []
                    out.append((i, *(100 * sum(x in g for x in s) / max(1, len(s)) for g in ("HGI", "E", "BTS"))))
                return np.array(out)

            def done(r):
                if r is not None:
                    self._series_of, self._series = (fr[0], len(fr)), r
                    if self.view is view:
                        self.refresh_plot()
            self.win.run("Estrutura secundária na trajetória", work, done)
            return
        self.refresh_plot()

    def plot(self):
        if self.view is None or self.bb is None:
            return None
        if self.what.currentData() == "time":
            r = self._series
            if r is None or self._series_of[0] is not self.view.frames[0]:
                return None
            ids = [int(i) for i in r[:, 0]]
            return Plot("Estrutura secundária", "Geometria", "Resíduos (%)", [Series(r[:, 0] + 1, r[:, k], n, slot=k - 1, ids=ids) for k, n in ((1, "Hélice"), (2, "Folha"), (3, "Voltas e pontes"))], zero=True)
        phi, psi, _ = self.ang
        ok = np.isfinite(phi) & np.isfinite(psi)
        gly = np.array([q[0] == "GLY" for q in self.bb.names])
        s = np.array(self.sec)
        groups = [("Hélice", np.isin(s, list("HGI")) & ~gly), ("Folha", (s == "E") & ~gly), ("Demais", ~np.isin(s, list("HGIE")) & ~gly), ("Glicina", gly)]
        ser = []
        for slot, (n, m) in enumerate(groups):
            k = np.flatnonzero(ok & m)
            if len(k):
                ser.append(Series(phi[k], psi[k], n, "points", slot, [int(i) for i in k], [f"{self._name(i)}: φ {fmt(phi[i], 1)}°, ψ {fmt(psi[i], 1)}°, {protein.NAMES[s[i]]}" for i in k]))
        if not ser:
            return None
        ticks = [(float(x), f"{x}".replace("-", "−")) for x in range(-180, 181, 60)]
        return Plot("Diagrama de Ramachandran", "φ (°)", "ψ (°)", ser, xlim=(-180, 180), ylim=(-180, 180), x_ticks=ticks)

    def _export(self):
        path = self.win.save_name("Exportar tabela", "cadeia_principal.csv", "CSV (*.csv)")
        if not path or self.bb is None:
            return
        cell = lambda x: "" if np.isnan(x) else f"{x:.3f}"
        with open(path, "w", encoding="utf-8") as out:
            out.write("residuo,cadeia,numero,phi_graus,psi_graus,omega_graus,dssp\n")
            out.writelines(",".join((*self.bb.names[k], *(cell(a[k]) for a in self.ang), "" if self.sec[k] == "C" else self.sec[k])) + "\n" for k in range(len(self.sec)))
        self.win.notify(f"Tabela gravada em {path}")


class Coordination(Panel):
    key, title = "coordination", "Esfera de coordenação"

    def build(self, v):
        self.center = W.combo([], lambda _: self._sphere())
        self.head = W.label("", "title", True)
        self.table = W.Table(["Ligante", "d (Å)"], tall=6, snug=True)
        self.table.picked.connect(lambda i: self.view.viewer.set_selection([self.center.currentData(), i]))
        self.angles = W.Table(["Ângulo", "Graus"], tall=5, snug=True)
        self.angles.picked.connect(lambda p: self.view.viewer.set_selection([p[0], self.center.currentData(), p[1]]))
        self.shape = W.Table(["Índice", "Valor", "Referência"], sort=False, tall=6, snug=True)
        self.donor = W.combo([], lambda _: self._steric())
        self.only = W.combo([("ligante", "só o ligante deste doador"), ("todos", "todos os ligantes")], lambda _: self._steric())
        self.radius = W.spin(3.5, 1.5, 10, lambda _: self._steric(), 0.5, " Å", 2)
        self.scale = W.spin(1.17, 0.8, 1.5, lambda _: self._steric(), 0.01, "", 2)
        self.h = W.check("Incluir hidrogênios", False, lambda _: self._steric())
        self.steric = W.Table(["Propriedade", "Valor"], sort=False, tall=6, snug=True)
        self.msg = W.label("", "muted", True)
        self.result = None
        v.addWidget(W.column(W.group("Geometria", ("Centro", self.center), self.head, self.shape, self.table, self.angles),
                             W.group("Volume enterrado e mapa estérico", ("Doador", self.donor), ("Medir", self.only), ("Raio da esfera", self.radius), ("Escala dos raios", self.scale), self.h, self.steric, self.msg)))

    def fill(self):
        z = self.view.frame.numbers
        ids = centers(self.view.frame)
        sel = [i for i in self.view.viewer.selection if i < len(z) and i not in ids]
        cur = self.center.currentData()
        self.center.blockSignals(True)
        self.center.clear()
        for i in ids + sel[:1]:
            self.center.addItem(f"{el.SYMBOLS[z[i]]}{i + 1}", i)
        self.center.setCurrentIndex(max(0, self.center.findData(cur)))
        self.center.blockSignals(False)
        self._sphere()

    def _sphere(self):
        f, bonds, c = self.view.frame, self.view.bonds_for(self.view.frame), self.center.currentData()
        name = lambda i: f"{el.SYMBOLS[f.numbers[i]]}{i + 1}"
        self.sphere = None
        for t in (self.table, self.angles, self.shape):
            t.fill([])
        if c is None:
            return
        try:
            s = self.sphere = coordination.sphere(f, bonds, c)
        except ValueError as exc:
            self.head.setText(str(exc)[:1].upper() + str(exc)[1:] + ".")
            self._donors()
            return
        n = len(s.ligands)
        best = min(s.shapes, key=s.shapes.get) if s.shapes else None
        self.head.setText(f"{name(c)}: número de coordenação {n}" + (f". Mais próxima de {best[0].lower()}{best[1:]}" if best else ""))
        rows = []
        if s.tau4 is not None:
            rows += [["τ₄", (s.tau4, 3), "0 quadrada plana, 1 tetraédrica"], ["τ₄′", (s.tau4p, 3), "0 quadrada plana, 1 tetraédrica"]]
        if s.tau5 is not None:
            rows.append(["τ₅", (s.tau5, 3), "0 pirâmide quadrada, 1 bipirâmide trigonal"])
        if s.sigma is not None:
            rows.append(["Σ (°)", (s.sigma, 1), "0 no octaedro perfeito"])
        rows += [[f"S: {k}", (v, 3), "0 na forma perfeita"] for k, v in sorted(s.shapes.items(), key=lambda t: t[1])]
        rows.append(["Distância média (Å)", (float(s.distances.mean()), 4), f"variação de {fmt(float(np.ptp(s.distances)), 4)}"])
        self.shape.fill(rows)
        self.table.fill([[name(i), (float(d), 4)] for i, d in zip(s.ligands, s.distances)], list(s.ligands))
        self.angles.fill([[f"{name(a)}–{name(c)}–{name(b)}", (g, 2)] for a, b, g in s.angles], [(a, b) for a, b, _ in s.angles])
        self._donors()

    def _donors(self):
        z, cur = self.view.frame.numbers, self.donor.currentData()
        self.donor.blockSignals(True)
        self.donor.clear()
        for i in sorted(self.sphere.ligands, key=lambda i: (z[i] not in (15, 6, 7), -z[i], i)) if self.sphere else ():
            self.donor.addItem(f"{el.SYMBOLS[z[i]]}{i + 1}", i)
        self.donor.setCurrentIndex(max(0, self.donor.findData(cur)))
        self.donor.blockSignals(False)
        self._steric()

    def ligand(self):
        """Átomos ligados ao doador sem passar pelo centro."""
        c, near = self.center.currentData(), {}
        for b in self.view.bonds_for(self.view.frame):
            if b.kind not in ("contact", "hbond") and c not in (b.a, b.b):
                near.setdefault(b.a, []).append(b.b)
                near.setdefault(b.b, []).append(b.a)
        seen, todo = {self.donor.currentData()}, [self.donor.currentData()]
        while todo:
            for j in near.get(todo.pop(), ()):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        return seen

    def _steric(self):
        self.result = None
        f, c, d = self.view.frame, self.center.currentData(), self.donor.currentData()
        self.steric.fill([])
        self.msg.setText("")
        if d is None:
            self.refresh_plot()
            return
        lig = self.ligand()
        bound = [i for i in self.sphere.ligands if i in lig]
        out = [i for i in range(len(f.numbers)) if i not in lig] if self.only.currentData() == "ligante" else []
        try:
            b = coordination.buried_volume(f, c, out, bound, None, self.radius.value(), self.scale.value(), hydrogens=self.h.isChecked())
        except ValueError as exc:
            self.msg.setText(str(exc)[:1].upper() + str(exc)[1:] + ".")
            self.refresh_plot()
            return
        self.result = b
        rows = [["Volume enterrado", f"{fmt(b.percent, 1)} %"], *([f"Quadrante {k}", f"{fmt(q, 1)} %"] for k, q in zip(("NE", "NO", "SO", "SE"), b.quadrants))]
        if len(bound) == 1 and f.numbers[d] in (15, 33, 51):
            try:
                rows.append(["Ângulo de cone (Tolman)", f"{fmt(coordination.cone_angle(f, self.view.bonds_for(self.view.frame), c, d)[0], 1)}°"])
            except ValueError:
                pass
        self.steric.fill(rows)
        self.msg.setText("Raios de Bondi multiplicados pela escala. O ligante aponta para longe de quem olha, com o centro na origem." +
                         (" Ângulo de cone nesta conformação, com M–P de 2,28 Å." if len(rows) > 5 else ""))
        self.refresh_plot()

    def plot(self):
        b = self.result
        if self.calc is None or b is None:
            return None
        t = np.linspace(0, 2 * np.pi, 181)
        r = b.radius
        ring = Series(r * np.cos(t), r * np.sin(t), "", "line", 0, muted=True)
        z = b.height.T
        return Plot("Mapa estérico", "x (Å)", "y (Å)", [ring], xlim=(-r, r), ylim=(-r, r), equal=True,
                    heat=HeatMap(b.x, b.y, z, np.where(np.isfinite(z), np.arange(z.size).reshape(z.shape), -1), "z (Å)", landscape.contours(b.x, b.y, z, np.arange(-3, 3.1, 0.5))))


class Aromaticity(Panel):
    key, title = "aromaticity", "Anéis e aromaticidade"

    def build(self, v):
        self.table = W.Table(["Anel", "HOMA", "Alternância", "Desvio"], tall=8, snug=True)
        self.table.picked.connect(self._pick)
        self.nics = W.Table(["Anel", "(0)", "(0)zz", "(1)", "(1)zz"], tall=8, snug=True)
        self.nics.picked.connect(self._pick)
        self.box = W.group("NICS (ppm)", self.nics, W.label("Negativo: aromático. Positivo: antiaromático. NICS(1): média a 1 Å dos dois lados do plano; zz: componente perpendicular ao anel.", "muted", True))
        self.run = W.button("Calcular NICS…", lambda: self.win.prepare("pyscf", "nics"), tip="Blindagem magnética GIAO no centro dos anéis, com o PySCF")
        v.addWidget(W.column(W.group("Geometria", self.table), W.label("HOMA: 1 em anéis com ligações iguais às do benzeno, 0 ou menos em anéis com ligações localizadas. Vazio quando falta parâmetro para uma das ligações. Alternância: diferença média entre ligações vizinhas. Desvio: maior distância de um átomo ao plano. Ambos em Å.", "muted", True), self.box, W.row(self.run, None)))

    def fill(self):
        f = self.view.frame
        name = lambda ids: "–".join(f"{el.SYMBOLS[f.numbers[i]]}{i + 1}" for i in ids)
        rs = rings_of(self.calc, f, self.view.bonds_for(self.view.frame))
        self.table.fill([[f"{len(r.atoms)}: {name(r.atoms)}", (r.homa, 3), (r.alternation, 3), (r.planarity, 3)] for r in rs], [r.atoms for r in rs])
        c = self.calc.nics
        self.box.setVisible(bool(c))
        self.nics.fill([[f"{len(a)}: {name(a)}", *((x, 2) for x in v)] for a, v in c or ()], [a for a, _ in c or ()])

    def _pick(self, atoms):
        self.view.viewer.set_selection(list(atoms))


class Correlation(Panel):
    """Componentes da energia pós-HF, espaço ativo e estados do CASSCF, e acoplamento magnético."""
    key, title = "correlation", "Correlação e estados"

    def build(self, v):
        self.parts = W.Table(["Contribuição", "E (Eh)", "kcal/mol"], sort=False, tall=9, snug=True)
        self.cbs = W.label("", "muted", True)
        self.diag = W.Table(["Diagnóstico", "Valor", "Referência"], sort=False, tall=5, snug=True)
        self.post = W.group("Energia correlacionada", self.parts, self.cbs)
        self.checks = W.group("Uma só referência basta?", self.diag, W.label("T1 (Lee e Taylor) e D1 acima da referência, ou ocupações naturais longe de 2 e 0, indicam que o sistema pede um método multirreferência.", "muted", True))
        self.unit = W.combo([("eV", "eV"), ("cm⁻¹", "cm⁻¹"), ("kcal/mol", "kcal/mol")], lambda _: self._states())
        self.states = W.Table(["Estado", "E (Eh)", "ΔE", "ΔE NEVPT2"], sort=False, tall=8, snug=True)
        self.states.picked.connect(self._state)
        self.conf = W.Table(["Ocupação ativa", "Peso (%)"], sort=False, tall=8, snug=True)
        self.sbox = W.group("Estados", ("Unidade", self.unit), self.states, self.conf, W.label("2: par de elétrons; u e d: um elétron α ou β; 0: vazio. Os orbitais ativos estão na ordem da tabela abaixo. Só aparecem as configurações com mais de 5%.", "muted", True))
        self.active = W.Table(["Orbital ativo", "Ocupação"], sort=False, tall=10, snug=True)
        self.show = W.button("Ver nos orbitais", self._orbital)
        self.abox = W.group("Orbitais naturais do espaço ativo", self.active, W.row(self.show, None))
        self.g = W.spin(2.0, 1.0, 3.0, lambda _: self.refresh_plot(), 0.01, "", 2)
        self.levels = W.Table(["S total", "E (cm⁻¹)"], sort=False, tall=8, snug=True)
        self.spins = W.label("", "muted", True)
        self.jhead = W.label("", "nature", True)
        self.jbox = W.group("Acoplamento magnético", self.jhead, self.spins, self.levels, ("Fator g", self.g), W.label("Escada de Heisenberg, H = −2J S₁·S₂. O gráfico é χT de um par isolado, sem desdobramento de campo zero.", "muted", True))
        v.addWidget(W.column(self.post, self.checks, self.sbox, self.abox, self.jbox))

    def fill(self):
        c = self.calc.correlation or {}
        q, a, j = c.get("post"), c.get("cas"), c.get("j")
        self.post.setVisible(q is not None)
        self.checks.setVisible(bool(q) and ("t1" in q or "noon" in q))
        self.sbox.setVisible(a is not None)
        self.abox.setVisible(a is not None)
        self.jbox.setVisible(j is not None)
        if q:
            self._post(q)
        if a:
            self._states()
            self.active.fill([[str(a["first"] + k + 1), (o, 4)] for k, o in enumerate(a["occupations"])], list(range(a["orbitals"])))
        if j:
            self._coupling(j)

    def _post(self, q):
        rows = [("Hartree–Fock", q["hf"]), ("MP2", q["mp2"])]
        if "ccsd" in q:
            rows.append(("CCSD além do MP2", q["ccsd"] - q["mp2"]))
        if "triples" in q:
            rows.append(("Triplas (T)", q["triples"]))
        b, small = q.get("cbs"), q["hf"] + q.get("ccsd", q["mp2"]) + q.get("triples", 0)
        if b:
            rows.append(("Extrapolação de base", q["total"] - small))
        rows.append(("Total", q["total"]))
        self.parts.fill([[n, (e, 8), (None if n in ("Hartree–Fock", "Total") else e * HARTREE_KCAL, 2)] for n, e in rows])
        t = ("1 orbital de caroço congelado." if q["core"] == 1 else f"{q['core']} orbitais de caroço congelados.") if q["core"] else "Todos os elétrons correlacionados."
        if b:
            t += f" Limite de base completa por dois pontos (Neese e Valeev, 2011) com a base {b['basis']}: HF {fmt(b['hf'], 6)} Eh e correlação {fmt(b['corr'] + b['delta'], 6)} Eh" + (", com o MP2 extrapolado e o restante calculado na base menor." if b["way"] == "delta" else ".")
        self.cbs.setText(t)
        opened = self.calc.multiplicity != 1
        rows = [[n, (q[k], 4), r] for n, k, r in (("T1", "t1", "0,044" if opened else "0,02"), ("D1", "d1", "0,05")) if k in q]
        if q.get("noon"):
            n = np.array(q["noon"])
            weak, strong = n[n < 1], n[n >= 1.5]
            if len(strong):
                rows.append(["Menor ocupação dos pares", (float(strong.min()), 3), "perto de 2"])
            if len(weak):
                rows.append(["Maior ocupação dos virtuais", (float(weak.max()), 3), "perto de 0"])
        self.diag.fill(rows)

    def _states(self):
        a = (self.calc.correlation or {}).get("cas")
        if not a:
            return
        f = {"eV": HARTREE_EV, "cm⁻¹": HARTREE_CM, "kcal/mol": HARTREE_KCAL}[self.unit.currentData()]
        d = 1 if self.unit.currentData() == "cm⁻¹" else 3
        s = a["states"]
        two = "nevpt2" in s[0]
        self.states.fill([[(k + 1.0, 0), (q["energy"], 8), ((q["energy"] - s[0]["energy"]) * f, d), ((q["nevpt2"] - s[0]["nevpt2"]) * f if two else None, d)] for k, q in enumerate(s)], list(range(len(s))))
        self.states.choose(0)
        self._state(0)

    def _state(self, k):
        s = self.calc.correlation["cas"]["states"][k]
        self.conf.fill([[t, (100 * p, 1)] for t, p in s["configurations"]])

    def _orbital(self):
        a = self.calc.correlation["cas"]
        k = (self.active.selected() or [0])[0]
        self.win.show_panel("orbitals")
        self.win.panels["orbitals"].table.choose((0, a["first"] + k))

    def _pair(self, j):
        n = (j["multiplicity"] - 1 - 2 * j["low_ms"]) / 2
        return n / 2, (j["multiplicity"] - 1 - n) / 2

    def _coupling(self, j):
        v = self.calc.value("J")
        self.jhead.setText(f"J = {fmt(v, 1)} cm⁻¹: acoplamento {'ferromagnético' if v > 0 else 'antiferromagnético'}")
        a, b = self._pair(j)
        z = self.view.frame.numbers
        top = sorted(range(len(j["spins"])), key=lambda i: -abs(j["spins"][i]))[:6]
        self.spins.setText(f"S₁ = {fmt(a, 1)} e S₂ = {fmt(b, 1)}. Spins na solução de simetria quebrada: " + "; ".join(f"{el.SYMBOLS[z[i]]}{i + 1} {fmt(j['spins'][i], 2)}" for i in top if abs(j["spins"][i]) > 0.02) + ".")
        self.levels.fill([[(s, 1), (e, 1)] for s, e in magnetism.ladder(v, a, b)])

    def plot(self):
        c = (self.calc.correlation or {}) if self.calc else {}
        if "j" in c:
            t = np.linspace(2, 300, 300)
            return Plot("χT de um par isolado", "Temperatura (K)", "χT (cm³·K/mol)", [Series(t, magnetism.chi_t(t, self.calc.value("J"), *self._pair(c["j"]), self.g.value()))], zero=True)
        n = c.get("cas", {}).get("occupations") or c.get("post", {}).get("noon")
        if not n:
            return None
        first = c["cas"]["first"] if "cas" in c else 0
        return Plot("Ocupações naturais", "Orbital natural", "Ocupação", [Series(np.arange(first + 1, first + len(n) + 1.0), np.array(n), "", "sticks" if len(n) < 200 else "line", ids=list(range(len(n))), tips=[f"Orbital {first + k + 1}: {fmt(o, 4)}" for k, o in enumerate(n)])], zero=True)


class Nocv(Panel):
    """Canais da interação entre dois fragmentos (ETS-NOCV): energia, carga e densidade transferida de cada par de orbitais."""
    key, title = "nocv", "Canais da interação (NOCV)"

    def build(self, v):
        self.head, self.who, self.sum = W.label("", "title", True), W.label("", "muted", True), W.label("", None, True)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV"], lambda _: self.fill())
        self.table = W.Table(["Par", "ΔE", "%", "|ν| (e)", "1 → 2 (e)"], tall=9)
        self.table.setToolTip("ΔE: energia do par. |ν|: elétrons deslocados. 1 → 2: parte que passa do primeiro para o segundo fragmento; negativo no sentido contrário")
        self.table.picked.connect(lambda k: self.win.plot.select(k))
        self.table.opened.connect(lambda _: self._density())
        self.show = W.button("Densidade deslocada", self._density, primary=True, tip="Δρ do par: azul onde a densidade aumenta, vermelho onde diminui")
        self.lost, self.won = W.button("De onde sai", lambda: self._orbital(0), tip="Orbital que perde carga"), W.button("Para onde vai", lambda: self._orbital(1), tip="Orbital que ganha carga")
        v.addWidget(W.column(self.head, self.who, self.sum, W.row(W.label("Unidade"), self.unit, None), self.table, W.row(self.show, None), W.row(self.lost, self.won, None),
                             W.label("Cada par é um canal da ligação: doação, retrodoação ou polarização. O sinal da coluna 1 → 2 e a densidade deslocada dizem qual. As energias dependem de como os fragmentos foram escolhidos e da carga e do spin dados a eles.", "muted", True)))

    def _factor(self):
        return ENERGY[self.unit.currentData() or "kcal/mol"]

    def fill(self):
        n = self.calc.nocv if self.calc else None
        if n is None:
            return
        f, u = self._factor(), self.unit.currentData()
        z, x = self.calc.frames[-1].numbers, self.calc.frames[-1].coords
        self.head.setText(f"Energia orbital: {fmt(n.orbital * f, 1 if u != 'eV' else 3)} {u}")
        self.who.setText("; ".join(f"fragmento {k + 1}: {Frame(z[q], x[q]).formula}, átomos {W.ranges(q)}" for k, q in enumerate(n.fragments)))
        go = -sum(q[3] for q in n.pairs)
        self.sum.setText(f"Eletrostática e Pauli: {fmt(n.frozen * f, 1 if u != 'eV' else 3)} {u}. Total, sem contrapeso: {fmt((n.orbital + n.frozen) * f, 1 if u != 'eV' else 3)} {u}. "
                         f"Carga líquida do fragmento {1 if go >= 0 else 2} para o {2 if go >= 0 else 1}: {fmt(abs(go), 3)} e.")
        name = lambda k, s: f"{k + 1}" + ("" if s is None else f" {'αβ'[s]}")
        old = (self.table.selected() or [0])[0]
        self.table.fill([[name(k, s), (e * f, 2 if u != "eV" else 3), (100 * e / n.orbital, 1), (v, 3), (-g, 3)] for k, (v, e, s, g) in enumerate(n.pairs)], list(range(len(n.pairs))))
        self.table.choose(old if old < len(n.pairs) else 0)
        for w in (self.show, self.lost, self.won):
            w.setEnabled(n.path is not None and bool(n.pairs))

    def plot(self):
        n = self.calc.nocv if self.calc else None
        if n is None or not n.pairs:
            return None
        f, m = self._factor(), min(12, len(n.pairs))
        k = np.arange(m)
        y = np.array([n.pairs[i][1] * f for i in k])
        return Plot("Contribuição de cada par para a energia orbital", "Par", f"ΔE ({self.unit.currentData()})", [Series(k + 1.0, y, "", "bars", 0, k.tolist(), [f"Par {i + 1}: {fmt(float(v), 2)}" for i, v in enumerate(y)], width=0.35)], zero=True,
                    x_ticks=[(float(i + 1), str(i + 1)) for i in k])

    def picked(self, k):
        self.table.choose(k)

    def _run(self, title, kind, level, mo=None):
        n, view = self.calc.nocv, self.view
        k = (self.table.selected() or [0])[0]
        try:
            w = n.deformation(k) if mo is None else n.wavefunction()
        except (ValueError, OSError) as exc:
            self.win.notify(str(exc)[:1].upper() + str(exc)[1:] + ".")
            return

        def done(vol):
            if view is self.view:
                iso = level
                if mo is None:
                    vol.quantity, vol.comments = "densidade deslocada", (f"Δρ do par {k + 1}",)
                    iso = min(level, float(np.abs(vol.values).max()) / 3)
                self.win.surfaces.set_isosurface(view, "nto", vol, iso, (0.16, 0.38, 0.78), (0.86, 0.32, 0.22), 0.6)
                view.show_model()
        self.win.run(f"Par {k + 1}: {title}", lambda t: fields.compute(w, kind, None if mo is None else (n.place(k)[0], n.place(k)[1] + mo), None, 3.5, t.report, t.is_cancelled), done)

    def _density(self):
        self._run("densidade deslocada", "densidade", 0.003)

    def _orbital(self, side):
        self._run("para onde vai" if side else "de onde sai", "orbital", 0.05, side)


class Fragments(Panel):
    """Distorção de cada fragmento e interação entre eles ao longo de um caminho."""
    key, title = "strain", "Distorção e interação"

    def build(self, v):
        self.head = W.label("", "nature", True)
        self.who = W.label("", "muted", True)
        self.unit = W.combo(["kcal/mol", "kJ/mol"], lambda _: (self.fill(), self.refresh_plot(True)))
        self.split = W.check("Mostrar cada fragmento no gráfico", False, lambda _: self.refresh_plot())
        self.table = W.Table(["Ponto", "ΔE", "Dist. 1", "Dist. 2", "Interação"], sort=False)
        self.table.picked.connect(lambda k: (self.view.go(k), self.win.plot.select(k)))
        v.addWidget(W.column(self.head, self.who, W.row(W.label("Unidade"), self.unit, None), self.split, self.table,
                             W.label("ΔE = distorção 1 + distorção 2 + interação. A distorção é a energia para levar cada fragmento isolado à geometria que ele tem no caminho.", "muted", True)))

    def _terms(self):
        t, b, i = self.calc.strain.terms()
        f = 4.184 if self.unit.currentData() == "kJ/mol" else 1.0
        return t * f, b * f, i * f

    def fill(self):
        s = self.calc.strain
        if s is None:
            return
        t, b, i = self._terms()
        p, u = self.calc.path, self.unit.currentData()
        k = p.ts if p.ts is not None else int(np.argmax(t))
        self.head.setText(f"{'Estado de transição' if p.ts is not None and p.kind == 'irc' else 'Ponto mais alto'}: ΔE = {fmt(t[k], 1)}, distorção {fmt(b[:, k].sum(), 1)}, interação {fmt(i[k], 1)} {u}")
        z = self.view.frame.numbers
        name = lambda ids: Frame(z[ids], self.view.frame.coords[ids]).formula
        self.who.setText("; ".join(f"fragmento {n + 1}: {name(f)}, átomos {W.ranges(f)}" for n, f in enumerate(s.fragments)) + (". Referência: fragmentos isolados otimizados." if s.relaxed else ". Referência: geometria menos distorcida de cada fragmento no caminho."))
        self.table.fill([[(float(p.x[q]), 3), (t[q], 2), (b[0, q], 2), (b[1, q], 2), (i[q], 2)] for q in range(len(t))], list(range(len(t))))
        self.table.choose(k)

    def plot(self):
        if self.calc is None or self.calc.strain is None:
            return None
        t, b, i = self._terms()
        x, ids = np.asarray(self.calc.path.x, float), list(range(len(t)))
        rows = [("Total", t), ("Distorção", b.sum(0)), ("Interação", i)] + ([("Fragmento 1", b[0]), ("Fragmento 2", b[1])] if self.split.isChecked() else [])
        return Plot("Distorção e interação", self.calc.path.x_label, f"Energia ({self.unit.currentData()})", [Series(x, y, n, slot=k, ids=ids) for k, (n, y) in enumerate(rows)], zero=True)

    def picked(self, k):
        self.view.show_model()
        self.table.choose(k)
        self.view.go(k)
