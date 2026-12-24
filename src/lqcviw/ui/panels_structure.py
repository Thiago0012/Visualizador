"""Painéis de estrutura: seleção, exibição, construção, ensemble, trajetória, cristal e rede reacional."""
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QGridLayout, QLineEdit, QSizePolicy, QToolButton, QTreeWidget, QTreeWidgetItem, QWidget

from ..core import elements as el
from ..core.geometry import measure, measured_atoms, to_fractional
from ..core.units import fmt, sci
from ..editor import build as eb
from ..render import formula
from ..render.scene import PALETTES, PRESETS, REPRESENTATIONS, element_color, plane_mesh, scheme_name
from ..science import conformers, crystal, crystal_surface, displacements, dynamics, fields
from . import theme, widgets as W
from .measures import NAMES, atom_text, value_text
from .panels import Panel
from .plot import Plot, Series
from .viewer import LOOK, Surface


def atom_name(f, i):
    return f"{el.SYMBOLS[f.numbers[i]]}{i + 1}"


def ring_pair(x, ids):
    """Empilhamento de dois anéis medidos centro a centro: ângulo entre os planos, distância entre planos e deslizamento."""
    if len(ids) != 2 or not all(isinstance(e, tuple) for e in ids):
        return ""
    c = [x[list(e)].mean(0) for e in ids]
    n = [np.linalg.svd(x[list(e)] - q)[2][2] for e, q in zip(ids, c)]
    d = c[1] - c[0]
    h = abs(d @ n[0])
    return (f"Anéis: ângulo entre os planos {fmt(float(np.degrees(np.arccos(min(1, abs(n[0] @ n[1]))))), 1)}°; distância do centro ao outro plano {fmt(float(h), 3)} Å; "
            f"deslizamento {fmt(float(np.sqrt(max(0, d @ d - h * h))), 3)} Å.")


class Selection(Panel):
    key, title = "selection", "Seleção"

    def build(self, v):
        self.head = W.label("", "title", True)
        self.info = W.label("", None, True)
        self.value = W.spin(0, -360, 1000, None, 0.01, "", 4)
        self.whole = W.check("Mover o fragmento ligado", True)
        self.apply = W.button("Aplicar", self._set, primary=True)
        self.edit = W.group("Coordenada interna", ("Valor", self.value), self.whole, W.row(self.apply, None))
        self.order = W.combo([(1.0, "simples"), (2.0, "dupla"), (3.0, "tripla"), (1.5, "aromática"), ("coordination", "coordenação"), ("ionic", "iônica"), ("partial", "parcial"), (None, "nenhuma")])
        self.bond = W.group("Ligação entre os dois átomos", ("Tipo", self.order), W.row(W.button("Definir", self._bond), None))
        self.query = QLineEdit(placeholderText="ex.: C, Fe, 1-12, 20")
        self.query.returnPressed.connect(self._query)
        self.rep = W.combo([("", "global"), *[(k, t) for k, t in REPRESENTATIONS.items() if k != "formula"]], self._rep)
        self.color = W.ColorButton((0.8, 0.8, 0.8), "Cor dos átomos selecionados")
        self.color.changed.connect(self._color)
        self.scale = W.spin(1.0, 0.1, 5, self._scale, 0.1, "×", 2)
        self.alpha = W.spin(100, 0, 100, self._alpha, 5, " %")
        self.look = W.group("Aparência dos átomos", ("Representação", self.rep), ("Cor", W.row(self.color, W.button("Restaurar", self._reset), None)), ("Raio", self.scale), ("Opacidade", self.alpha),
                            W.row(W.button("Ocultar", self._hide), W.button("Isolar", self._isolate), W.button("Mostrar tudo", self._show), None))
        self.measures = W.Table(["Tipo", "Pontos", "Valor"], snug=True, tall=8)
        self.measures.picked.connect(lambda k: self.view.viewer.choose_measure(k))
        self.mbox = W.group("Medidas", self.measures, W.row(W.button("Remover", self._drop), W.button("Remover todas", self._clear), W.button("Evolução", self._series), None),
                            W.row(W.button("Copiar tabela", self._copy), W.button("Aparência…", lambda: self.win.measure_look()), None))
        self.mbox.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.rings = W.label("", "muted", True)
        self.table = W.Table(["Átomo", "x (Å)", "y (Å)", "z (Å)"])
        v.addWidget(W.column(W.row(self.query, W.button("Selecionar", self._query)), W.row(W.button("Tudo", self.all), W.button("Inverter", self.invert), W.button("Fragmento", self.fragment), W.button("Vizinhos", self.grow), None),
                             self.mbox, self.rings, self.head, self.info, self.edit, self.bond, self.look, self.table))

    def fill(self):
        view = self.view.viewer
        f, s = view.frame, [i for i in view.selection if i < len(view.frame.numbers)] if view.frame is not None else []
        if f is None:
            return
        n = len(s)
        x = f.coords
        self.head.setText("Nada selecionado" if not n else " – ".join(atom_name(f, i) for i in s) if n <= 4 else f"{n} átomos selecionados")
        t = "Clique em um átomo; Ctrl adiciona; Shift e arraste seleciona uma região; duplo clique seleciona a molécula."
        if n == 1:
            i = s[0]
            z = int(f.numbers[i])
            t = f"{el.NAMES[z]}, Z = {z}, massa {fmt(float(el.MASSES[z]), 3)} u\nx = {fmt(x[i, 0], 5)}  y = {fmt(x[i, 1], 5)}  z = {fmt(x[i, 2], 5)} Å"
            if f.cell is not None:
                q = to_fractional(x[i:i + 1], f.cell)[0]
                t += f"\nFracionárias: {fmt(q[0], 5)}  {fmt(q[1], 5)}  {fmt(q[2], 5)}"
            near = [b for b in view.bonds if i in (b.a, b.b) and b.kind not in ("contact",)]
            for b in near[:14]:
                j = b.b if b.a == i else b.a
                d = np.linalg.norm(x[j] + (np.asarray(b.shift) * (1 if b.a == i else -1) @ f.cell if f.cell is not None else 0) - x[i])
                kind = {"covalent": {1.0: "simples", 2.0: "dupla", 3.0: "tripla"}.get(float(b.order), f"ordem {fmt(b.order, 2)}"), "aromatic": "aromática", "coordination": "coordenação", "ionic": "iônica",
                        "metallic": "metálica", "partial": "parcial", "hbond": "ligação de hidrogênio"}[b.kind]
                t += f"\n{atom_name(f, j)}: {fmt(float(d), 4)} Å, {kind} ({b.source}{'; ' + b.note if b.note else ''})"
        elif 2 <= n <= 4:
            val = measure(x, s)
            t = {2: "Distância", 3: "Ângulo", 4: "Diedro"}[n] + ": " + fmt(val, 4) + (" Å" if n == 2 else "°")
            if n == 2:
                b = next((b for b in view.bonds if {b.a, b.b} == set(s)), None)
                if b is not None:
                    t += f"\nLigação: ordem {fmt(b.order, 2)}, origem: {b.source}"
                    self.order.setCurrentIndex(max(0, self.order.findData(b.kind if b.kind in ("coordination", "ionic", "partial") else float(b.order))))
                else:
                    self.order.setCurrentIndex(self.order.count() - 1)
            self.value.setRange(0.1 if n == 2 else -360, 1000 if n == 2 else 360)
            self.value.setDecimals(4 if n == 2 else 2)
            self.value.setSingleStep(0.01 if n == 2 else 1)
            self.value.setValue(val)
        elif n > 4:
            c = x[s].mean(0)
            t = f"Fórmula {el.formula(f.numbers[s])}\nCentro: {fmt(c[0], 4)}  {fmt(c[1], 4)}  {fmt(c[2], 4)} Å"
        self.info.setText(t)
        self.edit.setVisible(2 <= n <= 4 and self.view.session is not None)
        self.bond.setVisible(n == 2)
        self.look.setVisible(n > 0)
        self.table.setVisible(n > 0)
        if n:
            self.color.set(view.overrides.colors.get(s[0], el.COLORS[f.numbers[s[0]]]))
            for w, d, k in ((self.scale, view.overrides.scale, 1.0), (self.alpha, view.overrides.alpha, 1.0)):
                w.blockSignals(True)
                w.setValue(d.get(s[0], k) * (100 if w is self.alpha else 1))
                w.blockSignals(False)
            self.rep.blockSignals(True)
            self.rep.setCurrentIndex(max(0, self.rep.findData(view.overrides.representation.get(s[0], ""))))
            self.rep.blockSignals(False)
        self.table.fill([[atom_name(f, i), *((float(q), 5) for q in x[i])] for i in s[:3000]])
        m = view.measures
        see = [k for k, ids in enumerate(m) if max(measured_atoms(ids)) < len(x)]
        self.measures.fill([[NAMES[len(m[k])], " – ".join(atom_text(f, e) for e in m[k]), W.NumItem(measure(x, m[k]), 3, value_text(measure(x, m[k]), len(m[k]), LOOK))] for k in see], see)
        self.mbox.setVisible(bool(m))
        k = view.measure_chosen
        if k in see:
            self.measures.choose(k)
        self.rings.setText(ring_pair(x, m[k]) if k in see else "")
        self.rings.setVisible(bool(self.rings.text()))

    def _query(self):
        ids, f = [], self.view.viewer.frame
        try:
            for t in self.query.text().replace(";", ",").split(","):
                t = t.strip()
                if not t:
                    continue
                if t[0].isdigit():
                    a, _, b = t.partition("-")
                    ids += range(int(a) - 1, int(b or a))
                else:
                    z = el.atomic_number(t)
                    ids += np.flatnonzero(f.numbers == z).tolist()
        except ValueError as exc:
            self.win.notify(f"Seleção inválida: {exc}")
            return
        self.view.viewer.set_selection([i for i in ids if 0 <= i < len(f.numbers)])

    def all(self):
        self.win.active.viewer.set_selection(range(len(self.win.active.viewer.frame.numbers)))

    def invert(self):
        v = self.win.active.viewer
        s = set(v.selection)
        v.set_selection([i for i in range(len(v.frame.numbers)) if i not in s])

    def fragment(self):
        from ..core.bonding import molecules
        v = self.win.active.viewer
        s = set(v.selection)
        v.set_selection([i for m in molecules(len(v.frame.numbers), v.bonds) if s & set(m) for i in m])

    def grow(self):
        v = self.win.active.viewer
        s = list(v.selection)
        have = set(s)
        for b in v.bonds:
            if b.kind in ("hbond", "contact"):
                continue
            if b.a in have and b.b not in s:
                s.append(b.b)
            if b.b in have and b.a not in s:
                s.append(b.a)
        v.set_selection(s)

    def _set(self):
        s = self.view.session
        try:
            s.set_internal(self.view.viewer.selection, self.value.value(), self.whole.isChecked())
        except ValueError as exc:
            self.win.notify(str(exc)[:1].upper() + str(exc)[1:])

    def _bond(self):
        a, b = self.view.viewer.selection
        o = self.order.currentData()
        kind = o if isinstance(o, str) else None
        if self.view.session is not None:
            if o is None:
                self.view.session.delete_bond(a, b)
            else:
                self.view.session.set_bond(a, b, 1.0 if kind else o, kind)
        else:
            self.view.correct_bond(a, b, None if o is None else 1.0 if kind else o, kind)
        self.fill()

    def _each(self, name, value):
        v = self.view.viewer
        d = getattr(v.overrides, name)
        for i in v.selection:
            if value is None:
                d.pop(i, None)
            else:
                d[i] = value
        v.refresh()

    def _color(self, c):
        self._each("colors", c)

    def _reset(self):
        for k in ("colors", "scale", "alpha", "representation"):
            self._each(k, None)
        self.fill()

    def _scale(self, x):
        self._each("scale", None if x == 1 else x)

    def _alpha(self, x):
        self._each("alpha", None if x == 100 else x / 100)

    def _rep(self, r):
        self._each("representation", r or None)

    def _hide(self):
        v = self.view.viewer
        v.hidden = np.zeros(len(v.frame.numbers), bool) if v.hidden is None else v.hidden
        v.hidden[v.selection] = True
        v.set_selection([])

    def _isolate(self):
        v = self.view.viewer
        v.hidden = np.ones(len(v.frame.numbers), bool)
        v.hidden[v.selection] = False
        v.refresh()

    def _show(self):
        self.view.viewer.hidden = None
        self.view.viewer.refresh()

    def _drop(self):
        s = self.measures.selected()
        if s:
            self.view.viewer.drop_measure(s[0])

    def _clear(self):
        self.view.viewer.clear_measures()
        self.fill()

    def _copy(self):
        t = self.measures
        QApplication.clipboard().setText("\n".join("\t".join(t.item(r, c).text() for c in range(3)) for r in range(t.rowCount())))
        self.win.notify("Medidas copiadas: cole em uma planilha ou no texto.")

    def change(self, ids):
        """Leva uma medida para o campo de edição da coordenada interna."""
        self.view.viewer.set_selection(ids)
        self.value.setFocus()
        self.value.selectAll()

    def _series(self):
        s = self.measures.selected()
        ids = self.view.viewer.measures[s[0]] if s else tuple(self.view.viewer.selection)
        if len(ids) not in (2, 3, 4) or len(self.view.frames) < 2:
            self.win.notify("Selecione uma medida (ou 2 a 4 átomos) em um documento com várias geometrias.")
            return
        n = len(self.view.frames[0].numbers)
        if any(i >= n for e in ids for i in (e if isinstance(e, tuple) else (e,))):
            self.win.notify("A medida usa a cópia de um átomo em outra célula. Exiba o cristal como no arquivo e meça de novo.")
            return
        y = dynamics.series(self.view.frames, ids)
        f = self.view.frame
        self.win.show_custom_plot(Plot(" – ".join(atom_text(f, e) for e in ids), "Geometria", {2: "Distância (Å)", 3: "Ângulo (°)", 4: "Diedro (°)"}[len(ids)],
                                       [Series(np.arange(1, len(y) + 1.0), y, ids=list(range(len(y))))]), lambda k: self.view.go(k))


class Display(Panel):
    key, title = "display", "Exibição"

    def build(self, v):
        self.preset = W.combo([""], self._preset)
        self._names = None
        self.erase = W.button("Apagar", lambda: self.win.delete_scheme(self.preset.currentData()))
        self.palette_ = W.combo(list(PALETTES), lambda k: (self._set("palette", k), self._elem(self.elem.currentData())))
        self.weak = W.combo([("dash", "tracejadas"), ("bead", "pontilhadas")], lambda k: self._set("weak", k))
        self.hyd = W.combo(list(formula.HYDROGENS.items()), lambda k: self._set("hydrogens", k))
        self.carb = W.combo(list(formula.CARBONS.items()), lambda k: self._set("formula_carbons", k))
        self.rep = W.combo([(k, t) for k, t in REPRESENTATIONS.items() if k != "hidden"], lambda r: self._set("representation", r))
        self.nums, self.checks = {}, {}
        self.arrows = W.arrows(self.win)

        def num(key, lo, hi, step, dec=2):
            w = W.spin(0, lo, hi, lambda x, k=key: self._set(k, x), step, "", dec)
            self.nums[key] = w
            return w

        def chk(key, text, tip=None):
            w = W.check(text, False, lambda x, k=key: self._set(k, x), tip)
            self.checks[key] = w
            return w
        self.labels = W.combo([("", "nenhum"), "elemento", "número", "elemento e número", "propriedade", "resíduo"], self._labels)
        self.lsize = W.spin(12, 6, 48, self._lsize, suffix=" px")
        self.lsel = W.check("Só nos selecionados", False, self._lsel)
        self.lens = W.check("Comprimento das ligações", False, self._lens)
        self.bg = W.ColorButton((1, 1, 1), "Cor de fundo")
        self.bg.changed.connect(lambda c: self._set("background", c))
        self.bcol = W.ColorButton((0.62, 0.65, 0.69), "Cor das ligações")
        self.bcol.changed.connect(lambda c: self._set("bond_color", c))
        self.proj = W.combo([(False, "perspectiva"), (True, "ortográfica")], self._proj)
        self.elem = W.combo([(6, "C")], self._elem)
        self.ecol = W.ColorButton((0.4, 0.4, 0.4), "Cor do elemento")
        self.ecol.changed.connect(self._ecol)
        self.esize = W.spin(1.0, 0.2, 4, self._esize, 0.1, "×", 2)
        v.addWidget(W.column(
            W.group("Esquema visual", self.preset, W.row(W.button("Galeria…", self.win.scheme_gallery), W.button("Gravar…", self.win.save_scheme), self.erase, None)),
            W.group("Setas do movimento", ("Setas", self.arrows)),
            W.group("Representação", ("Modelo", self.rep), ("Cores", self.palette_), ("Hidrogênios", self.hyd), chk("same_size", "Átomos do mesmo tamanho"), chk("vdw_shell", "Esferas de van der Waals"), chk("flat", "Cor chapada, sem luz"), ("Raio dos átomos", num("atom_scale", 0.05, 1, 0.02)), ("Raio das ligações", num("bond_radius", 0.01, 0.5, 0.01, 3)),
                    ("Raio dos bastões", num("stick_radius", 0.01, 0.6, 0.01, 3)), ("Arame", num("wire_radius", 0.005, 0.1, 0.005, 3))),
            W.group("Ligações e contatos", chk("multiple_bonds", "Ligações múltiplas"), chk("two_color", "Duas cores"), ("Cor única", W.row(self.bcol, None)), chk("mark_inferred", "Tracejar ligações inferidas", "Ligações que não vieram do arquivo nem do usuário"),
                    chk("show_hbonds", "Ligações de hidrogênio"), chk("show_contacts", "Contatos intermoleculares", "Pares mais próximos que a soma dos raios de van der Waals"), ("Linhas", self.weak),
                    chk("polyhedra", "Poliedros de coordenação"), chk("ribbon", "Fita de proteína")),
            W.group("Fórmula 2D", ("Rótulos de C", self.carb), chk("formula_groups", "Condensar grupos (NO₂, CF₃, CO₂H)"), chk("formula_color", "Letras na cor do elemento")),
            W.group("Rótulos", ("Conteúdo", self.labels), ("Tamanho", self.lsize), self.lsel, self.lens),
            W.group("Elemento", ("Símbolo", self.elem), ("Cor", W.row(self.ecol, W.button("Restaurar", self._ereset), None)), ("Raio", self.esize)),
            W.group("Câmera e luz", ("Projeção", self.proj), ("Fundo", W.row(self.bg, None)), ("Ambiente", num("ambient", 0, 1, 0.05)), ("Difusa", num("diffuse", 0, 1.5, 0.05)), ("Brilho", num("specular", 0, 1, 0.05)),
                    ("Polimento", num("shininess", 2, 200, 5, 0)), ("Sombra de contato", num("ao", 0, 1, 0.05)), ("Contorno", num("outline", 0, 1, 0.05)), ("Profundidade", num("fog", 0, 1, 0.05)), chk("show_axes", "Eixos"), chk("show_cell", "Célula unitária")),
            W.row(W.button("Usar como padrão", lambda: self.win.set_default_style(self.view.viewer.style_)), None)))

    def fill(self):
        s = self.view.viewer.style_
        v = self.view.viewer
        for w, val in [(self.nums[k], getattr(s, k)) for k in self.nums] + [(self.lsize, v.label_size)]:
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)
        for w, val in [(self.checks[k], getattr(s, k)) for k in self.checks] + [(self.lsel, v.label_selected), (self.lens, v.bond_lengths)]:
            w.blockSignals(True)
            w.setChecked(val)
            w.blockSignals(False)
        mine = self.win.user_schemes()
        now = scheme_name(s, mine)
        names = [*(["(personalizado)"] if now is None else []), *mine, *PRESETS]
        self.preset.blockSignals(True)
        if names != self._names:
            self._names = names
            self.preset.clear()
            for k in names:
                self.preset.addItem(k, k)
        self.preset.setCurrentIndex(0 if now is None else self.preset.findData(now))
        self.preset.blockSignals(False)
        self.erase.setEnabled(now in mine)
        for w, d in ((self.palette_, s.palette), (self.weak, s.weak), (self.hyd, s.hydrogens), (self.carb, s.formula_carbons), (self.rep, s.representation), (self.labels, v.labels), (self.proj, v.camera.ortho)):
            w.blockSignals(True)
            w.setCurrentIndex(max(0, w.findData(d)))
            w.blockSignals(False)
        self.bg.set(s.background)
        self.bcol.set(s.bond_color)
        if v.frame is not None:
            zs = sorted({int(z) for z in v.frame.numbers})
            if [self.elem.itemData(i) for i in range(self.elem.count())] != zs:
                self.elem.blockSignals(True)
                self.elem.clear()
                for z in zs:
                    self.elem.addItem(el.SYMBOLS[z], z)
                self.elem.blockSignals(False)
            self._elem(self.elem.currentData())

    def _set(self, key, val):
        if self.view is None:
            return
        setattr(self.view.viewer.style_, key, val)
        if key in ("show_hbonds", "show_contacts"):
            self.view.show_frame(self.view.index)
        elif self.view.mode_index is not None:
            self.view.pose(self.view._phase)
        self.view.viewer.refresh()
        self.fill()

    def _preset(self, name):
        if self.view is not None and name in (*self.win.user_schemes(), *PRESETS):
            self.win.apply_scheme(name)

    def _labels(self, k):
        self.view.viewer.labels = k
        self.view.viewer.refresh()

    def _lsize(self, k):
        self.view.viewer.label_size = k
        self.view.viewer.refresh()

    def _lsel(self, k):
        self.view.viewer.label_selected = k
        self.view.viewer.refresh()

    def _lens(self, k):
        self.view.viewer.bond_lengths = k
        self.view.viewer.refresh()

    def _proj(self, k):
        self.view.viewer.camera.ortho = k
        self.view.viewer.update_view()

    def _elem(self, z):
        if z is None or self.view is None:
            return
        s = self.view.viewer.style_
        self.ecol.set(element_color(s, z))
        self.esize.blockSignals(True)
        self.esize.setValue(s.element_scale.get(z, 1.0))
        self.esize.blockSignals(False)

    def _ecol(self, c):
        self.view.viewer.style_.element_colors[self.elem.currentData()] = c
        self.view.viewer.refresh()

    def _esize(self, x):
        self.view.viewer.style_.element_scale[self.elem.currentData()] = x
        self.view.viewer.refresh()

    def _ereset(self):
        s, z = self.view.viewer.style_, self.elem.currentData()
        s.element_colors.pop(z, None)
        s.element_scale.pop(z, None)
        self._elem(z)
        self.view.viewer.refresh()


LAYOUT = [(1, 0, 0), (2, 0, 17), *((z, 1, z - 3 if z < 5 else z + 7) for z in range(3, 11)), *((z, 2, z - 11 if z < 13 else z - 1) for z in range(11, 19)), *((z, 3, z - 19) for z in range(19, 37)),
          *((z, 4, z - 37) for z in range(37, 55)), (55, 5, 0), (56, 5, 1), *((z, 5, z - 69) for z in range(72, 87)), (87, 6, 0), (88, 6, 1), *((z, 6, z - 101) for z in range(104, 119)),
          *((z, 8, z - 54) for z in range(57, 72)), *((z, 9, z - 86) for z in range(89, 104))]


class PeriodicTable(QWidget):
    chosen = Signal(int)

    def __init__(self):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(0)
        self.buttons = {}
        for z, r, c in LAYOUT:
            b = QToolButton()
            b.setText(el.SYMBOLS[z])
            b.setFixedSize(19, 20)
            b.setCheckable(True)
            col = el.COLORS[z] * 0.45 + 0.55
            ink = "#14181f"
            b.setStyleSheet(f"QToolButton{{font-size:7.5pt;padding:0;border:1px solid {theme.current.panel};border-radius:3px;color:{ink};background:{QColor.fromRgbF(*map(float, col)).name()};}}"
                            f"QToolButton:checked{{border:2px solid {theme.current.accent};}} QToolButton:hover{{border:1px solid {theme.current.text};}}")
            b.setToolTip(f"{el.NAMES[z]} ({z})")
            b.setAccessibleName(el.NAMES[z])
            b.clicked.connect(lambda _, q=z: self.pick(q))
            g.addWidget(b, r, c)
            self.buttons[z] = b
        g.setRowMinimumHeight(7, 5)

    def pick(self, z):
        for q, b in self.buttons.items():
            b.setChecked(q == z)
        self.chosen.emit(z)


class Build(Panel):
    key, title = "build", "Construir"

    def build(self, v):
        self.z, self.frag = 6, None
        self.tool = W.combo([("atom", "Átomo: clique para adicionar ou ligar"), ("change", "Trocar elemento"), ("frag", "Ligar fragmento ao átomo clicado"), ("del", "Apagar átomo"), ("sel", "Selecionar")], self._tool)
        self.order = W.combo([(1.0, "simples"), (2.0, "dupla"), (3.0, "tripla"), (1.5, "aromática")])
        self.pt = PeriodicTable()
        self.pt.chosen.connect(self._element)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(190)
        groups = {}
        for name, f in eb.library().items():
            g = groups.get(f["group"])
            if g is None:
                g = groups[f["group"]] = QTreeWidgetItem(self.tree, [f["group"]])
            QTreeWidgetItem(g, [name]).setData(0, Qt.UserRole, name)
        self.tree.currentItemChanged.connect(self._frag)
        self.tree.itemDoubleClicked.connect(lambda i, _: self._insert())
        self.smiles = QLineEdit(placeholderText="SMILES, ex.: c1ccccc1O")
        self.smiles.returnPressed.connect(self._smiles)
        self.metal = W.combo([(z, el.SYMBOLS[z]) for z in sorted(el.METALS) if z < 104], None, 26)
        self.geo = W.combo([(k, g[0]) for k, g in eb.GEOMETRIES.items()], None, "octaédrica")
        self.lig = W.combo([n for n, f in eb.library().items() if f["group"] == "Ligantes"])
        self.charge = W.spin(0, -20, 20, lambda _: self._charge())
        self.mult = W.spin(1, 1, 20, lambda _: self._charge())
        self.spin_note = W.label("", "warn", True)
        self.cons = W.Table(["Restrição", "Valor"], sort=False)
        self.cons.setMaximumHeight(110)
        self.pt.pick(6)
        v.addWidget(W.column(
            W.label("Clique: adiciona. Arraste entre átomos: liga. Alt e arraste: move. Alt+Shift e arraste: gira.", "muted", True),
            W.group("Ferramenta", ("Clique", self.tool), ("Ordem", self.order), self.pt),
            W.group("Hidrogênios e limpeza", W.row(W.button("Completar H", self.add_h), W.button("Remover H", self.del_h), None), W.row(W.button("Otimizar (campo de força)", lambda: self.win.quick_optimize(), "optimize"), None),
                    W.row(W.button("Recalcular ligações", lambda: self._do(lambda s: s.reperceive())), None)),
            W.group("Fragmentos", self.tree, W.row(W.button("Inserir solto", self._insert), W.button("Ligar à seleção", self._attach), None), W.row(self.smiles, W.button("Gerar 3D", self._smiles))),
            W.group("Complexo de coordenação", ("Metal", self.metal), ("Geometria", self.geo), ("Ligante", self.lig), W.row(W.button("Montar", self._complex), None)),
            W.group("Carga e spin", ("Carga", self.charge), ("Multiplicidade", self.mult), self.spin_note),
            W.group("Transformar", W.row(W.button("Duplicar", lambda: self._do(lambda s: s.duplicate(self._ids()))), W.button("Espelhar", lambda: self._do(lambda s: s.mirror())), W.button("Centralizar", lambda: self._do(lambda s: s.center())), None),
                    W.row(W.button("Alinhar aos eixos", lambda: self._do(lambda s: s.align_axes())), W.button("Combinar com…", lambda: self.win.combine()), None)),
            W.group("Restrições (otimização e TS)", self.cons, W.row(W.button("Fixar medida", self._constrain), W.button("Remover", self._unconstrain), None),
                    W.row(W.button("Congelar átomos", lambda: self._do(lambda s: s.freeze(self.view.viewer.selection))), W.button("Liberar", lambda: self._do(lambda s: s.freeze(self._ids(), False))), None))))

    def _ids(self):
        s = self.view.viewer.selection
        return s if s else list(range(len(self.view.session.state.numbers)))

    def fill(self):
        s = self.view.session
        self.setEnabled(s is not None)
        if s is None:
            return
        for w, k in ((self.charge, s.state.charge), (self.mult, s.state.multiplicity)):
            w.blockSignals(True)
            w.setValue(k)
            w.blockSignals(False)
        self.spin_note.setText("" if s.spin_consistent else "Carga e multiplicidade incompatíveis com o número de elétrons.")
        f = s.frame
        rows = [[" – ".join(atom_name(f, i) for i in ids), (val, 4 if len(ids) == 2 else 2)] for ids, val in s.state.constraints]
        if s.state.frozen:
            rows.append([f"{len(s.state.frozen)} átomo(s) congelado(s)", ""])
        self.cons.fill(rows)

    def _do(self, fn):
        s = self.view.session if self.view else None
        if s is None:
            return None
        try:
            return fn(s)
        except (ValueError, IndexError) as exc:
            t = str(exc)
            self.win.notify(t[:1].upper() + t[1:])
            return None

    def _tool(self, k):
        if self.view is not None:
            self.view.viewer.mode = "select" if k == "sel" else "build"

    def _element(self, z):
        self.z = z
        if hasattr(self, "tool") and self.tool.currentData() not in ("atom", "change"):
            self.tool.setCurrentIndex(0)

    def _frag(self, i, _=None):
        self.frag = i.data(0, Qt.UserRole) if i else None
        if self.frag:
            self.tool.setCurrentIndex(self.tool.findData("frag"))

    def add_h(self):
        n = self._do(lambda s: s.add_hydrogens(self.view.viewer.selection or None))
        if n == 0:
            self.win.notify("As valências usuais já estão completas.")

    def del_h(self):
        self._do(lambda s: s.remove_hydrogens(self.view.viewer.selection or None))

    def _insert(self):
        if not self.frag:
            self.win.notify("Escolha um fragmento na lista.")
            return
        z, x, b, _ = eb.fragment(self.frag)
        self._do(lambda s: s.insert(z, x, b, f"Inserir {self.frag}"))
        self.view.viewer.fit()

    def _attach(self):
        s = self.view.viewer.selection
        if not self.frag or len(s) != 1:
            self.win.notify("Escolha um fragmento e selecione um único átomo.")
            return
        self._do(lambda q: q.attach_fragment(self.frag, s[0]))

    def _smiles(self):
        from ..engines.forcefield import from_smiles
        t, view = self.smiles.text(), self.view
        if not t.strip():
            return

        def done(r):
            f, b, _, q = r
            empty = not len(view.session.state.numbers)
            view.session.insert(f.numbers, f.coords, b, "Inserir SMILES")
            if empty and q:
                view.session.set_charge(q, 1)
            view.viewer.fit(reorient=empty)
        self.win.run("Gerando geometria 3D", lambda _: from_smiles(t), done)

    def _complex(self):
        g = self.geo.currentData()

        def fn(s):
            z, x, b = eb.complex_(self.metal.currentData(), g, [self.lig.currentData()] * len(eb.GEOMETRIES[g][1]))
            s.insert(z, x, b, "Montar complexo")
        self._do(fn)
        self.view.viewer.fit()

    def _charge(self):
        self._do(lambda s: s.set_charge(self.charge.value(), self.mult.value()))

    def _constrain(self):
        ids = self.view.viewer.selection
        if len(ids) not in (2, 3, 4):
            self.win.notify("Selecione 2, 3 ou 4 átomos para fixar uma distância, ângulo ou diedro.")
            return
        self._do(lambda s: s.constrain(ids, measure(s.state.coords, ids)))

    def _unconstrain(self):
        k = self.cons.selected()
        if k and k[0] < len(self.view.session.state.constraints):
            self._do(lambda s: s.remove_constraint(k[0]))
        elif k:
            self._do(lambda s: s.freeze(list(s.state.frozen), False))

    # Cliques no 3D
    def clicked_empty(self, pos):
        if self.tool.currentData() in ("atom", "change"):
            self._do(lambda s: s.add_atom(self.z, pos))
        elif self.tool.currentData() == "frag" and self.frag:
            z, x, b, _ = eb.fragment(self.frag)
            self._do(lambda s: s.insert(z, x - x.mean(0), b, f"Inserir {self.frag}", pos))

    def clicked_atom(self, i):
        k = self.tool.currentData()
        if k == "atom":
            self._do(lambda s: s.grow(i, self.z, self.order.currentData()))
        elif k == "change":
            self._do(lambda s: s.set_element([i], self.z))
        elif k == "del":
            self._do(lambda s: s.delete([i]))
        elif k == "frag" and self.frag:
            self._do(lambda s: s.attach_fragment(self.frag, i))
        else:
            self.view.viewer.set_selection([i])

    def drew_bond(self, a, b):
        self._do(lambda s: s.set_bond(a, b, self.order.currentData()))


class Ensemble(Panel):
    key, title = "ensemble", "Confôrmeros"

    def build(self, v):
        self.rmsd = W.spin(0.5, 0.01, 10, None, 0.05, " Å", 3)
        self.T = W.spin(298.15, 1, 3000, None, 10, " K", 2)
        self.window = W.spin(0, 0, 200, None, 1, " kcal/mol", 1)
        self.window.setSpecialValueText("sem corte")
        self.heavy = W.check("RMSD só com átomos pesados", True)
        self.table = W.Table(["Nº", "ΔE (kcal/mol)", "Pop. (%)", "RMSD (Å)", "Grupo"])
        self.table.picked.connect(lambda k: self.view.go(k))
        self.note = W.label("", "muted", True)
        self.result = None
        v.addWidget(W.column(W.group("Análise", ("Limiar de grupo", self.rmsd), ("Temperatura", self.T), ("Janela de energia", self.window), self.heavy, W.row(W.button("Analisar", self.run, primary=True), None)),
                             self.table, self.note, W.row(W.button("Extrair representantes", self._leaders), W.button("Remover duplicatas", self._dedupe), None),
                             W.row(W.button("Exportar conjunto…", lambda: self.win.export_structure(True)), W.button("Preparar refinamento…", self._refine), None)))

    def bind(self, view):
        if view is not self.view:
            self.result = None
            self.table.fill([])
        super().bind(view)
        if self.result is None and len(view.frames) <= 400 and self.isVisible():
            self.run()

    def run(self):
        view = self.view
        fr = view.frames
        if len(fr) < 2:
            self.note.setText("São necessários pelo menos dois confôrmeros.")
            return
        b = view.bonds_for(fr[0])
        w = self.window.value() or None

        def done(r):
            if view is not self.view:
                return
            self.result = r
            self.table.fill([[(c.index + 1.0, 0), (c.relative, 3), (None if c.population is None else 100 * c.population, 2), (c.rmsd, 3), (c.cluster + 1.0, 0)] for c in r], [c.index for c in r])
            n = max(c.cluster for c in r) + 1
            t = f"{len(r)} confôrmeros em {n} grupo(s). RMSD ao mais estável, com permutação de átomos equivalentes."
            if r[0].relative is not None:
                t += " Populações de Boltzmann com as energias do arquivo (sem correção térmica)."
            else:
                t += " O arquivo não informa energias; as populações não são calculadas."
            self.note.setText(t)
            self.refresh_plot()
        self.win.run("Analisando confôrmeros", lambda k: conformers.analyse(fr, b, self.rmsd.value(), self.T.value(), w, self.heavy.isChecked(), k.is_cancelled), done)

    def plot(self):
        r = self.result
        if not r or r[0].relative is None:
            return None
        return Plot("Energias do ensemble", "RMSD ao mais estável (Å)", "ΔE (kcal/mol)", [Series(np.array([c.rmsd for c in r]), np.array([c.relative for c in r]), "", "points", ids=[c.index for c in r],
                    tips=[f"Confôrmero {c.index + 1}: {fmt(c.relative, 2)} kcal/mol, grupo {c.cluster + 1}" for c in r])], zero=True)

    def picked(self, k):
        self.table.choose(k)
        self.view.go(k)

    def _leaders(self):
        if not self.result:
            self.win.notify("Analise o ensemble antes.")
            return
        seen, out = set(), []
        for c in self.result:
            if c.cluster not in seen:
                seen.add(c.cluster)
                out.append(self.view.frames[c.index].copy())
        self.win.new_ensemble(out, f"{self.view.doc.name} (representantes)", self.calc)

    def _dedupe(self):
        view, fr = self.view, self.view.frames
        b = view.bonds_for(fr[0])

        def done(d):
            if not d:
                self.win.notify("Nenhuma duplicata encontrada.")
                return
            self.win.new_ensemble([f.copy() for k, f in enumerate(fr) if k not in set(d)], f"{view.doc.name} (sem {len(d)} duplicatas)", view.calc)
        self.win.run("Procurando duplicatas", lambda _: conformers.duplicates(fr, b), done)

    def _refine(self):
        from .calculation import BatchDialog
        BatchDialog(self.win, self.view).exec()


class Dynamics(Panel):
    key, title = "dynamics", "Análise da trajetória"

    def build(self, v):
        self.what = W.combo([("rmsd", "RMSD"), ("rmsf", "RMSF por átomo"), ("rdf", "Distribuição radial g(r)"), ("msd", "Deslocamento quadrático médio e difusão"), ("vdos", "Espectro vibracional da trajetória"), ("series", "Distância, ângulo ou diedro da seleção")], lambda _: self._mode())
        self.ref = W.spin(1, 1, 10_000_000)
        self.sel = W.check("Só átomos selecionados", False)
        self.a, self.b = W.combo([(8, "O")]), W.combo([(8, "O")])
        self.rmax = W.spin(10, 1, 100, None, 1, " Å", 1)
        self.dt = W.spin(0, 0, 1e6, None, 0.5, " fs", 3)
        self.dt.setSpecialValueText("não informado")
        self.g_dt = W.group("Tempo", ("Intervalo entre quadros", self.dt))
        self.g_rdf = W.group("Par de elementos", ("Centro", self.a), ("Vizinho", self.b), ("Alcance", self.rmax))
        self.table = W.Table(["x", "y"])
        self.note = W.label("", "muted", True)
        self.data = None
        v.addWidget(W.column(W.group("Análise", ("Grandeza", self.what), ("Quadro de referência", self.ref), self.sel), self.g_rdf, self.g_dt, W.row(W.button("Calcular", self.run, primary=True), W.button("Alinhar trajetória", self._align), None),
                             self.note, self.table, W.row(W.button("Exportar animação…", lambda: self.win.export_animation("frames")), None)))
        self._mode()

    def bind(self, view):
        if view is not self.view:
            self.data = None
            p = view.calc.path if view.calc is not None else None
            unit = {"Tempo (ps)": 1000.0, "Tempo (fs)": 1.0}.get(p.x_label) if p is not None and p.x is not None and len(p.x) > 1 else None
            self.dt.setValue(float(np.median(np.diff(p.x))) * unit if unit else 0)
            self.table.hide()
            self.note.setText("")
        super().bind(view)

    def fill(self):
        zs = sorted({int(z) for z in self.view.frame.numbers}) if self.view.frame is not None else []
        for w in (self.a, self.b):
            cur = w.currentData()
            w.clear()
            for z in zs:
                w.addItem(el.SYMBOLS[z], z)
            w.setCurrentIndex(max(0, w.findData(cur)))

    def _mode(self):
        self.g_rdf.setVisible(self.what.currentData() == "rdf")
        self.g_dt.setVisible(self.what.currentData() in ("msd", "vdos"))

    def run(self):
        view, k = self.view, self.what.currentData()
        fr = view.frames
        ids = view.chosen(self.what.currentData() == "series")
        atoms = ids if self.sel.isChecked() and ids else None
        if len(fr) < 2:
            self.note.setText("São necessárias várias geometrias.")
            return
        ref = min(self.ref.value(), len(fr)) - 1
        za, zb, rm = self.a.currentData(), self.b.currentData(), self.rmax.value()
        if k == "series" and len(ids) not in (2, 3, 4):
            self.note.setText("Selecione 2, 3 ou 4 átomos no modelo 3D.")
            return

        dt = self.dt.value()
        if k == "vdos" and not dt:
            self.note.setText("Informe o intervalo de tempo entre os quadros gravados.")
            return
        if k == "vdos" and len(fr) < 32:
            self.note.setText("São necessários ao menos 32 quadros.")
            return

        def work(task):
            if k == "vdos":
                nu, s = dynamics.vibrational_dos(dynamics.unwrap(fr), dt, el.MASSES[fr[0].numbers], atoms)
                top = 1e15 / (2 * dt * 100 * 299792458.0)
                m = nu <= min(4500, top)
                return Plot("Espectro vibracional da trajetória", "Número de onda (cm⁻¹)", "Densidade de estados", [Series(nu[m], s[m])], zero=True), (
                    f"Transformada de Fourier das velocidades. Resolução: {fmt(1e15 / (len(fr) * dt * 100 * 299792458.0), 0)} cm⁻¹; maior frequência visível com este intervalo: {fmt(top, 0)} cm⁻¹. "
                    "Inclui todos os modos, ativos ou não no infravermelho, com a anarmonicidade e a temperatura da simulação.")
            if k == "rmsd":
                y = dynamics.rmsd(dynamics.unwrap(fr), ref, atoms)
                return Plot(f"RMSD ao quadro {ref + 1}", "Quadro", "RMSD (Å)", [Series(np.arange(1, len(y) + 1.0), y, ids=list(range(len(y))))], zero=True), "Após sobreposição ótima (Kabsch)."
            if k == "rmsf":
                y = dynamics.rmsf(dynamics.unwrap(fr), atoms)
                return Plot("RMSF", "Átomo", "RMSF (Å)", [Series(np.arange(1, len(y) + 1.0), y)], zero=True), "Em torno da estrutura média, após alinhamento iterativo."
            if k == "rdf":
                r, g, n = dynamics.rdf(fr, za, zb, rm, cancel=task.is_cancelled)
                return Plot(f"g(r) {el.SYMBOLS[za]}–{el.SYMBOLS[zb]}", "r (Å)", "g(r)", [Series(r, g)], zero=True), f"{len(fr)} quadros; alcance limitado à metade da menor altura da célula. Coordenação até {fmt(r[-1], 1)} Å: {fmt(n[-1], 2)}."
            if k == "msd":
                t, y = dynamics.msd(dynamics.unwrap(fr), dt / 1000 if dt else 1.0, atoms)
                if dt and len(t) >= 8:
                    d, r2 = dynamics.diffusion(t, y)
                    a, b = int(0.2 * len(t)), max(int(0.8 * len(t)), int(0.2 * len(t)) + 3)
                    line = np.polyval(np.polyfit(t[a:b], y[a:b], 1), t[a:b])
                    return Plot("Deslocamento quadrático médio", "Intervalo (ps)", "MSD (Å²)", [Series(t, y, "MSD"), Series(t[a:b], line, "Ajuste linear", "line", 1, dashed=True)], zero=True), (
                        f"D = {sci(d, 2)} cm²/s (relação de Einstein, R² = {fmt(r2, 4)}). Vale se o trecho ajustado for linear: difusão só existe em líquidos e gases, e exige trajetórias longas.")
                return Plot("Deslocamento quadrático médio", "Intervalo (quadros)", "MSD (Å²)", [Series(t, y)], zero=True), "Média sobre origens de tempo. O arquivo pode não informar o intervalo entre quadros: o eixo é em quadros."
            y = dynamics.series(fr, ids)
            return Plot(" – ".join(atom_name(fr[0], i) for i in ids), "Quadro", {2: "Distância (Å)", 3: "Ângulo (°)", 4: "Diedro (°)"}[len(ids)], [Series(np.arange(1, len(y) + 1.0), y, ids=list(range(len(y))))]), \
                f"Média {fmt(float(y.mean()), 4)}, desvio padrão {fmt(float(y.std()), 4)}."

        def done(r):
            if view is not self.view:
                return
            self.data = r[0]
            self.note.setText(r[1])
            s = self.data.series[0]
            step = max(1, len(s.x) // 3000)
            self.table.setHorizontalHeaderLabels([self.data.x_label, self.data.y_label])
            self.table.fill([[(float(a), 3), (float(b), 4)] for a, b in zip(s.x[::step], s.y[::step])])
            self.table.show()
            self.refresh_plot()
        self.win.run("Analisando trajetória", work, done)

    def plot(self):
        return self.data

    def picked(self, k):
        self.view.go(k)

    def _align(self):
        view = self.view
        ids = view.chosen() if self.sel.isChecked() else None
        ref = min(self.ref.value(), len(view.frames)) - 1
        fr = view.frames

        def work(_):
            return dynamics.align(dynamics.unwrap(fr), ref, ids or None)
        self.win.run("Alinhando", work, lambda x: self.win.new_ensemble([f.copy(coords=q, cell=None, pbc=(False,) * 3) for f, q in zip(fr, x)], f"{view.doc.name} (alinhada)", view.calc, "md"))


class Crystal(Panel):
    key, title = "crystal", "Cristal"

    def build(self, v):
        self.table = W.Table(["Parâmetro", "Valor"], sort=False)
        self.table.setMinimumHeight(210)
        self.mode = W.combo([("file", "como no arquivo"), ("cell", "célula completa"), ("molecules", "moléculas inteiras")], lambda _: self._apply())
        self.n = [W.spin(1, 1, 30, lambda _: self._apply()) for _ in range(3)]
        self.hkl = [W.spin(k, -20, 20) for k in (1, 0, 0)]
        for w in self.n + self.hkl:
            w.setProperty("curto", "true")
        for q in (*self.n, *self.hkl):
            q.setMinimumWidth(58)
        self.poly = W.check("Poliedros de coordenação", False, self._poly)
        self.plane = W.label("", "muted", True)
        self.wave = W.spin(1.5406, 0.1, 5, None, 0.01, " Å", 4)
        self.tol = W.spin(0.01, 0.00001, 0.5, None, 0.005, " Å", 5)
        self.group = W.label("", None, True)
        self.sites = W.Table(["Sítio", "Wyckoff", "x", "y", "z"], tall=6, snug=True)
        self.sites.picked.connect(self._site)
        self.cells = W.row(W.button("Célula convencional", lambda: self._standard(False)), W.button("Célula primitiva", lambda: self._standard(True)), None)
        self.sym = None
        v.addWidget(W.column(self.table, W.group("Repetição periódica", ("Exibir", self.mode), ("Supercélula", W.row(*self.n)), self.poly, W.row(W.button("Criar documento", self._make), None)),
                             W.group("Plano (hkl)", ("Índices", W.row(*self.hkl)), ("Comprimento de onda", self.wave), W.row(W.button("Mostrar plano", self._plane), W.button("Ver de frente", self._face), W.button("Limpar", self._clear), None), self.plane),
                             W.group("Grupo espacial", ("Tolerância", self.tol), W.row(W.button("Determinar", self._group, tip="Pelas coordenadas, com o spglib"), W.button("Difração…", self._diffraction, tip="Difratograma de pó simulado"), None),
                                     self.group, self.sites, self.cells),
                             W.group("Olhar ao longo de", W.row(*[W.button(t, lambda k=k: self._along(k)) for k, t in enumerate(("a", "b", "c"))], None))))

    def fill(self):
        f = self.view.frame
        if f is None or f.cell is None:
            self.table.fill([])
            return
        p = crystal.parameters(f)
        unit = {"a": "Å", "b": "Å", "c": "Å", "α": "°", "β": "°", "γ": "°", "Volume": "Å³", "Densidade": "g/cm³"}
        rows = [[f"{k} ({unit[k]})", fmt(v, 4)] for k, v in p.items()]
        if self.calc.value("Grupo espacial"):
            rows.append(["Grupo espacial", str(self.calc.value("Grupo espacial"))])
        self.table.fill(rows)
        q = self.view.periodic
        for w, val in ((self.mode, None), *zip(self.n, q["n"])):
            w.blockSignals(True)
            if w is self.mode:
                w.setCurrentIndex(w.findData(q["mode"]))
            else:
                w.setValue(val)
            w.blockSignals(False)
        self.poly.setChecked(self.view.viewer.style_.polyhedra)
        if self.sym is not None and self.sym[0] is not f:
            self.sym = None
        for w in (self.group, self.sites, self.cells):
            w.setVisible(self.sym is not None)

    def _group(self):
        from ..science import diffraction
        f = self.view.frame
        try:
            g = diffraction.space_group(f, self.tol.value())
        except ValueError as exc:
            self.win.notify(str(exc).capitalize())
            return
        self.sym = (f, g)
        self.group.setText(f"{g.symbol}, nº {g.number}, {g.kind}, grupo pontual {g.point}, {g.operations} operações na célula. Símbolo de Hall: {g.hall}.")
        x = crystal.to_fractional(f.coords, f.cell)
        x = np.where(np.abs(x - np.round(x)) < 5e-6, np.round(x), x) % 1
        n = np.bincount(g.equivalent, minlength=len(x))
        ids = np.unique(g.equivalent)
        self.sites.fill([[f"{el.SYMBOLS[f.numbers[i]]}{i + 1}", f"{n[i]}{g.wyckoff[i]}", *((v, 4) for v in x[i])] for i in ids], [int(i) for i in ids])
        for w in (self.group, self.sites, self.cells):
            w.show()

    def _site(self, i):
        if self.sym is not None and self.sym[0] is self.view.frame:
            n = len(self.view.viewer.frame.numbers) if self.view.viewer.frame is not None else 0
            self.view.viewer.set_selection([int(k) for k in np.flatnonzero(self.sym[1].equivalent == i) if k < n])

    def _standard(self, primitive):
        from ..science import diffraction
        try:
            f = diffraction.standard_cell(self.view.frame, self.tol.value(), primitive)
        except ValueError as exc:
            self.win.notify(str(exc).capitalize())
            return
        self.win.new_ensemble([f], f"{self.view.doc.stem} ({f.label.lower()})", self.calc, None)

    def _diffraction(self):
        from .solids import DiffractionDialog
        DiffractionDialog(self.win, self.calc).show()

    def _apply(self):
        self.view.periodic = {"mode": self.mode.currentData(), "n": tuple(w.value() for w in self.n)}
        try:
            self.view.show_frame(self.view.index, fit=True)
        except ValueError as exc:
            self.view.periodic["n"] = (1, 1, 1)
            self.win.notify(str(exc).capitalize())

    def _poly(self, on):
        self.view.viewer.style_.polyhedra = on
        self.view.viewer.refresh()

    def _make(self):
        f, _ = self.view.displayed()
        f = f.copy(bonds=None)
        f.info.pop("imagens", None)
        self.win.new_ensemble([f], f"{self.view.doc.name} ({f.label or 'célula'})", self.calc, None)

    def _hkl(self):
        return tuple(w.value() for w in self.hkl)

    def _plane(self):
        f = self.view.frame
        try:
            _, d = crystal.plane_normal(f.cell, self._hkl())
            self.view.viewer.planes = plane_mesh(f.cell, self._hkl())
        except ValueError as exc:
            self.plane.setText(str(exc).capitalize())
            return
        t = crystal.bragg_angle(f.cell, self._hkl(), self.wave.value())
        self.plane.setText(f"d = {fmt(d, 4)} Å" + (f"; 2θ = {fmt(t, 3)}° (posição geométrica, sem intensidade)" if t else "; sem reflexão neste comprimento de onda"))
        self.view.viewer.refresh()

    def _face(self):
        try:
            n, _ = crystal.plane_normal(self.view.frame.cell, self._hkl())
        except ValueError:
            return
        self.view.viewer.look(n, self.view.frame.cell[2])

    def _along(self, k):
        c = self.view.frame.cell
        self.view.viewer.look(c[k], c[(k + 2) % 3])

    def _clear(self):
        self.view.viewer.planes = []
        self.plane.setText("")
        self.view.viewer.refresh()





class Displacements(Panel):
    """Elipsoides térmicos medidos ou calculados dos modos normais."""
    key, title = "thermal", "Elipsoides térmicos"

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.source = W.combo(list(displacements.KEYS.items()), lambda _: self._recalc())
        self.T = W.spin(298.15, 0, 3000, lambda _: self._recalc(), 10, " K", 2)
        self.cut = W.spin(10, 0, 500, lambda _: self._recalc(), 5, " cm⁻¹", 0)
        self.cut.setToolTip("Modos abaixo deste valor ficam de fora: a amplitude deles cresce com 1/ν² e o modelo harmônico deixa de valer")
        self._watched, self._busy = None, False
        self.modes = W.group("Cálculo pelos modos", ("Temperatura", self.T), ("Ignorar abaixo de", self.cut))
        self.on = W.check("Mostrar no 3D", True, lambda _: self._draw())
        self.prob = W.spin(50, 1, 99, lambda _: self._draw(), 5, " %")
        self.look = W.combo([("octante", "com um oitavo recortado"), ("anéis", "com elipses principais"), ("liso", "lisos")], lambda _: self._draw())
        self.table = W.Table(["Átomo", "Ueq (Å²)", "U1", "U2", "U3"], tall=8, snug=True)
        self.table.setToolTip("U1 a U3: deslocamentos quadráticos médios nos eixos principais, em Å². Clique para selecionar o átomo")
        self.table.picked.connect(lambda k: self._select([k]))
        self.rigid = W.Table(["Ligação", "Δ (10⁻⁴ Å²)", "d (Å)"], tall=6, snug=True)
        self.rigid.setToolTip("Diferença entre os deslocamentos quadráticos dos dois átomos ao longo da ligação")
        self.rigid.picked.connect(self._select)
        self.rigid_box = W.group("Teste da ligação rígida", self.rigid)
        v.addWidget(W.column(self.info, self.modes, W.group("Exibição", ("Valores", self.source), self.on, ("Probabilidade", self.prob), ("Desenho", self.look)),
                             self.table, self.rigid_box, W.row(W.button("Exportar tabela…", self._export), None)))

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
        if self.view is self._watched and self.view is not None and self.isVisible() and not self._busy:
            self.fill()

    def _modes(self):
        m = self.calc.modes if self.calc is not None else None
        f = self.view.frame
        last = self.view.session is None and self.view.index == len(self.view.frames) - 1           # os modos são os da última geometria
        return m if m is not None and m.vectors is not None and f is not None and last and np.shape(m.vectors)[1] == len(f.numbers) else None

    def _values(self):
        """(matrizes U, eixos principais) da fonte escolhida, ou None."""
        f, key = self.view.frame, self.source.currentData()
        if key == "U_calc" and self._modes() is not None:
            f.info[key] = displacements.from_modes(self._modes(), f.numbers, self.T.value(), self.cut.value())
        u = displacements.values(f, key)
        return None if u is None else (u, displacements.principal(u))

    def fill(self):
        f = self.view.frame
        if f is None:
            return
        have = {"U": displacements.values(f, "U") is not None, "U_calc": self._modes() is not None}
        for k in range(self.source.count()):
            self.source.model().item(k).setEnabled(have[self.source.itemData(k)])
        if not have[self.source.currentData()]:
            other = next((k for k in have if have[k]), None)
            if other:
                self.source.blockSignals(True)
                self.source.setCurrentIndex(self.source.findData(other))
                self.source.blockSignals(False)
        self._recalc()

    def _recalc(self):
        if self.view is None or self.view.frame is None:
            return
        f, got = self.view.frame, self._values()
        self.modes.setVisible(self.source.currentData() == "U_calc")
        if got is None:
            self.info.setText("Esta geometria não tem deslocamentos atômicos.")
            for t in (self.table, self.rigid):
                t.fill([], [])
            self._draw()
            return
        u, p = got
        name = lambda i: f"{el.SYMBOLS[f.numbers[i]]}{i + 1}"
        ids = [int(i) for i in np.flatnonzero(p.known)]
        self.table.fill([[name(i), (float(p.ueq[i]), 4), *((float(x), 4) for x in p.values[i])] for i in ids], ids)
        bonds = sorted(displacements.rigid_bonds(f, u, self.view.bonds_for(f)), key=lambda r: -r[5]) if self.source.currentData() == "U_calc" or np.ptp(p.values, axis=1)[p.known].max() > 1e-6 else []
        bonds = list({(*sorted((a, b)), round(r, 3)): (a, b, r, *t) for a, b, r, *t in bonds}.values())        # no cristal, cópias da mesma ligação
        self.rigid.fill([[f"{name(a)}–{name(b)}", (1e4 * d, 1), (r, 3)] for a, b, r, _, _, d in bonds], [[a, b] for a, b, *_ in bonds])
        self.rigid_box.setVisible(bool(bonds))
        bad, miss = int((p.known & ~p.good).sum()), int((~p.known).sum())
        t = "Cada elipsoide contém o núcleo com a probabilidade escolhida."
        if self.source.currentData() == "U_calc":
            t += " Só entram as vibrações do cálculo: num cristal medido somam-se o movimento da molécula inteira e a desordem."
        if miss:
            t += f" {miss} átomo(s) sem valor no arquivo ficam como esferas."
        if bad:
            t += f" {bad} átomo(s) têm matriz não positiva definida, sem elipsoide possível: " + ", ".join(name(i) for i in np.flatnonzero(p.known & ~p.good)[:6]) + "."
        self.info.setText(t)
        self._draw()

    def _draw(self):
        v = self.view.viewer
        key = self.source.currentData()
        v.thermal = (key, self.prob.value() / 100, self.look.currentData()) if self.on.isChecked() and displacements.values(self.view.frame, key) is not None else None
        v._thermal = None
        shown = v.frame
        if v.thermal is not None and shown is not None and shown is not self.view.frame and key == "U_calc":
            self._busy = True
            self.view.show_frame(self.view.index)           # leva os valores novos às cópias exibidas do cristal
            self._busy = False
        v.refresh()

    def _select(self, ids):
        v = self.view.viewer
        if v.frame is not None and max(ids) < len(v.frame.numbers):
            v.set_selection(ids)

    def _export(self):
        got = self._values()
        if got is None:
            self.win.notify("Não há valores para exportar.")
            return
        u, p = got
        f = self.view.frame
        rows = [[i + 1, el.SYMBOLS[f.numbers[i]], *(float(u[i][a, b]) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))), float(p.ueq[i]), *map(float, p.values[i])] for i in np.flatnonzero(p.known)]
        path = self.win.save_name("Exportar elipsoides", "elipsoides.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as out:
            if self.source.currentData() == "U_calc":
                out.write(f"# calculado dos modos normais, T = {self.T.value():.2f} K, modos acima de {self.cut.value():.0f} cm-1\n")
            out.write("atomo,elemento,Uxx_A2,Uyy_A2,Uzz_A2,Uxy_A2,Uxz_A2,Uyz_A2,Ueq_A2,U1_A2,U2_A2,U3_A2\n")
            out.writelines(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in rows)
        self.win.notify(f"Tabela gravada em {path}")


class Hirshfeld(Panel):
    """Superfície de Hirshfeld de uma molécula do cristal, seus contatos e a impressão digital."""
    key, title = "hirshfeld", "Superfície de Hirshfeld"

    def build(self, v):
        self.info = W.label("", "muted", True)
        self.mol = W.combo([])
        self.step = W.combo([(None, "automática"), (0.20, "normal"), (0.12, "alta"), (0.08, "muito alta")])
        self.neutron = W.check("Corrigir ligações X–H", True)
        self.neutron.setToolTip("Alonga C–H, N–H, O–H e B–H para 1,083, 1,009, 0,983 e 1,180 Å. Os raios X encurtam essas ligações")
        self.go = W.button("Calcular", self._compute, primary=True)
        self.color = W.combo(list(crystal_surface.MAPS.items()), lambda _: self._paint())
        self.pair = W.combo([("", "todos")], lambda _: self._filter())
        self.alpha = W.spin(100, 5, 100, lambda _: self._paint(), 5, " %")
        self.numbers = W.label("", None, True)
        self.table = W.Table(["Contato", "Área (%)", "Dentro (%)", "Fora (%)"], tall=6, snug=True)
        self.table.setToolTip("Dentro: o primeiro elemento está na molécula. Fora: está na vizinha. Clique para destacar o contato")
        self.table.picked.connect(lambda k: self.pair.setCurrentIndex(self.pair.findData(k)))
        self.alone = W.check("Só a molécula envolvida", True, lambda _: self._isolate())
        self.shown = W.group("Exibição", self.alone, ("Colorir por", self.color), ("Contato", self.pair), ("Opacidade", self.alpha))
        self.buttons = W.row(W.button("Remover", self._remove), W.button("Exportar…", self._export, tip="Tabela de contatos e impressão digital, em CSV"),
                             W.button("Aglomerado", self._cluster, tip="Abre em outro documento a molécula e todas as vizinhas que a tocam"), None)
        v.addWidget(W.column(self.info, W.group("Molécula", ("Envolver", self.mol), ("Qualidade", self.step), self.neutron,
                                               W.row(self.go, W.button("Usar a seleção", self._pick, tip="Escolhe a molécula do átomo selecionado no 3D"), None)),
                             self.numbers, self.table, self.shown, self.buttons))
        self.mols, self.ref = [], None

    def _result(self):
        """(superfície exibida, resultado) do documento aberto."""
        s = next((s for s in self.view.viewer.surfaces if s.group == "hirshfeld"), None) if self.view is not None else None
        return (s, s.result) if s is not None else (None, None)

    def fill(self):
        f = self.view.frame
        if f is None or f.cell is None:
            return
        if self.ref is not f:
            self.ref = f
            b = self.view.bonds_for(f)
            self.mols = crystal_surface.components(len(f.numbers), b)
            net = crystal.whole_molecules(f, b).info["rede estendida"]
            self.mol.clear()
            for k, m in enumerate(self.mols[:500]):
                self.mol.addItem(f"{k + 1}: {el.formula(f.numbers[m])}", k)
            self.go.setEnabled(not net)
            self.info.setText("As ligações deste cristal formam uma rede estendida: não há molécula finita para envolver." if net else
                              "Envolve uma molécula do cristal onde a densidade dela iguala a das vizinhas, e mostra por quais átomos elas se tocam.")
        self._show()

    def _pick(self):
        ids = set(self.view.chosen())
        k = next((k for k, m in enumerate(self.mols[:500]) if ids & set(m)), None)
        if k is None:
            self.win.notify("Selecione no 3D um átomo da molécula desejada.")
            return
        self.mol.setCurrentIndex(k)

    def _compute(self):
        view, f = self.view, self.view.frame
        k = self.mol.currentData()
        if k is None:
            return
        atoms, step, neutron, bonds = self.mols[k], self.step.currentData(), self.neutron.isChecked(), self.view.bonds_for(f)

        def done(r):
            if view is not self.view or view.frame is not f:
                return
            if view.periodic["mode"] != "molecules" or view.periodic["n"] != (1, 1, 1):
                view.periodic = {"mode": "molecules", "n": (1, 1, 1)}        # a superfície acompanha a molécula inteira
                view.show_frame(view.index)
            v = view.viewer
            v.surfaces = [s for s in v.surfaces if s.group != "hirshfeld"]
            s = Surface("Superfície de Hirshfeld", *r.mesh, (0.8, 0.8, 0.8), self.alpha.value() / 100, group="hirshfeld")
            s.stats, s.result, s.atoms = (r.area, r.enclosed), r, atoms
            v.surfaces.append(s)
            self._show()
            self._paint()
            view.show_model()
            self.refresh_plot()
            QTimer.singleShot(150, lambda: self._isolate() if self.view is view else None)      # com o gráfico já aberto, no tamanho final
        self.win.run("Superfície de Hirshfeld", lambda q: crystal_surface.surface(f, bonds, atoms, step, neutron, q.report, q.is_cancelled), done)

    def _show(self):
        _, r = self._result()
        for w in (self.numbers, self.table, self.shown, self.buttons):
            w.setVisible(r is not None)
        if r is None:
            return
        self.numbers.setText(f"Área {fmt(r.area, 1)} Å², volume {fmt(r.enclosed, 1)} Å³, globularidade {fmt(r.globularity, 3)}. "
                             f"d_norm de {fmt(float(r.dnorm.min()), 3)} a {fmt(float(r.dnorm.max()), 3)}.")
        same = lambda n: len(set(n.split("···"))) == 1
        self.table.fill([[n, (100 * a, 1), (100 * i, 1), (100 * (a if same(n) else a - i), 1)] for n, a, i in r.contacts], [n for n, *_ in r.contacts])
        keep = self.pair.currentData()
        self.pair.blockSignals(True)
        self.pair.clear()
        self.pair.addItem("todos", "")
        for n, *_ in r.contacts:
            self.pair.addItem(n, n)
        self.pair.setCurrentIndex(max(0, self.pair.findData(keep)))
        self.pair.blockSignals(False)

    def _isolate(self):
        """Oculta as demais moléculas, que ficariam na frente da superfície."""
        s, _ = self._result()
        v = self.view.viewer
        v.hidden = None
        if s is not None and self.alone.isChecked() and v.frame is not None and len(v.frame.numbers) == len(self.ref.numbers):
            v.hidden = ~np.isin(np.arange(len(self.ref.numbers)), s.atoms)
        if v.hidden is not None:
            v.fit_atoms(s.atoms)
        else:
            v.fit()
        v.refresh()

    def _cluster(self):
        s, r = self._result()
        f, n = crystal_surface.cluster(self.ref, self.view.bonds_for(self.ref), s.atoms, r.neighbours)
        self.win.new_ensemble([f], f"{self.view.doc.stem} (aglomerado de {n + 1} moléculas)", None, None)

    def _filter(self):
        self._paint()
        self.refresh_plot()

    def _paint(self):
        s, r = self._result()
        if s is None:
            return
        kind, pair = self.color.currentData(), self.pair.currentData()
        val = {"dnorm": r.dnorm, "di": r.di, "de": r.de, "shape": r.shape, "curved": r.curved}[kind]
        lo, hi = {"dnorm": (min(-0.1, float(val.min())), max(0.1, float(np.quantile(val, 0.99)))), "shape": (-1.0, 1.0), "curved": (-4.0, 0.4)}.get(kind) or (float(val.min()), float(np.quantile(val, 0.99)))
        # Em d_norm, o branco fica no zero, a soma dos raios de van der Waals: vermelho mais perto, azul mais longe.
        scale = (lambda x: np.where(x < 0, x / -lo, x / hi)) if kind == "dnorm" else (lambda x: 2 * (x - lo) / (hi - lo) - 1)
        paint = lambda x: fields.colormap(scale(x), -1, 1, "Azul–branco–vermelho" if kind in ("dnorm", "shape") else "Viridis", kind in ("dnorm", "shape"))
        s.color = paint(val)
        if pair:
            z = self.ref.numbers
            off = np.array([crystal_surface.pair_name(z[a], z[b]) != pair for a, b in zip(r.inner, r.outer)])
            s.color[off] = 0.82
        s.alpha = self.alpha.value() / 100
        self.view.viewer.colorbar = ([tuple(c) for c in paint(np.linspace(lo, hi, 41))], lo, hi, crystal_surface.MAPS[kind])
        self.view.viewer.refresh()

    def plot(self):
        if self.view is None:
            return None
        _, r = self._result()
        if r is None:
            return None
        from .plot import HeatMap
        pair = self.pair.currentData()
        high = max(3.0, float(np.ceil(np.quantile(np.r_[r.di, r.de], 0.995) * 5) / 5))
        c, h = r.fingerprint(high=high)
        name = "Impressão digital: todos os contatos"
        if pair:
            c, h = r.fingerprint(pair, high=high)
            name = f"Impressão digital: {pair}, {fmt(next(100 * a for n, a, _ in r.contacts if n == pair), 1)}% da área"
        h = np.where(h > 0, h, np.nan)
        # Um valor isolado e alto apagaria o resto da figura: a escala vai até o quantil 99,5.
        top = np.nanquantile(h, 0.995)
        return Plot(name, "di (Å)", "de (Å)", [], heat=HeatMap(c, c, np.minimum(h, top), np.full(h.shape, -1), "% da área"), equal=True)

    def _remove(self):
        v = self.view.viewer
        v.surfaces = [s for s in v.surfaces if s.group != "hirshfeld"]
        v.colorbar = v.hidden = None
        v.refresh()
        self._show()
        self.refresh_plot()

    def _export(self):
        _, r = self._result()
        p = self.win.save_name("Exportar contatos", "hirshfeld.csv", "CSV (*.csv)")
        if not p or r is None:
            return
        c, h = r.fingerprint()
        with open(p, "w", encoding="utf-8") as out:
            out.write(f"# area_A2,{r.area:.4f}\n# volume_A3,{r.enclosed:.4f}\ncontato,area_pct,dentro_pct\n")
            out.writelines(f"{n},{100 * a:.4f},{100 * i:.4f}\n" for n, a, i in r.contacts)
            out.write("\ndi_A,de_A,area_pct\n")
            out.writelines(f"{c[i]:.3f},{c[j]:.3f},{h[j, i]:.6f}\n" for j, i in np.argwhere(h > 0))
        self.win.notify(f"Tabela gravada em {p}")


def profile_plot(mechs, title, unit="kcal/mol", quantity="E"):
    """Diagrama de energia. ``mechs``: [(nome, [(rótulo, Eh, é sela)])]; cada mecanismo é relativo ao seu primeiro ponto."""
    from ..core.units import ENERGY
    ser, links = [], []
    for m, (name, rows) in enumerate(mechs):
        e = np.array([np.nan if r[1] is None else r[1] for r in rows])
        y = (e - e[0]) * ENERGY[unit]
        ser.append(Series(np.arange(len(y), dtype=float), y, name if len(mechs) > 1 else "", "levels", m, [(m, k) for k in range(len(y))],
                          [f"{r[0]}: {fmt(v, 2)} {unit}" + (" (sela)" if r[2] else "") for r, v in zip(rows, y)], width=0.24,
                          marks={k: (f"{rows[k][0]} " if len(mechs) == 1 else "") + fmt(v, 1) for k, v in enumerate(y) if np.isfinite(v)}))
        ok = [k for k in range(len(y)) if np.isfinite(y[k])]
        links += [(m, a, m, b, "") for a, b in zip(ok, ok[1:])]
    n = max(len(r) for _, r in mechs)
    return Plot(title, "Coordenada de reação (etapas)", f"Δ{quantity} ({unit})", ser, xlim=(-0.5, n - 0.5), links=links, x_ticks=[])


