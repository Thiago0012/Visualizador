"""Janela de superfícies de sólidos: média planar de uma grade, função trabalho e imagem de STM."""
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QTabWidget

from ..core.units import fmt, sci
from ..science import slabs
from . import widgets as W
from .dialogs import Dialog
from .plot import HeatMap, Plot, PlotWidget, Series
from .theory import _names, _split, sentence


class SlabDialog(Dialog):
    def __init__(self, win):
        super().__init__(win, "Superfícies de sólidos: potencial médio e STM", (1080, 700))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].volume is not None]
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self._calc)
        up = lambda *_: self.timer.start()
        self.which = W.combo([(k, q[0]) for k, q in enumerate(self.items)], lambda _: self._load())
        self.field = W.combo([], up)
        self.axis = W.combo([(2, "c"), (1, "b"), (0, "a")], up)
        self.kind = W.combo([("planar", "Média em cada plano"), ("current", "STM, corrente constante"), ("height", "STM, altura constante")], lambda _: self._mode())
        self.window_ = W.spin(0, 0, 100, up, 0.5, " Å", 3)
        self.fermi = W.spin(0, -1000, 1000, up, 0.1, " eV", 4)
        self.has_fermi = W.check("Função trabalho, com o nível de Fermi", False, up)
        self.has_fermi.setToolTip("O nível de Fermi precisa estar na mesma referência do potencial, como no par OUTCAR e LOCPOT")
        self.iso = W.spin(1e-5, 1e-12, 10, up, 1e-6, " ua", 9)
        self.tip = W.spin(3, 0.1, 30, up, 0.25, " Å", 2)
        self.side = W.combo([(True, "de cima"), (False, "de baixo")], up)
        self.nx, self.ny = W.spin(15, 2, 200, up, 2, " Å", 1), W.spin(15, 2, 200, up, 2, " Å", 1)
        self.atoms = W.check("Marcar os átomos da camada externa", True, up)
        self.planar_box = W.group("Média planar", ("Janela macroscópica", self.window_), self.has_fermi, ("Nível de Fermi", self.fermi))
        self.stm_box = W.group("Imagem", ("Lado", self.side), ("Isovalor", self.iso), ("Altura da ponta", self.tip), ("Largura", self.nx), ("Comprimento", self.ny), self.atoms)
        self.hint = W.label("", "muted", True)
        self.head, self.warn, self.plot = W.label("", "title", True), W.label("", "muted", True), PlotWidget()
        left = W.column(W.group("Grade", ("Cálculo", self.which), ("Campo", self.field), ("Normal", self.axis), ("Análise", self.kind)), self.planar_box, self.stm_box, self.hint, margins=(0, 0, 8, 0))
        tabs = QTabWidget()
        tabs.addTab(W.column(self.plot, W.row(None, W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))), margins=(0, 6, 0, 0), stretch=False), "Gráfico")
        _split(self, left, ((self.head, 0), (self.warn, 0), (tabs, 1)), (380, 700))
        self.buttons(None)
        self._ready = True
        self.which.setCurrentIndex(next((k for k, q in enumerate(self.items) if q[1] is win.active), 0))
        self._load()
        self._mode()

    def _load(self):
        if not hasattr(self, "_ready"):
            return
        self.field.blockSignals(True)
        self.field.clear()
        if self.items:
            _, view, c = self.items[self.which.currentData()]
            for k, v in enumerate((c.volume, *c.volume.others)):
                self.field.addItem((v.comments[0] if v.comments and v.quantity == "campo" else v.quantity).capitalize(), k)
            v = np.abs(c.volume.values)
            self.iso.blockSignals(True)
            self.iso.setValue(float(f"{max(1e-9, 1e-4 * float(np.quantile(v, 0.999))):.1g}"))
            self.iso.blockSignals(False)
            # O nível de Fermi costuma estar em outra saída da mesma pasta.
            folder = view.doc.path.parent if view.doc.path is not None else None
            e = next((x.value("Energia de Fermi") for _, w, x in self.items_all() if x.value("Energia de Fermi") is not None and folder is not None and w.doc.path is not None and w.doc.path.parent == folder), None)
            self.fermi.blockSignals(True)
            self.has_fermi.blockSignals(True)
            self.has_fermi.setChecked(e is not None)
            self.fermi.setValue(float(e or 0))
            self.fermi.blockSignals(False)
            self.has_fermi.blockSignals(False)
        self.field.blockSignals(False)
        self.timer.start()

    def items_all(self):
        return _names(self.win)

    def _mode(self):
        k = self.kind.currentData()
        self.planar_box.setVisible(k == "planar")
        self.stm_box.setVisible(k != "planar")
        self.iso.setEnabled(k == "current")
        self.tip.setEnabled(k == "height")
        self.hint.setText("" if k == "planar" else "Use a densidade de estados perto do nível de Fermi, como o PARCHG do VASP ou o CUBE do pp.x (plot_num = 5). Com a densidade total, a figura mostra só o relevo dos átomos.")
        self.hint.setVisible(bool(self.hint.text()))
        self.timer.start()

    def _calc(self):
        self.warn.setText("")
        try:
            if not self.items:
                raise ValueError("abra uma grade de um cálculo periódico: LOCPOT, CHGCAR, PARCHG, XSF ou CUBE")
            _, _, c = self.items[self.which.currentData()]
            v = (c.volume, *c.volume.others)[self.field.currentData()]
            f = c.frames[-1] if c.frames else None
            self._planar(v, f) if self.kind.currentData() == "planar" else self._stm(v, f)
        except ValueError as exc:
            self.head.setText("")
            self.plot.set_plot(Plot(note=sentence(exc)))

    def _planar(self, v, f):
        a = self.axis.currentData()
        pot = v.quantity == "potencial eletrostático"
        self.has_fermi.setEnabled(pot)
        self.fermi.setEnabled(pot and self.has_fermi.isChecked())
        p = slabs.planar(v, a, self.window_.value())
        y, m = slabs.electron_energy(p) if pot else (p.mean, p.macro)
        ser = [Series(p.z, y, "média no plano")]
        if self.window_.value() > 0:
            ser.append(Series(p.z, m, "média macroscópica", slot=1))
        note, head = [], ""
        h = slabs.heights(f, v, a) if f is not None and len(f.numbers) else np.zeros(0)
        if pot:
            head = f"Energia de um elétron: de {fmt(float(y.min()), 3)} a {fmt(float(y.max()), 3)} eV"
            try:
                q = slabs.vacuum(p, y, h)
                dv = q.above - q.below
                note.append(f"Vácuo de {fmt(q.width, 1)} Å. Nível do vácuo: {fmt(q.above, 3)} eV acima da placa e {fmt(q.below, 3)} eV abaixo.")
                if self.has_fermi.isChecked():
                    e = self.fermi.value()
                    head = f"Função trabalho: {fmt(q.above - e, 3)} eV" + (f" acima e {fmt(q.below - e, 3)} eV abaixo da placa" if abs(dv) > 0.02 else "")
                    ser.append(Series([p.z[0], p.z[-1]], [e, e], "nível de Fermi", slot=2, dashed=True))
                ser.append(Series([p.z[0], p.z[-1]], [q.above, q.above], "vácuo", slot=3, dashed=True))
                if q.slope > 0.02:
                    note.append(f"O potencial ainda varia {fmt(q.slope, 3)} eV/Å no vácuo: aumente a lacuna ou use a correção de dipolo.")
            except ValueError as exc:
                note.append(sentence(exc))
        elif v.unit == "e/bohr³":
            total = slabs.electrons_along(p)[-1]
            head = f"{fmt(float(total), 3)} elétrons na célula" if "spin" not in v.quantity else f"Integral: {fmt(float(total), 3)}"
        else:
            head = f"De {fmt(float(y.min()), 4)} a {fmt(float(y.max()), 4)} {v.unit}".strip()
        if len(h):
            lo, hi = min(float(np.min(q.y)) for q in ser), max(float(np.max(q.y)) for q in ser)
            hz = np.unique(np.round(p.z[0] + np.mod(h - p.z[0], p.length), 3))
            ser.append(Series(hz, np.full(len(hz), lo - 0.04 * (hi - lo)), "camadas de átomos", "points", 7))
        self.head.setText(head)
        self.warn.setText(" ".join(note))
        self.plot.set_plot(Plot("Média em cada plano" + (" do potencial" if pot else ""), "Altura (Å)", "Energia de um elétron (eV)" if pot else f"{v.quantity.capitalize()}" + (f" ({v.unit})" if v.unit else ""), ser, xlim=(float(p.z[0]), float(p.z[-1]))), True)

    def _stm(self, v, f):
        if f is None or not len(f.numbers):
            raise ValueError("a grade não traz os átomos: não é possível localizar a superfície")
        if v.signed:
            raise ValueError("este campo tem valores negativos: a imagem de STM exige uma densidade de estados ou de carga")
        a, mode = self.axis.currentData(), self.kind.currentData()
        h, top = slabs.heights(f, v, a), self.side.currentData()
        r = slabs.stm(v, h, mode, self.iso.value() if mode == "current" else self.tip.value(), top, (self.nx.value(), self.ny.value()), axis=a)
        ok = np.isfinite(r.z)
        lo, hi = float(r.z[ok].min()), float(r.z[ok].max())
        ser = []
        if self.atoms.isChecked():
            x, y, names = slabs.outer_atoms(f, v, top, (self.nx.value(), self.ny.value()), a)
            ser = [Series(x, y, "átomos da camada externa", "points", 1, list(range(len(x))), names)] if len(x) else []
        if mode == "current":
            self.head.setText(f"Relevo de {fmt(hi - lo, 3)} Å, com a ponta de {fmt(lo, 2)} a {fmt(hi, 2)} Å do átomo mais externo")
            title, label = f"STM com corrente constante, isovalor {sci(self.iso.value(), 1)} ua", "altura (Å)"
        else:
            self.head.setText(f"Ponta a {fmt(self.tip.value(), 2)} Å: a densidade varia {fmt(hi / max(lo, 1e-300), 1)} vezes na imagem" if lo > 0 else f"Ponta a {fmt(self.tip.value(), 2)} Å da superfície")
            title, label = f"STM com altura constante de {fmt(self.tip.value(), 2)} Å", "densidade (ua)"
        if not ok.all():
            self.warn.setText("Nas áreas em branco o isovalor não é atingido até 1,5 Å abaixo do átomo mais externo.")
        self.plot.set_plot(Plot(title, "x (Å)", "y (Å)", ser, heat=HeatMap(r.x, r.y, r.z, np.full(r.z.shape, -1), label), equal=True), True)
