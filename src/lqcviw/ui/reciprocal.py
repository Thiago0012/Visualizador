"""Janela do espaço recíproco: zona de Brillouin, caminho de pontos k e superfície de Fermi."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import QFileDialog, QPlainTextEdit, QSizePolicy, QTabWidget

from ..core.model import Frame
from ..science import diffraction, fields, reciprocal
from . import theme, widgets as W
from .dialogs import Dialog
from .theory import _names, _split, sentence
from .viewer import Surface, Viewer

SIZE = 5.0          # raio da zona na cena, em unidades da cena
greek = lambda t: t.replace("G", "Γ")


class ReciprocalDialog(Dialog):
    def __init__(self, win, path=None):
        super().__init__(win, "Espaço recíproco", (1120, 740))
        self.setModal(False)
        self.items = [q for q in _names(win) if q[2].frames[-1].cell is not None]
        self.grid, self.kp, self.zone, self.b, self.cell, self.turn = None, None, None, None, None, 0
        self.timer = QTimer(self, singleShot=True, interval=300)
        self.timer.timeout.connect(self._fermi)
        self.which = W.combo([(k, q[0]) for k, q in enumerate(self.items)], lambda _: self._load())
        self.primitive = W.check("Reduzir à célula primitiva", True, lambda _: self._load())
        self.primitive.setToolTip("A zona de uma célula convencional é menor que a do cristal e dobra as bandas")
        self.path = W.line("GXWKG,UX", lambda _: self._path())
        self.path.setToolTip("Rótulos em sequência; a vírgula separa trechos sem ligação. G é o ponto Γ")
        self.reset = W.button("Restaurar", self._default, tip="Volta ao caminho recomendado para a rede")
        self.n = W.spin(40, 2, 500, lambda _: self._write(), 5, "", 0)
        self.kind = W.combo(list(reciprocal.FORMATS.items()), lambda _: self._write())
        self.info = W.label("", "muted", True)
        self.make = W.button("Abrir a célula primitiva", self._make, tip="O caminho vale para esta célula: calcule as bandas com ela")
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.head, self.warn = W.label("", "title", True), W.label("", "warn", True)
        self.view = Viewer()
        self.view.style_.show_cell = False
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.view.camera.set_matrix(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))        # z para cima, visto um pouco de lado
        self.view.camera.rotate([1, 0, 0], np.radians(16))
        self.view.camera.rotate([0, 1, 0], np.radians(-24))
        self.view.set_structure(Frame(np.zeros(0, int), np.zeros((0, 3))), [])
        self.energy = W.spin(0, -1e5, 1e5, lambda _: self.timer.start(), 0.05, "", 4)
        self.speed = W.check("Colorir pelo módulo do gradiente da energia", False, lambda _: self._paint())
        self.speed.setToolTip("Proporcional à velocidade de Fermi. Azul: devagar; vermelho: depressa")
        self.bands = W.Table(["Banda", "Mínimo", "Máximo", "Ocupação (%)"], sort=False, multi=True, tall=5, snug=True)
        self.bands.itemSelectionChanged.connect(self.timer.start)
        self.drop = W.button("Fechar arquivo", self._drop)
        self.fermi_box = W.group("Superfície de Fermi", W.row(W.button("Abrir BXSF…", self._open, tip="Bandas em malha 3D: fs.x do Quantum ESPRESSO, WannierTools, XCrySDen e outros"), self.drop, None))
        self.sheet_box = W.group("Folhas", ("Energia", self.energy), self.speed, self.bands)
        self.crystal_box = W.group("Cristal", ("Estrutura", self.which), self.primitive, self.info, W.row(self.make, None))
        self.path_box = W.group("Caminho de pontos k", ("Trechos", self.path), W.row(self.reset, None), ("Pontos por trecho", self.n), ("Formato", self.kind))
        left = W.column(self.crystal_box, self.path_box, self.fermi_box, self.sheet_box, margins=(0, 0, 8, 0))
        self.tabs = QTabWidget()
        self.tabs.addTab(W.column(self.view, W.row(None, W.button("Salvar imagem…", self._image)), margins=(0, 6, 0, 0), stretch=False), "Zona de Brillouin")
        self.points = W.Table(["Ponto", "k₁", "k₂", "k₃", "|k| (Å⁻¹)"], sort=False)
        self.tabs.addTab(W.column(self.text, W.row(None, W.button("Copiar", lambda: (QGuiApplication.clipboard().setText(self.text.toPlainText()), self.win.notify("Caminho copiado."))), W.button("Salvar…", self._save)), margins=(0, 6, 0, 0), stretch=False), "Entrada do cálculo")
        self.tabs.addTab(self.points, "Pontos especiais")
        _split(self, left, ((self.head, 0), (self.warn, 0), (self.tabs, 1)), (400, 720))
        self.buttons(None)
        self._ready = True
        self.which.setCurrentIndex(next((k for k, q in enumerate(self.items) if q[1] is win.active), 0))
        if path is not None:
            self.load(path)
        else:
            self._load()

    def _alive(self):
        import shiboken6
        return shiboken6.isValid(self)

    # Zona e caminho -------------------------------------------------------------------------------

    def _load(self):
        if not hasattr(self, "_ready"):
            return
        self.kp = self.zone = self.b = self.cell = None
        self.warn.hide()
        fermi = self.grid is not None
        self.crystal_box.setVisible(not fermi)
        self.path_box.setVisible(not fermi)
        self.tabs.setTabVisible(1, not fermi)
        self.tabs.setTabVisible(2, not fermi)
        for w in (self.drop, self.sheet_box):
            w.setVisible(fermi)
        try:
            if fermi:
                self.b = self.grid.vectors
            elif not self.items:
                raise ValueError("abra um cristal para ver a zona de Brillouin, ou um arquivo BXSF para ver a superfície de Fermi")
            else:
                f = self.items[self.which.currentData()][2].frames[-1]
                self.cell = f
                if self.primitive.isChecked() and len(f.numbers) <= 1000:       # caixas de dinâmica não têm célula menor
                    p = diffraction.standard_cell(f, 0.01, True)
                    self.cell = p if len(p.numbers) < len(f.numbers) else f
                same = self.cell is f
                self.make.setVisible(not same)
                self.info.setText("A célula do arquivo já é primitiva." if same and self.primitive.isChecked() else "" if same else
                                  f"O arquivo traz {len(f.numbers)} átomos; a célula primitiva tem {len(self.cell.numbers)}. O caminho vale para ela.")
                self.info.setVisible(bool(self.info.text()))
                self.b = reciprocal.reciprocal(self.cell.cell)
                self.kp = reciprocal.standard_path(self.cell.cell)
                self.kp.default = self.kp.path
            self.zone = reciprocal.zone(self.b)
        except ValueError as exc:
            self._message(exc)
            self.text.clear()
            self.points.fill([])
            self.view.surfaces, self.view.extra_lines, self.view.spheres, self.view.tubes, self.view.notes, self.view.colorbar = [], [], [], [], [], None
            self.view.refresh()
            return
        self._sheets = []
        if self.kp is not None:
            self.points.fill([[greek(k), *((float(x), 4) for x in v), (float(np.linalg.norm(v @ self.b)), 4)] for k, v in self.kp.points.items()])
            self.path.blockSignals(True)
            self.path.setText(self.kp.path)
            self.path.blockSignals(False)
            self._path()
            self.head.setText(f"Rede {self.kp.lattice}: zona com {len(self.zone.faces)} faces")
        else:
            self._scene()
        QTimer.singleShot(0, lambda: self._alive() and self.view.fit())

    def _message(self, exc):
        self.head.setText("")
        self.warn.setText(sentence(exc))
        self.warn.show()

    def _default(self):
        if self.kp is not None:
            self.path.setText(self.kp.default)

    def _path(self):
        if self.kp is None:
            return
        self.warn.hide()
        try:
            t = self.path.text().upper().replace("Γ", "G")
            reciprocal.parse(t, self.kp.points)
            self.kp.path = t.strip()
        except ValueError as exc:
            self.warn.setText(sentence(exc))
            self.warn.show()
            return
        self._write()
        self._scene()

    def _write(self):
        if self.kp is not None:
            self.text.setPlainText(reciprocal.write(self.kp, self.b, self.kind.currentData(), int(self.n.value())))

    def _scene(self):
        """Arestas e faces da zona, pontos especiais e caminho; ou as folhas da superfície de Fermi."""
        v, k = self.view, SIZE / self.zone.radius
        edge = np.concatenate([np.stack([f, np.roll(f, -1, 0)], 1).reshape(-1, 3) for f in self.zone.faces]) * k
        v.extra_lines = [(edge.astype("f4"), (0.35, 0.40, 0.48, 1.0))]
        tri, x, n = [], [], []
        for f, m in zip(self.zone.faces, self.zone.normals):
            c = f[0]
            if np.cross(f[1] - c, f[2] - c) @ m < 0:
                f = f[::-1]
            tri += [(len(x), len(x) + i, len(x) + i + 1) for i in range(1, len(f) - 1)]
            x += list(f * k)
            n += [m] * len(f)
        v.surfaces = [Surface("zona", np.array(x, "f4"), np.array(n, "f4"), np.array(tri, "i4"), (0.45, 0.62, 0.85), 0.16 if self.grid is None else 0.05, group="zona")]
        v.spheres, v.tubes, v.notes, v.colorbar = [], [], [], None
        if self.kp is not None:
            seg = self.kp.segments()
            red = (0.80, 0.25, 0.12, 1.0)
            v.tubes = [([self.kp.points[p] @ self.b * k for p in s], 0.035, red) for s in seg]
            used = {p for s in seg for p in s}
            v.spheres = [(q @ self.b * k, 0.10, red if p in used else (0.45, 0.48, 0.53, 1.0)) for p, q in self.kp.points.items()]
            v.notes = [(q @ self.b * k, greek(p), None) for p, q in self.kp.points.items()]
        v.surfaces += self._sheets
        v.refresh()

    def _make(self):
        name, view, _ = self.items[self.which.currentData()]
        self.win.new_ensemble([self.cell.copy()], f"{view.doc.stem} (célula primitiva)", None, None)

    def _save(self):
        if not self.text.toPlainText():
            return
        k = self.kind.currentData()
        p = self.win.save_name("Salvar caminho", {"vasp": "KPOINTS", "qe": "k_points.txt", "siesta": "bandlines.fdf", "abinit": "kpt.abi"}.get(k, "caminho_k.txt"), "Todos os arquivos (*)")
        if p:
            Path(p).write_text(self.text.toPlainText(), encoding="utf-8")
            self.win.notify(f"Caminho gravado em {p}")

    def _image(self):
        p = self.win.save_name("Salvar imagem", "zona_de_brillouin.png", "PNG (*.png)")
        if p and not self.view.image(self.view.width() * 2, self.view.height() * 2).save(p):
            self.win.error("Imagem não gravada", p)

    # Superfície de Fermi --------------------------------------------------------------------------

    def _open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir BXSF", self.win.settings.value("ui/folder", str(Path.home())), "Bandas em malha 3D (*.bxsf);;Todos os arquivos (*)")
        if p:
            self.load(p)

    def load(self, path):
        def failed(exc):
            if self._alive():
                self._message(exc)
        self.win.run(f"Lendo {Path(path).name}", lambda k: reciprocal.read_bxsf(path), lambda g: self._alive() and self.set_grid(g, Path(path).name), failed)

    def set_grid(self, grid, name=""):
        self.grid, self.name, self._sheets = grid, name, []
        self.energy.blockSignals(True)
        self.energy.setValue(grid.fermi)
        self.energy.blockSignals(False)
        self._load()
        self._table()
        self.head.setText(f"{name}: {len(grid.values)} bandas em malha de {' × '.join(map(str, grid.values.shape[1:]))}")
        self.timer.start()

    def _table(self):
        g, e = self.grid, self.energy.value()
        self.bands.blockSignals(True)
        keep = self.bands.selected()
        fill = g.filling(e)
        self.bands.fill([[t, (float(v.min()), 4), (float(v.max()), 4), (100 * float(q), 2)] for t, v, q in zip(g.labels, g.values, fill)], list(range(len(g.values))))
        for k in keep or g.crossing(e).tolist():
            if k < self.bands.rowCount():
                for c in range(self.bands.columnCount()):
                    self.bands.item(k, c).setSelected(True)
        self.bands.blockSignals(False)

    def _drop(self):
        self.grid = None
        self._load()

    def _fermi(self):
        if self.grid is None or self.zone is None:
            return
        g, e, z, bands = self.grid, self.energy.value(), self.zone, sorted(self.bands.selected())
        self.turn += 1
        turn = self.turn

        def work(task):
            out = []
            for i, b in enumerate(bands):
                if task.is_cancelled():
                    return []
                q = reciprocal.fermi_surface(g, b, e, z)
                if q is not None:
                    out.append((b, *q))
                task.report((i + 1) / len(bands))
            return out

        def done(r):
            if not self._alive() or turn != self.turn or self.grid is not g:
                return
            k = SIZE / z.radius
            self._sheets = []
            for b, x, n, s, f in r:
                m = len(x)          # os dois lados: as folhas cortadas pela zona são abertas
                q = Surface(g.labels[b], np.vstack([x, x]).astype("f4") * k, np.vstack([n, -n]).astype("f4"), np.vstack([f, f[:, ::-1] + m]).astype("i4"), (0.5, 0.5, 0.5), 1.0, group="fermi")
                q.speed, q.band = np.r_[s, s], b
                self._sheets.append(q)
            on = g.crossing(e).tolist()
            self.warn.setText("Nenhuma banda cruza esta energia: não há superfície de Fermi." if not on else "Selecione na tabela as bandas a mostrar." if not r else "")
            self.warn.setVisible(bool(self.warn.text()))
            self._table()
            self._paint()
        self.win.run("Superfície de Fermi", work, done)

    def _paint(self):
        if self.grid is None or self.zone is None:
            return
        self._scene()
        if self.speed.isChecked() and self._sheets:
            v = np.concatenate([s.speed for s in self._sheets])
            lo, hi = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
            for s in self._sheets:
                s.color = fields.colormap(s.speed, lo, hi, "Azul–branco–vermelho")
            self.view.colorbar = (fields.MAPS["Azul–branco–vermelho"], lo, hi, "|∇E|")
        else:
            for s in self._sheets:
                c = theme.current.series[s.band % len(theme.current.series)].lstrip("#")
                s.color = tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
        self.view.refresh()
