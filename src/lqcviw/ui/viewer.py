"""Visualizador 3D: câmera, seleção, medidas, animação, superfícies e exportação de imagem."""
import logging
from dataclasses import dataclass

import moderngl
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QOpenGLContext, QColor, QImage, QPainter, QPen
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from ..core import elements as el
from ..core.geometry import spot
from ..core.units import fmt
from ..render import scene as sc
from ..render.camera import Camera
from ..render.renderer import Renderer, pick
from ..science import displacements
from . import measures, overlay, theme
from .measures import NEED

log = logging.getLogger("lqcviw")
LOOK = measures.Look()       # aparência das medidas, comum a todos os documentos


@dataclass(eq=False)
class Surface:
    """Isosuperfície ou malha colorida exibida sobre a estrutura."""
    name: str
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    color: object               # tupla RGB ou (n, 3)
    alpha: float = 0.6
    visible: bool = True
    group: str = ""
    level: float = 0.0
    style: str = "sólida"       # sólida | malha

    def mesh(self):
        c = np.asarray(self.color, "f4")
        rgb = np.tile(c, (len(self.vertices), 1)) if c.ndim == 1 else c
        return sc.Mesh(self.vertices, self.normals, np.column_stack([rgb, np.full(len(rgb), self.alpha, "f4")]), self.faces)

    def edges(self):
        f = self.faces
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
        return self.vertices[e.ravel()]


class _Overlay(QWidget):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, _):
        with theme.painting(self) as q:
            self.viewer.paint_overlay(q, self.width(), self.height(), 1.0)
            self.viewer.paint_tools(q)


class _QtLoader:
    """Funções OpenGL do contexto que o Qt acabou de ativar.

    Cada visor tem o próprio contexto. Pedir as funções ao Qt vale para GLX, EGL (Wayland) e Windows;
    a detecção do moderngl só encontra o segundo contexto em diante quando ele é GLX.
    """

    def __init__(self):
        ctx = QOpenGLContext.currentContext()
        if ctx is None:
            raise RuntimeError("o Qt não conseguiu criar um contexto OpenGL")
        self.load_opengl_function = lambda name: int(ctx.getProcAddress(name.encode()) or 0)

    def __enter__(self):
        pass

    def __exit__(self, *args):
        pass

    def release(self):
        pass


class Viewer(QOpenGLWidget):
    selection_changed = Signal()
    atom_activated = Signal(int)
    measured = Signal()
    mode_left = Signal()
    empty_clicked = Signal(object)          # posição 3D no plano do alvo (modo construir)
    atom_clicked = Signal(int)
    drag_started = Signal()
    atoms_dragged = Signal(object, object)  # índices, deslocamento
    atoms_rotated = Signal(object, object, float)
    bond_drawn = Signal(int, int)
    camera_changed = Signal()
    hovered = Signal(str)
    gl_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame, self.bonds = None, []
        self.style_, self.overrides = sc.Style(), sc.AtomOverrides()
        self.camera = Camera()
        self.selection, self.highlight, self.measures = [], [], []
        self.measure_options, self.measure_chosen = {}, None    # {medida: {"color", "at"}}; medida em destaque
        self._boxes, self._picks, self._box_drag, self._rings = [], [], None, None
        self._auto = True           # enquadramento automático enquanto o usuário não mexe no zoom nem desloca
        self.hidden = None
        self.colors = None
        self.thermal = self._thermal = None
        self.surfaces, self.planes, self.arrows, self.extra_lines, self.spheres, self.tubes = [], [], [], [], [], []
        self.labels, self.label_size, self.values, self.label_selected = "", 12, None, False
        self.bond_labels, self.notes, self.colorbar = [], [], None
        self.bond_lengths = False
        self.mode = "select"        # select | distance | angle | dihedral | build
        self.renderer = None
        self._scene_dirty = True
        self._press = self._last = self._rubber = None
        self._moving = False
        self._hover = self._pointer = None
        self._bond_from = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(160, 120)
        self.setAccessibleName("Visualizador 3D")
        self.over = _Overlay(self)

    # Conteúdo -------------------------------------------------------------------------------------

    def set_structure(self, frame, bonds, fit=False, keep_selection=False):
        same = self.frame is not None and frame is not None and len(frame.numbers) == len(self.frame.numbers)
        self.frame, self.bonds = frame, bonds
        if not same:
            self.colors = self.values = self.hidden = None
            self.measures, self.measure_options, self.measure_chosen, self._picks = [], {}, None, []
            self.highlight = []
            self.overrides = sc.AtomOverrides()
            self.bond_labels = []
        if not (keep_selection or same) and self.selection:
            self.selection = []
            self.selection_changed.emit()
        if fit:
            self.fit(reorient=True)
        self.refresh()

    def set_coords(self, coords, bonds=None):
        """Atualização rápida de posições para animações e trajetórias."""
        self.frame.coords = np.asarray(coords, float)
        if bonds is not None:
            self.bonds = bonds
        self.refresh()

    def refresh(self):
        self._scene_dirty = True
        self.update()
        self.over.update()

    def update_view(self):
        self.update()
        self.over.update()
        self.camera_changed.emit()

    def thermal_shapes(self):
        """Elipsoides térmicos dos átomos exibidos, conforme ``thermal`` = (chave em Frame.info, probabilidade, estilo)."""
        if self.thermal is None or self.frame is None:
            return None
        key, p, style = self.thermal
        if self._thermal is None or self._thermal[:2] != (self.frame, self.thermal):
            u = displacements.values(self.frame, key)
            if u is None:
                return None
            q = displacements.principal(u)
            semi = displacements.probability_scale(p) * np.sqrt(np.where(q.good[:, None], np.maximum(q.values, 0), 0))
            self._thermal = (self.frame, self.thermal, sc.Thermal(semi, q.axes, style))
        return self._thermal[2]

    def build_scene(self):
        f = self.frame
        s = sc.build(f, self.bonds, self.style_, self.overrides, self.selection, self.highlight, self.colors, self.hidden, thermal=self.thermal_shapes())
        for start, vec, color, r in self.arrows:
            sc.add_arrows(s, np.atleast_2d(start), np.atleast_2d(vec), color, r)
        for g in self.surfaces:
            if g.visible and g.style == "malha":
                s.lines.append((g.edges(), (*np.asarray(g.color)[:3], 1.0) if np.ndim(g.color) == 1 else (0.3, 0.3, 0.35, 1)))
        full = [g for g in self.surfaces if g.visible and g.style != "malha"]
        # Opacas e translúcidas em malhas separadas: só as opacas escondem o que está atrás.
        for part in ([g.mesh() for g in full if g.alpha > 0.995], [g.mesh() for g in full if g.alpha <= 0.995] + self.planes):
            solid = sc.merge(part)
            if solid is not None:
                s.meshes.append(solid)
        s.lines += self.extra_lines
        if self.spheres:
            p, r, c = zip(*self.spheres)
            s.sph_pos = np.concatenate([s.sph_pos, np.array(p, "f4")])
            s.sph_r = np.concatenate([s.sph_r, np.array(r, "f4")])
            s.sph_c = np.concatenate([s.sph_c, np.array(c, "f4")])
        if self.tubes:
            rows = [(*a, *b, r, *c, *c) for pts, r, c in self.tubes for a, b in zip(pts, pts[1:])]
            s.cyl = np.concatenate([s.cyl, np.array(rows, "f4")])
        return s

    def bounds(self):
        """Pontos e raios que a câmera deve enquadrar."""
        f = self.frame
        x, r = f.coords, np.full(len(f.numbers), 1.8 if self.style_.representation == "cpk" or self.style_.vdw_shell else 0.6)
        if f.cell is not None and self.style_.show_cell:
            c = sc.cell_edges(f.cell)
            x, r = np.vstack([x, c]), np.concatenate([r, np.full(len(c), 0.2)])
        for g in self.surfaces:
            if g.visible and len(g.vertices):
                b = np.array([g.vertices.min(0), g.vertices.max(0)])
                x, r = np.vstack([x, b]), np.concatenate([r, [0.1, 0.1]])
        return x, r

    def fit(self, reorient=False):
        self._auto = True
        if self.frame is not None and len(self.frame.numbers):
            x, r = self.bounds()
            if reorient and self.frame.cell is not None:
                self.camera.set_matrix(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))
                self.camera.rotate([1, 0, 0], np.radians(12))
                self.camera.rotate([0, 1, 0], np.radians(-14))
                reorient = False
            self.camera.fit(x, r, max(0.2, self.width() / max(1, self.height())), reorient)
        self.update_view()

    def look(self, direction, up):
        """Orienta a câmera para olhar ao longo de −direction."""
        z = np.asarray(direction, float)
        z = z / np.linalg.norm(z)
        x = np.cross(up, z)
        if np.linalg.norm(x) < 1e-6:
            x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        self.camera.set_matrix(np.array([x, np.cross(z, x), z]))
        self.fit()

    # OpenGL ---------------------------------------------------------------------------------------

    def initializeGL(self):
        self.renderer = None
        try:
            loader = _QtLoader()
            moderngl.init_context(loader)
            ctx = moderngl.get_context()
            ctx.extra = loader
            if ctx.version_code < 330:
                raise RuntimeError(f"versão encontrada: {ctx.version_code // 100}.{ctx.version_code // 10 % 10}")
            self.renderer = Renderer(ctx)
        except Exception as exc:
            log.exception("OpenGL indisponível")
            self.gl_failed.emit(str(exc))
        self._scene_dirty = True

    def _with_context(self, action):
        if self.renderer is not None and self.context() is not None:
            self.makeCurrent()
            action()
            self.doneCurrent()

    def hideEvent(self, e):
        self._with_context(lambda: self.renderer.free_targets())        # abas de trás não ocupam a placa de vídeo
        super().hideEvent(e)

    def dispose(self):
        """Libera os recursos do OpenGL antes de o documento ser fechado."""
        self._with_context(lambda: self.renderer.release())
        self.renderer = None

    def paintGL(self):
        if self.renderer is None:
            return
        r = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * r)), max(1, round(self.height() * r))
        ctx = self.renderer.ctx
        target = ctx.detect_framebuffer(self.defaultFramebufferObject())
        if self.frame is None:
            target.use()
            ctx.viewport = (0, 0, w, h)
            ctx.clear(*self.style_.background, 1.0)
            return
        if self._scene_dirty:
            self.scene = self.build_scene()
            self.renderer.upload(self.scene)
            self._scene_dirty = False
        # Durante o movimento de cenas grandes a superamostragem é reduzida para manter a fluidez.
        big = len(self.frame.numbers) > 3000
        self.renderer.render(target, w, h, self.camera, self.style_, 1 if self._moving and big else 2, line_scale=r)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.over.resize(self.size())
        if self._auto and e.oldSize().isValid() and self.frame is not None and len(self.frame.numbers):
            self.fit()

    def image(self, width, height, transparent=False, ss=3, annotations=True, camera=None):
        """QImage da cena na resolução pedida, com as anotações vetoriais compostas."""
        if self.renderer is None or self.frame is None:
            raise RuntimeError("o visualizador 3D não está ativo")
        self.makeCurrent()
        try:
            self.renderer.upload(self.build_scene())
            cam = camera or self.camera
            data = self.renderer.image(width, height, cam, self.style_, ss, transparent)
        finally:
            self._scene_dirty = True
            self.doneCurrent()
        h, w = data.shape[:2]
        img = QImage(data.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888_Premultiplied).copy()
        q = QPainter(img)
        (self.paint_overlay if annotations else self.paint_formula)(q, w, h, h / max(1, self.height()), cam)
        q.end()
        self.update()
        return img

    def vector(self, path, width, height, dpi, annotations=True, transparent=False):
        """Fórmula 2D em SVG ou PDF, com traços e letras vetoriais."""
        from PySide6.QtCore import QMarginsF, QSizeF
        from PySide6.QtGui import QPageSize, QPdfWriter
        from PySide6.QtSvg import QSvgGenerator
        if self.style_.representation != "formula" or self.overrides.representation or any(g.visible for g in self.surfaces) or self.arrows or self.planes:
            raise ValueError("SVG e PDF servem à fórmula 2D sem superfícies, setas nem átomos em 3D; para o restante use PNG ou TIFF")
        if str(path).lower().endswith(".pdf"):
            dev = QPdfWriter(str(path))
            dev.setResolution(dpi)
            dev.setPageSize(QPageSize(QSizeF(width / dpi * 25.4, height / dpi * 25.4), QPageSize.Millimeter))
            dev.setPageMargins(QMarginsF(0, 0, 0, 0))
        else:
            dev = QSvgGenerator()
            dev.setFileName(str(path))
            dev.setResolution(dpi)
            dev.setSize(QSizeF(width, height).toSize())
            dev.setViewBox(QRectF(0, 0, width, height))
            dev.setTitle("LQCViw")
        q = QPainter()
        if not q.begin(dev):
            raise OSError("não foi possível gravar neste local")
        if not transparent:
            q.fillRect(QRectF(0, 0, width, height), QColor.fromRgbF(*self.style_.background))
        (self.paint_overlay if annotations else self.paint_formula)(q, width, height, height / max(1, self.height()))
        q.end()

    def thumbnails(self, styles, width, height):
        """QImage da estrutura atual em cada estilo, sem rótulos nem superfícies. Restaura o estado ao final."""
        if self.renderer is None or self.frame is None:
            return []
        keep = self.style_
        out = []
        try:
            for st in styles:
                self.style_ = st
                cam = self.camera.copy()
                x, rad = self.bounds()
                cam.fit(x, rad, width / height)
                self.makeCurrent()
                self.renderer.upload(sc.build(self.frame, self.bonds, st, self.overrides, (), (), self.colors, self.hidden))
                data = self.renderer.image(width, height, cam, st, 2)
                self.doneCurrent()
                img = QImage(data.tobytes(), width, height, 4 * width, QImage.Format_RGBA8888_Premultiplied).copy()
                q = QPainter(img)
                self.paint_formula(q, width, height, height / 500, cam)
                q.end()
                out.append(img)
        finally:
            self.style_ = keep
            self._scene_dirty = True
            self.update()
        return out

    def fit_atoms(self, ids):
        """Enquadra os átomos indicados e passa a girar em torno deles."""
        self._auto = False
        x = self.frame.coords[list(ids)]
        self.camera.fit(x, 1.0, max(0.2, self.width() / max(1, self.height())))
        self.camera.radius = float(np.linalg.norm(self.frame.coords - self.camera.center, axis=1).max() + 3)
        self.update_view()

    def pivot(self, ids):
        """Gira em torno do centro dos átomos indicados, sem mover a imagem."""
        self._auto = False
        c = self.frame.coords[list(ids)].mean(0)
        d = self.camera.matrix @ (c - self.camera.center)
        self.camera.center = c
        self.camera.shift = self.camera.shift + d[:2] / self.camera.scale
        self.camera.radius = float(np.linalg.norm(self.frame.coords - c, axis=1).max() + 3)
        self.update_view()

    # Anotações ------------------------------------------------------------------------------------

    def overlay_state(self):
        b = self.style_.background
        dark = sum(b) < 1.4
        return dict(labels=self.labels, label_ids=self.selection if self.label_selected else None, label_size=self.label_size, values=self.values,
                    measures=self.measures, measure_options=self.measure_options, measure_chosen=self.measure_chosen, look=LOOK, **self._tool_data(), axes=self.style_.show_axes, colorbar=self.colorbar, foreground="#f2f4f7" if dark else "#14181f",
                    background=QColor.fromRgbF(*b).name(), accent="#8fbaf5" if dark else "#1d56a8", hidden=self.hidden, bond_labels=self.bond_labels or self._lengths(),
                    notes=self.notes, show_cell=self.style_.show_cell, label_shift=0.34 if self.style_.representation == "formula" else 0.0)

    def paint_overlay(self, q, w, h, scale, cam=None):
        if self.frame is not None:
            self.paint_formula(q, w, h, scale, cam)
            boxes = overlay.draw(q, w, h, cam or self.camera, self.frame, self.bonds, self.overlay_state(), scale)
            if cam is None and scale == 1.0:
                self._boxes = boxes

    def _tool_data(self):
        """Raio desenhado de cada átomo (Å) e pares ligados, para posicionar as medidas."""
        if not self.measures and self.mode not in NEED:
            return dict(radii=None, linked=())
        return dict(radii=self._drawn_radii(), linked={(min(b.a, b.b), max(b.a, b.b)) for b in self.bonds if b.kind not in ("hbond", "contact") and b.shift == (0, 0, 0)})

    def _drawn_radii(self):
        f = self.frame
        r = sc.atom_radii(self.style_, f.numbers, self.style_.representation).astype(float)
        for i, rep in self.overrides.representation.items():
            if i < len(r):
                r[i] = sc.atom_radii(self.style_, f.numbers[i:i + 1], rep)[0]
        return r

    def measure_at(self, pos):
        """Índice da medida cuja etiqueta está sob o cursor, ou None."""
        return next((k for k, r in reversed(self._boxes) if k is not None and k < len(self.measures) and r.contains(QPointF(pos))), None)

    def choose_measure(self, k):
        self.measure_chosen = k if k is not None and k < len(self.measures) else None
        self.over.update()

    def drop_measure(self, k):
        self.measure_options.pop(self.measures.pop(k), None)
        self.measure_chosen = None
        self.over.update()
        self.measured.emit()

    def clear_measures(self):
        self.measures.clear()
        self.measure_options.clear()
        self.measure_chosen = None
        self.over.update()

    def ring_centers(self):
        """[(átomos, centro)] dos anéis de até 8 átomos, que também podem ser medidos."""
        f = self.frame
        if f is None or len(f.numbers) > 1500 or f.periodic:
            return []
        key = (len(f.numbers), len(self.bonds), sum(b.a * 31 + b.b for b in self.bonds))
        if self._rings is None or self._rings[0] != key:
            from ..science.aromaticity import rings
            self._rings = key, [tuple(int(i) for i in r.atoms) for r in rings(f, self.bonds)]
        return [(a, f.coords[list(a)].mean(0)) for a in self._rings[1]]

    def point_at(self, pos):
        """Átomo ou centro de anel sob o cursor."""
        i = self.atom_at(pos)
        if i is not None:
            return i
        rs = self.ring_centers()
        if not rs:
            return None
        p = self.camera.project(np.array([c for _, c in rs]), self.width(), self.height())
        d = np.hypot(p[:, 0] - pos.x(), p[:, 1] - pos.y())
        return rs[int(d.argmin())][0] if d.min() < 9 else None

    def _lengths(self):
        """Comprimento de cada ligação visível, ou só entre os selecionados quando essa opção está ligada."""
        f = self.frame
        if not self.bond_lengths or f is None or len(self.bonds) > 3000:
            return []
        ids = set(self.selection) if self.label_selected else None
        see = sc.shown_hydrogens(f.numbers, self.bonds, self.style_.hydrogens)
        out = []
        for b in self.bonds:
            if b.shift != (0, 0, 0) or b.kind == "contact" or not (see[b.a] and see[b.b]) or ids is not None and not {b.a, b.b} <= ids:
                continue
            if self.hidden is None or not (self.hidden[b.a] or self.hidden[b.b]):
                out.append((b.a, b.b, fmt(float(np.linalg.norm(f.coords[b.a] - f.coords[b.b])), 3)))
        return out

    def paint_formula(self, q, w, h, scale=1.0, cam=None):
        """Parte vetorial do modelo 2D; é estrutura, não anotação, e por isso sai em toda exportação."""
        f, st = self.frame, self.style_
        if f is None or not len(f.numbers) or st.representation != "formula":
            return
        reps = [self.overrides.representation.get(i, st.representation) for i in range(len(f.numbers))]
        q.setRenderHint(QPainter.Antialiasing)
        overlay.draw_formula(q, w, h, cam or self.camera, f, self.bonds, dict(hidden=self.hidden), st, reps, overlay.formula_colors(st, f, self.colors, self.overrides), scale)

    def paint_tools(self, q):
        """Elementos de interação, que não aparecem na imagem exportada."""
        c = QColor(theme.current.accent)
        if self._rubber:
            a, b = self._rubber
            f = QColor(c)
            f.setAlpha(35)
            q.setPen(QPen(c, 1))
            q.setBrush(f)
            q.drawRect(QRectF(a, b).normalized())
        if self.mode in NEED and self.frame is not None and len(self.frame.numbers):
            self._paint_measuring(q, NEED[self.mode])
        if self._bond_from is not None and self._last is not None:
            p = self.camera.project(self.frame.coords[self._bond_from], self.width(), self.height())[0]
            q.setPen(QPen(c, 2))
            q.drawLine(QPointF(*p[:2]), self._last)

    def _paint_measuring(self, q, need):
        """Prévia da medida em andamento: átomos numerados, valor provisório sob o cursor e o próximo passo."""
        q.setRenderHint(QPainter.Antialiasing)
        w, h, st = self.width(), self.height(), self.overlay_state()
        m = measures.Painter_(q, w, h, self.camera, self.frame, st["radii"], st["linked"], LOOK, st["accent"], st["background"], 1.0)
        rs = self.ring_centers()
        if rs:
            measures.ring_marks(q, self.camera.project(np.array([c for _, c in rs]), w, h), m.ink, st["background"])
        ids = [*self._picks]
        if self._hover is not None and self._hover not in ids:
            ids.append(self._hover)
        if len(ids) == need:
            m.draw(None, tuple(ids), ghost=True)
        elif self._picks and self._pointer is not None:
            pts = [*m.at([spot(self.frame.coords, e) for e in ids])]
            if len(ids) == len(self._picks):
                pts.append(np.array([self._pointer.x(), self._pointer.y()]))
            m.path(pts, dash=True)
        for k, e in enumerate(self._picks):
            m.badge(e, str(k + 1))
        if self._hover is not None and self._hover not in self._picks:
            m.badge(self._hover, str(len(self._picks) + 1))
        k = len(self._picks)
        step = {2: ("primeiro átomo", "segundo átomo"), 3: ("primeiro átomo", "vértice", "terceiro átomo"), 4: ("primeiro átomo", "primeiro átomo do eixo", "segundo átomo do eixo", "quarto átomo")}[need][k]
        measures.hint(q, w, f"{measures.NAMES[need]}: clique no {step} ({k + 1} de {need})" + (" ou em um centro de anel" if rs else "") + ".  Esc " + ("recomeça" if k else "encerra"), theme.current)

    # Seleção --------------------------------------------------------------------------------------

    def atom_at(self, pos):
        f = self.frame
        if f is None or not len(f.numbers):
            return None
        reps = self.overrides.representation
        r = sc.atom_radii(self.style_, f.numbers, self.style_.representation)
        for i, rep in reps.items():
            if i < len(r):
                r[i] = sc.atom_radii(self.style_, f.numbers[i:i + 1], rep)[0]
        r = np.maximum(r, 0.22)
        if self.hidden is not None:
            r = np.where(self.hidden, 0, r)
        if getattr(self, "scene", None) is not None and self.scene.pick_radius is not None and len(self.scene.pick_radius) == len(r):
            r = np.where(self.scene.pick_radius <= 0, 0, r)
        return pick(self.camera, f.coords, r, pos.x(), pos.y(), self.width(), self.height())

    def set_selection(self, ids):
        n = len(self.frame.numbers) if self.frame is not None else 0
        self.selection = [i for i in dict.fromkeys(int(i) for i in ids) if 0 <= i < n]
        self.refresh()
        self.selection_changed.emit()

    def add_measure(self, ids):
        """Cria a medida (uma repetida só é destacada) e a deixa escolhida."""
        ids, self._picks = tuple(ids), []
        same = next((k for k, m in enumerate(self.measures) if m in (ids, ids[::-1])), None)
        if same is None:
            self.measures.append(ids)
        self.measure_chosen = len(self.measures) - 1 if same is None else same
        self.refresh()
        self.measured.emit()

    def set_mode(self, mode):
        self.mode, self._picks = mode, []
        self.over.update()

    def _click(self, pos, mod):
        i = self.atom_at(pos)
        if self.mode in NEED:
            i = self.point_at(pos)
            if i is None:
                self._picks = []
            elif i in self._picks:
                self._picks.remove(i)
            else:
                self._picks.append(i)
                if len(self._picks) == NEED[self.mode]:
                    self.add_measure(self._picks)
            self.over.update()
            return
        self.measure_chosen = None
        if self.mode == "build":
            if i is None:
                self.empty_clicked.emit(self.camera.screen_to_plane(pos.x(), pos.y(), self.width(), self.height(), self.camera.center))
            else:
                self.atom_clicked.emit(i)
            return
        if i is None:
            if not mod & (Qt.ControlModifier | Qt.ShiftModifier):
                self.set_selection([])
        elif mod & (Qt.ControlModifier | Qt.ShiftModifier):
            self.set_selection([k for k in self.selection if k != i] if i in self.selection else [*self.selection, i])
        else:
            self.set_selection([i])

    def _anchor(self, k):
        """Ponto da tela a que a etiqueta de uma medida se refere."""
        img = QImage(8, 8, QImage.Format_ARGB32)
        q, st = QPainter(img), self.overlay_state()
        m = measures.Painter_(q, self.width(), self.height(), self.camera, self.frame, st["radii"], st["linked"], LOOK, st["accent"], st["background"], 1.0)
        ids = self.measures[k]
        x = [spot(self.frame.coords, e) for e in ids]
        a, _ = {2: m._distance, 3: m._angle, 4: m._dihedral}[len(ids)](ids, x, m.at(x))
        q.end()
        return a

    # Eventos --------------------------------------------------------------------------------------

    def mousePressEvent(self, e):
        self.setFocus()
        self._press = self._last = e.position()
        self._dragged = False
        self._drag_ids = None
        self._box_drag = self.measure_at(e.position()) if e.button() == Qt.LeftButton and self.mode != "build" and not self._picks else None
        if self.mode == "build" and e.button() == Qt.LeftButton:
            i = self.atom_at(e.position())
            if i is not None and e.modifiers() & Qt.AltModifier:
                self._drag_ids = self.selection if i in self.selection else [i]
                self.drag_started.emit()
            elif i is not None:
                self._bond_from = i

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._press is None:
            self._pointer = pos
            box = None if self._picks else self.measure_at(pos)
            i = None if box is not None else self.point_at(pos) if self.mode in NEED else self.atom_at(pos)
            self.setCursor(Qt.PointingHandCursor if box is not None else Qt.CrossCursor if self.mode in NEED else Qt.ArrowCursor)
            if i != self._hover:
                self._hover = i
                f = self.frame
                self.hovered.emit("" if i is None or isinstance(i, tuple) else f"{el.SYMBOLS[f.numbers[i]]}{i + 1}   "
                                  f"({f.coords[i][0]:.4f}; {f.coords[i][1]:.4f}; {f.coords[i][2]:.4f}) Å".replace(".", ","))
                self.over.update()
            elif self.mode != "select" and (self.selection or self._picks):
                self.over.update()
            return
        d = pos - self._last
        if not self._dragged and (pos - self._press).manhattanLength() < 4:
            return
        self._dragged = self._moving = True
        b, mod = e.buttons(), e.modifiers()
        if self._box_drag is not None:
            ids = self.measures[self._box_drag]
            o = self.measure_options.setdefault(ids, {})
            if "at" not in o:       # parte de onde a etiqueta está agora
                r = next(r for k, r in self._boxes if k == self._box_drag).center()
                a = self._anchor(self._box_drag)
                o["at"] = ((r.x() - a[0]) / self.height(), (r.y() - a[1]) / self.height())
            o["at"] = (o["at"][0] + d.x() / self.height(), o["at"][1] + d.y() / self.height())
        elif self._drag_ids is not None:
            c = self.frame.coords[self._drag_ids].mean(0)
            if b & Qt.LeftButton and mod & Qt.ShiftModifier:
                m = self.camera.matrix
                ax = m.T @ np.array([d.y(), d.x(), 0.0])
                if np.linalg.norm(ax) > 0:
                    self.atoms_rotated.emit(self._drag_ids, ax, float(np.hypot(d.x(), d.y()) * 0.6))
            else:
                a = self.camera.screen_to_plane(self._last.x(), self._last.y(), self.width(), self.height(), c)
                z = self.camera.screen_to_plane(pos.x(), pos.y(), self.width(), self.height(), c)
                self.atoms_dragged.emit(self._drag_ids, z - a)
        elif self._bond_from is not None:
            pass
        elif b & Qt.LeftButton and mod & Qt.ShiftModifier and self.mode == "select":
            self._rubber = (self._press, pos)
        elif b & Qt.LeftButton:
            if mod & Qt.ControlModifier:
                self.camera.rotate([0, 0, 1], np.radians(-d.x() * 0.5))
            else:
                n = float(np.hypot(d.x(), d.y()))
                if n:
                    self.camera.rotate([d.y(), d.x(), 0], np.radians(n * 0.45))
            self.update_view()
        elif b & (Qt.MiddleButton | Qt.RightButton):
            k = 2 / max(1, self.height())
            self._auto = False
            self.camera.shift = self.camera.shift + np.array([d.x() * k, -d.y() * k])
            self.update_view()
        self._last = pos
        self.over.update()

    def mouseReleaseEvent(self, e):
        if self._press is None:
            return
        if self._box_drag is not None:
            k, self._box_drag = self._box_drag, None
            if not self._dragged:
                self.choose_measure(None if k == self.measure_chosen else k)
                self.measured.emit()
        elif self._rubber:
            r = QRectF(*self._rubber).normalized()
            p = self.camera.project(self.frame.coords, self.width(), self.height())
            ids = [i for i in range(len(p)) if r.contains(QPointF(p[i, 0], p[i, 1])) and (self.hidden is None or not self.hidden[i])]
            self._rubber = None
            self.set_selection([*self.selection, *ids] if e.modifiers() & Qt.ControlModifier else ids)
        elif self._bond_from is not None:
            a, self._bond_from = self._bond_from, None
            b = self.atom_at(e.position())
            if self._dragged and b is not None and b != a:
                self.bond_drawn.emit(a, b)
            elif not self._dragged:
                self._click(e.position(), e.modifiers())
        elif not self._dragged and e.button() == Qt.LeftButton:
            self._click(e.position(), e.modifiers())
        self._press = None
        if self._moving:
            self._moving = False
            self.update()
        self.over.update()

    def contextMenuEvent(self, e):
        if getattr(self, "_dragged", False):
            e.accept()
            return
        super().contextMenuEvent(e)

    def mouseDoubleClickEvent(self, e):
        i = self.atom_at(e.position())
        if i is None:
            self.fit()
        else:
            from ..core.bonding import molecules
            for m in molecules(len(self.frame.numbers), self.bonds):
                if i in m:
                    self.set_selection(m)
                    break
            self.atom_activated.emit(i)

    def wheelEvent(self, e):
        self._auto = False
        self.camera.scale = float(np.clip(self.camera.scale * 0.999 ** e.angleDelta().y(), 0.2, 1e5))
        self.update_view()

    def keyPressEvent(self, e):
        step = np.radians(5)
        rot = {Qt.Key_Left: ([0, 1, 0], -step), Qt.Key_Right: ([0, 1, 0], step), Qt.Key_Up: ([1, 0, 0], -step), Qt.Key_Down: ([1, 0, 0], step)}.get(e.key())
        if rot:
            self.camera.rotate(*rot)
            self.update_view()
        elif e.key() == Qt.Key_Escape:
            if self.mode in NEED and not self._picks:
                self.mode_left.emit()
            self._picks, self.measure_chosen = [], None
            self.set_selection([])
        elif e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.measure_chosen is not None:
            self.drop_measure(self.measure_chosen)
        elif e.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self._auto = False
            self.camera.scale /= 1.1
            self.update_view()
        elif e.key() == Qt.Key_Minus:
            self.camera.scale *= 1.1
            self.update_view()
        else:
            super().keyPressEvent(e)
