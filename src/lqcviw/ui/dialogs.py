"""Janelas auxiliares: figuras, animações, cortes, topologia, comparação, mecanismos, reações e diagnóstico."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QTextCursor
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QLineEdit, QListWidget, QListWidgetItem, QScrollArea, QSplitter, QTableWidgetItem, QTextBrowser, QToolButton,
                               QVBoxLayout, QWidget)

from ..core import elements as el
from ..core.bonding import perceive
from ..core.elements import formula
from ..core.geometry import fragment_side, kabsch
from ..core.model import Frame
from ..core.units import ENERGY, HARTREE_KCAL, fmt, sci
from ..render.scene import PRESETS, SCHEMES, scheme, scheme_name
from ..science import fields, kinetics, molecule, reaction, thermo
from . import theme, widgets as W
from .i18n import t as tr
from .panels_structure import atom_name, profile_plot
from .plot import Plot, PlotWidget, Series, number


class Dialog(QDialog):
    def __init__(self, win, title, size=None):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr(title))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(14, 12, 14, 12)
        self.box.setSpacing(10)
        if size:
            self.resize(*size)

    def buttons(self, ok="OK", slot=None):
        b = QDialogButtonBox()
        if ok:
            k = b.addButton(tr(ok), QDialogButtonBox.AcceptRole)
            k.setProperty("primary", "true")
            b.accepted.connect(slot or self.accept)
            self.ok = k
        b.addButton(tr("Fechar" if not ok else "Cancelar"), QDialogButtonBox.RejectRole)
        b.rejected.connect(self.reject)
        self.box.addWidget(b)
        return b


class SchemeDialog(Dialog):
    """Galeria: a estrutura atual desenhada em cada esquema visual."""
    W_, H_ = 220, 150

    def __init__(self, win, view):
        super().__init__(win, "Esquemas visuais", (1010, 720))
        self.view = view
        mine = win.user_schemes()
        self.names = [*mine, *PRESETS]
        big = view.viewer.frame is not None and len(view.viewer.frame.numbers) > 5000
        # Em estruturas muito grandes as miniaturas demorariam; os nomes continuam disponíveis.
        styles = [] if big else [scheme(n, mine) for n in self.names]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            r = self.devicePixelRatioF()
            images = view.viewer.thumbnails(styles, round(self.W_ * r), round(self.H_ * r))
        finally:
            QApplication.restoreOverrideCursor()
        body = QWidget()
        v = QVBoxLayout(body)
        self.cards = {}
        now = scheme_name(view.viewer.style_, mine)
        for title, names in {**({"Meus esquemas": mine} if mine else {}), **SCHEMES}.items():
            v.addWidget(W.label(title, "title"))
            g = QGridLayout()
            g.setSpacing(8)
            for k, n in enumerate(names):
                b = QToolButton()
                b.setText(n)
                b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                b.setIconSize(QSize(self.W_, self.H_))
                b.setCheckable(True)
                b.setChecked(n == now)
                b.setAccessibleName(n)
                i = self.names.index(n)
                if i < len(images):
                    px = QPixmap.fromImage(images[i])
                    px.setDevicePixelRatio(r)
                    b.setIcon(QIcon(px))
                b.clicked.connect(lambda _, n=n: self.choose(n))
                g.addWidget(b, k // 4, k % 4)
                self.cards[n] = b
            g.setColumnStretch(4, 1)
            v.addLayout(g)
        v.addStretch(1)
        a = QScrollArea()
        a.setWidgetResizable(True)
        a.setWidget(body)
        self.box.addWidget(a, 1)
        self.buttons(None)

    def choose(self, name):
        """Aplica na hora; a galeria continua aberta para comparar."""
        self.win.apply_scheme(name)
        for n, b in self.cards.items():
            b.setChecked(n == name)


class ImageDialog(Dialog):
    def __init__(self, win, view):
        super().__init__(win, "Exportar imagem")
        self.view = view
        v = view.viewer
        a = v.width() / max(1, v.height())
        self.w = W.spin(2400, 64, 16384, self._w, 100, " px")
        self.h = W.spin(round(2400 / a), 64, 16384, None, 100, " px")
        self.lock = W.check("Manter proporção da tela", True)
        self.dpi = W.spin(300, 50, 1200, lambda _: self._size(), 50, " dpi")
        self.transparent = W.check("Fundo transparente", False)
        self.notes = W.check("Incluir rótulos, medidas e eixos", True)
        self.quality = W.combo([(2, "2×2"), (3, "3×3"), (4, "4×4")], None, 3)
        self.size_ = W.label("", "muted")
        self.a = a
        self.h.valueChanged.connect(lambda _: self._size())
        self.box.addWidget(W.group("Tamanho", ("Largura", self.w), ("Altura", self.h), self.lock, ("Resolução", self.dpi), self.size_))
        self.box.addWidget(W.group("Conteúdo", self.transparent, self.notes, ("Suavização", self.quality)))
        self.buttons("Exportar…", self._save)
        self._size()

    def _w(self, x):
        if self.lock.isChecked():
            self.h.setValue(round(x / self.a))
        self._size()

    def _size(self):
        self.size_.setText(f"{fmt(self.w.value() / self.dpi.value() * 2.54, 1)} × {fmt(self.h.value() / self.dpi.value() * 2.54, 1)} cm impressos")

    def _save(self):
        p = self.win.save_name("Exportar imagem", self.view.doc.stem + ".png", "PNG (*.png);;TIFF (*.tif);;JPEG (*.jpg)" + (";;SVG (*.svg);;PDF (*.pdf)" if self.view.viewer.style_.representation == "formula" else ""))
        if not p:
            return
        try:
            if Path(p).suffix.lower() in (".svg", ".pdf"):
                self.view.viewer.vector(p, self.w.value(), self.h.value(), self.dpi.value(), self.notes.isChecked(), self.transparent.isChecked())
                self.win.notify(f"Fórmula vetorial gravada em {p}")
                self.accept()
                return
            img = self.view.viewer.image(self.w.value(), self.h.value(), self.transparent.isChecked(), self.quality.currentData(), self.notes.isChecked())
            if Path(p).suffix.lower() in (".jpg", ".jpeg") and self.transparent.isChecked():
                raise ValueError("JPEG não aceita transparência; use PNG ou TIFF")
            img.setDotsPerMeterX(round(self.dpi.value() / 0.0254))
            img.setDotsPerMeterY(round(self.dpi.value() / 0.0254))
            if not img.save(p):
                raise OSError("não foi possível gravar neste local ou formato")
        except (OSError, ValueError, RuntimeError) as exc:
            self.win.error("Imagem não exportada", str(exc))
            return
        self.win.notify(f"Imagem de {img.width()} × {img.height()} px gravada em {p}")
        self.accept()


class MeasureDialog(Dialog):
    """Cor, unidade, casas decimais e estilo das medidas. As mudanças aparecem na hora e ficam gravadas."""

    def __init__(self, win):
        super().__init__(win, "Aparência das medidas", (420, 380))
        self.setModal(False)
        from . import measures
        from .viewer import LOOK
        self.look = LOOK

        def on(key):
            def put(v):
                setattr(LOOK, key, v)
                win.look_changed()
            return put
        self.color = W.ColorButton(QColor(LOOK.color or theme.current.accent).getRgbF()[:3], "Cor das medidas")
        self.color.changed.connect(lambda c: on("color")(QColor.fromRgbF(*c).name()))
        self.unit = W.combo(list(measures.LENGTHS), on("unit"), LOOK.unit)
        rows = [("Cor", W.row(self.color, W.button("Cor do tema", lambda: (on("color")(""), self.color.set(QColor(theme.current.accent).getRgbF()[:3]))), None)), ("Unidade de distância", self.unit),
                ("Casas nas distâncias (Å)", W.spin(LOOK.digits, 1, 6, on("digits"))), ("Casas nos ângulos", W.spin(LOOK.angle_digits, 0, 4, on("angle_digits"))),
                ("Tamanho do texto", W.spin(LOOK.size, 8, 40, on("size"), suffix=" px")), ("Espessura do traço", W.spin(LOOK.width, 0.6, 6, on("width"), 0.2, " px", 1)),
                W.check("Preencher o setor de ângulos e diedros", LOOK.fill, on("fill")), W.check("Etiqueta com fundo", LOOK.box, on("box")), W.check("Mostrar os átomos junto do valor", LOOK.names, on("names"))]
        self.box.addWidget(W.group("Todas as medidas", *rows))
        self.box.addWidget(W.label("Arraste uma etiqueta no 3D para mudá-la de lugar. O botão direito sobre ela muda a cor só daquela medida.", "muted", True))
        self.box.addStretch(1)
        self.buttons(None)


class AnimationDialog(Dialog):
    """MP4, GIF, WebP ou sequência de PNG da vibração, da trajetória ou de um giro."""

    def __init__(self, win, view, kind="frames"):
        super().__init__(win, "Exportar animação")
        self.view = view
        kinds = []
        if len(view.frames) > 1 and view.session is None:
            kinds.append(("frames", "Geometrias do documento"))
        if view.mode_index is not None:
            kinds.append(("vibration", "Vibração exibida"))
        kinds.append(("spin", "Giro completo"))
        self.kind = W.combo(kinds, None, kind)
        self.kind.setMinimumContentsLength(24)
        self.w, self.h = W.spin(1280, 128, 3840, None, 16, " px"), W.spin(720, 128, 2160, None, 16, " px")
        self.fps = W.spin(25, 1, 60, None, 1, " qps")
        self.sec = W.spin(3, 1, 120, None, 1, " s")
        self.box.addWidget(W.group("Animação", ("Conteúdo", self.kind), ("Largura", self.w), ("Altura", self.h), ("Quadros por segundo", self.fps), ("Duração (vibração e giro)", self.sec)))
        self.bar = W.label("", "muted")
        self.box.addWidget(self.bar)
        self.buttons("Exportar…", self._save)

    def _save(self):
        p = self.win.save_name("Exportar animação", self.view.doc.stem + ".mp4", "MP4 (*.mp4);;GIF (*.gif);;Sequência PNG (*.png)")
        if not p:
            return
        try:
            n = export_animation(self.view, p, self.kind.currentData(), self.w.value(), self.h.value(), self.fps.value(), self.sec.value(), self._tick)
        except (OSError, ValueError, RuntimeError) as exc:
            self.win.error("Animação não exportada", str(exc))
            return
        if n is None:
            self.win.notify("Exportação cancelada.")
            return
        self.win.notify(f"Animação com {n} quadros gravada em {p}")
        self.accept()

    def _tick(self, k, n):
        from PySide6.QtWidgets import QApplication
        self.bar.setText(f"Quadro {k} de {n}. Feche a janela para cancelar.")
        QApplication.processEvents()
        return self.isVisible()


def export_animation(view, path, kind, w, h, fps, seconds, tick=None):
    """Renderiza quadro a quadro; o arquivo só aparece no destino quando completo."""
    v, ext = view.viewer, Path(path).suffix.lower()
    if ext not in (".mp4", ".gif", ".png"):
        raise ValueError("use .mp4, .gif ou .png")
    w, h = w - w % 2, h - h % 2
    n = len(view.frames) if kind == "frames" else max(2, int(fps * seconds))
    was = view.vibration.isActive()
    view.vibration.stop()
    view.nav.stop()
    index, cam = view.index, v.camera.copy()
    if kind == "vibration" and view.mode_index is None:
        raise ValueError("nenhuma vibração está em exibição")
    tmp = Path(path).with_name("." + Path(path).stem + ".parcial" + ext)
    out = None
    try:
        if ext != ".png":
            import imageio.v2 as iio
            try:
                out = iio.get_writer(str(tmp), format="FFMPEG", fps=fps, codec="libx264", quality=8, macro_block_size=2) if ext == ".mp4" else iio.get_writer(str(tmp), duration=1000 / fps, loop=0)
            except Exception as exc:
                raise RuntimeError(f"o codificador de vídeo não está disponível ({exc}); exporte como GIF ou PNG") from exc
        for k in range(n):
            if tick is not None and not tick(k + 1, n):
                return None
            if kind == "frames":
                view.show_frame(k)
            elif kind == "vibration":
                cyc = max(1, round(seconds * view.speed))       # número inteiro de ciclos: a repetição é contínua
                view.pose(2 * np.pi * cyc * k / n)
            else:
                v.camera = cam.copy()
                v.camera.rotate([0, 1, 0], 2 * np.pi * k / n)
            img = v.image(w, h, ss=2)
            if out is None:
                if not img.save(str(Path(path).with_name(f"{Path(path).stem}_{k + 1:05d}.png"))):
                    raise OSError("não foi possível gravar os quadros")
            else:
                q = img.convertToFormat(QImage.Format_RGB888)
                out.append_data(np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :3 * q.width()].reshape(q.height(), q.width(), 3))
        if out is not None:
            out.close()
            out = None
            tmp.replace(path)
        return n
    finally:
        if out is not None:
            out.close()
        tmp.unlink(missing_ok=True)
        v.camera = cam
        if kind == "frames":
            view.show_frame(index)
        elif kind == "vibration":
            view.pose(0.0)
            if was:
                view.vibration.start()
        v.refresh()


class SliceWidget(QWidget):
    """Mapa de cores com curvas de nível e átomos próximos do plano."""

    def __init__(self, z, plane, frame, name):
        super().__init__()
        self.z, self.pl, self.frame, self.name = z, plane, frame, name
        v = np.abs(z[np.isfinite(z)])
        self.limit = float(np.percentile(v, 97)) or 1.0
        self.signed = bool(np.nanmin(z) < -1e-9)
        self.lines, self.fill = True, True
        self.setMinimumSize(420, 420)

    def levels(self):
        m = np.nanmax(np.abs(self.z))
        k = [a * 10.0 ** e for e in range(-4, 4) for a in (1, 2, 4, 8)]
        k = [v for v in k if v < m]
        return ([-v for v in reversed(k)] if self.signed else []) + k

    def paintEvent(self, _):
        with theme.painting(self) as q:
            self.draw(q, QRectF(self.rect()))

    def draw(self, q, r):
        q.setRenderHint(QPainter.Antialiasing)
        q.fillRect(r, QColor("white"))
        s = min(r.width(), r.height())
        a = QRectF(r.center().x() - s / 2, r.center().y() - s / 2, s, s)
        n = len(self.z)
        if self.fill:
            c = fields.colormap(self.z, -self.limit if self.signed else 0, self.limit, "Azul–branco–vermelho" if self.signed else "Viridis", self.signed)
            im = np.ascontiguousarray((c[::-1] * 255).astype(np.uint8))
            q.setRenderHint(QPainter.SmoothPixmapTransform)
            q.drawImage(a, QImage(im.data, n, n, 3 * n, QImage.Format_RGB888))
        if self.lines:
            from skimage.measure import find_contours
            z = np.nan_to_num(self.z, nan=0.0)
            for lv in self.levels():
                q.setPen(QPen(QColor("#1c2128") if self.fill else QColor("#b03030" if lv < 0 else "#1d56a8"), s / 700, Qt.DashLine if lv < 0 else Qt.SolidLine))
                for c in find_contours(z, lv):
                    p = QPainterPath()
                    pts = np.column_stack([a.left() + c[:, 1] / (n - 1) * s, a.bottom() - c[:, 0] / (n - 1) * s])
                    p.moveTo(*pts[0])
                    for t in pts[1:]:
                        p.lineTo(*t)
                    q.drawPath(p)
        c0, u, v, half, _ = self.pl
        d = self.frame.coords - c0
        nrm = np.cross(u, v)
        f = QFont()
        f.setPixelSize(max(1, round(s / 38)))
        f.setBold(True)
        q.setFont(f)
        for i, p in enumerate(d):
            x, y, h = p @ u, p @ v, p @ nrm
            if abs(h) < 0.3 and abs(x) < half and abs(y) < half:
                c = QPointF(a.left() + (x + half) / (2 * half) * s, a.bottom() - (y + half) / (2 * half) * s)
                q.setPen(QPen(QColor("#14181f"), s / 400))
                q.setBrush(QColor("white"))
                q.drawEllipse(c, s / 34, s / 34)
                q.drawText(QRectF(c.x() - s / 20, c.y() - s / 30, s / 10, s / 15), Qt.AlignCenter, el.SYMBOLS[self.frame.numbers[i]])


class SliceDialog(Dialog):
    def __init__(self, win, z, plane, frame, name, view):
        super().__init__(win, f"Corte 2D: {name}", (620, 720))
        self.setModal(False)
        self.view = view
        self.map = SliceWidget(z, plane, frame, name)
        self.box.addWidget(self.map, 1)
        lim = W.spin(self.map.limit, 1e-6, 1e6, self._limit, self.map.limit / 5, " ua", 5)
        self.box.addWidget(W.row(W.label("Saturação"), lim, W.check("Cores", True, lambda x: self._set("fill", x)), W.check("Curvas de nível", True, lambda x: self._set("lines", x)), None))
        self.box.addWidget(W.label(f"Mínimo {number(float(np.nanmin(z)))}, máximo {number(float(np.nanmax(z)))} (unidades atômicas); quadro de {fmt(2 * plane[3], 1)} Å. "
                                   "Níveis: 1, 2, 4 e 8 × 10ⁿ. Símbolos: átomos a menos de 0,3 Å do plano.", "muted", True))
        self.box.addWidget(W.row(W.button("Mostrar plano no 3D", self._in3d), W.button("Exportar…", self._save), None, W.button("Fechar", self.close)))

    def _limit(self, x):
        self.map.limit = x
        self.map.update()

    def _set(self, k, x):
        setattr(self.map, k, x)
        self.map.update()

    def _in3d(self):
        from ..render.scene import Mesh
        _, u, v, _, g = self.map.pl
        k = g[::2, ::2]
        n = len(k)
        c = fields.colormap(self.map.z[::2, ::2], -self.map.limit if self.map.signed else 0, self.map.limit, "Azul–branco–vermelho" if self.map.signed else "Viridis", self.map.signed)
        i = np.arange((n - 1) * n).reshape(n - 1, n)[:, :-1].ravel()
        f = np.concatenate([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + n + 1, i + n])])
        self.view.viewer.planes = [Mesh(k.reshape(-1, 3).astype("f4"), np.tile(np.cross(u, v), (n * n, 1)).astype("f4"),
                                        np.column_stack([c.reshape(-1, 3), np.full(n * n, 0.8)]).astype("f4"), f.astype("i4"))]
        self.view.viewer.refresh()

    def _save(self):
        p = self.win.save_name("Exportar corte", "corte.png", "PNG (*.png);;SVG (*.svg);;Dados CSV (*.csv)")
        if not p:
            return
        if p.endswith(".csv"):
            from ..io.writers import atomic_write
            g = self.map.pl[4].reshape(-1, 3)
            atomic_write(p, "x_A;y_A;z_A;valor_ua\n" + "\n".join(f"{a:.6f};{b:.6f};{c:.6f};{w:.8e}" for (a, b, c), w in zip(g, self.map.z.ravel())) + "\n")
        elif p.endswith(".svg"):
            from PySide6.QtCore import QSize
            from PySide6.QtSvg import QSvgGenerator
            g = QSvgGenerator()
            g.setFileName(p)
            g.setSize(QSize(900, 900))
            g.setViewBox(QRectF(0, 0, 900, 900))
            q = QPainter(g)
            self.map.draw(q, QRectF(0, 0, 900, 900))
            q.end()
        else:
            im = QImage(2000, 2000, QImage.Format_RGB32)
            q = QPainter(im)
            self.map.draw(q, QRectF(0, 0, 2000, 2000))
            q.end()
            im.save(p)
        self.win.notify(f"Corte gravado em {p}")


class TopologyDialog(Dialog):
    def __init__(self, win, topo, view):
        super().__init__(win, "Topologia da densidade (QTAIM)", (820, 420))
        self.setModal(False)
        f = view.calc.frames[-1] if view.calc.frames else view.frame
        n = {k: len(topo.of(k)) for k in ("NCP", "BCP", "RCP", "CCP")}
        self.box.addWidget(W.label(f"{n['NCP']} núcleos − {n['BCP']} BCP + {n['RCP']} RCP − {n['CCP']} CCP = {n['NCP'] - n['BCP'] + n['RCP'] - n['CCP']}. "
                                   + ("Relação de Poincaré–Hopf satisfeita." if topo.complete else "A relação de Poincaré–Hopf (= 1) não foi satisfeita: a busca está incompleta."), None if topo.complete else "warn", True))
        t = W.Table(["Tipo", "Átomos", "ρ (e/bohr³)", "∇²ρ (e/bohr⁵)", "Elipticidade", "G (ua)", "V (ua)", "H (ua)", "|V|/G"])
        pts = [p for p in topo.points if p.kind != "NCP"]
        t.fill([[p.kind, "–".join(f"{el.SYMBOLS[f.numbers[i]]}{i + 1}" for i in p.atoms), (p.rho, 5), (p.laplacian, 5), (p.ellipticity, 4), (p.energy["G"], 5), (p.energy["V"], 5), (p.energy["H"], 5),
                 (-p.energy["V"] / p.energy["G"] if p.energy["G"] > 1e-9 else None, 3)] for p in pts])
        t.picked.connect(lambda k: view.viewer.set_selection(pts[k].atoms))
        self.table = t
        self.box.addWidget(t, 1)
        self.box.addWidget(W.label("A presença de um BCP não prova, por si só, uma ligação química. Densidades com potencial efetivo de caroço não contêm os elétrons internos.", "muted", True))
        self.buttons(None)


class PotentialDialog(Dialog):
    """Extremos do potencial eletrostático na superfície molecular e descritores de Murray e Politzer."""

    def __init__(self, win, r, frame, view):
        super().__init__(win, "Potencial na superfície molecular", (520, 560))
        self.setModal(False)
        k = HARTREE_KCAL
        rows = [("Máximo", *q) for q in r.maxima] + [("Mínimo", *q) for q in r.minima]
        self.table = t = W.Table(["Tipo", "V (kcal/mol)", "V (ua)", "Átomo mais próximo", "Distância (Å)"], sort=False)
        t.fill([[n, (e * k, 1), (e, 5), f"{el.SYMBOLS[frame.numbers[a]]}{a + 1}", (float(np.linalg.norm(p - frame.coords[a])), 2)] for n, p, e, a in rows], list(range(len(rows))))
        t.picked.connect(lambda i: view.viewer.set_selection([rows[i][3]]))
        s = r.stats
        q = W.Table(["Descritor", "Valor", "Unidade"], sort=False, tall=9, snug=True)
        q.fill([["Área", (s["area"], 1), "Å²"], ["Fração com V > 0", (100 * s["positive"], 1), "%"], ["Fração polar, |V| > 10 kcal/mol", (100 * s["polar"], 1), "%"],
                ["Média das regiões positivas", (s["mean+"] * k, 2), "kcal/mol"], ["Média das regiões negativas", (s["mean-"] * k, 2), "kcal/mol"],
                ["σ²₊", (s["var+"] * k * k, 1), "(kcal/mol)²"], ["σ²₋", (s["var-"] * k * k, 1), "(kcal/mol)²"], ["ν, equilíbrio de cargas", (s["nu"], 4), ""], ["Π, desvio médio", (s["pi"] * k, 2), "kcal/mol"]])
        self.box.addWidget(t, 1)
        self.box.addWidget(W.label("Superfície de densidade 0,001 e/bohr³. Um máximo na ponta de um halogênio, calcogênio ou pnicogênio, no prolongamento da ligação, é um σ-hole. Extremos separados por menos de 0,8 kcal/mol contam como um só.", "muted", True))
        self.box.addWidget(q)
        self.buttons(None)


class MoleculeDialog(Dialog):
    """Massa, inércia, dimensões, área, volume, grupo pontual e padrão isotópico da estrutura ou da seleção."""

    def __init__(self, win, view):
        super().__init__(win, "Propriedades da molécula", (520, 640))
        self.view = view
        self.sel = W.check("Só os átomos selecionados", False, lambda _: self._calc())
        self.sel.setEnabled(bool(view.viewer.selection))
        self.tol = W.spin(0.05, 0.001, 0.5, lambda _: self._calc(), 0.01, " Å", 3)
        self.probe = W.spin(1.4, 0.0, 5.0, lambda _: self._calc(), 0.1, " Å", 2)
        self.table = W.Table(["Propriedade", "Valor", "Unidade"], sort=False)
        self.note = W.label("", "muted", True)
        self.box.addWidget(W.group("Cálculo", self.sel, ("Tolerância da simetria", self.tol), ("Raio da sonda", self.probe)))
        self.box.addWidget(self.table, 1)
        self.box.addWidget(self.note)
        self.sym = W.button("Impor simetria", self._symmetrize, tip="Abre uma cópia com a simetria encontrada tornada exata")
        self.box.addWidget(W.row(self.sym, W.button("Tabela de caracteres…", lambda: SymmetryDialog(self.win, self.view, self.tol.value()).exec()), W.button("Padrão isotópico", self._isotopes), None))
        self.buttons(None)
        self._calc()

    def _frame(self):
        f = self.view.viewer.frame
        ids = [i for i in self.view.viewer.selection if i < len(f.numbers)] if self.sel.isChecked() else range(len(f.numbers))
        return Frame(f.numbers[list(ids)], f.coords[list(ids)])

    def _calc(self):
        f = self._frame()
        n = len(f.numbers)
        i = molecule.inertia(f)
        rows = [("Fórmula", formula(f.numbers), ""), ("Massa molar média", fmt(float(el.MASSES[f.numbers].sum()), 4), "g/mol"),
                ("Massa do isotopólogo principal", fmt(float(el.ISOTOPE_MASSES[f.numbers].sum()), 5), "u"),
                ("Centro de massa", "(" + "; ".join(fmt(round(float(v), 4) + 0.0, 4) for v in i.center) + ")", "Å")]
        if n > 1:
            rows += [(f"Momento de inércia I{k}", fmt(float(m), 4), "u·Å²") for k, m in zip("abc", i.moments)]
            rows += [(f"Constante rotacional {k}", fmt(float(b), 4), "GHz") for k, b in zip("ABC", i.rotational) if np.isfinite(b)]
        rows.append(("Tipo de rotor", i.top, ""))
        rows.append(("Dimensões com raios de vdW", " × ".join(fmt(float(d), 2) for d in molecule.dimensions(f)), "Å"))
        notes = []
        if n <= 2000:
            a, v = molecule.surface(f)
            rows += [("Área de van der Waals", fmt(a, 1), "Å²"), ("Volume de van der Waals", fmt(v, 1), "Å³"), ("Área acessível à sonda", fmt(molecule.surface(f, self.probe.value())[0], 1), "Å²")]
        else:
            notes.append("Área e volume são calculados até 2000 átomos.")
        self.ops = None
        if 1 < n <= 300:
            self.ops = molecule.operations(f, self.tol.value())
            linear = np.linalg.svd(f.coords - f.coords.mean(0), compute_uv=False)[1] < self.tol.value()
            rows.append(("Grupo pontual", ("D∞h" if molecule.centrosymmetric(f, self.tol.value()) else "C∞v") if linear else molecule.point_group(self.ops), ""))
            if self.ops is not None:
                rows.append(("Operações de simetria", str(len(self.ops)), ""))
        elif n > 300:
            notes.append("O grupo pontual é procurado até 300 átomos.")
        if self.view.viewer.frame.cell is not None:
            notes.append("Célula periódica: os valores são do conjunto de átomos exibido, sem as imagens vizinhas.")
        self.sym.setEnabled(bool(self.ops) and len(self.ops) > 1 and not self.sel.isChecked())
        self.table.fill(rows)
        self.note.setText(" ".join(notes))

    def _symmetrize(self):
        f = self.view.viewer.frame
        try:
            x, group, moved = molecule.symmetrize(f, self.tol.value())
        except ValueError as exc:
            self.win.error("Simetria não aplicada", str(exc))
            return
        if self.view.session is None:
            self.win.edit_structure()
        self.win.active.session.set_coords(x, f"Impor simetria {group}")
        self.view = self.win.active
        self._calc()
        self.win.notify(f"Simetria {group} imposta; maior deslocamento de um átomo: {fmt(moved, 4)} Å.")

    def _isotopes(self):
        f = self._frame()
        q = self.view.calc.charge or 0
        z, n = np.unique(f.numbers, return_counts=True)
        try:
            m, w = molecule.isotope_pattern(dict(zip(z.tolist(), n.tolist())), 0 if self.sel.isChecked() else q)
        except ValueError as exc:
            self.win.error("Padrão isotópico indisponível", str(exc))
            return
        charged = q and not self.sel.isChecked()
        s = Series(m, w, formula(f.numbers), "sticks", marks={int(k): fmt(float(m[k]), 4) for k in np.argsort(-w)[:6] if w[k] > 3})
        pad = max(1.0, 0.15 * np.ptp(m))
        self.win.show_custom_plot(Plot("Padrão isotópico", "m/z" if charged else "Massa (u)", "Intensidade relativa (%)", [s], xlim=(m.min() - pad, m.max() + pad), zero=True))
        self.accept()


class SterimolDialog(Dialog):
    """Parâmetros Sterimol do grupo ligado por uma ligação escolhida, em todas as geometrias do cálculo."""

    def __init__(self, win, view):
        super().__init__(win, "Tamanho de um substituinte (Sterimol)", (760, 560))
        self.setModal(False)
        self.view = view
        self.head = W.label("", "title", True)
        self.hydrogen = W.combo([(1.10, "1,10 Å (atual)"), (1.20, "1,20 Å (Bondi)")], lambda _: self._calc())
        self.table = W.Table(["Geometria", "L (Å)", "B₁ (Å)", "B₅ (Å)", "ΔE (kcal/mol)"], tall=8)
        self.table.picked.connect(lambda k: self.view.go(k))
        self.note = W.label("", None, True)
        self.box.addWidget(W.label("Selecione no 3D dois átomos ligados: primeiro o de base, que fica, e depois o primeiro átomo do substituinte. L é o comprimento ao longo da ligação; B₁ e B₅ são a menor e a maior largura.", "muted", True))
        self.box.addWidget(W.row(W.button("Usar a seleção", self._take, primary=True), W.button("Inverter", self._swap), W.label("Raio do hidrogênio"), self.hydrogen, None))
        self.box.addWidget(self.head)
        self.box.addWidget(self.table, 1)
        self.box.addWidget(self.note)
        self.buttons(None)
        self.pair, self.result = None, []
        self._take()

    def _take(self):
        s = self.view.chosen(True)
        if len(s) == 2:
            self.pair = tuple(s)
        elif self.pair is None:
            self.head.setText("Nenhuma ligação escolhida")
            return
        else:
            self.win.notify("Selecione exatamente dois átomos ligados.")
            return
        self._calc()

    def _swap(self):
        if self.pair is not None:
            self.pair = self.pair[::-1]
            self._calc()

    def _calc(self):
        from ..science.coordination import sterimol
        if self.pair is None:
            return
        self.result, rows, ids = [], [], []
        self.table.fill([])
        self.note.setText("")
        frames = [self.view.frame] if self.view.session is not None else self.view.frames
        a, b = self.pair
        if max(a, b) >= len(frames[0].numbers):
            self.pair = None
            self.head.setText("Os átomos escolhidos não existem mais")
            return
        bonds = perceive(self.view.frame)
        if not any({a, b} == {q.a, q.b} and q.kind not in ("hbond", "contact") for q in bonds):
            self.head.setText(f"{atom_name(self.view.frame, a)} e {atom_name(self.view.frame, b)} não estão ligados")
            return
        group = fragment_side(bonds, len(self.view.frame.numbers), a, b)
        if group is None:
            self.head.setText(f"A ligação {atom_name(self.view.frame, a)}–{atom_name(self.view.frame, b)} faz parte de um anel: não há um substituinte separado")
            return
        e = [f.energy for f in frames]
        low = min((x for x in e if x is not None), default=None)
        step = max(1, len(frames) // 2000)
        for k in range(0, len(frames), step):
            try:
                s = sterimol(frames[k], a, b, group, self.hydrogen.currentData())
            except ValueError:
                continue
            self.result.append(s)
            rows.append([(k + 1.0, 0), (s.length, 2), (s.narrow, 2), (s.wide, 2), (None if e[k] is None else (e[k] - low) * HARTREE_KCAL, 2)])
            ids.append(k)
        self.table.fill(rows, ids)
        self.head.setText(f"{formula([self.view.frame.numbers[i] for i in group])}, ligado a {atom_name(self.view.frame, a)} por {atom_name(self.view.frame, b)}")
        if len(self.result) > 1:
            t = [f"{n} de {fmt(min(v), 2)} a {fmt(max(v), 2)} Å" for n, v in (("L", [s.length for s in self.result]), ("B₁", [s.narrow for s in self.result]), ("B₅", [s.wide for s in self.result]))]
            self.note.setText(f"{len(self.result)} geometrias: " + "; ".join(t) + "." + (f" Uma em cada {step} foi medida." if step > 1 else ""))


class SymmetryDialog(Dialog):
    """Tabela de caracteres do grupo da molécula, atividade no IR e no Raman e contagem dos modos."""

    def __init__(self, win, view, tolerance=0.05):
        super().__init__(win, "Simetria e tabela de caracteres", (820, 560))
        self.setModal(False)
        self.view = view
        self.tol = W.spin(tolerance, 0.001, 0.5, lambda _: self._calc(), 0.01, " Å", 3)
        self.head, self.note = W.label("", "title", True), W.label("", None, True)
        self.table = W.Table([""], sort=False)
        self.box.addWidget(W.row(W.label("Tolerância"), self.tol, W.button("Reclassificar modos e orbitais", self._assign, tip="Refaz os rótulos de simetria deste cálculo com a tolerância escolhida, no lugar dos que o arquivo traz"), None))
        self.box.addWidget(self.head)
        self.box.addWidget(self.table, 1)
        self.box.addWidget(self.note)
        self.box.addWidget(W.label("Os rótulos seguem Mulliken. Em moléculas planas C2v e D2h, x é perpendicular ao plano; outra escolha de eixos troca B1, B2 e B3 entre si.", "muted", True))
        self.buttons(None)
        self._calc()

    def _calc(self):
        from ..science import irreps
        f = self.view.viewer.frame
        self.result = None
        self.table.setColumnCount(0)
        self.note.setText("")
        try:
            if not 2 <= len(f.numbers) <= 300:
                raise ValueError("a simetria é procurada em estruturas de 2 a 300 átomos")
            self.result = t = irreps.table(f, self.tol.value())
            count = irreps.vibrations(t)
        except (ValueError, StopIteration) as exc:
            self.head.setText((str(exc) or "As operações encontradas não formam um grupo nesta tolerância")[:1].upper() + (str(exc) or "As operações encontradas não formam um grupo nesta tolerância")[1:] + ".")
            self.table.fill([])
            return
        line = "∞" in t.group
        self.head.setText(f"Grupo {t.group}" + ("" if line else f", {len(t.rotations)} " + ("operações" if len(t.rotations) > 1 else "operação")))
        rows = [(r, n) for r, n in zip(t.irreps, count) if not line or r.label[0] in "ΣΠΔΦ"]
        names = ["", *([] if line else t.names), "Modos", "IR", "Raman"]
        self.table.setColumnCount(len(names))
        self.table.setHorizontalHeaderLabels(names)
        self.table.fill([[r.label, *([] if line else [(float(r.characters[c[0]]) + 0.0, 0 if abs(r.characters[c[0]] - round(r.characters[c[0]])) < 1e-3 else 3) for c in t.classes]), (float(n), 0), "ativo" if r.infrared else "", "ativo" if r.raman else ""] for r, n in rows])
        many = lambda pick: sum(n for r, n in rows if pick(r))
        gamma = " + ".join(f"{n if n > 1 else ''}{r.label}" for r, n in rows if n)
        self.note.setText(f"Γ vibracional = {gamma or 'nenhum modo'}. Fundamentais ativas: {many(lambda r: r.infrared)} no IR e {many(lambda r: r.raman)} no Raman." + (" Caracteres omitidos: o grupo tem infinitas operações." if line else ""))

    def _assign(self):
        from ..science import irreps
        c = self.view.calc
        if c.modes is None and c.orbitals is None:
            self.win.notify("Este cálculo não tem modos nem orbitais para classificar.")
            return
        done = irreps.assign(c, self.tol.value(), 300, True)
        self.win.notify("Simetria insuficiente para classificar." if done is None or len(done.rotations) < 2 else f"Modos e orbitais classificados em {done.group}.")
        self.win.show_panel(self.view.panel, False)


class CompareDialog(Dialog):
    """Sobrepõe estruturas de documentos abertos e informa RMSD e diferenças geométricas."""

    def __init__(self, win, view):
        super().__init__(win, "Comparar estruturas", (560, 560))
        self.view = view
        others = [v for v in win.views() if v is not view and v.frame is not None]
        self.other = W.combo([(k, v.doc.name) for k, v in enumerate(others)], lambda _: self._calc())
        self.others = others
        self.heavy = W.check("Ignorar hidrogênios no ajuste", True, lambda _: self._calc())
        self.sym = W.check("Considerar átomos equivalentes por simetria", True, lambda _: self._calc())
        self.sel = W.check("Ajustar só pelos átomos selecionados", False, lambda _: self._calc())
        self.res = W.label("", "title", True)
        self.table = W.Table(["Átomo", "Desvio (Å)"])
        self.bonds = W.Table(["Ligação", view.doc.name[:18], "Outra", "Diferença (Å)"])
        self.box.addWidget(W.group("Comparar com", ("Documento", self.other), self.heavy, self.sym, self.sel))
        self.box.addWidget(self.res)
        s = QSplitter()
        s.addWidget(self.table)
        s.addWidget(self.bonds)
        self.box.addWidget(s, 1)
        self.buttons("Abrir sobreposição", self._open)
        self.fit = None
        self._calc()

    def _calc(self):
        self.fit = None
        self.ok.setEnabled(False)
        if not self.others:
            self.res.setText("Abra outro documento para comparar.")
            return
        o = self.others[self.other.currentData()]
        f, g = self.view.frame, o.frame
        if len(f.numbers) != len(g.numbers) or (np.sort(f.numbers) != np.sort(g.numbers)).any():
            self.res.setText("As estruturas têm composições diferentes.")
            return
        order = None
        if (f.numbers != g.numbers).any():
            order = self._match(f, self.view.bonds_for(f), g, o.bonds_for(g))
            if order is None:
                self.res.setText("A ordem dos átomos difere e as conectividades não são equivalentes.")
                return
            g = g.copy(numbers=g.numbers[order], coords=g.coords[order], bonds=None)
        ids = [i for i in range(len(f.numbers)) if f.numbers[i] != 1 or not self.heavy.isChecked()] or list(range(len(f.numbers)))
        if self.sel.isChecked() and len(self.view.chosen()) >= 3:
            ids = self.view.chosen()
        best, perm = None, None
        if self.sym.isChecked() and not self.sel.isChecked():
            from ..science.conformers import symmetry_maps
            keep, perms = symmetry_maps(f.numbers, self.view.bonds_for(f), heavy=self.heavy.isChecked())
            for p in perms:
                r = kabsch(g.coords[p], f.coords[keep])
                if best is None or r[2] < best[2]:
                    best, perm = r, (keep, p)
        else:
            best = kabsch(g.coords[ids], f.coords[ids])
        r, t, d = best
        y = g.coords @ r.T + t
        q = y.copy()
        if perm is not None:
            q[perm[0]] = y[perm[1]]
        dev = np.linalg.norm(q - f.coords, axis=1)
        self.fit = (o, g, y)
        self.ok.setEnabled(True)
        self.res.setText(f"RMSD = {fmt(d, 4)} Å" + (" (átomos reordenados pela conectividade)" if order is not None else ""))
        show = perm[0] if perm is not None else range(len(dev))
        self.table.fill([[f"{el.SYMBOLS[f.numbers[i]]}{i + 1}", (dev[i], 4)] for i in show])
        rows = []
        for b in self.view.bonds_for(f):
            if b.kind in ("hbond", "contact") or any(b.shift):
                continue
            a, c = (float(np.linalg.norm(k.coords[b.a] - k.coords[b.b])) for k in (f, g))
            rows.append([f"{el.SYMBOLS[f.numbers[b.a]]}{b.a + 1}–{el.SYMBOLS[f.numbers[b.b]]}{b.b + 1}", (a, 4), (c, 4), (c - a, 4)])
        self.bonds.fill(rows)

    @staticmethod
    def _match(f, bf, g, bg):
        import networkx as nx

        def graph(x, b):
            q = nx.Graph()
            q.add_nodes_from((i, {"z": int(z)}) for i, z in enumerate(x.numbers))
            q.add_edges_from((k.a, k.b) for k in b if k.kind not in ("hbond", "contact"))
            return q
        m = nx.isomorphism.GraphMatcher(graph(f, bf), graph(g, bg), node_match=lambda a, b: a["z"] == b["z"])
        best = None
        for k, p in enumerate(m.isomorphisms_iter()):
            o = [p[i] for i in range(len(f.numbers))]
            d = kabsch(g.coords[o], f.coords)[2]
            if best is None or d < best[0]:
                best = (d, o)
            if k > 500:
                break
        return None if best is None else best[1]

    def _open(self):
        o, g, y = self.fit
        self.win.open_overlay(self.view, o, g, y)
        self.accept()


class MechanismDialog(Dialog):
    """Monta e compara diagramas de energia a partir de cálculos abertos."""

    def __init__(self, win):
        super().__init__(win, "Diagramas de reação e mecanismos", (980, 640))
        self.setModal(False)
        self.mechs = [reaction.Mechanism("Mecanismo 1")]
        self.sources = QListWidget()
        self.sources.itemDoubleClicked.connect(lambda _: self._add())
        self.which = W.combo([(0, "Mecanismo 1")], lambda _: self._fill())
        self.name = QLineEdit("Mecanismo 1")
        self.name.editingFinished.connect(self._rename)
        self.q = W.combo([("E", "Energia eletrônica"), ("E+ZPE", "E + ZPE"), ("H", "Entalpia H"), ("G", "Energia livre G")], lambda _: self._recompute())
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV"], lambda _: self._draw())
        self.table = W.Table(["Etapa", "Tipo", "ΔE", "Nível de cálculo"], sort=False)
        self.plot = PlotWidget()
        self.plot.picked.connect(self._pick)
        self.note = W.label("", "warn", True)
        self.sum = W.label("", None, True)
        self.cycle = W.check("Ciclo catalítico (TOF)", False, lambda _: self._draw(), "A última etapa é o catalisador regenerado. Usa a energia livre G e o modelo da amplitude energética de Kozuch e Shaik")
        self.T = W.spin(298.15, 1, 3000, lambda _: self._draw(), 10, " K", 2)
        left = QWidget()
        v = QVBoxLayout(left)
        v.setContentsMargins(0, 0, 8, 0)
        for w in (W.label("Cálculos abertos"), self.sources, W.row(W.button("Adicionar ao diagrama", self._add, primary=True), None), W.row(self.which, W.button("Novo mecanismo", self._new), None), W.row(W.label("Nome"), self.name),
                  self.table, W.row(W.button("Subir", lambda: self._move(-1)), W.button("Descer", lambda: self._move(1)), W.button("Remover", self._del), None)):
            v.addWidget(w)
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(8, 0, 0, 0)
        v.addWidget(W.row(self.q, self.unit, self.cycle, self.T, None, W.button("Concentrações…", self._micro, tip="Simula o mecanismo no tempo, a partir das energias livres"), W.button("Exportar gráfico…", lambda: self.win.export_plot(self.plot))))
        v.addWidget(self.plot, 1)
        v.addWidget(self.sum)
        v.addWidget(self.note)
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(right)
        s.setSizes([380, 600])
        self.box.addWidget(s, 1)
        self.buttons(None)
        for view in win.views():
            for c in view.doc.calculations:
                if c.energy is not None or c.value("Energia livre G") is not None:
                    i = QListWidgetItem(f"{view.doc.name}: {c.title}")
                    i.setData(Qt.UserRole, (view, c))
                    self.sources.addItem(i)
        self.sources.setSelectionMode(QListWidget.ExtendedSelection)
        self.sources.setToolTip("Selecione um ou mais cálculos, na ordem da reação")
        for w in (self.q, self.unit):
            w.setSizeAdjustPolicy(w.SizeAdjustPolicy.AdjustToContents)
        self._fill()

    @property
    def mech(self):
        return self.mechs[self.which.currentData() or 0]

    def _add(self):
        rows = self.sources.selectedItems()
        if not rows:
            self.win.notify("Escolha um ou mais cálculos na lista.")
            return
        for i in sorted(rows, key=self.sources.row):
            view, c = i.data(Qt.UserRole)
            names = [v.doc.stem for v in self.win.views()]
            stem = view.doc.stem
            generic = names.count(stem) > 1 or stem in ("calc", "resultado")
            s = reaction.Step((c.title if generic and c.title else stem)[:18], thermo.quantity(c, self.q.currentData()), "sela" if c.is_ts else "mínimo", c, c.frames[-1] if c.frames else view.frame)
            s.view = view
            self.mech.steps.append(s)
        self._fill()

    def _new(self):
        n = len(self.mechs)
        if n >= 8:
            self.win.notify("Compare no máximo oito mecanismos por diagrama.")
            return
        self.mechs.append(reaction.Mechanism(f"Mecanismo {n + 1}"))
        self.which.addItem(f"Mecanismo {n + 1}", n)
        self.which.setCurrentIndex(n)

    def _rename(self):
        self.mech.name = self.name.text() or self.mech.name
        self.which.setItemText(self.which.currentIndex(), self.mech.name)
        self._draw()

    def _del(self):
        for k in sorted(self.table.selected(), reverse=True):
            del self.mech.steps[k]
        self._fill()

    def _move(self, d):
        s = self.table.selected()
        if s and 0 <= s[0] + d < len(self.mech.steps):
            q = self.mech.steps
            q[s[0]], q[s[0] + d] = q[s[0] + d], q[s[0]]
            self._fill()
            self.table.choose(s[0] + d)

    def _recompute(self):
        for m in self.mechs:
            for s in m.steps:
                s.energy = thermo.quantity(s.calc, self.q.currentData())
        self._fill()

    def _fill(self):
        m = self.mech
        self.name.setText(m.name)
        self._draw()

    def _draw(self):
        m, u = self.mech, self.unit.currentData()
        r = m.relative(u) if m.steps else []
        self.table.fill([[s.label, s.kind, (e, 2), s.calc.level or "nível não identificado"] for s, e in zip(m.steps, r)])
        full = [k for k in self.mechs if len(k.steps) > 0]
        from .plot import Plot
        self.plot.set_plot(profile_plot([(k.name, [(s.label, s.energy, s.kind == "sela") for s in k.steps]) for k in full], "Diagrama de energia", u, self.q.currentData()) if full else Plot("Adicione pelo menos dois cálculos ao diagrama", hide_y=True, x_ticks=[]))
        self.full = full
        lines = []
        for k in full:
            b = [f"{t}: {fmt(a, 2)} direta" + (f", {fmt(c, 2)} reversa" if c is not None else "") for t, a, c in k.barriers(u) if a is not None]
            sp = k.span(u)
            if b:
                lines.append(f"{k.name}: " + "; ".join(b) + (f". Maior subida: {fmt(sp[0], 2)} {u} ({sp[1]} → {sp[2]})" if sp else ""))
        self.T.setEnabled(self.cycle.isChecked())
        if self.cycle.isChecked():
            for k in full:
                lines.append(f"{k.name}: " + self._tof(k, u))
        self.sum.setText("\n".join(lines))
        calcs = [s.calc for k in full for s in k.steps]
        w = thermo.compatibility(calcs) if calcs else []
        w += [f"'{s.label}' não contém a grandeza escolhida" for k in full for s in k.steps if s.energy is None]
        w += [f"'{s.label}': sem frequências, a natureza do ponto não está verificada" for k in full for s in k.steps if s.calc.modes is None]
        self.note.setText("Atenção: " + "; ".join(dict.fromkeys(w)) + "." if w else "")

    def _micro(self):
        from ..science.microkinetics import from_mechanism
        from .studies import MicrokineticsDialog
        g = [reaction.Step(s.label, thermo.quantity(s.calc, "G"), s.kind) for s in self.mech.steps]
        e = g if g and all(s.energy is not None for s in g) else self.mech.steps
        try:
            MicrokineticsDialog(self.win, from_mechanism(e), None, "" if e is g else "Os arquivos não trazem a energia livre: a simulação usa a grandeza do diagrama e serve só como estimativa.").show()
        except ValueError as exc:
            self.win.notify(str(exc)[:1].upper() + str(exc)[1:] + ".")

    def _tof(self, k, u):
        if self.q.currentData() != "G":
            return "escolha Energia livre G para estimar a TOF."
        if len(k.steps) < 3 or any(s.energy is None for s in k.steps):
            return "faltam etapas com energia livre para fechar o ciclo."
        try:
            tof, span, i, t, x = kinetics.energetic_span([s.kind for s in k.steps], [s.energy for s in k.steps], self.T.value())
        except ValueError as exc:
            return f"{exc}."
        return (f"TOF = {sci(tof, 2)} s⁻¹; amplitude energética {fmt(span * ENERGY[u], 2)} {u}; determinantes: {k.steps[i].label} (controle {fmt(100 * x[i], 0)} %) e "
                f"{k.steps[t].label} (controle {fmt(100 * x[t], 0)} %).")

    def _pick(self, ident):
        m, k = ident
        s = self.full[m].steps[k]
        self.win.activate(s.view)
        s.view.set_calc(s.calc)
        s.view.show_model()


class ReactionDialog(Dialog):
    """ΔE, ΔH e ΔG de uma equação balanceada, com verificação de massa, carga e nível."""

    def __init__(self, win):
        super().__init__(win, "Energia de reação", (720, 520))
        self.items = [(v, c) for v in win.views() for c in v.doc.calculations if c.energy is not None and c.frames]
        self.terms = []
        self.src = W.combo([(k, f"{v.doc.name}: {c.title}") for k, (v, c) in enumerate(self.items)])
        self.nu = W.spin(1, 0.001, 100, None, 1, "", 3)
        self.table = W.Table(["Lado", "ν", "Espécie", "Cálculo"], sort=False)
        self.unit = W.combo(["kcal/mol", "kJ/mol", "eV", "Eh"], lambda _: self._calc())
        self.T = W.spin(298.15, 1, 3000, lambda _: self._calc(), 10, " K", 2)
        self.out = W.label("", None, True)
        self.warn = W.label("", "warn", True)
        self.box.addWidget(W.group("Adicionar", ("Cálculo", self.src), ("Coeficiente ν", self.nu), W.row(W.button("Como reagente", lambda: self._add(-1)), W.button("Como produto", lambda: self._add(1)), W.button("Remover linha", self._del), None)))
        self.box.addWidget(self.table, 1)
        self.box.addWidget(W.row(self.unit, W.label("Temperatura para K"), self.T, None))
        self.box.addWidget(self.out)
        self.box.addWidget(self.warn)
        self.buttons(None)

    def _add(self, sign):
        if self.src.currentData() is not None:
            self.terms.append((sign * self.nu.value(), self.items[self.src.currentData()][1]))
            self._calc()

    def _del(self):
        for k in sorted(self.table.selected(), reverse=True):
            del self.terms[k]
        self._calc()

    def _calc(self):
        self.table.fill([["reagente" if n < 0 else "produto", (abs(n), 3), c.frames[-1].formula, c.title + (f" ({c.level})" if c.level else "")] for n, c in self.terms])
        if not (any(n < 0 for n, _ in self.terms) and any(n > 0 for n, _ in self.terms)):
            self.out.setText("Adicione pelo menos um reagente e um produto.")
            self.warn.setText("")
            return
        u, lines, warn = self.unit.currentData(), [], []
        for q in ("E", "E+ZPE", "H", "G"):
            try:
                v, w = thermo.reaction(self.terms, q)
            except ValueError as exc:
                if "conserva" in str(exc):
                    self.out.setText("")
                    self.warn.setText(str(exc).capitalize() + ".")
                    return
                lines.append(f"Δ({q}): indisponível, {exc}")
                continue
            warn = w
            lines.append(f"Δ({q}) = {fmt(v * ENERGY[u], 6 if u == 'Eh' else 3)} {u}")
            if q == "G":
                k = -v * thermo.EH / (thermo.R * self.T.value()) / np.log(10)
                lines.append(f"log₁₀ K = {fmt(k, 2)} a {fmt(self.T.value(), 2)} K, se ΔG foi calculada nesta temperatura")
        self.out.setText("\n".join(lines))
        self.warn.setText("Atenção: " + "; ".join(warn) + "." if warn else "")


class DiagnosticsDialog(Dialog):
    def __init__(self, win):
        super().__init__(win, "Diagnóstico e programas", (720, 560))
        from ..engines import base
        self.table = W.Table(["Componente", "Situação", "Detalhe"], sort=False)
        self.paths = {k: QLineEdit(win.settings.value(f"engines/{k}", "") or "") for k in base.PROGRAMS}
        rows = []
        for k, e in self.paths.items():
            e.setPlaceholderText("procurar no PATH")
            rows.append((base.PROGRAMS[k][1], W.row(e, W.button("Escolher…", lambda q=e: self._pick(q)))))
        self.box.addWidget(self.table, 1)
        self.box.addWidget(W.group("Caminhos dos programas externos", *rows, W.row(W.button("Verificar", self._check, primary=True), W.button("Copiar relatório", self._copy), None)))
        self.soft = QCheckBox("Desenhar pelo processador, sem a placa de vídeo (vale na próxima abertura)", checked=win.settings.value("ui/software", False, bool))
        self.soft.toggled.connect(lambda on: win.settings.setValue("ui/software", on))
        self.box.addWidget(self.soft)
        self.box.addWidget(W.label("O LQCViw funciona sem internet e não envia dados.", "muted"))
        self.buttons(None)
        self._check()

    def _pick(self, e):
        p, _ = QFileDialog.getOpenFileName(self, "Escolher executável")
        if p:
            e.setText(p)

    def _check(self):
        import platform
        import sys

        import PySide6

        from .. import __version__
        from ..engines import base
        for k, e in self.paths.items():
            self.win.settings.setValue(f"engines/{k}", e.text().strip())
        base.configure({k: e.text().strip() for k, e in self.paths.items()})
        rows = [["LQCViw", __version__, sys.executable], ["Python", platform.python_version(), platform.platform()], ["Qt", PySide6.__version__, self.win.windowHandle() and QGuiApplication.platformName() or ""]]
        r = next((v.viewer.renderer for v in self.win.views() if v.viewer.renderer), None)
        if r is not None:
            rows.append(["OpenGL", r.info["versão"], r.info["renderizador"]])
        for k, t, ok, d in base.availability():
            rows.append([t, "disponível" + (f", {base.version(k)}" if ok and k in ("xtb", "crest") else "") if ok else "ausente", d])
        self.rows = rows
        self.table.fill(rows)

    def _copy(self):
        QGuiApplication.clipboard().setText("\n".join("\t".join(r) for r in self.rows))


class HelpDialog(Dialog):
    """Texto em HTML ou Markdown, com busca."""

    def __init__(self, win, title, text, size=(700, 600), markdown=False):
        super().__init__(win, title, size)
        self.setModal(False)
        b = QTextBrowser()
        b.setOpenExternalLinks(True)
        (b.setMarkdown if markdown else b.setHtml)(text)
        find = QLineEdit(placeholderText="Buscar neste texto (Enter: próxima)")
        find.setClearButtonEnabled(True)

        def search():
            if find.text() and not b.find(find.text()):
                b.moveCursor(QTextCursor.Start)
                b.find(find.text())
        find.returnPressed.connect(search)
        self.box.addWidget(find)
        b.setStyleSheet("padding: 6px 10px;")
        self.box.addWidget(b, 1)
        self.buttons(None)




class PlotDialog(Dialog):
    """Textos, limites e aspecto do gráfico; valem na tela e na exportação."""

    def __init__(self, win, plot):
        super().__init__(win, "Ajustes do gráfico", (440, 0))
        self.plot = plot
        o, p = plot.opts, plot.plot
        t, x, y = o.texts.get(p.title, (p.title, p.x_label, p.y_label))
        self.t, self.x, self.y = (W.line(h, text=v) for h, v in (("Título", t), ("Eixo x", x), ("Eixo y", y)))
        x0, x1, y0, y1 = plot.limits()
        self.lim = [W.line("", text=f"{v:.6g}".replace(".", ",")) for v in (x0, x1, y0, y1)]
        self.font_ = W.spin(o.font, 6, 40, None, 0.5, " px", 1)
        self.line_ = W.spin(o.line, 0.5, 8, None, 0.25, " px", 2)
        self.grid = W.check("Linhas de grade", o.grid)
        self.sticks = W.check("Linhas teóricas sob a curva", o.sticks)
        self.min_ = W.spin(o.peak_min, 0.1, 100, None, 1, " %", 1)
        self.dig = W.spin(o.peak_digits, 0, 4)
        self.box.addWidget(W.group("Textos", ("Título", self.t), ("Eixo x", self.x), ("Eixo y", self.y)))
        self.box.addWidget(W.group("Limites", ("Eixo x", W.row(self.lim[0], W.label("a"), self.lim[1])), ("Eixo y", W.row(self.lim[2], W.label("a"), self.lim[3]))))
        self.box.addWidget(W.group("Aspecto", ("Letra", self.font_), ("Espessura da linha", self.line_), self.grid, self.sticks))
        self.box.addWidget(W.group("Rótulos de pico", ("Altura mínima", self.min_), ("Casas decimais", self.dig)))
        self.start = [w.text() for w in self.lim]
        b = self.buttons("Aplicar", self._apply)
        r = b.addButton(tr("Restaurar"), QDialogButtonBox.ResetRole)
        r.clicked.connect(self._reset)

    def _apply(self):
        o, p = self.plot.opts, self.plot.plot
        try:
            v = [float(w.text().replace(".", "").replace(",", ".") if "," in w.text() else w.text()) for w in self.lim]
            if v[1] <= v[0] or v[3] <= v[2]:
                raise ValueError
        except ValueError:
            self.win.notify("Limites inválidos: cada eixo precisa de mínimo menor que o máximo.")
            return
        if [w.text() for w in self.lim] != self.start:
            self.plot.view = tuple(v)
        o.texts[p.title] = (self.t.text(), self.x.text(), self.y.text())
        o.font, o.line, o.grid, o.sticks, o.peak_min, o.peak_digits = self.font_.value(), self.line_.value(), self.grid.isChecked(), self.sticks.isChecked(), self.min_.value(), self.dig.value()
        self.plot.update()
        self.accept()

    def _reset(self):
        from .plot import Options
        k = self.plot.opts.peaks
        self.plot.opts = Options(peaks=k)
        self.plot.view = None
        self.plot.update()
        self.accept()


def results_row(doc, c):
    """Valores de um cálculo para a tabela de resultados. Ausente = None."""
    from ..science.vibrations import stationary_point
    own = doc.origin(c)             # em um conjunto, o arquivo de onde veio o cálculo
    r = getattr(own, "report", None)
    f = c.frames[-1] if c.frames else None
    m, o = c.modes, c.orbitals
    im = m.imaginary if m is not None and len(m.freqs) else None
    return {"Arquivo": doc.name, "Cálculo": c.title, "Programa": own.program or own.format, "Nível": c.level, "Situação": c.status, "Fórmula": f.formula if f is not None else None, "Carga": c.charge, "Mult.": c.multiplicity,
            "E (Eh)": c.energy, "H (Eh)": c.value("Entalpia H"), "G (Eh)": c.value("Energia livre G"), "ZPE (Eh)": c.value("Energia de ponto zero"), "Imag.": None if im is None else len(im), "Natureza": None if im is None else stationary_point(c).kind,
            "ν̃ menor (cm⁻¹)": None if im is None else float(min(m.freqs)), "Gap (eV)": None if o is None or o.gap() is None else o.gap() * 27.211386245981, "Dipolo (D)": c.value("Momento dipolar"), "⟨S²⟩": c.value("⟨S²⟩"),
            "Tempo (h)": None if r is None or r.wall is None else r.wall / 3600, "Erros": None if r is None else sum(q.severity == "erro" for q in r.messages)}


RESULT_DIGITS = {"E (Eh)": 8, "H (Eh)": 8, "G (Eh)": 8, "ZPE (Eh)": 6, "ν̃ menor (cm⁻¹)": 1, "Gap (eV)": 3, "Dipolo (D)": 3, "⟨S²⟩": 4, "Tempo (h)": 2}


class ResultsDialog(Dialog):
    """Uma linha por cálculo, dos documentos abertos ou de uma pasta inteira, sem precisar abrir cada arquivo."""

    def __init__(self, win):
        super().__init__(win, "Tabela de resultados", (1100, 560))
        self.rows, self.paths, self.failed = [], [], []
        self.find = W.line("Filtrar: nome, nível, situação…", lambda _: self._fill())
        self.info = W.label("", "muted", True)
        self.cols = list(RESULT_COLUMNS)
        self.table = W.Table(self.cols, multi=True, shortest=130)
        self.table.opened.connect(lambda k: self.paths[k] and self.win.open_paths([self.paths[k]]))
        self.box.addWidget(W.row(W.button("Documentos abertos", self._open), W.button("Ler uma pasta…", self._folder), self.find))
        self.box.addWidget(self.table, 1)
        self.box.addWidget(self.info)
        b = self.buttons(None)
        e = b.addButton(tr("Exportar CSV…"), QDialogButtonBox.ActionRole)
        e.clicked.connect(self._csv)
        self._open()

    def _set(self, docs):
        self.rows = [results_row(d, c) for d in docs for c in d.calculations]
        self.paths = [d.path for d in docs for _ in d.calculations]
        self._fill()

    def _open(self):
        self.failed = []
        self._set([v.doc for v in self.win.views() if v.session is None])

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta com cálculos", self.win.settings.value("ui/folder", str(Path.home())))
        if d:
            self.read_folder(d)

    def read_folder(self, folder):
        from ..core.model import Cancelled
        from ..io import registry

        def work(k):
            from .opening import scan
            files = [p for p, kind, n, _ in scan(folder, lambda x: None, k.is_cancelled)[0] if n < 300_000_000 and not kind.startswith(("Trajetória", "Binário"))][:2000]
            docs, bad = [], []
            for i, p in enumerate(files):
                if k.is_cancelled():
                    raise Cancelled("leitura cancelada")
                k.report(i / max(1, len(files)))
                try:
                    d = registry.load(p, None, k.is_cancelled)
                    if not any(c.energy is not None or c.modes is not None or c.wavefunction is not None or c.transitions is not None for c in d.calculations):
                        continue        # estrutura ou entrada, sem resultado
                    for c in d.calculations:                # só os números ficam na memória
                        c.wavefunction = c.volume = None
                    docs.append(d)
                except registry.ReadError as exc:
                    bad.append((p, str(exc)))
            return docs, bad

        def done(r):
            self.failed = r[1]
            self._set(r[0])
        self.info.setText("Lendo a pasta…")
        self.win.run(f"Lendo {Path(folder).name}", work, done, lambda e: self.info.setText(e))

    def _fill(self):
        q = self.find.text().lower()
        k = [i for i, r in enumerate(self.rows) if not q or q in " ".join(str(v) for v in r.values() if v is not None).lower()]
        self.table.fill([[(v, RESULT_DIGITS[n]) if n in RESULT_DIGITS else (None if v is None else float(v), 0) if n in ("Carga", "Mult.", "Imag.", "Erros") else v for n, v in self.rows[i].items()] for i in k], k)
        t = f"{len(k)} de {len(self.rows)} cálculos. Clique duas vezes para abrir o arquivo."
        if self.failed:
            t += f" {len(self.failed)} arquivo(s) não reconhecido(s): " + ", ".join(p.name for p, _ in self.failed[:6]) + ("…" if len(self.failed) > 6 else "") + "."
        self.info.setText(t)

    def csv(self):
        q = lambda v: "" if v is None else f"{v:.10g}" if isinstance(v, float) else '"' + str(v).replace('"', '""') + '"'
        return ";".join(self.cols) + "\n" + "\n".join(";".join(q(v) for v in r.values()) for r in self.rows) + "\n"

    def _csv(self):
        p = self.win.save_name("Exportar tabela", "resultados.csv", "CSV (*.csv)")
        if p:
            from ..io.writers import atomic_write
            atomic_write(p, "\ufeff" + self.csv())
            self.win.notify(f"Tabela gravada em {p}")


RESULT_COLUMNS = ("Arquivo", "Cálculo", "Programa", "Nível", "Situação", "Fórmula", "Carga", "Mult.", "E (Eh)", "H (Eh)", "G (Eh)", "ZPE (Eh)", "Imag.", "Natureza", "ν̃ menor (cm⁻¹)", "Gap (eV)", "Dipolo (D)", "⟨S²⟩", "Tempo (h)", "Erros")


class SpectraDialog(Dialog):
    """Sobrepõe espectros de vários documentos e calcula a média ponderada por Boltzmann de um conjunto de confôrmeros."""

    KINDS = {"ir": "Infravermelho", "raman": "Raman", "vcd": "Dicroísmo circular vibracional (VCD)", "uvvis": "UV-Vis", "ecd": "Dicroísmo circular (ECD)", "xas": "Absorção de raios X (XAS)"}

    def __init__(self, win):
        super().__init__(win, "Comparar espectros", (980, 640))
        self.kind = W.combo(list(self.KINDS.items()), lambda _: self._list())
        self.width_ = W.spin(12, 0.5, 200, lambda _: self._draw(), 1, " cm⁻¹", 1)
        self.ev = W.spin(0.33, 0.02, 2, lambda _: self._draw(), 0.02, " eV", 3)
        self.scale = W.spin(1.0, 0.5, 1.5, lambda _: self._draw(), 0.001, decimals=4)
        self.norm = W.check("Normalizar cada curva ao máximo", False, lambda _: self._draw())
        self.weight = W.combo([("", "sem média"), ("G", "energia livre G"), ("E", "energia eletrônica")], lambda _: self._draw())
        self.temp = W.spin(298.15, 1, 5000, lambda _: self._draw(), 5, " K", 2)
        self.list = QListWidget()
        self.list.itemChanged.connect(lambda _: self._draw())
        self.table = W.Table(["Espectro", "Peso (%)", "Semelhança"], sort=False)
        self.data, self.move = None, W.spin(0, -2, 2, lambda _: self._draw(), 0.02, " eV", 3)
        self.exp = W.button("Abrir experimental…", self._experiment, tip="CSV, texto com duas colunas ou JCAMP-DX. IR em transmitância é convertido em absorbância")
        self.fit = W.button("Ajustar", self._fit, tip="Procura o fator de escala (IR, Raman) ou o deslocamento de energia (UV-Vis, ECD) que mais aproxima o calculado do experimental")
        self.drop = W.button("Remover", lambda: (setattr(self, "data", None), self._draw()))
        self.enant = W.label("", "nature", True)
        self.note = W.label("", "warn", True)
        self.plot = PlotWidget()
        left = W.column(W.group("Espectro", ("Tipo", self.kind), ("Largura (vibracional)", self.width_), ("Largura (eletrônico)", self.ev), ("Fator de escala", self.scale), ("Deslocar", self.move), self.norm), W.group("Experimento", W.row(self.exp, self.fit, self.drop, None), self.enant),
                        W.label("Documentos abertos"), self.list, W.group("Média de Boltzmann", ("Pesos por", self.weight), ("Temperatura", self.temp)), self.table, self.note, margins=(0, 0, 8, 0))
        left.setMaximumWidth(380)
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(self.plot)
        s.setStretchFactor(1, 1)
        self.box.addWidget(s, 1)
        b = self.buttons(None)
        b.addButton(tr("Exportar gráfico…"), QDialogButtonBox.ActionRole).clicked.connect(lambda: self.win.export_plot(self.plot))
        have = [k for k in self.KINDS if self._entries(k)]
        if have:
            self.kind.setCurrentIndex(self.kind.findData(have[0]))
        self._list()

    def _entries(self, kind):
        from ..science import spectra
        fn = {"ir": lambda c: spectra.ir(c.modes), "raman": lambda c: spectra.raman(c.modes), "vcd": lambda c: spectra.vcd(c.modes), "uvvis": lambda c: spectra.uvvis(c.transitions), "ecd": lambda c: spectra.ecd(c.transitions), "xas": lambda c: spectra.xas(c.transitions)}[kind]
        out = []
        for v in self.win.views():
            for c in v.doc.calculations:
                s = fn(c)
                if s is not None and len(s.x) and np.abs(s.heights).max() > 0:
                    out.append([v.doc.name + (f", {c.title}" if len(v.doc.calculations) > 1 else ""), c, s, v.doc])
        names = [o[0] for o in out]
        for o in out:           # nomes repetidos recebem o programa e a pasta
            if names.count(o[0]) > 1 and o[3].path is not None:
                o[0] += f" ({o[3].program or o[3].format}, {o[3].path.parent.name})"
        return [tuple(o) for o in out]

    def _list(self):
        vib = self.kind.currentData() in ("ir", "raman", "vcd")
        self.width_.setEnabled(vib)
        self.scale.setEnabled(vib)
        self.ev.setEnabled(not vib)
        self.move.setEnabled(not vib)
        if getattr(self, "_kind", None) != self.kind.currentData():      # o experimento de um tipo não serve para outro
            self._kind, self.data = self.kind.currentData(), None
            x = self._kind == "xas"             # raios X: linhas mais largas e correções de energia maiores
            for w, a, b, v in ((self.ev, 0.02, 10 if x else 2, 1.0 if x else 0.33), (self.move, -60 if x else -2, 60 if x else 2, 0.0)):
                w.blockSignals(True)
                w.setRange(a, b)
                w.setValue(v)
                w.blockSignals(False)
        self.items = self._entries(self.kind.currentData())
        self.list.blockSignals(True)
        self.list.clear()
        for k, (n, *_) in enumerate(self.items):
            i = QListWidgetItem(n)
            i.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            i.setCheckState(Qt.Checked if k < 8 else Qt.Unchecked)
            self.list.addItem(i)
        self.list.blockSignals(False)
        self._draw()

    def _experiment(self):
        from ..science import spectra
        p, _ = QFileDialog.getOpenFileName(self, "Espectro experimental", self.win.settings.value("ui/folder", str(Path.home())), "Espectro (*.csv *.txt *.dat *.asc *.jdx *.dx);;Todos os arquivos (*)")
        if not p:
            return
        try:
            d = spectra.read_experimental(p)
        except (OSError, ValueError) as exc:
            self.win.error("Espectro não aberto", str(exc))
            return
        self.set_experiment(d)

    def set_experiment(self, data):
        from ..science import spectra
        changed = False
        if self.kind.currentData() == "ir":
            data, changed = spectra.absorbance(data)
        self.data = data
        self.norm.blockSignals(True)
        self.norm.setChecked(True)          # as unidades do experimento não são as do cálculo
        self.norm.blockSignals(False)
        self._draw()
        if changed:
            self.win.notify("O espectro estava em transmitância e foi convertido em absorbância.")

    def _fit(self):
        """Ajusta ao experimento a média ou, sem ela, o espectro marcado que mais se parece com ele."""
        from ..core.units import EV_CM
        from ..science import spectra
        if self.data is None or not getattr(self, "mix", None):
            return
        vib = self.kind.currentData() in ("ir", "raman", "vcd")
        x = np.linspace(self.data[0, 0], self.data[-1, 0], 1500)
        y = spectra.on_grid(self.data, x)
        xas = self.kind.currentData() == "xas"
        w = self.width_.value() if vib else self.ev.value() * (1 if xas else EV_CM)
        find = spectra.best_scale if vib else (lambda *q: spectra.best_shift(*q, 60.0, 0.1)) if xas else spectra.best_shift
        signs = (1, -1) if self.kind.currentData() in ("ecd", "vcd") else (1,)           # no ECD e no VCD a amostra pode ser o enantiômero
        k = max((find(sp, x, s * y, w) for sp in self.mix for s in signs), key=lambda q: q[1])[0]
        self.scale.setValue(k) if vib else self.move.setValue(k if xas else k / EV_CM)

    def _draw(self):
        from ..core.units import EV_CM
        from ..science import spectra
        from .plot import Plot, Series
        self.mix = None
        self.enant.hide()
        for b in (self.fit, self.drop):
            b.setEnabled(self.data is not None)
        on = [(k, *self.items[k]) for k in range(self.list.count()) if self.list.item(k).checkState() == Qt.Checked]
        kind = self.kind.currentData()
        self.note.setText("")
        if not on:
            self.plot.set_plot(Plot("Nenhum documento aberto traz este espectro" if not self.items else "Marque ao menos um documento"))
            self.table.fill([])
            return
        vib, ev = kind in ("ir", "raman", "vcd"), 1.0 if kind == "xas" else EV_CM
        lim = [spectra.limits(s) for *_, s, _ in on]
        x = np.linspace(min(a for a, _ in lim), max(b for _, b in lim), 3000)
        ys = []
        for *_, s, _ in on:
            q = spectra.Spectrum(**{**vars(s), "x": s.x * self.scale.value() if vib else s.x + self.move.value() * ev})
            ys.append(spectra.curve(q, x, self.width_.value() if vib else self.ev.value() * ev, "gauss"))
        ref, w, ser = ys[0], None, []
        self.mix = [q[3] for q in on]
        q = self.weight.currentData()
        if q:
            e = [c.value("Energia livre G") if q == "G" else c.energy for _, _, c, _, _ in on]
            forms = {c.frames[-1].formula for _, _, c, _, _ in on if c.frames}
            levels = {(c.level, d.program) for _, _, c, _, d in on}
            if None in e:
                self.note.setText("Falta a energia pedida em pelo menos um documento: a média não foi calculada.")
            elif len(forms) > 1 or len(levels) > 1:
                self.note.setText("Fórmulas, programas ou níveis de teoria diferentes: a média de Boltzmann não tem sentido e não foi calculada.")
            else:
                w = thermo.boltzmann(np.array(e), self.temp.value())
                w = w[0] if isinstance(w, tuple) else w
        norm = (lambda y: y / (np.abs(y).max() or 1)) if self.norm.isChecked() else (lambda y: y)
        for (k, n, *_), y in zip(on[:7], ys):
            ser.append(Series(x, norm(y), n, slot=k % 8))
        if w is not None:
            mean = np.tensordot(w, np.array(ys), 1)
            ser.append(Series(x, norm(mean), "Média de Boltzmann", muted=True, dashed=True))
            m = on[0][3]
            self.mix = [spectra.Spectrum(**{**vars(m), "x": np.concatenate([q[3].x for q in on]), "heights": np.concatenate([p * q[3].heights for p, q in zip(w, on)])})]
        lines = [(n, None if w is None else 100 * w[i], ys[i]) for i, (_, n, *_) in enumerate(on)] + ([("Média de Boltzmann", None, mean)] if w is not None else [])
        gx = x
        if self.data is not None:           # semelhança só no intervalo medido
            gx = x[(x >= self.data[0, 0]) & (x <= self.data[-1, 0])]
            if len(gx) < 10:
                self.note.setText("O experimento não cobre a região do espectro calculado.")
                gx = x
            ref = spectra.on_grid(self.data, gx)
            ser.append(Series(self.data[:, 0], norm(self.data[:, 1]), "Experimento", slot=7))
        rows = [[n, (p, 1), (spectra.similarity(gx, ref, np.interp(gx, x, y)), 4)] for n, p, y in lines]
        self.table.setHorizontalHeaderItem(2, QTableWidgetItem("Com o experimento" if self.data is not None else "Com o 1º"))
        self.table.fill(rows)
        if self.data is not None and kind in ("ecd", "vcd"):
            q = spectra.similarity(gx, ref, np.interp(gx, x, lines[-1][2]))
            self.enant.setText(f"Semelhança com a configuração calculada: {fmt(q, 3)}; com o enantiômero: {fmt(-q, 3)}. " + ("Isso indica a configuração desenhada." if q > 0.6 else "Isso indica o enantiômero da estrutura desenhada." if q < -0.6 else "Diferença insuficiente para atribuir a configuração."))
            self.enant.show()
        s = on[0][3]
        self.plot.set_plot(Plot(self.KINDS[kind], s.x_label, "Intensidade normalizada" if self.norm.isChecked() else s.y_label, ser, s.reverse, zero=True), True)


class DataPlotDialog(Dialog):
    """Gráfico a partir de colunas de qualquer arquivo de dados, sem sair do programa."""

    def __init__(self, win, path=None, sheets=None):
        super().__init__(win, "Gráfico de dados", (980, 640))
        self.sheets = []            # [(arquivo, Sheet)]
        self.sheet = W.combo([], lambda _: self._sheet())
        self.x = W.combo([], lambda _: self._draw())
        self.y = QListWidget()
        self.y.itemChanged.connect(lambda _: self._draw())
        self.kind = W.combo([("line", "Linha"), ("points", "Pontos"), ("area", "Área"), ("bars", "Barras")], lambda _: self._draw())
        self.scale = W.combo([("", "linear"), ("log", "log₁₀ y"), ("norm", "normalizado ao máximo")], lambda _: self._draw())
        self.smooth = W.spin(1, 1, 1001, lambda _: self._draw(), 2, " pontos")
        self.fx, self.fy = W.line("automático", lambda _: self._draw()), W.line("automático", lambda _: self._draw())
        self.sx, self.sy = W.spin(1, -1e9, 1e9, lambda _: self._draw(), 1, decimals=6), W.spin(1, -1e9, 1e9, lambda _: self._draw(), 1, decimals=6)
        self.rev = W.check("Inverter o eixo x", False, lambda _: self._draw())
        self.fit = W.combo([(0, "nenhum"), (1, "reta"), (2, "parábola"), (3, "cúbica")], lambda _: self._draw())
        self.out = W.label("", None, True)
        self.plot = PlotWidget()
        left = W.column(W.row(W.button("Abrir arquivo…", self._open, "open", True), W.button("Colar", self._paste), None), W.group("Dados", ("Tabela", self.sheet), ("Eixo x", self.x)), W.label("Colunas no eixo y"), self.y,
                        W.group("Aparência", ("Tipo", self.kind), ("Escala", self.scale), ("Média móvel", self.smooth), ("Ajuste", self.fit), ("Multiplicar x por", self.sx), ("Multiplicar y por", self.sy), ("Título do eixo x", self.fx), ("Título do eixo y", self.fy), self.rev), self.out, margins=(0, 0, 8, 0))
        left.setMaximumWidth(360)
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(self.plot)
        s.setStretchFactor(1, 1)
        self.box.addWidget(s, 1)
        b = self.buttons(None)
        b.addButton(tr("Ajustes…"), QDialogButtonBox.ActionRole).clicked.connect(lambda: PlotDialog(self.win, self.plot).exec())
        b.addButton(tr("Exportar…"), QDialogButtonBox.ActionRole).clicked.connect(lambda: self.win.export_plot(self.plot))
        if path:
            self.add(path, sheets) if sheets else self.load(path)

    def _open(self):
        p, _ = QFileDialog.getOpenFileNames(self, "Dados", self.win.settings.value("ui/folder", str(Path.home())), "Dados (*.csv *.dat *.txt *.xvg *.agr *.ener *.log *.tsv);;Todos (*)")
        for q in p:
            self.load(q)

    def _paste(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="lqcviw-") as d:
            f = Path(d) / "Área de transferência"
            f.write_text(QGuiApplication.clipboard().text(), encoding="utf-8")
            self.load(f)

    def load(self, path):
        from ..io import columns
        try:
            new = columns.read(Path(path))
        except (OSError, ValueError, UnicodeError) as exc:
            self.win.error("Dados não lidos", f"{Path(path).name}: {exc}")
            return
        self.add(path, new)

    def add(self, path, new):
        for s in new:
            self.sheets.append((Path(path).name, s))
            self.sheet.addItem(Path(path).name + (f", {s.title}" if len(new) > 1 else ""), len(self.sheets) - 1)
        self.sheet.setCurrentIndex(self.sheet.count() - 1)

    def _sheet(self):
        k = self.sheet.currentData()
        if k is None:
            return
        s = self.sheets[k][1]
        self.x.blockSignals(True)
        self.y.blockSignals(True)
        self.x.clear()
        self.y.clear()
        self.x.addItem("Número da linha", -1)
        for i, n in enumerate(s.names):
            self.x.addItem(n, i)
            q = QListWidgetItem(n)
            q.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            q.setCheckState(Qt.Checked if i == min(1, len(s.names) - 1) or 1 <= i <= 4 and len(s.names) <= 5 else Qt.Unchecked)
            self.y.addItem(q)
        self.x.setCurrentIndex(1 if len(s.names) > 1 else 0)
        self.x.blockSignals(False)
        self.y.blockSignals(False)
        self._draw()

    def _draw(self):
        from .plot import Plot, Series
        k = self.sheet.currentData()
        if k is None:
            return
        name, s = self.sheets[k]
        ix = self.x.currentData()
        x = np.arange(1, len(s.data) + 1.0) if ix == -1 else s.data[:, ix] * self.sx.value()
        cols = [i for i in range(self.y.count()) if self.y.item(i).checkState() == Qt.Checked][:8]
        ser, note, mode = [], [], self.scale.currentData()
        for n, i in enumerate(cols):
            y = s.data[:, i] * self.sy.value()
            w = min(self.smooth.value(), len(y))
            if w > 1:           # bordas sem janela completa ficam vazias
                q = np.full(len(y), np.nan)
                h = w // 2
                q[h:h + len(y) - w + 1] = np.convolve(y, np.ones(w) / w, "valid")
                y = q
            if mode == "log":
                y = np.where(y > 0, np.log10(np.where(y > 0, y, 1)), np.nan)
            elif mode == "norm":
                y = y / (np.nanmax(np.abs(y)) or 1)
            kind = self.kind.currentData()
            ser.append(Series(x, y, s.names[i], kind, n, width=0.4 * (np.nanmedian(np.abs(np.diff(x))) if len(x) > 1 else 1) if kind == "bars" else 0.5))
            deg, ok = self.fit.currentData(), np.isfinite(x) & np.isfinite(y)
            if deg and ok.sum() > deg:
                c = np.polyfit(x[ok], y[ok], deg)
                r = y[ok] - np.polyval(c, x[ok])
                t = ((y[ok] - y[ok].mean()) ** 2).sum()
                g = np.linspace(x[ok].min(), x[ok].max(), 300)
                ser.append(Series(g, np.polyval(c, g), "", slot=n, dashed=True))
                pw = {0: "", 1: " x", 2: " x²", 3: " x³"}
                note.append(f"{s.names[i]}: y = " + " + ".join(number(v, 6) + pw[deg - j] for j, v in enumerate(c)).replace("+ −", "− ") + (f"; R² = {fmt(1 - (r @ r) / t, 5)}" if t else ""))
        self.out.setText("\n".join(note))
        yl = self.fy.text() or s.y_label or (s.names[cols[0]] if len(cols) == 1 else "")
        self.plot.set_plot(Plot(s.title or Path(name).stem, self.fx.text() or s.x_label or ("Linha" if ix == -1 else s.names[ix]), {"log": f"log₁₀ {yl}".strip(), "norm": "Valor normalizado"}.get(mode, yl), ser, self.rev.isChecked(), zero=self.kind.currentData() == "bars"))
