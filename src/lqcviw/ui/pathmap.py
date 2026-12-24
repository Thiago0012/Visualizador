"""Mapa dos caminhos em três dimensões: no piso, a forma da molécula; na altura, a energia. Desenho vetorial, para tela e publicação."""
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QSizePolicy, QToolTip, QWidget

from . import theme
from .plot import export_drawing, heat_colors, marker, nice_ticks

HOME = (-32.0, 24.0)        # graus: giro em torno do eixo de energia e inclinação
HEIGHT = 0.95               # altura da caixa em relação ao maior lado do piso
TITLE, UNIT = "Mapa dos caminhos em três dimensões", "ΔE (kcal/mol)"


@dataclass(eq=False)
class Curve:
    key: int
    name: str
    slot: int                   # cor da série, a mesma do gráfico de energia
    xy: np.ndarray              # (M, 2) posição no plano da forma; NaN onde não há geometria
    z: np.ndarray               # (M,) kcal/mol
    marks: list                 # [(índice, nome, é sela)]
    tips: list = field(default_factory=list)
    linked: bool = True         # falso: pontos de uma malha, sem ordem entre eles

    @property
    def ok(self):
        return np.isfinite(self.xy).all(1) & np.isfinite(self.z)


class Sheet:
    """Superfície de energia sobre uma malha de duas coordenadas. Só há face entre quatro pontos calculados."""

    def __init__(self, x, y, z, index, labels, tips, marks=()):
        """``z``, ``index``: (ny, nx), com NaN e −1 onde não há cálculo. ``marks``: [((j, i), nome, é sela)]."""
        self.x, self.y = (2 * (v - v[0]) / (v[-1] - v[0]) - 1 for v in (np.asarray(x, float), np.asarray(y, float)))
        self.z, self.labels = np.asarray(z, float), labels
        j, i = np.nonzero(np.isfinite(self.z))
        n = int(index.max()) + 1
        xy, e = np.full((n, 2), np.nan), np.full(n, np.nan)
        xy[index[j, i]] = np.c_[self.x[i], self.y[j]]
        e[index[j, i]] = self.z[j, i]
        self.curve = Curve(0, "", 0, xy, e, [(int(index[q]), name, s) for q, name, s in marks], tips, False)
        self.rows = [f"{index[a, b] + 1};{x[b]:.6g};{y[a]:.6g};{self.z[a, b]:.6f}" for a, b in sorted(zip(j, i), key=lambda q: index[q])]
        self.ticks = []
        for v in (x, y):
            t, dec = nice_ticks(float(v[0]), float(v[-1]), 4)
            self.ticks.append([(2 * (a - v[0]) / (v[-1] - v[0]) - 1, f"{a:.{dec}f}".replace(".", ",").replace("-", "−")) for a in t if v[0] - 1e-9 <= a <= v[-1] + 1e-9])


class PathMap(QWidget):
    picked = Signal(object)         # (rota, ponto)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves, self.current, self.selected = [], None, None
        self.caption, self.axes = "", ("Forma, eixo 1", "Forma, eixo 2")
        self.hint = "Arraste para girar; o botão direito desloca; a roda aproxima."
        self.title, self.unit, self.sheet = TITLE, UNIT, None
        self.yaw, self.pitch = HOME
        self.zoom, self.shift = 1.0, np.zeros(2)
        self._drag = self._hover = None
        self._moved = False
        self.save = None            # chamado pelo menu para exportar
        self.turning = QTimer(self)
        self.turning.setInterval(33)
        self.turning.timeout.connect(self._turn)
        self._spin = False
        self.setContextMenuPolicy(Qt.PreventContextMenu)        # o botão direito desloca; o menu abre ao soltar sem mover
        self.setMouseTracking(True)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(self.title)

    def sizeHint(self):
        return QSize(460, 420)

    def set(self, curves, current=None, share=None, caption="", title=TITLE, unit=UNIT):
        """``share``: fração da variação de forma em cada eixo do piso, ou None quando desconhecida."""
        self.curves, self.current, self.caption, self._hover, self.sheet = curves, current, caption, None, None
        self.axes = tuple(f"Forma, eixo {k + 1}" + (f" ({100 * share[k]:.0f}%)" if share else "") for k in range(2))
        self.title, self.unit = title, unit
        self.update()

    def set_sheet(self, sheet, caption="", title="Superfície de energia", unit=UNIT):
        """Energia sobre duas coordenadas varridas, em vez de caminhos no plano da forma."""
        self.set([sheet.curve], 0, None, caption, title, unit)
        self.sheet, self.axes = sheet, sheet.labels

    def select(self, ident):
        if ident != self.selected:
            self.selected = ident
            self.update()

    def home(self):
        (self.yaw, self.pitch), self.zoom, self.shift = HOME, 1.0, np.zeros(2)
        self.update()

    def spin(self, on):
        """Giro automático em torno do eixo de energia, uma volta em cerca de 25 s. Para enquanto o mapa não está à vista."""
        self._spin = on
        self.turning.start() if on and self.isVisible() else self.turning.stop()

    def _turn(self):
        if self._drag is None:
            self.yaw = (self.yaw + 0.48 + 180) % 360 - 180
            self.update()

    def showEvent(self, e):
        super().showEvent(e)
        if self._spin:
            self.turning.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.turning.stop()

    def closer(self, factor, at=None):
        """Aproxima ou afasta, mantendo no lugar o ponto da tela ``at`` ou o centro."""
        new = float(np.clip(self.zoom * factor, 0.4, 12))
        area = getattr(self, "_area", None)
        if area is not None:
            c, size = np.array([area.center().x(), area.center().y()]), np.array([area.width(), area.height()])
            p = c if at is None else np.array([at.x(), at.y()])
            self.shift = (p + (c + self.shift * size - p) * new / self.zoom - c) / size
        self.zoom = new
        self.update()

    def look(self, yaw, pitch):
        self.yaw, self.pitch = yaw, pitch
        self.update()

    # Geometria ------------------------------------------------------------------------------------

    @staticmethod
    def _box(curves):
        """(centro do piso, meios lados do piso, maior meio lado, energia do piso, energia do topo, marcas do eixo, casas)."""
        xy = np.concatenate([c.xy[c.ok] for c in curves])
        z = np.concatenate([c.z[c.ok] for c in curves])
        lo, hi = xy.min(0), xy.max(0)
        half = (hi - lo) / 2
        big = max(float(half.max()), 1e-6)
        half = np.maximum(half * 1.12, 0.22 * big)        # caminhos quase retos ainda mostram um piso
        z0, z1 = float(z.min()), float(z.max())
        if z1 - z0 < 1e-9:
            z0, z1 = z0 - 0.5, z1 + 0.5
        ticks, dec = nice_ticks(z0, z1, 5)
        step = ticks[1] - ticks[0] if len(ticks) > 1 else z1 - z0
        z0 = min(z0, step * np.floor(z0 / step + 1e-9))
        z1 += 0.05 * (z1 - z0)
        ticks, dec = nice_ticks(z0, z1, 5)
        return (lo + hi) / 2, half, float(half.max()), z0, z1, ticks, dec

    def _camera(self, area, box):
        """Função (piso, energia) → (x, y na tela, profundidade)."""
        mid, half, big, z0, z1, *_ = box
        a, p = np.radians(self.yaw), np.radians(self.pitch)
        high = 2 * HEIGHT
        round_ = float(np.hypot(*(half / big)))
        k = min(area.width() / (2 * round_), area.height() / (2 * (round_ * np.sin(p) + high / 2 * np.cos(p)))) * self.zoom
        cx, cy = area.center().x() + self.shift[0] * area.width(), area.center().y() + self.shift[1] * area.height()

        def f(xy, z):
            q = (np.asarray(xy, float) - mid) / big
            h = ((np.asarray(z, float) - z0) / (z1 - z0) - 0.5) * high
            x = q[..., 0] * np.cos(a) - q[..., 1] * np.sin(a)
            y = q[..., 0] * np.sin(a) + q[..., 1] * np.cos(a)
            return cx + k * x, cy - k * (h * np.cos(p) + y * np.sin(p)), y * np.cos(p) - h * np.sin(p)
        return f

    # Desenho --------------------------------------------------------------------------------------

    def paintEvent(self, _):
        with theme.painting(self) as q:
            q.fillRect(self.rect(), QColor(theme.current.canvas))
            self._area, self._cam = self.draw(q, QRectF(self.rect()), theme.current)

    def draw(self, q, rect, c, scale=1.0, interactive=True):
        q.setRenderHint(QPainter.Antialiasing)
        font = QFont("Inter")
        font.setStyleHint(QFont.SansSerif)
        font.setPixelSize(max(1, round(12 * scale)))
        bold = QFont(font)
        bold.setWeight(QFont.DemiBold)
        q.setFont(font)
        fm = QFontMetricsF(font)
        ink, muted = QColor(c.text), QColor(c.muted)
        pad = 12 * scale
        shown = [v for v in self.curves if v.ok.any()]
        q.setFont(bold)
        q.setPen(ink)
        y = rect.top() + 7 * scale
        q.drawText(QPointF(rect.left() + pad, y + fm.ascent()), QFontMetricsF(bold).elidedText(self.title, Qt.ElideRight, rect.width() - 2 * pad))
        q.setFont(font)
        y += fm.height() + 3 * scale
        if not shown:
            q.setPen(muted)
            q.drawText(rect.adjusted(pad, y - rect.top(), -pad, -pad), Qt.AlignCenter | Qt.TextWordWrap, "Marque uma rota com geometrias para ver o mapa.")
            return QRectF(rect), None
        if len(shown) > 1:
            x = rect.left() + pad
            for v in shown:
                w = fm.horizontalAdvance(v.name) + 30 * scale
                if x + w > rect.right() - pad and x > rect.left() + pad:
                    x, y = rect.left() + pad, y + fm.height() + 2 * scale
                q.setPen(QPen(QColor(c.series[v.slot % len(c.series)]), 2.5 * scale, Qt.SolidLine, Qt.FlatCap))
                q.drawLine(QPointF(x, y + fm.height() / 2), QPointF(x + 12 * scale, y + fm.height() / 2))
                q.setPen(muted)
                q.drawText(QPointF(x + 16 * scale, y + fm.ascent()), v.name)
                x += w
            y += fm.height() + 4 * scale
        text = " ".join(t for t in (self.caption, self.hint if interactive and rect.height() > 330 * scale else "") if t)
        foot = QRectF(rect.left() + pad, rect.bottom(), 0, 0)
        if text:
            width = rect.width() - 2 * pad
            foot = fm.boundingRect(QRectF(0, 0, width, 1e4), int(Qt.TextWordWrap), text)
            foot = QRectF(rect.left() + pad, rect.bottom() - foot.height() - 6 * scale, width, foot.height())
            q.setPen(muted)
            q.drawText(foot, Qt.TextWordWrap, text)
        box = self._box(shown)
        mid, half, big, z0, z1, ticks, dec = box
        labels = [f"{v:.{dec}f}".replace(".", ",").replace("-", "−") for v in ticks]
        wide = max(fm.horizontalAdvance(t) for t in (*labels, self.unit)) + 10 * scale
        under = fm.height() * (1 if self.sheet is None else 2.3)
        area = QRectF(QPointF(rect.left() + pad + wide, y + fm.height() + 8 * scale), QPointF(rect.right() - pad, foot.top() - under - 12 * scale))
        area.setWidth(max(area.width(), 20))
        area.setHeight(max(area.height(), 20))
        f = self._camera(area, box)
        q.save()
        q.setClipRect(QRectF(rect.left(), y, rect.width(), foot.top() - 2 * scale - y))
        corner = mid + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        cx, cy, cd = f(corner, np.full(4, z0))

        def line(a, za, b, zb):
            x, y, _ = f(np.array([a, b]), np.array([za, zb]))
            q.drawLine(QPointF(x[0], y[0]), QPointF(x[1], y[1]))
        # Piso
        q.setPen(QPen(QColor(c.axis), scale))
        q.setBrush(QColor(c.window) if interactive else Qt.NoBrush)
        q.drawPolygon(QPolygonF([QPointF(a, b) for a, b in zip(cx, cy)]))
        q.setBrush(Qt.NoBrush)
        q.setPen(QPen(QColor(c.grid if interactive else c.line), scale))
        cell = 2 * big / 6
        for d in range(2):
            n = max(1, round(2 * half[d] / cell))
            for t in np.linspace(-1, 1, n + 1)[1:-1]:
                a, b = mid - half, mid + half
                a = np.array([mid[0] + t * half[0], a[1]]) if d == 0 else np.array([a[0], mid[1] + t * half[1]])
                b = np.array([a[0], b[1]]) if d == 0 else np.array([b[0], a[1]])
                line(a, z0, b, z0)
        # Eixo de energia no canto mais à esquerda da tela
        busy = []
        flat = np.cos(np.radians(self.pitch))
        if flat > 0.15:
            k = int(np.argmin(cx))
            q.setPen(QPen(QColor(c.axis), scale))
            line(corner[k], z0, corner[k], z1)
            for v, t in zip(ticks, labels):
                x, yy, _ = f(corner[k], v)
                q.setPen(QPen(QColor(c.axis), scale))
                q.drawLine(QPointF(x - 4 * scale, yy), QPointF(x, yy))
                q.setPen(muted)
                q.drawText(QRectF(x - 206 * scale, yy - fm.height() / 2, 200 * scale, fm.height()), Qt.AlignRight | Qt.AlignVCenter, t)
            x, yy, _ = f(corner[k], z1)
            q.setPen(muted)
            title = QRectF(max(rect.left() + pad, x - wide + 6 * scale), yy - 7 * scale - fm.ascent(), fm.horizontalAdvance(self.unit), fm.height())
            q.drawText(title, Qt.AlignLeft, self.unit)
            busy.append((title, None))
        # Nomes dos eixos do piso, nas duas arestas da frente
        front = int(np.argmin(cd))
        for d, name in enumerate(self.axes):
            j = next(j for j in ((front + 1) % 4, (front - 1) % 4) if abs(corner[j][d] - corner[front][d]) > 1e-12)
            mx, my = (cx[front] + cx[j]) / 2, (cy[front] + cy[j]) / 2
            w = fm.horizontalAdvance(name)
            right = cx[j] >= cx[front]
            down = 0.0
            if self.sheet is not None:
                down = fm.height() + 2 * scale
                for t, label in self.sheet.ticks[d]:
                    at = corner[front].copy()
                    at[d] = t
                    tx, ty, _ = f(at, z0)
                    tw = fm.horizontalAdvance(label)
                    r = QRectF(tx + 5 * scale if right else tx - 5 * scale - tw, ty + 2 * scale, tw, fm.height())
                    if not any(r.intersects(o) for o, _ in busy):
                        busy.append((r, None))
                        q.drawText(r, Qt.AlignCenter, label)
            x = min(mx + 8 * scale, rect.right() - pad - w) if right else max(mx - 8 * scale - w, rect.left() + pad)
            near = x if right else x + w        # a aresta sobe para longe da frente: esta ponta do texto é a que pode tocá-la
            u = np.clip((near - cx[front]) / ((cx[j] - cx[front]) or 1), 0, 1)
            q.drawText(QPointF(x, max(my, cy[front] + u * (cy[j] - cy[front])) + fm.height() + 2 * scale + down), name)
        # Sombra no piso e linhas de queda
        for v in shown if self.sheet is None else []:
            col = QColor(c.series[v.slot % len(c.series)])
            col.setAlpha(110 if v.key == self.current or self.current is None else 60)
            q.setPen(QPen(col, 1.2 * scale, Qt.DotLine))
            sx, sy, _ = f(v.xy, np.full(len(v.z), z0))
            self._polyline(q, sx, sy, v.ok)
            q.setPen(QPen(QColor(c.axis), scale))
            for i, *_ in v.marks:
                if v.ok[i]:
                    line(v.xy[i], z0, v.xy[i], v.z[i])
        # Caminhos, do fundo para a frente; só há traço entre pontos calculados vizinhos
        if self.sheet is not None:
            self._faces(q, f, c, scale)
        parts = []
        for v in shown:
            if not v.linked:
                continue
            x, yy, d = f(v.xy, v.z)
            col = QColor(c.series[v.slot % len(c.series)])
            main = v.key == self.current or len(shown) == 1
            if not main:                # cor misturada com o fundo: transparência marcaria as emendas dos traços
                a, b = np.array(col.getRgb()[:3]), np.array(QColor(c.canvas).getRgb()[:3])
                col = QColor(*(int(v) for v in np.round(0.68 * a + 0.32 * b)))
            pen = QPen(col, (3.2 if main else 1.8) * scale, Qt.SolidLine, Qt.RoundCap)
            parts += [((d[i] + d[i + 1]) / 2, pen, x[i], yy[i], x[i + 1], yy[i + 1]) for i in range(len(x) - 1) if v.ok[i] and v.ok[i + 1]]
        for _, pen, a, b, a2, b2 in sorted(parts, key=lambda t: -t[0]):
            q.setPen(pen)
            q.drawLine(QPointF(a, b), QPointF(a2, b2))
        ring, tags = QColor(c.canvas), []
        for v in sorted(shown, key=lambda v: v.key == self.current):
            x, yy, _ = f(v.xy, v.z)
            for i, name, saddle in v.marks:
                if v.ok[i] and name:
                    marker(q, x[i], yy[i], 5 * scale, "losango" if saddle else "círculo", QColor(c.series[v.slot % len(c.series)]) if saddle else ink, ring, 1.5 * scale)
                    tags.append((v.key != self.current, x[i], yy[i], name, bold if saddle else font))
        placed = busy
        for _, x, yy, name, ft in sorted(tags, key=lambda t: t[0]):
            w, h = QFontMetricsF(ft).horizontalAdvance(name), fm.height()
            if any(n == name and np.hypot(r.center().x() - x, r.center().y() - yy) < 34 * scale for r, n in placed):
                continue
            for dx, dy in ((-w / 2, -h - 8 * scale), (9 * scale, -h / 2), (-w - 9 * scale, -h / 2), (-w / 2, 8 * scale)):
                r = QRectF(x + dx, yy + dy, w, h)
                if not any(r.intersects(o) for o, _ in placed) and rect.contains(r):
                    placed.append((r, name))
                    path = QPainterPath()
                    path.addText(QPointF(r.left(), r.top() + fm.ascent()), ft, name)
                    q.setPen(QPen(ring, 3.5 * scale, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    q.setBrush(Qt.NoBrush)
                    q.drawPath(path)
                    q.fillPath(path, ink)
                    break
        if interactive:
            for ident, r, fill in ((self._hover, 5, QColor(c.muted)), (self.selected, 6.5, ink)):
                v = next((v for v in shown if ident is not None and v.key == ident[0]), None)
                if v is not None and ident[1] < len(v.z) and v.ok[ident[1]]:
                    x, yy, _ = f(v.xy[ident[1]], v.z[ident[1]])
                    marker(q, float(x), float(yy), r * scale, "losango" if any(i == ident[1] and s for i, _, s in v.marks) else "círculo", fill, ring, 2 * scale)
        q.restore()
        return area, f

    def _faces(self, q, f, c, scale):
        """Faces da malha, do fundo para a frente, com a cor da energia; os pontos calculados ficam nos cantos."""
        s = self.sheet
        lo, hi = np.nanmin(s.z), np.nanmax(s.z)
        gx, gy = np.meshgrid(s.x, s.y)
        x, y, d = f(np.stack([gx, gy], -1), np.nan_to_num(s.z, nan=lo))
        ok, parts = np.isfinite(s.z), []
        for j in range(len(s.y) - 1):
            for i in range(len(s.x) - 1):
                k = ([j, j, j + 1, j + 1], [i, i + 1, i + 1, i])
                if ok[k].all():
                    parts.append((d[k].mean(), x[k], y[k], (s.z[k].mean() - lo) / ((hi - lo) or 1)))
        edge = QColor(c.canvas)
        edge.setAlpha(150)
        q.setPen(QPen(edge, 0.8 * scale, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for _, a, b, t in sorted(parts, key=lambda v: -v[0]):
            q.setBrush(QColor(*heat_colors(np.array(t)).round().astype(int)))
            q.drawPolygon(QPolygonF([QPointF(u, v) for u, v in zip(a, b)]))
        lone = ok.copy()                    # pontos que não formam nenhuma face
        for j, i in zip(*np.nonzero(ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:])):
            lone[j:j + 2, i:i + 2] = False
        q.setPen(Qt.NoPen)
        for j, i in zip(*np.nonzero(lone)):
            q.setBrush(QColor(*heat_colors(np.array((s.z[j, i] - lo) / ((hi - lo) or 1))).round().astype(int)))
            q.drawEllipse(QPointF(x[j, i], y[j, i]), 3 * scale, 3 * scale)
        q.setBrush(Qt.NoBrush)

    @staticmethod
    def _polyline(q, x, y, ok):
        path, pen = QPainterPath(), False
        for a, b, o in zip(x, y, ok):
            if o:
                path.lineTo(a, b) if pen else path.moveTo(a, b)
            pen = bool(o)
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)

    # Interação ------------------------------------------------------------------------------------

    def _nearest(self, pos):
        if getattr(self, "_cam", None) is None:
            return None
        best = None
        for v in self.curves:
            if not v.ok.any():
                continue
            x, y, _ = self._cam(v.xy, v.z)
            d = np.where(v.ok, np.hypot(x - pos.x(), y - pos.y()), np.inf)
            for i, *_ in v.marks:           # os pontos estacionários têm alvo maior
                d[i] -= 4
            if self.selected is not None and self.selected[0] == v.key:         # pontos sobrepostos: o mais perto do atual no caminho
                d = d + 1e-3 * np.abs(np.arange(len(d)) - self.selected[1])
            k = int(np.argmin(d))
            t = float(d[k]) - (1 if v.key == self.current else 0)
            if best is None or t < best[0]:
                best = (t, (v.key, k))
        return best[1] if best and best[0] < 14 else None

    def mousePressEvent(self, e):
        if e.button() in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            self._drag, self._moved = e.position(), False

    def mouseMoveEvent(self, e):
        p = e.position()
        if self._drag is not None:
            d = p - self._drag
            if not self._moved and abs(d.x()) + abs(d.y()) < 4:
                return
            self._moved, self._drag = True, p
            if e.buttons() & (Qt.MiddleButton | Qt.RightButton) or e.modifiers() & Qt.ShiftModifier:
                self.shift = self.shift + [d.x() / max(1, self._area.width()), d.y() / max(1, self._area.height())]
            else:
                self.yaw = (self.yaw + 0.5 * d.x() + 180) % 360 - 180
                self.pitch = float(np.clip(self.pitch + 0.5 * d.y(), 0, 90))
            self.update()
            return
        near = self._nearest(p)
        if near != self._hover:
            self._hover = near
            v = next((v for v in self.curves if near and v.key == near[0]), None)
            if v is not None and v.tips:
                QToolTip.showText(e.globalPosition().toPoint(), v.tips[near[1]], self)
            else:
                QToolTip.hideText()
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is None:
            return
        self._drag = None
        if e.button() == Qt.LeftButton and not self._moved:
            near = self._nearest(e.position())
            if near:
                self.picked.emit(near)
        elif e.button() == Qt.RightButton and not self._moved:
            self._menu(e.globalPosition().toPoint())

    def leaveEvent(self, _):
        self._hover = None
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.home()

    def wheelEvent(self, e):
        self.closer(1.15 ** (e.angleDelta().y() / 120), e.position())

    def event(self, e):
        if e.type() == QEvent.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:       # pinça no touchpad
            self.closer(1 + e.value(), e.position())
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            self.closer(0.8 if e.key() == Qt.Key_Minus else 1.25)
            return
        step = {Qt.Key_Left: (-5, 0), Qt.Key_Right: (5, 0), Qt.Key_Up: (0, 5), Qt.Key_Down: (0, -5)}.get(e.key())
        if step is None:
            super().keyPressEvent(e)
            return
        self.look((self.yaw + step[0] + 180) % 360 - 180, float(np.clip(self.pitch + step[1], 0, 90)))

    def angles(self, m):
        """Põe em ``m`` as posições prontas."""
        m.addAction("Vista inicial (duplo clique)", self.home)
        m.addAction("De cima: só o piso", lambda: self.look(0.0, 90.0))
        m.addAction("De lado, pelo eixo 1", lambda: self.look(0.0, 0.0))
        m.addAction("De lado, pelo eixo 2", lambda: self.look(90.0, 0.0))
        return m

    def _menu(self, pos):
        m = self.angles(QMenu(self))
        m.addSeparator()
        m.addAction("Copiar imagem", self.copy)
        if self.save is not None:
            m.addAction("Exportar mapa…", self.save)
        m.exec(pos)

    # Exportação -----------------------------------------------------------------------------------

    def copy(self):
        from PySide6.QtGui import QGuiApplication
        k = 3
        img = QImage(self.width() * k, self.height() * k, QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor("white"))
        q = QPainter(img)
        self.draw(q, QRectF(img.rect()), theme.LIGHT, k, interactive=False)
        q.end()
        QGuiApplication.clipboard().setImage(img)

    def table(self):
        if self.sheet is not None:
            return "\n".join([";".join(("ponto", *(t.replace(";", ",") for t in self.sheet.labels), self.unit)), *self.sheet.rows]) + "\n"
        rows = [f"rota;ponto;nome;forma_1;forma_2;{self.unit}"]
        for v in self.curves:
            names = {i: n for i, n, _ in v.marks}
            rows += [f"{v.name};{i + 1};{names.get(i, '')};" + ";".join("" if not np.isfinite(t) else f"{t:.6f}" for t in (*v.xy[i], v.z[i])) for i in range(len(v.z))]
        return "\n".join(rows) + "\n"

    def export(self, path, width_mm=160, height_mm=130, dpi=300, transparent=False):
        export_drawing(lambda q, rect, k: self.draw(q, rect, theme.LIGHT, k, interactive=False), path, width_mm, height_mm, dpi, transparent, self.title, self.table)
