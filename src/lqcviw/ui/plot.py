"""Gráfico vetorial próprio: a mesma rotina desenha na tela, em PNG, SVG e PDF."""
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from . import theme


def number(v, digits=6):
    """Número curto em notação pt-BR."""
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{digits}g}".replace(".", ",").replace("-", "−")


@dataclass(eq=False)
class Series:
    x: np.ndarray
    y: np.ndarray
    name: str = ""
    kind: str = "line"          # line | area | points | sticks | levels | bars
    slot: int = 0               # posição fixa na paleta
    ids: list | None = None     # identificador emitido ao clicar
    tips: list | None = None
    axis_scale: float | None = None     # hastes: altura máxima relativa à área do gráfico
    dashed: bool = False
    muted: bool = False
    marks: dict = field(default_factory=dict)   # índice → rótulo direto
    width: float = 0.5          # meia-largura dos níveis e das barras
    dots: dict | None = None    # linhas: índice → "círculo" ou "losango"; com isto, só estes pontos são marcados
    weight: float = 1.0         # multiplica a espessura da linha
    faint: bool = False         # linha de contexto, mais clara que a principal


@dataclass(eq=False)
class HeatMap:
    """Malha retangular colorida. ``ids[j, i]`` é o ponto de origem (−1 quando não há)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ids: np.ndarray
    label: str = ""
    contours: list = field(default_factory=list)    # [(nível, [curvas])]


@dataclass(eq=False)
class Options:
    """Ajustes do usuário, válidos na tela e na exportação."""
    font: float = 11.5
    line: float = 2.0
    grid: bool = True
    sticks: bool = True
    peaks: bool = False
    peak_min: float = 5.0       # % do maior pico
    peak_digits: int = 0
    texts: dict = field(default_factory=dict)       # título do gráfico → (título, eixo x, eixo y)


@dataclass(eq=False)
class Plot:
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    series: list = field(default_factory=list)
    reverse_x: bool = False
    xlim: tuple | None = None
    ylim: tuple | None = None
    zero: bool = False          # inclui y = 0
    note: str = ""
    links: list = field(default_factory=list)       # [(série, i, série, j, texto)]
    x_ticks: list | None = None                     # [(valor, rótulo)]
    hide_y: bool = False
    heat: HeatMap | None = None
    equal: bool = False         # mesma escala nos dois eixos
    near: bool = False          # a curva apontada é a mais próxima do cursor, e não só no eixo x: para curvas que se cruzam

    def table(self, extra=()):
        """Colunas para CSV: x e y de cada série."""
        if self.heat is not None:
            h = self.heat
            rows = [";".join(repr(float(v)) for v in (h.x[i], h.y[j], h.z[j, i])) for j in range(len(h.y)) for i in range(len(h.x)) if np.isfinite(h.z[j, i])]
            return ";".join((self.x_label, self.y_label, h.label)) + "\n" + "\n".join(rows) + "\n"
        head, cols = [], []
        for s in self.series + list(extra):
            head += [f"{s.name or 'x'} [{self.x_label}]", f"{s.name or 'y'} [{self.y_label}]"]
            cols += [np.asarray(s.x, float), np.asarray(s.y, float)]
        n = max((len(c) for c in cols), default=0)
        rows = [";".join("" if i >= len(c) or not np.isfinite(c[i]) else repr(float(c[i])) for c in cols) for i in range(n)]
        return ";".join(head) + "\n" + "\n".join(rows) + "\n"


def nice_ticks(lo, hi, count, whole=False):
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return [lo], 1
    raw = span / max(1, count)
    mag = 10 ** np.floor(np.log10(raw))
    step = mag * min((m for m in (1, 2, 2.5, 5, 10) if m * mag >= raw - 1e-12 * mag), default=10)
    if whole and step < 1:
        step = mag = 1.0
    elif whole:
        step = float(round(step))
    t = np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step
    t[np.abs(t) < 1e-9 * step] = 0.0
    dec = max(0, int(np.ceil(-np.log10(step) - 1e-9)) + (1 if abs(step / mag - 2.5) < 1e-9 else 0))
    return list(t), dec


# Rampa sequencial de um só matiz: claro = baixo, escuro = alto.
HEAT = np.array([[0xeb, 0xf3, 0xfd], [0xb7, 0xd3, 0xf6], [0x7f, 0xb1, 0xec], [0x46, 0x8c, 0xdc], [0x1f, 0x66, 0xb4], [0x12, 0x44, 0x7d], [0x0a, 0x28, 0x4d]], float)


def marker(q, x, y, r, shape, fill, ring, width):
    """Símbolo com um anel na cor do fundo: círculo para mínimos, losango para selas."""
    q.setPen(QPen(ring, width))
    q.setBrush(QBrush(fill))
    if shape == "losango":
        k = 1.25 * r
        q.drawPolygon(QPolygonF([QPointF(x, y - k), QPointF(x + k, y), QPointF(x, y + k), QPointF(x - k, y)]))
    else:
        q.drawEllipse(QPointF(x, y), r, r)


def heat_colors(t):
    """Cores RGB (0–255) para t em [0, 1]."""
    k = np.linspace(0, 1, len(HEAT))
    return np.stack([np.interp(t, k, HEAT[:, c]) for c in range(3)], -1)


def peaks(x, y, minimum=0.05):
    """Índices dos máximos locais acima de ``minimum`` × (maior valor), do mais alto para o mais baixo."""
    y = np.asarray(y, float)
    if len(y) < 3 or not np.isfinite(y).any():
        return []
    top = np.nanmax(np.abs(y))
    k = np.flatnonzero((np.abs(y[1:-1]) >= np.abs(y[:-2])) & (np.abs(y[1:-1]) > np.abs(y[2:])) & (np.abs(y[1:-1]) >= minimum * top)) + 1 if top > 0 else []
    return sorted((int(i) for i in k), key=lambda i: -abs(y[i]))


class PlotWidget(QWidget):
    picked = Signal(object)         # id do ponto clicado
    hovered = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = Plot()
        self.view = None            # (x0, x1, y0, y1) após ampliação
        self.opts = Options()
        self.pins = []              # [(rótulo x, rótulo y, Series)]: curvas mantidas ao trocar de arquivo
        self.selected = None
        self._drag = self._band = self._hover = None
        self._area = QRectF()
        self.setMouseTracking(True)
        self.setMinimumSize(200, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Gráfico")

    def sizeHint(self):
        return QSize(520, 240)

    def set_plot(self, plot, keep_view=False):
        self.plot = plot
        self.selected = None if not keep_view else self.selected
        if not keep_view:
            self.view = None
        self._hover = None
        self.update()

    def shown(self):
        """Séries do gráfico atual e as curvas fixadas que têm os mesmos eixos."""
        p = self.plot
        own = p.series if self.opts.sticks else [s for s in p.series if s.axis_scale is None]
        return own + [s for a, b, s in self.pins if (a, b) == (p.x_label, p.y_label) and p.heat is None]

    def can_pin(self):
        return self.plot.heat is None and any(s.kind in ("line", "area", "points") and len(s.x) for s in self.plot.series)

    def pin(self, name):
        """Mantém a curva principal visível nos próximos gráficos com os mesmos eixos."""
        s = next(s for s in self.plot.series if s.kind in ("line", "area", "points") and len(s.x))
        used = {q.slot for *_, q in self.pins} | {q.slot for q in self.plot.series}
        slot = next((k for k in range(len(theme.current.series)) if k not in used), 7)
        x, y = np.array(s.x, float), np.array(s.y, float)
        self.pins.append((self.plot.x_label, self.plot.y_label, Series(x, y, name, "points" if s.kind == "points" else "line", slot)))
        self.update()

    def unpin(self):
        self.pins = []
        self.update()

    def select(self, ident):
        if ident != self.selected:
            self.selected = ident
            self.update()

    # Limites --------------------------------------------------------------------------------------

    def limits(self):
        if self.view:
            return self.view
        p = self.plot
        if p.heat is not None:
            out = []
            for v in (p.heat.x, p.heat.y):
                d = np.diff(v)
                out += [v[0] - d[0] / 2, v[-1] + d[-1] / 2]
            return tuple(float(v) for v in out)
        xs = [np.r_[np.asarray(s.x, float) - s.width, np.asarray(s.x, float) + s.width] if s.kind == "bars" else np.asarray(s.x, float) for s in self.shown() if len(s.x)]
        ys = [np.asarray(s.y, float) for s in self.shown() if len(s.y) and s.axis_scale is None]
        x = np.concatenate(xs) if xs else np.array([0.0, 1.0])
        y = np.concatenate(ys) if ys else np.array([0.0, 1.0])
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        x0, x1 = p.xlim or ((x.min(), x.max()) if len(x) else (0, 1))
        y0, y1 = (y.min(), y.max()) if len(y) else (0, 1)
        if p.zero:
            y0, y1 = min(0, y0), max(0, y1)
        if x1 - x0 < 1e-12:
            x0, x1 = x0 - 0.5, x1 + 0.5
        elif not p.xlim:
            pad = 0.03 * (x1 - x0)
            x0, x1 = x0 - pad, x1 + pad
        if y1 - y0 < 1e-12:
            d = max(1e-6, abs(y1) * 0.05) or 1
            y0, y1 = y0 - d, y1 + d
        pad = (y1 - y0) * 0.10
        y0, y1 = (0 if p.zero and y0 == 0 else y0 - pad), y1 + pad
        return (x0, x1, *(p.ylim or (y0, y1)))

    def _map(self, area, lim):
        x0, x1, y0, y1 = lim
        rev = self.plot.reverse_x

        def f(x, y):
            u = (np.asarray(x, float) - x0) / (x1 - x0)
            if rev:
                u = 1 - u
            return area.left() + u * area.width(), area.bottom() - (np.asarray(y, float) - y0) / (y1 - y0) * area.height()
        return f

    def _data_x(self, px):
        x0, x1, *_ = self.limits()
        u = (px - self._area.left()) / max(1, self._area.width())
        return x0 + (1 - u if self.plot.reverse_x else u) * (x1 - x0)

    # Desenho --------------------------------------------------------------------------------------

    def paintEvent(self, _):
        with theme.painting(self) as q:
            q.fillRect(self.rect(), QColor(theme.current.canvas))
            self._area = self.draw(q, QRectF(self.rect()), theme.current)

    def draw(self, q, rect, c, scale=1.0, interactive=True):
        p, o = self.plot, self.opts
        title_, xl, yl = o.texts.get(p.title, (p.title, p.x_label, p.y_label))
        series = self.shown()
        q.setRenderHint(QPainter.Antialiasing)
        font = QFont("Inter")
        font.setStyleHint(QFont.SansSerif)
        font.setPixelSize(max(1, round(o.font * scale)))
        q.setFont(font)
        fm = QFontMetricsF(font)
        if p.heat is None and not any(len(s.x) for s in series):      # sem dados, eixos numerados seriam inventados
            q.setPen(QColor(c.muted))
            q.drawText(rect.adjusted(16 * scale, 0, -16 * scale, 0), Qt.AlignCenter | Qt.TextWordWrap, p.note or title_ or "Nenhum gráfico para mostrar")
            return QRectF(rect)
        x0, x1, y0, y1 = lim = self.limits()
        yt, yd = nice_ticks(y0, y1, max(2, int(rect.height() / (42 * scale))))
        ylab = [f"{v:.{min(yd, 8)}f}".replace(".", ",").replace("-", "−") if max(abs(y0), abs(y1)) < 1e6 else number(v, 3) for v in yt]
        left = (max([fm.horizontalAdvance(t) for t in ylab] or [0]) + 10 * scale if not p.hide_y else 4 * scale) + (fm.height() + 4 * scale if yl and not p.hide_y else 0) + 6 * scale
        legend = [s for s in series if s.name]
        legend = legend if len(legend) > 1 else []
        right = 14 * scale if p.heat is None else 78 * scale
        # Legenda à direita do título quando cabe; senão, em linhas próprias.
        inner = rect.width() - left - right - (0 if p.heat is None else max(0, fm.horizontalAdvance(p.heat.label) - 60 * scale))
        lw = [fm.horizontalAdvance(s.name) + 28 * scale for s in legend]
        bold = QFont(font)
        bold.setWeight(QFont.DemiBold)
        tw = QFontMetricsF(bold).horizontalAdvance(title_) + 18 * scale if title_ else 0
        lines = []
        if legend and sum(lw) + tw > inner:
            for s, w in zip(legend, lw):
                if lines and sum(v for _, v in lines[-1]) + w <= inner:
                    lines[-1].append((s, w))
                else:
                    lines.append([(s, w)])
        rows = (1 if title_ or legend and not lines else 0) + len(lines)
        top = 10 * scale + (rows * (fm.height() + 3 * scale) + 3 * scale if rows else 0)
        bottom = (fm.height() + 6 * scale) * (2 if xl else 1) + 6 * scale
        area = QRectF(rect.left() + left, rect.top() + top, max(10, rect.width() - left - right), max(10, rect.height() - top - bottom))
        if p.equal:
            k = min(area.width() / (x1 - x0), area.height() / (y1 - y0))
            area = QRectF(area.left() + (area.width() - k * (x1 - x0)) / 2, area.top(), k * (x1 - x0), k * (y1 - y0))
        ink, muted = QColor(c.text), QColor(c.muted)
        # Grade discreta
        f = self._map(area, lim)
        if not p.hide_y:
            for v, t in zip(yt, ylab):
                _, py = f(x0, v)
                if o.grid and p.heat is None:
                    q.setPen(QPen(QColor(c.grid), scale))
                    q.drawLine(QPointF(area.left(), py), QPointF(area.right(), py))
                q.setPen(muted)
                q.drawText(QRectF(area.left() - 200 * scale - 6 * scale, py - fm.height() / 2, 200 * scale, fm.height()), Qt.AlignRight | Qt.AlignVCenter, t)
        q.setPen(QPen(QColor(c.axis), scale))
        q.drawLine(area.bottomLeft(), area.bottomRight())
        if y0 < 0 < y1 and p.heat is None:
            _, pz = f(x0, 0)
            q.drawLine(QPointF(area.left(), pz), QPointF(area.right(), pz))
        if p.x_ticks is None:
            whole = bool(series) and all(len(s.x) and np.all(np.mod(s.x[np.isfinite(s.x)] if isinstance(s.x, np.ndarray) else s.x, 1) == 0) for s in series if not s.dashed and s.axis_scale is None)
            xt, xd = nice_ticks(x0, x1, max(2, int(area.width() / (74 * scale))), whole)
            ticks = [(v, f"{v:.{min(xd, 8)}f}".replace(".", ",").replace("-", "−")) for v in xt]
        else:
            ticks = [v for v in p.x_ticks if x0 <= v[0] <= x1]
        last = -1e9
        for v, t in sorted(ticks, key=lambda k: f(k[0], y0)[0]):
            px, _ = f(v, y0)
            w = fm.horizontalAdvance(t)
            if px - w / 2 < last + 4 * scale:
                continue
            q.setPen(QPen(QColor(c.axis), scale))
            q.drawLine(QPointF(px, area.bottom()), QPointF(px, area.bottom() + 3 * scale))
            q.setPen(muted)
            q.drawText(QPointF(px - w / 2, area.bottom() + 5 * scale + fm.ascent()), t)
            last = px + w / 2
        q.setPen(muted)
        if xl:
            q.drawText(QRectF(area.left(), rect.bottom() - fm.height() - 5 * scale, area.width(), fm.height()), Qt.AlignCenter, xl)
        if yl and not p.hide_y:
            q.save()
            q.translate(rect.left() + 5 * scale, area.center().y())
            q.rotate(-90)
            room = 2 * min(area.center().y() - rect.top(), rect.bottom() - area.center().y()) - 4 * scale
            q.drawText(QRectF(-room / 2, 0, room, fm.height()), Qt.AlignCenter, fm.elidedText(yl, Qt.ElideRight, room))
            q.restore()
        # Título e legenda na mesma linha
        yy, start = rect.top() + 7 * scale, rect.left() + left        # título e legenda usam toda a largura, também quando a área é quadrada
        if title_:
            b = QFont(font)
            b.setWeight(QFont.DemiBold)
            q.setFont(b)
            q.setPen(ink)
            title = QFontMetricsF(b).elidedText(title_, Qt.ElideRight, inner)
            q.drawText(QPointF(start, yy + fm.ascent()), title)
            q.setFont(font)
        def key(s, xx, yy):
            q.setPen(QPen(self._color(s, c), 2.5 * scale, Qt.DashLine if s.dashed else Qt.SolidLine, Qt.FlatCap))
            q.drawLine(QPointF(xx, yy + fm.height() / 2), QPointF(xx + 12 * scale, yy + fm.height() / 2))
            q.setPen(muted)
            q.drawText(QPointF(xx + 16 * scale, yy + fm.ascent()), s.name)
        if legend and not lines:
            xx = start + inner - sum(lw) + 12 * scale
            for s, w in zip(legend, lw):
                key(s, xx, yy)
                xx += w
        for n, line in enumerate(lines):
            xx = start
            for s, w in line:
                key(s, xx, yy + (n + bool(title_)) * (fm.height() + 3 * scale))
                xx += w
        if p.heat is not None:
            self._heat(q, f, area, c, scale, fm)
        q.save()
        q.setClipRect(area.adjusted(-1, -4 * scale, 1, 2 * scale))
        for s in sorted(series, key=lambda s: s.weight):         # a curva em destaque fica por cima
            self._series(q, s, f, area, c, scale, lim, interactive)
        for a, i, b, j, text in p.links:
            sa, sb = p.series[a], p.series[b]
            xa, ya = f(sa.x[i] + sa.width, sa.y[i])
            xb, yb = f(sb.x[j] - sb.width, sb.y[j])
            q.setPen(QPen(self._color(sa, c), 1.3 * scale, Qt.DashLine))
            q.drawLine(QPointF(xa, ya), QPointF(xb, yb))
        q.restore()
        q.setPen(ink)
        placed = []
        if o.peaks and p.heat is None:
            self._peaks(q, series, f, area, fm, scale, lim, placed)
        for s in sorted(series, key=lambda s: -s.weight):       # a curva em destaque escolhe primeiro o lugar dos rótulos
            for i, t in s.marks.items():
                if not np.isfinite(s.y[i]) or not x0 <= s.x[i] <= x1:
                    continue
                px, py = f(s.x[i], s.y[i])
                w = fm.horizontalAdvance(t)
                r = QRectF(min(max(px - w / 2, area.left()), area.right() - w), py + 4 * scale if s.kind == "bars" and s.y[i] < 0 else py - fm.height() - 5 * scale, w, fm.height())
                if any(r.intersects(o) for o in placed):
                    r.moveTop(py + 6 * scale)
                if any(r.intersects(o) for o in placed) or r.top() < rect.top():
                    continue
                placed.append(r)
                if s.dots is not None:          # rótulo sobre curvas que se cruzam: contorno na cor do fundo
                    path = QPainterPath()
                    path.addText(QPointF(r.left(), r.top() + fm.ascent()), font, t)
                    q.strokePath(path, QPen(QColor(c.canvas), 3 * scale, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                q.drawText(r, Qt.AlignCenter, t)
        if interactive:
            self._cursor(q, f, area, c, lim)
        return area

    def _peaks(self, q, series, f, area, fm, scale, lim, placed):
        total = [s for s in series if s.kind in ("line", "area") and s.muted and s.name.startswith("Total")]
        dec = self.opts.peak_digits or (1 if abs(lim[1] - lim[0]) < 100 else 0)
        for s in total or series:         # com projeções, só a curva total recebe rótulos
            if s.kind not in ("line", "area") or s.muted and not total:
                continue
            x, y = np.asarray(s.x, float), np.asarray(s.y, float)
            for k in peaks(x, y, self.opts.peak_min / 100)[:40]:
                if not lim[0] <= x[k] <= lim[1]:
                    continue
                px, py = f(x[k], y[k])
                if not area.top() - 4 * scale <= py <= area.bottom():
                    continue
                t = f"{x[k]:.{dec}f}".replace(".", ",").replace("-", "−")
                w = fm.horizontalAdvance(t)
                r = QRectF(min(max(px - w / 2, area.left()), area.right() - w), py - fm.height() - 3 * scale, w, fm.height()) if y[k] >= 0 else QRectF(px - w / 2, py + 3 * scale, w, fm.height())
                if any(r.adjusted(-2, 0, 2, 0).intersects(v) for v in placed):
                    continue
                placed.append(r)
                q.drawText(r, Qt.AlignCenter, t)

    def _heat(self, q, f, area, c, scale, fm):
        h = self.plot.heat
        ok = np.isfinite(h.z)
        lo, hi = float(h.z[ok].min()), float(h.z[ok].max())
        t = np.where(ok, (h.z - lo) / ((hi - lo) or 1), 0)
        rgb = heat_colors(t).round().astype(int)

        def edges(v):
            m = (v[1:] + v[:-1]) / 2
            return np.r_[2 * v[0] - m[0], m, 2 * v[-1] - m[-1]]
        ex, ey = f(edges(h.x), 0)[0], f(0, edges(h.y))[1]
        q.save()
        q.setClipRect(area)
        q.setRenderHint(QPainter.Antialiasing, False)
        for j in range(len(h.y)):
            for i in range(len(h.x)):
                if ok[j, i]:
                    q.fillRect(QRectF(QPointF(ex[i], ey[j]), QPointF(ex[i + 1], ey[j + 1])).normalized().adjusted(0, 0, 0.5, 0.5), QColor(*rgb[j, i]))
        q.setRenderHint(QPainter.Antialiasing, True)
        for level, curves in h.contours:
            dark = (level - lo) / ((hi - lo) or 1) < 0.55
            q.setPen(QPen(QColor(28, 33, 40, 150) if dark else QColor(255, 255, 255, 170), scale))
            for k in curves:
                px, py = f(k[:, 0], k[:, 1])
                path = QPainterPath(QPointF(px[0], py[0]))
                for a, b in zip(px[1:], py[1:]):
                    path.lineTo(a, b)
                q.drawPath(path)
        if self.selected is not None and (h.ids == self.selected).any():
            j, i = np.argwhere(h.ids == self.selected)[0]
            q.setBrush(Qt.NoBrush)
            q.setPen(QPen(QColor(c.series[1]), 2.5 * scale))
            q.drawRect(QRectF(QPointF(ex[i], ey[j]), QPointF(ex[i + 1], ey[j + 1])).normalized())
        q.restore()
        # Escala de cores
        x0, w = area.right() + 10 * scale, 11 * scale
        n = 64
        for k in range(n):
            y = area.bottom() - (k + 1) / n * area.height()
            q.fillRect(QRectF(x0, y, w, area.height() / n + 1), QColor(*heat_colors(np.array(k / (n - 1))).round().astype(int)))
        q.setPen(QColor(c.muted))
        ticks, dec = nice_ticks(lo, hi, max(2, int(area.height() / (40 * scale))))
        for v in ticks:
            y = area.bottom() - (v - lo) / ((hi - lo) or 1) * area.height()
            q.drawText(QPointF(x0 + w + 4 * scale, y + fm.ascent() / 2 - scale), f"{v:.{min(dec, 6)}f}".replace(".", ",").replace("-", "−"))
        q.drawText(QRectF(area.right() - 200 * scale, area.top() - fm.height() - 3 * scale, 200 * scale + 74 * scale, fm.height()), Qt.AlignRight, h.label)

    @staticmethod
    def _color(s, c):
        return QColor(c.muted) if s.muted else QColor(c.series[s.slot % len(c.series)])

    def _series(self, q, s, f, area, c, scale, lim, interactive=True):
        if not len(s.x):
            return
        col = self._color(s, c)
        x, y = np.asarray(s.x, float), np.asarray(s.y, float)
        if s.kind == "sticks":
            if s.axis_scale is not None:
                top = np.nanmax(np.abs(y)) or 1
                h = y / top * s.axis_scale * area.height()
                base = f(x[0], 0)[1] if lim[2] < 0 else area.bottom()
                px = f(x, np.zeros_like(x))[0]
                tops = base - h
            else:
                px, tops = f(x, y)
                base = f(x[0], 0)[1]
            for k, (a, b) in enumerate(zip(np.atleast_1d(px), np.atleast_1d(tops))):
                on = s.ids is not None and self.selected is not None and s.ids[k] == self.selected
                q.setPen(QPen(QColor(c.accent) if on else col, (3 if on else 1.5) * scale, Qt.SolidLine, Qt.FlatCap))
                q.drawLine(QPointF(a, base), QPointF(a, b))
            return
        px, py = f(x, y)
        if s.kind == "levels":
            for k in range(len(x)):
                if not np.isfinite(py[k]):
                    continue
                a, b = f(x[k] - s.width, y[k])[0], f(x[k] + s.width, y[k])[0]
                on = s.ids is not None and self.selected is not None and s.ids[k] == self.selected
                q.setPen(QPen(QColor(c.accent) if on else col, (4 if on else 2.6) * scale, Qt.SolidLine, Qt.FlatCap))
                q.drawLine(QPointF(a, py[k]), QPointF(b, py[k]))
            return
        if s.kind == "bars":
            base = f(x[0], max(0, lim[2]))[1]
            for k in np.flatnonzero(np.isfinite(py)):
                a, b = sorted((f(x[k] - s.width, 0)[0], f(x[k] + s.width, 0)[0]))
                a, b = a + scale, b - scale
                r = min(4 * scale, (b - a) / 2, abs(base - py[k]))
                on = s.ids is not None and s.ids[k] == self.selected
                bar = QPainterPath()
                bar.addRoundedRect(QRectF(a, min(py[k], base), b - a, abs(base - py[k])), r, r)
                foot = QPainterPath()
                foot.addRect(QRectF(a, base - r if py[k] < base else base, b - a, r))
                q.fillPath(bar.united(foot), QColor(c.accent) if on else col)
            return
        ok = np.isfinite(px) & np.isfinite(py)
        if s.kind == "area" and ok.any():
            base = min(max(f(x[0], 0)[1], area.top()), area.bottom())
            path = QPainterPath(QPointF(px[ok][0], base))
            for a, b in zip(px[ok], py[ok]):
                path.lineTo(a, b)
            path.lineTo(px[ok][-1], base)
            soft = QColor(col)
            soft.setAlpha(46)
            q.fillPath(path, soft)
        if s.kind in ("line", "area"):
            path, pen = QPainterPath(), False
            for a, b, o in zip(px, py, ok):
                if not o:
                    pen = False
                elif pen:
                    path.lineTo(a, b)
                else:
                    path.moveTo(a, b)
                    pen = True
            if s.faint:
                col.setAlpha(150)
            q.setPen(QPen(col, self.opts.line * s.weight * scale, Qt.DashLine if s.dashed else Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            q.setBrush(Qt.NoBrush)
            q.drawPath(path)
            col.setAlpha(255)
        if s.dots is not None:
            for k, shape in s.dots.items():
                if ok[k]:
                    marker(q, px[k], py[k], 4.5 * scale, shape, col, QColor(c.canvas), 1.5 * scale)
            if interactive and self.selected is not None and s.ids is not None and self.selected in s.ids:
                k = s.ids.index(self.selected)
                if ok[k]:
                    marker(q, px[k], py[k], 6 * scale, s.dots.get(k, "círculo"), QColor(c.text), QColor(c.canvas), 2 * scale)
        elif s.kind == "points" or s.ids is not None and len(x) <= 120 and s.kind == "line":
            r = (1.4 if len(x) > 1500 else 4 if s.kind == "points" else 3) * scale
            q.setPen(Qt.NoPen if len(x) > 1500 else QPen(QColor(c.canvas), 1.2 * scale))
            for k in np.flatnonzero(ok):
                on = s.ids is not None and self.selected is not None and s.ids[k] == self.selected
                q.setBrush(QBrush(QColor(c.accent) if on else col))
                m = r * (1.7 if on else 1)
                q.drawEllipse(QPointF(px[k], py[k]), m, m)
        elif s.ids is not None and self.selected in s.ids:
            k = s.ids.index(self.selected)
            if ok[k]:
                q.setPen(QPen(QColor(c.canvas), 1.2 * scale))
                q.setBrush(QColor(c.accent))
                q.drawEllipse(QPointF(px[k], py[k]), 5 * scale, 5 * scale)

    def _cursor(self, q, f, area, c, lim):
        if self._band:
            a, b = sorted(self._band)
            col = QColor(c.accent)
            col.setAlpha(40)
            q.fillRect(QRectF(a, area.top(), b - a, area.height()), col)
        elif self._hover is not None:
            s, k = self._hover
            if s.kind in ("line", "area", "points") and k < len(s.x):
                px, py = f(s.x[k], s.y[k])
                q.setPen(QPen(QColor(c.axis), 1, Qt.DashLine))
                q.drawLine(QPointF(px, area.top()), QPointF(px, area.bottom()))
                q.setPen(QPen(QColor(c.canvas), 1.2))
                q.setBrush(self._color(s, c))
                q.drawEllipse(QPointF(px, py), 4, 4)

    # Interação ------------------------------------------------------------------------------------

    def _nearest(self, pos, pick=False):
        f = self._map(self._area, self.limits())
        best = None
        h = self.plot.heat
        if h is not None:
            gx, gy = np.meshgrid(h.x, h.y)
            ok = h.ids.ravel() >= 0
            px, py = f(gx.ravel()[ok], gy.ravel()[ok])
            half = max(abs(px[0] - px).max() / max(1, len(h.x) - 1), 4)
            k = int(np.argmin(np.hypot(px - pos.x(), py - pos.y())))
            z, ids = h.z.ravel()[ok], h.ids.ravel()[ok]
            s = Series(gx.ravel()[ok], gy.ravel()[ok], kind="heat", ids=ids.tolist(),
                       tips=[f"{self.plot.x_label}: {number(a, 5)}\n{self.plot.y_label}: {number(b, 5)}\n{h.label}: {number(v, 5)}" for a, b, v in zip(gx.ravel()[ok], gy.ravel()[ok], z)])
            d = float(np.hypot(px[k] - pos.x(), py[k] - pos.y()))
            return (0.0 if d <= 1.5 * half else 1e9, s, k)
        for s in self.shown():
            if not len(s.x) or pick and s.ids is None:
                continue
            x, y = np.asarray(s.x, float), np.asarray(s.y, float)
            px, py = f(x, y)
            d = np.abs(px - pos.x())
            if s.kind in ("points", "levels", "bars"):
                if s.kind in ("levels", "bars"):
                    half = abs(f(s.width, 0)[0] - f(0, 0)[0])
                    d = np.maximum(d - half, 0)
                if s.kind != "bars":
                    d = np.hypot(d, py - pos.y())
            elif self.plot.near:
                d = np.hypot(d, py - pos.y())
            d = np.where(np.isfinite(d), d, np.inf)
            k = int(np.argmin(d))
            tie = 0 if s.ids is not None else 0.5
            if best is None or d[k] + tie < best[0]:
                best = (float(d[k]) + tie, s, k)
        return best

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is not None:
            if e.buttons() & Qt.LeftButton and abs(pos.x() - self._drag) > 5:
                self._band = (self._drag, min(max(pos.x(), self._area.left()), self._area.right()))
            self.update()
            return
        near = self._nearest(pos) if self._area.contains(pos) else None
        new = near[1:] if near and near[0] < 40 else None
        def key(h):
            return h and (h[1] if h[0].kind == "heat" else (id(h[0]), h[1]))
        if key(new) != key(self._hover):
            self._hover = new
            if new:
                s, k = new
                tip = s.tips[k] if s.tips else f"{s.name + ': ' if s.name else ''}{number(float(s.x[k]))}; {number(float(s.y[k]))}"
                QToolTip.showText(e.globalPosition().toPoint(), tip, self)
                self.hovered.emit(s.ids[k] if s.ids else None)
            else:
                QToolTip.hideText()
            self.update()

    def leaveEvent(self, _):
        self._hover = None
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._area.contains(e.position()):
            self._drag = e.position().x()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or self._drag is None:
            return
        band, self._drag, self._band = self._band, None, None
        if self.plot.heat is not None:
            band = None
        if band and abs(band[1] - band[0]) > 5:
            a, b = sorted((self._data_x(band[0]), self._data_x(band[1])))
            _, _, y0, y1 = self.limits()
            self.view = (a, b, y0, y1)
        else:
            near = self._nearest(e.position(), True)
            if near and near[0] < 30:
                s, k = near[1:]
                self.selected = s.ids[k]
                self.picked.emit(s.ids[k])
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.view = None
        self.update()

    def wheelEvent(self, e):
        if self.plot.heat is not None:
            return
        x0, x1, y0, y1 = self.limits()
        c = self._data_x(e.position().x())
        k = 0.85 if e.angleDelta().y() > 0 else 1 / 0.85
        if e.modifiers() & Qt.ControlModifier:
            m = y0 if self.plot.zero and y0 >= 0 else (y0 + y1) / 2
            self.view = (x0, x1, m + (y0 - m) * k, m + (y1 - m) * k)
        else:
            self.view = (c + (x0 - c) * k, c + (x1 - c) * k, y0, y1)
        self.update()

    # Exportação -----------------------------------------------------------------------------------

    def export(self, path, width_mm=160, height_mm=90, dpi=300, transparent=False):
        """Grava PNG, SVG, PDF ou CSV conforme a extensão. Sempre no tema claro, para publicação."""
        export_drawing(lambda q, rect, k: self.draw(q, rect, theme.LIGHT, k, interactive=False), path, width_mm, height_mm, dpi, transparent, self.plot.title,
                       lambda: self.plot.table([s for s in self.shown() if s not in self.plot.series]))


def export_drawing(draw, path, width_mm, height_mm, dpi, transparent, title, table):
    """Grava em PNG, SVG ou PDF o que ``draw(pintor, retângulo, escala)`` desenha na tela, ou em CSV o texto de ``table()``."""
    from pathlib import Path

    from ..io.writers import atomic_write
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        atomic_write(path, table())
        return
    base = 96 / 25.4            # px lógicos por mm
    w, h = width_mm * base, height_mm * base
    if ext == ".svg":
        from PySide6.QtCore import QBuffer, QByteArray, QSize as _S
        from PySide6.QtSvg import QSvgGenerator
        data = QByteArray()
        buf = QBuffer(data)
        buf.open(QBuffer.WriteOnly)
        g = QSvgGenerator()
        g.setOutputDevice(buf)
        g.setSize(_S(round(w), round(h)))
        g.setViewBox(QRectF(0, 0, w, h))
        g.setTitle(title or "LQCViw")
        q = QPainter(g)
        draw(q, QRectF(0, 0, w, h), 1.0)
        q.end()
        atomic_write(path, bytes(data))
    elif ext == ".pdf":
        from PySide6.QtCore import QMarginsF, QSizeF
        from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter
        g = QPdfWriter(str(path))
        g.setResolution(1200)
        g.setPageLayout(QPageLayout(QPageSize(QSizeF(width_mm, height_mm), QPageSize.Millimeter), QPageLayout.Portrait, QMarginsF()))
        q = QPainter(g)
        draw(q, QRectF(0, 0, g.width(), g.height()), g.width() / w)
        q.end()
    elif ext == ".png":
        k = dpi / 96
        img = QImage(round(w * k), round(h * k), QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent if transparent else QColor("white"))
        img.setDotsPerMeterX(round(dpi / 0.0254))
        img.setDotsPerMeterY(round(dpi / 0.0254))
        q = QPainter(img)
        draw(q, QRectF(0, 0, img.width(), img.height()), k)
        q.end()
        if not img.save(str(path)):
            raise OSError("não foi possível gravar a imagem")
    else:
        raise ValueError("use a extensão .png, .svg, .pdf ou .csv")
