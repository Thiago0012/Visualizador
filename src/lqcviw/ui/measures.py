"""Desenho das medidas sobre o modelo: cota para distâncias, setor para ângulos e leque com seta para diedros."""
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF

from ..core import elements as el
from ..core.geometry import measure, spot
from ..core.units import BOHR, fmt
from .widgets import ranges

LENGTHS = {"Å": 1.0, "pm": 100.0, "nm": 0.1, "bohr": 1 / BOHR}
NEED = {"distance": 2, "angle": 3, "dihedral": 4}
NAMES = {2: "Distância", 3: "Ângulo", 4: "Diedro"}


@dataclass
class Look:
    """Aparência comum a todas as medidas; vale para todos os documentos."""
    color: str = ""             # vazio: cor de destaque do tema
    size: int = 13              # corpo do texto, px
    width: float = 1.6
    digits: int = 3             # casas decimais das distâncias em Å
    angle_digits: int = 1
    unit: str = "Å"
    fill: bool = True           # setor de ângulos e diedros preenchido
    names: bool = False         # mostra os átomos junto do valor
    box: bool = True            # etiqueta com fundo


def atom_text(frame, e):
    if isinstance(e, tuple):
        return f"centro do anel {ranges(e)}"
    return f"{el.SYMBOLS[frame.numbers[e]]}{e + 1}"


def value_text(value, n, look):
    if n == 2:
        k = LENGTHS[look.unit]
        return f"{fmt(value * k, max(0, look.digits - round(np.log10(k)) if look.unit != 'bohr' else look.digits))} {look.unit}"
    return fmt(value, look.angle_digits) + "°"


def text_of(frame, ids, look):
    t = value_text(measure(frame.coords, ids), len(ids), look)
    return " – ".join(atom_text(frame, e) for e in ids) + "  " + t if look.names else t


def kind_icon(n):
    return {2: "distance", 3: "angle", 4: "dihedral"}[n]


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0


class Painter_:
    """Desenha uma lista de medidas em uma imagem de ``w`` × ``h`` e guarda onde ficou cada etiqueta."""

    def __init__(self, q, w, h, cam, frame, radii, linked, look, ink, back, scale=1.0, chosen=None):
        from .overlay import _font
        self.q, self.w, self.h, self.cam, self.frame, self.look, self.s = q, w, h, cam, frame, replace(look), scale
        self.radii, self.linked, self.chosen = radii, linked, chosen
        self.ink, self.back = QColor(look.color or ink), QColor(back)
        self.font = _font(look.size * scale, True)
        self.fm = QFontMetricsF(self.font)
        self.boxes = []             # [(índice, QRectF)]

    # Projeção ---------------------------------------------------------------------------------------

    def at(self, p):
        return self.cam.project(np.asarray(p), self.w, self.h)[:, :2]

    def px(self, e):
        """Raio de um átomo na tela."""
        if isinstance(e, tuple):
            return 3.5 * self.s
        c = self.frame.coords[e]
        a = self.at([c, c + self.cam.matrix[0]])
        return float(np.linalg.norm(a[1] - a[0]) * self.radii[e])

    def joined(self, a, b):
        return not isinstance(a, tuple) and not isinstance(b, tuple) and (min(a, b), max(a, b)) in self.linked

    # Traços -----------------------------------------------------------------------------------------

    def pen(self, width=1.0, dash=False, alpha=255, color=None):
        c = QColor(color or self.ink)
        c.setAlpha(alpha)
        p = QPen(c, self.look.width * width * self.s, Qt.SolidLine, Qt.FlatCap if dash else Qt.RoundCap, Qt.RoundJoin)
        if dash:
            p.setDashPattern([3.4, 2.6])
        return p

    def path(self, points, **k):
        """Traço com contorno da cor do fundo: continua visível sobre átomos e superfícies."""
        poly = QPolygonF([QPointF(*p[:2]) for p in points])
        self.q.setBrush(Qt.NoBrush)
        halo = QColor(self.back)
        halo.setAlpha(170)
        self.q.setPen(QPen(halo, (self.look.width * k.get("width", 1.0) + 2.4) * self.s, Qt.SolidLine, Qt.FlatCap, Qt.RoundJoin))
        self.q.drawPolyline(poly)
        self.q.setPen(self.pen(**k))
        self.q.drawPolyline(poly)

    def arrow(self, tip, way, size=8.0):
        """Ponta de seta cheia em ``tip``, apontando no sentido ``way``."""
        d = _unit(np.asarray(way[:2], float))
        n, s = np.array([-d[1], d[0]]), size * self.s
        a = np.asarray(tip[:2])
        self.q.setPen(Qt.NoPen)
        self.q.setBrush(self.ink)
        self.q.drawPolygon(QPolygonF([QPointF(*a), QPointF(*(a - d * s + n * s * 0.36)), QPointF(*(a - d * s * 0.74)), QPointF(*(a - d * s - n * s * 0.36))]))

    def fan(self, center, rim):
        if not self.look.fill:
            return
        c = QColor(self.ink)
        c.setAlpha(46)
        self.q.setPen(Qt.NoPen)
        self.q.setBrush(c)
        self.q.drawPolygon(QPolygonF([QPointF(*p[:2]) for p in (center, *rim)]))

    def dashed(self, a, b, ea, eb):
        """Reta tracejada entre as superfícies de dois átomos sem ligação."""
        d = b - a
        size = np.linalg.norm(d)
        ra, rb = self.px(ea), self.px(eb)
        if size > ra + rb + 4 * self.s:
            a, b = a + d / size * ra, b - d / size * rb
        self.path([a, b], dash=True)

    # Medidas ----------------------------------------------------------------------------------------

    def draw(self, k, ids, option=None, ghost=False):
        o = option or {}
        keep = self.ink, self.look.width
        if o.get("color"):
            self.ink = QColor(o["color"])
        self.q.save()
        if ghost:
            self.q.setOpacity(0.62)
        if k is not None and k == self.chosen:
            self.look.width = keep[1] * 1.7
        x = [spot(self.frame.coords, e) for e in ids]
        p = self.at(x)
        for e, c in zip(ids, p):
            if isinstance(e, tuple):
                self.q.setPen(self.pen(0.9))
                self.q.setBrush(self.back)
                self.q.drawEllipse(QPointF(*c), 3.5 * self.s, 3.5 * self.s)
        anchor, way = {2: self._distance, 3: self._angle, 4: self._dihedral}[len(ids)](ids, x, p)
        self.look.width = keep[1]
        self._label(k, text_of(self.frame, ids, self.look), anchor, way, o)
        self.q.restore()
        self.ink = keep[0]

    def _distance(self, ids, x, p):
        a, b = p
        d = b - a
        size = float(np.linalg.norm(d))
        if size < 2:
            return a, np.array([0.0, -1.0])
        u = d / size
        n = np.array([-u[1], u[0]])
        if not self.joined(*ids):
            self.dashed(a, b, *ids)
            return self._clear_spot(a, b, ids), np.zeros(2)
        # Átomos ligados: cota paralela à ligação, do lado com menos átomos.
        near = self.at(self.frame.coords) - (a + b) / 2
        r = near[np.linalg.norm(near, axis=1) < 1.6 * size] @ n
        side = -1.0 if (r > 1).sum() > (r < -1).sum() or (r > 1).sum() == (r < -1).sum() and n[1] > 0 else 1.0
        n = n * side
        off = max(self.px(e) for e in ids) + 11 * self.s
        s, e = a + n * off, b + n * off
        for q, r_ in ((a, self.px(ids[0])), (b, self.px(ids[1]))):
            self.path([q + n * (r_ + 2 * self.s), q + n * (off + 5 * self.s)], width=0.6)
        self.path([s, e], width=0.85)
        self.arrow(s, -u)
        self.arrow(e, u)
        return (s + e) / 2, n

    def _clear_spot(self, a, b, ids):
        """Ponto da reta mais próximo do meio em que a etiqueta não cobre outro átomo."""
        others = [i for i in range(len(self.frame.numbers)) if i not in ids]
        if not others or len(others) > 2000:
            return (a + b) / 2
        c = self.at(self.frame.coords[others])
        r = np.array([self.px(i) for i in others]) if len(others) < 200 else self.px(others[0])
        half = np.array([self.fm.horizontalAdvance("0,000 Å") / 2 + 6 * self.s, self.fm.height() / 2 + 2 * self.s])
        best = None
        for t in (0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74):
            q = a + (b - a) * t
            gap = np.maximum(np.abs(c - q) - half, 0)
            hit = float(np.maximum(0, r - np.hypot(gap[:, 0], gap[:, 1])).sum())
            if best is None or hit < best[0] - 0.5:
                best = hit, q
            if not hit:
                break
        return best[1]

    def _angle(self, ids, x, p):
        for i in (0, 2):
            if not self.joined(ids[1], ids[i]):
                self.dashed(p[1], p[i], ids[1], ids[i])
        u, v = x[0] - x[1], x[2] - x[1]
        r = float(np.clip(0.52 * min(np.linalg.norm(u), np.linalg.norm(v)), 0.35, 1.1))
        u, v = _unit(u), _unit(v)
        om = float(np.arccos(np.clip(u @ v, -1, 1)))
        if np.sin(om) < 1e-3:
            return p[1], np.array([0.0, -1.0])
        t = np.linspace(0, 1, 40)[:, None]
        rim = self.at(x[1] + r * (np.sin((1 - t) * om) * u + np.sin(t * om) * v) / np.sin(om))
        self.fan(p[1], rim)
        self.path(rim)
        m = rim[20]
        return m, _unit(m - p[1])

    def _dihedral(self, ids, x, p):
        for i in range(3):
            if not self.joined(ids[i], ids[i + 1]):
                self.dashed(p[i], p[i + 1], ids[i], ids[i + 1])
        axis = _unit(x[2] - x[1])
        c = (x[1] + x[2]) / 2
        u, v = x[0] - x[1], x[3] - x[2]
        u, v = u - (u @ axis) * axis, v - (v @ axis) * axis
        r = float(np.clip(0.75 * min(np.linalg.norm(u), np.linalg.norm(v)), 0.45, 1.1))
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-3:
            return self.at(c)[0], np.array([0.0, -1.0])
        u, v = _unit(u), _unit(v)
        w = np.cross(axis, u)
        om = float(np.arctan2(v @ w, v @ u))
        t = np.linspace(0, om, 48)[:, None]
        rim = self.at(c + r * (np.cos(t) * u + np.sin(t) * w))
        o = self.at(c)[0]
        self.fan(o, rim)
        self.path([o, rim[0]], width=0.7)
        self.path([o, rim[-1]], width=0.7)
        self.path(rim)
        if abs(om) > 0.2:
            back = next((q for q in rim[::-1] if np.linalg.norm(q - rim[-1]) > 6 * self.s), rim[-2])
            self.arrow(rim[-1], rim[-1] - back)
        m = rim[24]
        d = _unit(m - o)
        return m, d if np.linalg.norm(d) > 0 else np.array([0.0, -1.0])

    # Etiqueta ---------------------------------------------------------------------------------------

    def _label(self, k, text, anchor, way, o):
        pad, s = 5.5 * self.s, self.s
        w, h = self.fm.horizontalAdvance(text) + 2 * pad, self.fm.height() + 2.5 * s
        if "at" in o:                               # posição escolhida com o mouse, em frações da altura da imagem
            c = np.asarray(anchor) + np.asarray(o["at"]) * self.h
        else:
            reach = abs(way[0]) * w / 2 + abs(way[1]) * h / 2 + (4 * s if np.any(way) else 0)
            c = np.asarray(anchor) + np.asarray(way) * reach
            side = np.array([-way[1], way[0]]) if np.any(way) else _unit(np.array([0.0, -1.0]))
            for step in (0, 1, -1, 2, -2, 3, -3):
                q = c + side * step * (h + 3 * s) + np.asarray(way) * abs(step) * 4 * s
                r = QRectF(q[0] - w / 2, q[1] - h / 2, w, h)
                if not any(r.intersects(b) for _, b in self.boxes):
                    c = q
                    break
        r = QRectF(c[0] - w / 2, c[1] - h / 2, w, h)
        gap = np.asarray(c) - np.asarray(anchor)
        if "at" in o and np.linalg.norm(gap) > h:       # linha de chamada
            self.q.setPen(self.pen(0.55, alpha=170))
            self.q.drawLine(QPointF(*anchor), QPointF(*c))
        self.boxes.append((k, r))
        chosen = k is not None and k == self.chosen
        if self.look.box or chosen:
            b = QColor(self.ink) if chosen else QColor(self.back)
            b.setAlpha(255 if chosen else 236)
            self.q.setBrush(b)
            self.q.setPen(self.pen(0.65, alpha=255 if chosen else 150))
            self.q.drawRoundedRect(r, 4 * s, 4 * s)
            self.q.setFont(self.font)
            self.q.setPen(QColor("#ffffff") if chosen and self.ink.lightnessF() < 0.62 else QColor("#10141a") if chosen else self.ink)
            self.q.drawText(r, Qt.AlignCenter, text)
        else:
            from .overlay import _halo
            _halo(self.q, QPointF(r.left() + pad, c[1] + self.fm.capHeight() / 2), text, self.font, self.ink, self.back)

    # Elementos da ferramenta ------------------------------------------------------------------------

    def badge(self, e, text):
        """Número de ordem sobre um átomo já escolhido."""
        p, r = self.at([spot(self.frame.coords, e)])[0], self.px(e) + 4 * self.s
        self.q.setBrush(Qt.NoBrush)
        halo = QColor(self.back)
        halo.setAlpha(200)
        self.q.setPen(QPen(halo, 4 * self.s))
        self.q.drawEllipse(QPointF(*p), r, r)
        self.q.setPen(self.pen(1.2))
        self.q.drawEllipse(QPointF(*p), r, r)
        c = p + np.array([r, -r]) * 0.75
        self.q.setBrush(self.ink)
        self.q.setPen(QPen(self.back, 1.2 * self.s))
        self.q.drawEllipse(QPointF(*c), 8 * self.s, 8 * self.s)
        self.q.setPen(QColor("#ffffff") if self.ink.lightnessF() < 0.62 else QColor("#10141a"))
        self.q.setFont(self.font)
        self.q.drawText(QRectF(c[0] - 9, c[1] - 9, 18, 18), Qt.AlignCenter, text)


def hint(q, w, text, theme):
    """Faixa discreta no topo com o próximo passo da ferramenta."""
    from .overlay import _font
    f = _font(12.5)
    fm = QFontMetricsF(f)
    r = QRectF((w - fm.horizontalAdvance(text) - 26) / 2, 10, fm.horizontalAdvance(text) + 26, 27)
    b = QColor(theme.panel)
    b.setAlpha(240)
    q.setRenderHint(QPainter.Antialiasing)
    q.setBrush(b)
    q.setPen(QPen(QColor(theme.line), 1))
    q.drawRoundedRect(r, 6, 6)
    q.setFont(f)
    q.setPen(QColor(theme.text))
    q.drawText(r, Qt.AlignCenter, text)


def ring_marks(q, points, color, back):
    """Centros de anel que podem entrar em uma medida."""
    for p in points:
        path = QPainterPath()
        path.addEllipse(QPointF(*p[:2]), 5, 5)
        q.setPen(QPen(QColor(back), 4))
        q.drawPath(path)
        q.setPen(QPen(QColor(color), 1.5))
        q.setBrush(QColor(back))
        q.drawPath(path)
