"""Anotações 2D sobre a cena: rótulos, medidas, eixos, escala de cores. Usadas na tela e na exportação."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen

from ..core import elements as el
from ..core.geometry import measured_atoms
from ..core.units import fmt
from ..render import formula
from ..render.scene import aromatic_centers, element_palette

AXES = (((0.80, 0.16, 0.16), "x"), ((0.10, 0.56, 0.20), "y"), ((0.12, 0.33, 0.80), "z"))


def _font(px, bold=False):
    f = QFont("Inter")
    f.setStyleHint(QFont.SansSerif)
    f.setPixelSize(max(1, round(px)))
    if bold:
        f.setWeight(QFont.DemiBold)
    return f


def _halo(q, pos, text, font, color, back):
    """Texto com contorno da cor do fundo, legível sobre qualquer átomo."""
    path = QPainterPath()
    path.addText(pos, font, text)
    b = QColor(back)
    b.setAlpha(225)
    q.setPen(QPen(b, font.pixelSize() * 0.28, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    q.setBrush(Qt.NoBrush)
    q.drawPath(path)
    q.fillPath(path, color)


def label_text(kind, i, frame, extra):
    if kind == "elemento":
        return el.SYMBOLS[frame.numbers[i]]
    if kind == "número":
        return str(i + 1)
    if kind == "elemento e número":
        return f"{el.SYMBOLS[frame.numbers[i]]}{i + 1}"
    if kind == "propriedade" and extra is not None and i < len(extra) and np.isfinite(extra[i]):
        return f"{extra[i]:+.3f}".replace(".", ",").replace("-", "−")
    if kind == "resíduo":
        r = frame.info.get("resíduos")
        return f"{r[i][1]}{r[i][3]}" if r and r[i][0] == "CA" else ""
    return ""


def _group_size(q_font, parts):
    """Largura do rótulo e posição do centro do átomo principal, com os índices em corpo menor."""
    big, small = QFontMetricsF(q_font), QFontMetricsF(_font(q_font.pixelSize() * 0.7, True))
    x, spans = 0.0, []
    for t, n in parts:
        a = big.horizontalAdvance(t)
        b = small.horizontalAdvance(str(n)) if n > 1 else 0.0
        spans.append((x, a, b))
        x += a + b
    return x, spans


def _place(at, parts, others, font, fm, cap):
    """Posição de cada pedaço do rótulo (símbolo, quantidade, x, base) e a caixa do átomo principal.

    O resto do rótulo vai para a direita, a esquerda (HO–, O₂N–), abaixo ou acima: a primeira posição livre de ligações.
    """
    size = font.pixelSize()
    pad, a = 0.10 * size, fm.horizontalAdvance(parts[0][0])
    base = at[1] + cap / 2
    box = (at[0] - a / 2 - pad, at[1] - cap / 2 - pad, at[0] + a / 2 + pad, at[1] + cap / 2 + pad)
    main = [(*parts[0], at[0] - a / 2, base)]
    rest = parts[1:]
    if not rest:
        return main, box
    best = None
    for way, order, dy in (("right", rest, 0.0), ("left", rest[::-1], 0.0), ("down", rest, cap + 0.34 * size), ("up", rest, -cap - 0.34 * size)):
        total, spans = _group_size(font, order)
        x = at[0] + a / 2 if way == "right" else at[0] - a / 2 - total if way == "left" else at[0] - fm.horizontalAdvance(rest[0][0]) / 2
        r = (x, at[1] + dy - cap / 2, x + total, at[1] + dy + cap / 2)
        hits = 0
        for o in others:
            t = np.linspace(0, 1, 40)[:, None]
            q = at + (o - at) * t
            hits += int(((q[:, 0] > r[0] - pad) & (q[:, 0] < r[2] + pad) & (q[:, 1] > r[1] - pad) & (q[:, 1] < r[3] + pad)).sum())
        if best is None or hits < best[0]:
            best = hits, main + [(t, n, x + s[0], base + dy) for (t, n), s in zip(order, spans)]
        if not hits:
            break
    return best[1], box


def _clip(a, b, box):
    """Fração do segmento a→b em que ele sai do retângulo (x0, y0, x1, y1) que contém a."""
    d, t = b - a, 1.0
    for k in (0, 1):
        if abs(d[k]) > 1e-9:
            edge = box[k + 2] if d[k] > 0 else box[k]
            t = min(t, max(0.0, (edge - a[k]) / d[k]))
    return t


def draw_formula(q, w, h, cam, frame, bonds, st, style, reps, colors, scale=1.0):
    """Fórmula 2D: ligações em traço e símbolos sobre a projeção da câmera. ``reps``: modelo de cada átomo."""
    n = len(frame.numbers)
    visible = formula.shown_hydrogens(frame.numbers, bonds, style.hydrogens)
    labels, absorbed = formula.labels(frame.numbers, bonds, visible, style.formula_carbons, style.formula_groups)
    mine = np.array([r == "formula" for r in reps]) & visible
    if st.get("hidden") is not None:
        mine &= ~np.asarray(st["hidden"])
    mine[list(absorbed)] = False
    p = cam.project(frame.coords, w, h)
    unit = h / (2 * cam.scale)                       # pixels por ångström no plano do centro
    pen = float(np.clip(0.050 * unit, 1.0 * scale, 9 * scale))
    font = _font(np.clip(0.52 * unit, 7 * scale, 90 * scale), True)
    fm = QFontMetricsF(font)
    cap = fm.capHeight()
    back = style.background
    black = QColor("#f2f4f7" if sum(back) < 1.4 else "#111418")
    near = [[] for _ in range(n)]
    links = [b for b in bonds if b.kind in formula.LINKS and mine[b.a] and mine[b.b] and b.shift == (0, 0, 0)]
    for b in links:
        near[b.a].append(b.b)
        near[b.b].append(b.a)
    boxes, texts = {}, {}
    for i, parts in labels.items():
        if not mine[i]:
            continue
        texts[i], boxes[i] = _place(p[i, :2], parts, [p[k, :2] for k in near[i]], font, fm, cap)
    rings = aromatic_centers(bonds, frame.coords)
    ringp = {k: cam.project(c, w, h)[0, :2] for k, c in rings.items()}
    gap = max(0.17 * unit, 2.6 * pen)

    def line(a, b, dash=False):
        k = QPen(black, pen, Qt.SolidLine, Qt.FlatCap if dash else Qt.RoundCap)
        if dash:
            k.setDashPattern([3.2, 2.4])
        q.setPen(k)
        q.drawLine(QPointF(*a), QPointF(*b))
    q.save()
    q.setBrush(Qt.NoBrush)
    for b in sorted(links, key=lambda b: -(p[b.a, 2] + p[b.b, 2])):
        a, c = p[b.a, :2].copy(), p[b.b, :2].copy()
        d = c - a
        size = np.linalg.norm(d)
        if size < 1e-6:
            continue
        lo = _clip(a, c, boxes[b.a]) if b.a in boxes else 0.0
        hi = 1 - (_clip(c, a, boxes[b.b]) if b.b in boxes else 0.0)
        if lo >= hi:
            continue                                 # rótulos sobrepostos nesta orientação: não há traço visível
        nrm = np.array([-d[1], d[0]]) / size
        s, e = a + d * lo, a + d * hi
        if b.kind == "partial" or b.kind == "ionic" or b.kind == "aromatic" and (min(b.a, b.b), max(b.a, b.b)) not in ringp:
            line(s, e, True)
            continue
        if b.kind in ("coordination", "metallic") or b.kind != "aromatic" and b.order < 1.5:
            line(s, e)
            continue
        if b.kind != "aromatic" and b.order >= 2.5:
            for k in (-1, 0, 1):
                line(s + nrm * gap * k, e + nrm * gap * k)
            continue
        # Lado da segunda linha: dentro do anel, ou onde estão os outros vizinhos; ligação terminal é simétrica.
        if b.kind == "aromatic":
            side = float((ringp[min(b.a, b.b), max(b.a, b.b)] - a) @ nrm)
        else:
            others = [(p[j, :2] - a) @ nrm for i, o in ((b.a, b.b), (b.b, b.a)) for j in near[i] if j != o]
            end = len(near[b.a]) == 1 or len(near[b.b]) == 1
            side = 0.0 if end or not others else float(np.sum(others))
        if abs(side) < 0.12 * unit:
            for k in (-0.5, 0.5):
                line(s + nrm * gap * k, e + nrm * gap * k)
            continue
        v = nrm * gap * np.sign(side)
        cut = min(0.14 * size, 0.24 * unit) / size
        line(s, e)
        i0 = max(lo, cut) if b.a not in boxes else lo
        i1 = min(hi, 1 - cut) if b.b not in boxes else hi
        line(a + d * i0 + v, a + d * i1 + v, b.kind == "aromatic")
    q.setPen(Qt.NoPen)
    small = _font(font.pixelSize() * 0.7, True)
    for i in sorted(texts, key=lambda k: -p[k, 2]):
        path = QPainterPath()
        for t, k, x, base in texts[i]:
            path.addText(QPointF(x, base), font, t)
            if k > 1:
                path.addText(QPointF(x + fm.horizontalAdvance(t), base + 0.22 * font.pixelSize()), small, str(k))
        c = colors[i] if colors is not None else None
        tint = black if c is None else QColor.fromRgbF(*map(float, formula.ink(c, back)))
        q.fillPath(path, tint)
    q.restore()


def formula_colors(style, frame, colors, overrides):
    """Cor de cada rótulo da fórmula, ou None para tudo em preto."""
    if colors is None and not overrides.colors and not style.formula_color:
        return None
    if colors is not None:
        c = np.array(colors, float)
    elif style.formula_color:
        pal = element_palette(style.palette)
        for z, v in style.element_colors.items():
            pal[int(z)] = v
        c = pal[frame.numbers].astype(float)
    else:
        c = np.zeros((len(frame.numbers), 3))
    for i, v in overrides.colors.items():
        if i < len(c):
            c[i] = v
    return c


def draw(q, w, h, cam, frame, bonds, st, scale=1.0):
    """``st``: dicionário com labels, label_ids, label_size, values, measures, axes, colorbar, foreground, background, hidden.

    Retorna onde ficou a etiqueta de cada medida: [(índice, retângulo)].
    """
    q.setRenderHint(QPainter.Antialiasing)
    q.setRenderHint(QPainter.TextAntialiasing)
    fg, bg = QColor(st["foreground"]), QColor(st["background"])
    size = st.get("label_size", 12) * scale
    n = len(frame.numbers)
    if n:
        p = cam.project(frame.coords, w, h)
    kind = st.get("labels") or ""
    shift = st.get("label_shift", 0.0) * h / (2 * cam.scale)
    if kind and n:
        font = _font(size)
        fm = QFontMetricsF(font)
        ids = st.get("label_ids")
        ids = range(n) if ids is None else [i for i in ids if i < n]
        hidden = st.get("hidden")
        if len(ids) <= 3000:
            for i in sorted(ids, key=lambda k: -p[k, 2]):
                if hidden is not None and hidden[i] or not (0 <= p[i, 0] <= w and 0 <= p[i, 1] <= h):
                    continue
                t = label_text(kind, i, frame, st.get("values"))
                if t:
                    _halo(q, QPointF(p[i, 0] + shift - fm.horizontalAdvance(t) / 2, p[i, 1] - shift + fm.ascent() * 0.38), t, font, fg, bg)
    if st.get("bond_labels") and n:
        font = _font(size * 0.9)
        fm = QFontMetricsF(font)
        for a, b, t in st["bond_labels"]:
            if a < n and b < n:
                m = (p[a] + p[b]) / 2
                _halo(q, QPointF(m[0] - fm.horizontalAdvance(t) / 2, m[1] + fm.ascent() * 0.38), t, font, QColor("#8a4b00"), bg)
    boxes = []
    if st.get("measures") and n:
        from .measures import Look, Painter_
        m = Painter_(q, w, h, cam, frame, st["radii"], st["linked"], st.get("look") or Look(), st.get("accent", "#1d56a8"), bg, scale, st.get("measure_chosen"))
        for k, ids in enumerate(st["measures"]):
            if max(measured_atoms(ids)) < n:
                m.draw(k, ids, st["measure_options"].get(ids))
        boxes = m.boxes
    for pos, t, color in st.get("notes", ()):
        s = cam.project(np.asarray(pos), w, h)[0]
        _halo(q, QPointF(s[0] + 5 * scale, s[1] - 5 * scale), t, _font(size), QColor(color or st["foreground"]), bg)
    if frame.cell is not None and st.get("cell_labels", True) and st.get("show_cell", True):
        for v, t in zip(frame.cell, "abc"):
            s = cam.project(v * 1.04, w, h)[0]
            _halo(q, QPointF(s[0], s[1]), t, _font(size * 1.1, True), QColor(st["foreground"]), bg)
        s = cam.project(np.zeros(3), w, h)[0]
        _halo(q, QPointF(s[0] - 12 * scale, s[1] + 4 * scale), "0", _font(size), QColor(st["foreground"]), bg)
    if st.get("axes"):
        o, L = np.array([38 * scale, h - 38 * scale]), 24 * scale
        m = cam.matrix
        for k in sorted(range(3), key=lambda k: m[2, k]):
            d = np.array([m[0, k], -m[1, k]]) * L
            c = QColor.fromRgbF(*AXES[k][0])
            q.setPen(QPen(c, 2 * scale, Qt.SolidLine, Qt.RoundCap))
            q.drawLine(QPointF(*o), QPointF(*(o + d)))
            e = o + d * 1.32
            f = _font(11 * scale, True)
            q.setFont(f)
            g = QFontMetricsF(f)
            q.drawText(QPointF(e[0] - g.horizontalAdvance(AXES[k][1]) / 2, e[1] + g.ascent() * 0.36), AXES[k][1])
    bar = st.get("colorbar")
    if bar:
        stops, lo, hi, title = bar
        bw, bh = 12 * scale, min(170 * scale, h * 0.45)
        r = QRectF(w - bw - 58 * scale, h - bh - 26 * scale, bw, bh)
        g = QLinearGradient(r.bottomLeft(), r.topLeft())
        for k, c in enumerate(stops):
            g.setColorAt(k / (len(stops) - 1), QColor.fromRgbF(*c))
        q.fillRect(r, g)
        q.setPen(QPen(QColor(st["foreground"]), 0.8 * scale))
        q.drawRect(r)
        f = _font(11 * scale)
        q.setFont(f)
        g = QFontMetricsF(f)
        dig = max(0, 3 - int(np.floor(np.log10(max(abs(lo), abs(hi), 1e-9)))) - 1)
        for v, y in ((lo, r.bottom()), ((lo + hi) / 2, r.center().y()), (hi, r.top())):
            q.drawText(QPointF(r.right() + 5 * scale, y + g.ascent() * 0.36), fmt(v, min(5, dig)))
        q.drawText(QPointF(min(r.left(), w - g.horizontalAdvance(title) - 8 * scale), r.top() - 10 * scale), title)
    return boxes
