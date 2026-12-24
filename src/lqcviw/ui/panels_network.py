"""Painel da rede reacional: rotas, passos, mínimos e selas, com a molécula, o gráfico de energia e o mapa no mesmo ponto."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QTableWidgetItem, QWidget

from ..core.units import HARTREE_KCAL, fmt, many
from ..io.adts_search import AXIS
from ..science import pathmap
from ..science.routes import QUANTITIES, SYMBOL, ends, finite, imaginary, ways
from . import theme, widgets as W
from .panels import Panel
from .pathmap import Curve
from .plot import Plot, Series

STATUS = {"certificado": ("good", Qt.SolidLine), "candidato": ("warn", Qt.DashLine), "inconclusivo": ("muted", Qt.DotLine), "rejeitado": ("bad", Qt.DotLine), "não informado": ("muted", Qt.SolidLine)}


class NetworkGraph(QWidget):
    """Grafo da rede reacional: mínimos em nós, selas nas arestas; o traço e o rótulo indicam o estado declarado."""
    node_picked, edge_picked = Signal(int), Signal(str)

    def __init__(self):
        super().__init__()
        self.net, self.route, self.sel = None, None, None
        self.setMinimumHeight(230)
        self.setMouseTracking(True)

    def set(self, net):
        import networkx as nx
        self.net, self.route, self.sel = net, None, None
        g = nx.Graph()
        g.add_nodes_from(range(len(net.nodes)))
        g.add_edges_from((e.a, e.b) for e in self._linked())
        ends = [i for i, n in enumerate(net.nodes) if n.role in ("reagente", "produto")]
        pos = {}
        if len(ends) >= 2:
            pos = {ends[0]: (-1.0, 0.0), ends[-1]: (1.0, 0.0)}
        p = nx.spring_layout(g, pos=pos or None, fixed=list(pos) or None, seed=3, iterations=200) if len(g) else {}
        x = np.array([p[i] for i in range(len(net.nodes))]) if p else np.zeros((0, 2))
        if len(x):
            x = (x - x.min(0)) / np.maximum(np.ptp(x, axis=0), 1e-6)
            if np.ptp(x[:, 1]) < 1e-3:
                x[:, 1] = 0.5
        self.x = x
        self.update()

    def _linked(self):
        """Selas com os dois mínimos conhecidos: só estas têm lugar no grafo."""
        n = len(self.net.nodes)
        return [e for e in [*self.net.edges, *self.net.candidates] if None not in (e.a, e.b) and max(e.a, e.b) < n]

    def _points(self):
        return self.x * [max(10, self.width() - 80), max(10, self.height() - 66)] + [40, 30] if len(self.x) else self.x

    def _edges(self):
        """[(aresta, ponto a, controle, ponto b)] com arestas paralelas afastadas."""
        p, count, out = self._points(), {}, []
        for e in self._linked():
            k = (min(e.a, e.b), max(e.a, e.b))
            q = count[k] = count.get(k, -1) + 1
            a, b = p[k[0]], p[k[1]]
            d = b - a
            n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) or 1)
            out.append((e, a, (a + b) / 2 + n * ((q + 1) // 2 * (1 if q % 2 else -1)) * 34, b))
        return out

    def paintEvent(self, _):
        with theme.painting(self) as q:
            self._paint(q)

    def _paint(self, q):
        c = theme.current
        q.setRenderHint(QPainter.Antialiasing)
        q.fillRect(self.rect(), QColor(c.canvas))
        if self.net is None:
            return
        f = QFont()
        f.setPixelSize(11)
        q.setFont(f)
        fm = QFontMetricsF(f)
        on = set() if self.route is None else {self.net.edges[k].id for k in self.route["edges"]}
        used = []
        for e, a, m, b in self._edges():
            col, dash = STATUS[e.status]
            q.setPen(QPen(QColor(getattr(c, col)), 4 if e.id == self.sel else 3 if e.id in on else 1.5, dash))
            q.drawLine(QPointF(*a), QPointF(*m))
            q.drawLine(QPointF(*m), QPointF(*b))
            if e.id == self.sel or any(e is o for o in self.net.edges):       # candidatos só mostram o nome quando selecionados
                w = fm.horizontalAdvance(e.id)
                r = QRectF(m[0] - w / 2, m[1] - 5 - fm.ascent(), w, fm.height())
                if e.id == self.sel or not any(r.intersects(v) for v in used):
                    used.append(r)
                    q.setPen(QColor(c.text))
                    q.drawText(r, Qt.AlignCenter, e.id)
        nodes = set() if self.route is None else set(self.route["nodes"])
        for i, (n, p) in enumerate(zip(self.net.nodes, self._points())):
            q.setPen(QPen(QColor(c.accent), 4 if self.sel == i else 3 if i in nodes else 1.5))
            q.setBrush(QColor(c.accent_soft if n.role != "intermediário" else c.panel))
            q.drawEllipse(QPointF(*p), 8, 8)
            t = n.label or n.id
            q.setPen(QColor(c.text))
            q.drawText(QPointF(p[0] - fm.horizontalAdvance(t) / 2, p[1] + 22), t)
        q.end()

    def mousePressEvent(self, e):
        if self.net is None or not len(self.x):
            return
        p = np.array([e.position().x(), e.position().y()])
        d = np.linalg.norm(self._points() - p, axis=1)
        if d.min() < 14:
            self.sel = int(d.argmin())
            self.node_picked.emit(self.sel)
        else:
            best = min(((min(np.linalg.norm(p - m), np.linalg.norm(p - (a + m) / 2), np.linalg.norm(p - (b + m) / 2)), ed) for ed, a, m, b in self._edges()), key=lambda t: t[0], default=(99, None))
            if best[0] < 22:
                self.sel = best[1].id
                self.edge_picked.emit(best[1].id)
        self.update()


class NetworkPanel(Panel):
    key, title = "network", "Caminhos e selas"

    def build(self, v):
        self._watched, self._busy = None, False
        self.paths, self.points, self.net, self.mapped = [], {}, None, False
        self.head = W.label("", "muted", True)
        self.routes = W.Table(["Rota", "Barreira", "Passa por", "Estado"], sort=False, tall=6, snug=True, shortest=92)
        self.routes.setToolTip("Clique em uma rota para percorrê-la. A caixa mostra ou esconde a curva no gráfico e no mapa. Barreira em kcal/mol")
        self.routes.picked.connect(lambda k: self._go(k))
        self.routes.itemChanged.connect(self._checked)
        self.quantity = W.combo(list(QUANTITIES.items()), lambda _: self._quantity())
        self.steps = W.Table(["Rota", "Passo", "Direta", "Inversa", "Topo"], sort=False, tall=8, snug=True)
        self.steps.setToolTip("Barreiras em kcal/mol. Direta: do mínimo anterior até a sela. Inversa: do mínimo seguinte até a sela. Topo: energia da sela a partir do reagente. Clique para ver a sela")
        self.steps.picked.connect(lambda i: self._go(*i))
        self.steps_box = W.group("Passos e barreiras (kcal/mol)", ("Energia", self.quantity), self.steps)
        self.table = W.Table(["Ponto", "Tipo", "ΔE", "ν imag.", "Estado"], tall=10, snug=True)
        self.table.setToolTip("ΔE em kcal/mol a partir do reagente; ν imaginária em cm⁻¹. Clique para ver o ponto; duplo clique abre os resultados dele")
        self.table.picked.connect(self._point)
        self.table.opened.connect(self._open)
        self.info = W.label("", None, True)
        self.open = W.button("Vibrações, cargas e orbitais", self._open, tip="Abre os resultados calculados deste ponto; para voltar, escolha os caminhos na árvore de documentos")
        self.branch = W.button("Abrir IRC da sela", self._branches, tip="Abre os dois sentidos do caminho que sai desta sela como um documento novo")
        self.arrows = W.check("Setas do movimento nas selas", True, lambda on: self.win.a_arrows.setChecked(on), "Mostra ou esconde as setas do modo imaginário quando a molécula está parada em uma sela")
        self.graph = NetworkGraph()
        self.graph.node_picked.connect(lambda i: self._point(self.net.nodes[i].id))
        self.graph.edge_picked.connect(self._point)
        self.graph_box = W.Section("Grafo da rede", self.graph, False)
        self.notes = W.label("", "muted", True)
        v.addWidget(W.column(self.head, self.routes, self.info, W.row(self.open, self.branch, None), self.arrows, self.steps_box,
                             W.group("Mínimos e selas", self.table), W.row(W.button("Exportar rotas (CSV)…", self._export), None), self.graph_box, self.notes))

    # Conteúdo -------------------------------------------------------------------------------------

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

    @property
    def state(self):
        return self.view.network_state

    def fill(self):
        net = self.calc.network if self.calc is not None else None
        if net is None:
            return
        self.net = net
        self.paths = ways(net)
        self.points = {q.id: q for q in [*net.nodes, *net.edges, *net.candidates]}
        self.arrows.setVisible(any(f.info.get("modo imaginário") is not None for f in self.view.frames))
        st, n = self.state, len(self.paths)
        st["on"] = [k for k in st["on"] if k < n] if "on" in st else [k for k, p in enumerate(self.paths) if p.main][:len(theme.current.series)]
        st["cur"] = min(st.get("cur", 0), max(0, n - 1))
        ref = next((q for q in net.nodes if q.role == "reagente"), net.nodes[0] if net.nodes else None)
        self.zero = None if ref is None else ref.energy
        self.head.setText(f"{many(sum(p.main for p in self.paths), 'rota')} entre reagente e produto, {many(len(net.nodes), 'mínimo')} e {many(len(net.edges) + len(net.candidates), 'sela')}. Busca: {net.status or 'situação não informada'}."
                          + (" A enumeração de rotas foi truncada pelo ADTS." if net.truncated else ""))
        self.routes.blockSignals(True)
        self.routes.fill([[self._tick(k, p), (p.barrier, 2), p.passes, p.state] for k, p in enumerate(self.paths)], list(range(n)))
        for k, p in enumerate(self.paths):
            self.routes.item(k, 2).setToolTip(p.passes)
        self.routes.blockSignals(False)
        rows, ids = [], []
        for q in self.points.values():
            saddle = q.id not in {m.id for m in net.nodes}
            nu = imaginary(q) if saddle else None
            cell = W.NumItem(None if nu is None else -abs(nu), 0, None if nu is None else f"{fmt(abs(nu), 0)}i")
            if nu is not None:
                W.mark(cell)
            rows.append([q.id if saddle or q.label in ("", q.id) else f"{q.label} ({q.id})", " ".join(["sela", *([" – ".join(ends(net, q))] if ends(net, q) else [])]) if saddle else q.role, (self._relative(q), 2), cell,
                         q.status if saddle else None])
            ids.append(q.id)
        self.table.fill(rows, ids)
        have = [k for k in QUANTITIES if any(k in q.thermo for q in self.points.values())]
        for k in range(self.quantity.count()):
            self.quantity.model().item(k).setEnabled(self.quantity.itemData(k) in ("E", *have))
        if self.quantity.currentData() not in ("E", *have):
            self.quantity.setCurrentIndex(0)
        self.quantity.setToolTip("" if len(have) > 1 else "Este arquivo só traz a energia eletrônica")
        self._fill_steps()
        self.graph.set(net)
        self.graph_box.setVisible(bool(net.edges or net.candidates))
        self.branch.setVisible(any(e.branches for e in [*net.edges, *net.candidates]))
        self.open.setVisible(any(q.calc is not None for q in self.points.values()))
        self.mapped = any(finite(p) for p in self.paths)
        self.notes.setText(" ".join([*net.notes, *([] if self.mapped or not self.paths else ["Este arquivo não traz as geometrias dos caminhos, então não há mapa 3D."]), "Certificada, candidata e inconclusiva são os estados declarados pelo ADTS: o LQCViw não os altera nem deduz conexões."]))
        if self.paths:
            self._go(st["cur"], st.get("index"), show=False)
        elif st.get("point") in self.points:
            self._point(st["point"])

    def _relative(self, q):
        return q.relative if q.relative is not None else None if None in (q.energy, self.zero) else (q.energy - self.zero) * HARTREE_KCAL

    def _tick(self, k, p):
        it = QTableWidgetItem(p.name)
        it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked if k in self.state["on"] else Qt.Unchecked)
        pix = QPixmap(14, 14)
        pix.fill(Qt.transparent)
        q = QPainter(pix)
        q.fillRect(0, 5, 14, 4, QColor(theme.current.series[p.slot % len(theme.current.series)]))
        q.end()
        icon = QIcon(pix)
        icon.addPixmap(pix, QIcon.Selected)         # sem isto a linha escolhida tingiria a cor da rota
        it.setIcon(icon)
        it.setSizeHint(QSize(self.fontMetrics().horizontalAdvance(p.name) + 66, 24))        # caixa, traço da cor e nome
        return it

    def _fill_steps(self):
        key, rows, ids = self.quantity.currentData() or "E", [], []
        for k, p in enumerate(self.paths):
            for s in p.steps(key):
                rows.append([p.name, f"{s['de']} → {s['ts']} → {s['para']}", (s["ida"], 2), (s["volta"], 2), (s["topo"], 2)])
                ids.append((k, p.where(s["ts"])))
        self.steps.fill(rows, ids)

    # Rota e ponto atuais --------------------------------------------------------------------------

    def _checked(self, it):
        if it.column() or self._busy:
            return
        k = it.data(Qt.UserRole)
        on = set(self.state["on"])
        on = on | {k} if it.checkState() == Qt.Checked else on - {k}
        self.state["on"] = sorted(on)
        self.refresh_plot(True)

    def _go(self, k, i=None, show=True):
        """Torna ``k`` a rota atual e leva a molécula ao ponto ``i`` dela."""
        p, st = self.paths[k], self.state
        st["cur"], st["index"], st["point"] = k, i or 0, None
        if k not in st["on"]:
            st["on"] = sorted([*st["on"], k])
            self._busy = True
            for r in range(self.routes.rowCount()):
                if self.routes.ident(r) == k:
                    self.routes.item(r, 0).setCheckState(Qt.Checked)
            self._busy = False
        self.routes.choose(k)
        self.graph.route = p.route
        self.graph.update()
        if p.frames:
            self.view.set_frames(p.frames, int(np.abs(np.array(p.at) - st["index"]).argmin()), self._describe(k))
        else:
            name = p.name_at(st["index"])
            self._stationary(self.points.get(p.ids.get(name)))
        self._follow()
        if show:
            self.view.show_model()
        self.refresh_plot(True)

    def _stationary(self, q):
        """Mostra um ponto que não está em nenhum caminho com geometrias."""
        fr = self.calc.frames
        if q is None or q.frame is None or not any(f is q.frame for f in fr):
            return
        self.view.set_frames(fr, next(k for k, f in enumerate(fr) if f is q.frame))

    def _moved(self, pos):
        """O navegador, o gráfico e o mapa apontam sempre para o mesmo ponto."""
        if self.view is not self._watched or self.view is None or self.net is None or self.calc is None or self.calc.network is not self.net or not self.paths:
            return
        p = self.paths[self.state["cur"]]
        if self.view.frames is p.frames and pos < len(p.at):
            self.state["index"], self.state["point"] = p.at[pos], None
        elif self.view.frames is self.calc.frames:
            q = next((q for q in self.points.values() if q.frame is self.view.frame), None)
            i = None if q is None else p.where_id(q.id)
            if i is not None:
                self.state["index"], self.state["point"] = i, None
            elif q is not None:
                self.state["point"] = q.id
        self._follow()

    def _follow(self):
        st = self.state
        if not self.paths:
            return
        p, i = self.paths[st["cur"]], st["index"]
        lone = self.points.get(st.get("point"))
        ident = None if lone is not None else (st["cur"], i)
        if self.win.active is self.view and self.view.panel == self.key:
            self.win.plot.select(ident)
            self.win.map.select(ident)
        name = p.name_at(i)
        q = lone or self.points.get(p.ids.get(name))
        self.shown = q
        t = self._text(q) if q is not None else p.tip(i).replace("\n", ". ") + "."
        self.info.setText(t + (f" {p.track.note}" if lone is None and p.track is not None and not p.track.complete else ""))
        self.open.setEnabled(q is not None and q.calc is not None)
        self.branch.setEnabled(bool(getattr(q, "branches", None)))
        self.table.choose(q.id if q is not None else None)
        self.graph.sel = None if q is None else q.id if hasattr(q, "branches") else next(k for k, n in enumerate(self.net.nodes) if n is q)
        self.graph.update()
        self.steps.choose((st["cur"], i))

    def _describe(self, k):
        p = self.paths[k]

        def text(pos):
            i = p.at[pos]
            name = p.name_at(i)
            return f"{p.name}{': ' + name if name else ''}   {i + 1} de {len(p.track.s)}   ΔE = {fmt(float(p.track.relative[i]), 2)} kcal/mol"
        return text

    def _text(self, q):
        e = self._relative(q)
        t = f"{q.id}, sela" if hasattr(q, "branches") else f"{q.label or q.id}, {q.role}"
        if hasattr(q, "branches"):
            link = ends(self.net, q)
            t += f" que liga {' e '.join(link)}" if link and q.status == "certificado" else " (este arquivo não informa a certificação)" if q.status == "não informado" else f" sem conexão certificada ({q.status})"
            if q.info.get("imagem de") is not None:
                t += f", equivalente por simetria à TS{q.info['imagem de']}"
            if imaginary(q) is not None:
                t += f", com frequência imaginária de {fmt(abs(imaginary(q)), 1)}i cm⁻¹"
        return t + "." + (f" ΔE = {fmt(e, 2)} kcal/mol a partir do reagente." if e is not None else "") + (f" E = {fmt(q.energy, 8)} Eh." if q.energy is not None else "")

    def _point(self, ident):
        """Vai ao ponto estacionário: na rota atual, em outra rota que passe por ele, no IRC da sela ou só na geometria dele."""
        q = self.points.get(ident)
        if q is None:
            return
        order = sorted(range(len(self.paths)), key=lambda k: (k != self.state["cur"], not self.paths[k].main, k))
        for k in order:
            i = self.paths[k].where_id(ident)
            if i is not None and self.paths[k].frames:
                self._go(k, i)
                return
        self.state["point"] = ident
        self._stationary(q)
        self.view.show_model()
        if self.paths:
            self._follow()
        else:
            self.shown = q
            self.info.setText(self._text(q))
            self.open.setEnabled(q.calc is not None)
            self.branch.setEnabled(bool(getattr(q, "branches", None)))
            self.table.choose(ident)

    def _open(self, ident=None):
        q = self.points.get(ident) if ident is not None else getattr(self, "shown", None)
        if q is None or q.calc is None:
            self.win.notify("Este arquivo não traz resultados separados para este ponto.")
            return
        self.view.panel = "vibrations" if q.calc.modes is not None else "summary"
        self.view.set_calc(q.calc)

    def _branches(self):
        e = getattr(self, "shown", None)
        if not getattr(e, "branches", None):
            self.win.notify("Escolha uma sela com caminhos de descida gravados.")
            return
        a = e.branches[0].frames
        b = e.branches[1].frames if len(e.branches) > 1 else []
        same = bool(b) and np.allclose(a[0].coords, e.frame.coords, atol=1e-3)         # os ramos do ADTS com PySCF começam na própria sela
        fr = [f.copy() for f in reversed(a[1:] if same else a)] + [e.frame.copy()] + [f.copy() for f in (b[1:] if same else b)]
        self.win.new_ensemble(fr, f"{e.id} (ramos)", self.calc, "irc", e.branches[0].note)

    # Mapa -----------------------------------------------------------------------------------------

    def chart3d(self, m):
        if self.calc is None or self.calc.network is None or self.calc.network is not self.net or not self.mapped:
            return False
        key = tuple(id(p.track) for p in self.paths)
        if getattr(m, "source", None) != key:       # o plano usa todos os caminhos: esconder uma rota não move as outras
            m.source, m.placed = key, pathmap.place([p.track for p in self.paths if p.track is not None])
            m.home()
        pos, share = m.placed
        it = iter(pos)
        where = {k: next(it) for k, p in enumerate(self.paths) if p.track is not None}
        text = (f"O piso mostra {fmt(100 * sum(share), 1 if 0.995 < sum(share) < 0.9995 else 0)}% da variação das distâncias entre os átomos. " if share else
                f"Posições no piso gravadas pelo ADTS{'' if self.net.shown is None else f', com {fmt(self.net.shown, 0)}% da variação de forma'}. " if any(p.track is not None and p.track.uv is not None for p in self.paths) else "")
        m.set([Curve(k, p.name, p.slot, where[k], p.track.relative, p.track.marks, [p.tip(i) for i in range(len(p.track.s))]) for k, p in enumerate(self.paths) if k in self.state["on"] and k in where],
              self.state["cur"], share, text + "Só há traço entre pontos calculados.")
        m.select(None if self.state.get("point") else (self.state["cur"], self.state["index"]))
        return True

    # Gráfico --------------------------------------------------------------------------------------

    def _quantity(self):
        self._fill_steps()
        self.refresh_plot()

    def plot(self):
        if self.calc is None or self.calc.network is None or not self.paths or self.calc.network is not self.net:
            return None
        key, st = self.quantity.currentData() or "E", self.state
        shown = [(k, self.paths[k]) for k in st["on"]]
        if key != "E" or not any(p.track is not None for _, p in shown):
            return self._levels(shown, key)
        ser = []
        for k, p in shown:
            t = p.track
            if t is None:
                continue
            main = k == st["cur"]
            ser.append(Series(t.s, t.relative, p.name, "line", p.slot, [(k, i) for i in range(len(t.s))], [p.tip(i) for i in range(len(t.s))], weight=1.7 if main else 1.0, faint=not main,
                              dots={i: "losango" if ts else "círculo" for i, _, ts in t.marks},
                              marks={i: f"{n} {fmt(float(t.relative[i]), 1)}" if ts else n for i, n, ts in t.marks if main or i}))
        return Plot("Energia ao longo das rotas", AXIS, "ΔE (kcal/mol)", ser, near=True)

    def _levels(self, shown, key):
        """Diagrama de níveis: para as grandezas que só existem nos pontos estacionários."""
        ser, links, n, said = [], [], 1, set()
        for k, p in shown:
            rows = p.levels(key)
            y = np.array([np.nan if v is None else v for _, v, _ in rows])
            if not np.isfinite(y).any():
                continue
            m, n = len(ser), max(n, len(rows))
            text = {i: f"{rows[i][0]} {fmt(float(v), 1)}" for i, v in enumerate(y) if np.isfinite(v)}
            text = {i: t for i, t in text.items() if (i, t) not in said}        # R e P são os mesmos em todas as rotas
            said |= set(text.items())
            ser.append(Series(np.arange(len(y), dtype=float), y, p.name, "levels", p.slot, [(k, p.where(a)) for a, *_ in rows], [f"{p.name}\n{a}: {fmt(float(v), 2)} kcal/mol" + (" (sela)" if s else "") for (a, _, s), v in zip(rows, y)],
                              width=0.24, marks=text))
            ok = [i for i in range(len(y)) if np.isfinite(y[i])]
            links += [(m, a, m, b, "") for a, b in zip(ok, ok[1:])]
        if not ser:
            return Plot(QUANTITIES[key], note="Nenhuma rota visível tem esta energia em todos os pontos")
        name = QUANTITIES[key] + (f" a {fmt(self.net.temperature, 2)} K" if key in "HG" and self.net.temperature else "")
        return Plot(name, "Passos da rota", f"Δ{SYMBOL[key]} (kcal/mol)", ser, xlim=(-0.5, n - 0.5), links=links, x_ticks=[])

    def refresh_plot(self, keep=False):
        super().refresh_plot(keep)
        if self.paths:
            self.win.plot.select(None if self.state.get("point") else (self.state["cur"], self.state["index"]))

    def picked(self, ident):
        self._go(*ident)

    def _export(self):
        from ..io.adts import export_routes
        p = self.win.save_name("Exportar rotas", "rotas.csv", "CSV (*.csv)")
        if p:
            export_routes(p, [(q.name, q.table()) for q in self.paths])
            self.win.notify(f"Rotas gravadas em {p}")
