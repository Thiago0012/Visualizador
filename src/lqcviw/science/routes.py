"""Rotas de uma rede reacional, prontas para tabelas e gráficos: passos, barreiras e a posição de cada ponto estacionário no caminho."""
from dataclasses import dataclass, field

import numpy as np

from ..core.units import HARTREE_KCAL, fmt

QUANTITIES = {"E": "Energia eletrônica", "E0": "Energia com ponto zero", "H": "Entalpia", "G": "Energia livre de Gibbs"}
SYMBOL = {"E": "E", "E0": "E₀", "H": "H", "G": "G"}


def value(q, key):
    """Energia ``key`` de um mínimo ou sela em Eh, ou None quando o arquivo não a traz."""
    v = q.thermo.get(key)
    return q.energy if v is None and key == "E" else v


def imaginary(saddle):
    """Frequência imaginária declarada para a sela (cm⁻¹, negativa), ou None."""
    v = saddle.info.get("frequência imaginária")
    if v is None:
        v = min((f for f in saddle.info.get("frequências") or [] if f is not None and f < 0), default=None)
    return None if v is None else -abs(float(v))


def ends(net, saddle):
    """Nomes dos mínimos que o arquivo associa à sela, do reagente para o produto."""
    k = [i for i in (saddle.a, saddle.b) if i is not None and i < len(net.nodes)]
    return [net.nodes[i].label or net.nodes[i].id for i in sorted(k, key=lambda i: ({"reagente": 0, "produto": 2}.get(net.nodes[i].role, 1), i))]


@dataclass(eq=False)
class Way:
    """Uma rota do reagente ao produto ou, com ``main`` falso, o IRC de uma sela que não está em nenhuma delas."""
    name: str
    slot: int
    main: bool
    nodes: list                     # mínimos, na ordem
    saddles: list
    track: object = None
    route: dict | None = None
    given: float | None = None      # barreira declarada pelo arquivo, kcal/mol
    zero: dict = field(default_factory=dict)        # energia do reagente em cada grandeza, Eh

    def __post_init__(self):
        self.names = {}
        t = self.track
        self.at = [i for i, f in enumerate(t.frames) if f is not None] if t is not None else []
        self.frames = [t.frames[i] for i in self.at]
        self.ids = {n.label or n.id: n.id for n in self.nodes} | {e.id: e.id for e in self.saddles}
        self.marks = {i: n for i, n, _ in t.marks} if t is not None else dict(enumerate(self._sequence()))
        self.tops = {i for i, _, ts in t.marks if ts} if t is not None else set(range(1, len(self.marks), 2))

    def _sequence(self):
        out = [self.nodes[0].label or self.nodes[0].id]
        for e, n in zip(self.saddles, self.nodes[1:]):
            out += [e.id, n.label or n.id]
        return out

    @property
    def passes(self):
        return " → ".join(self._sequence() if self.saddles else self.marks.values())

    @property
    def barrier(self):
        return self.given if self.given is not None else self.track.barrier if self.track is not None else None

    @property
    def state(self):
        s = [e.status for e in self.saddles]
        if not s or set(s) == {"não informado"}:
            return "não informado"
        n = s.count("certificado")
        return "certificada" if n == len(s) else f"{n} de {len(s)} selas certificadas" if len(s) > 1 else s[0]

    def name_at(self, i):
        return self.marks.get(i, "")

    def where(self, name):
        return next((i for i, n in self.marks.items() if n == name), None)

    def where_id(self, ident):
        return next((self.where(n) for n, k in self.ids.items() if k == ident), None)

    def relative(self, q, key):
        """kcal/mol a partir do reagente, ou None."""
        if key == "E" and q.relative is not None:
            return q.relative
        v, z = value(q, key), self.zero.get(key)
        return None if v is None or z is None else (v - z) * HARTREE_KCAL

    def levels(self, key="E"):
        """[(nome, kcal/mol a partir do reagente ou None, é sela)] dos pontos estacionários."""
        out = [(self.nodes[0].label or self.nodes[0].id, self.relative(self.nodes[0], key), False)]
        for e, n in zip(self.saddles, self.nodes[1:]):
            out += [(e.id, self.relative(e, key), True), (n.label or n.id, self.relative(n, key), False)]
        return out

    def steps(self, key="E"):
        """[{"de", "ts", "para", "ida", "volta", "topo"}] em kcal/mol; None no que faltar."""
        if key == "E" and self.track is not None and self.track.steps:
            return self.track.steps
        v = self.levels(key)
        minus = lambda a, b: None if None in (a, b) else a - b
        return [{"de": a[0], "ts": t[0], "para": b[0], "ida": minus(t[1], a[1]), "volta": minus(t[1], b[1]), "topo": t[1]} for a, t, b in zip(v[::2], v[1::2], v[2::2])]

    def tip(self, i):
        """Texto de um ponto do caminho."""
        n, t = self.name_at(i), self.track
        out = [f"{self.name}, ponto {i + 1} de {len(t.s) if t is not None else len(self.marks)}"]
        if n:
            out.append(n + (" (sela)" if i in self.tops else ""))
        if t is not None:
            out += [f"s = {fmt(float(t.s[i]), 3)} u½·bohr", f"ΔE = {fmt(float(t.relative[i]), 2)} kcal/mol"]
        return "\n".join(out)

    def table(self):
        """[(ponto, nome, tipo, s, energia Eh, kcal/mol)] para exportar; None no que o arquivo não traz."""
        kind = lambda i: ("sela" if i in self.tops else "mínimo") if i in self.marks else "ponto do IRC"
        t = self.track
        if t is not None:
            return [(i + 1, self.name_at(i), kind(i), float(t.s[i]), None if t.energies is None else float(t.energies[i]), float(t.relative[i])) for i in range(len(t.s))]
        q = {n.label or n.id: n.energy for n in self.nodes} | {e.id: e.energy for e in self.saddles}
        return [(i + 1, n, kind(i), None, q[n], r) for i, (n, r, _) in enumerate(self.levels())]


def ways(net):
    """Rotas da rede e, depois delas, os IRCs das selas que nenhuma rota usa. A posição na lista define a cor."""
    ref = next((n for n in net.nodes if n.role == "reagente"), net.nodes[0] if net.nodes else None)
    zero = {} if ref is None else {k: value(ref, k) for k in QUANTITIES}
    out = [Way(r["id"], k, True, [net.nodes[i] for i in r["nodes"]], [net.edges[i] for i in r["edges"]], r.get("track"), r, r.get("barrier"), zero) for k, r in enumerate(net.routes)]
    used = {i for r in net.routes for i in r["edges"]}
    for i, e in enumerate(net.edges):
        if i in used or e.track is None:
            continue
        names = [n for _, n, _ in e.track.marks]
        ends = [next(n for n in (net.nodes[e.a], net.nodes[e.b]) if (n.label or n.id) == t) for t in (names[0], names[-1])]
        t = e.track
        out.append(Way(f"IRC da {e.id}", len(out), False, ends, [e], t, None, None if e.relative is None or ends[0].relative is None else e.relative - ends[0].relative, zero))
    return out


def finite(way):
    """Se o caminho tem ao menos uma geometria e uma energia."""
    return bool(way.frames) and bool(np.isfinite(way.track.relative).any())
