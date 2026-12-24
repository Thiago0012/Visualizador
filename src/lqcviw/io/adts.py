"""Contrato de integração com o ADTS (exploração adaptativa de rotas reacionais): a rede de rotas e o motor próprio antigo.

As saídas do ADTS integrado ao PySCF (.adts, .out e as rotas) ficam em ``adts_search`` e usam as mesmas classes.

Lê ``network.json`` (ou o diretório de resultados) do ADTS ≥ 0.25, esquema de exportação 1. O LQCViw não importa código
do ADTS: a fronteira são os arquivos. Coordenadas do JSON em bohr; elementos vêm dos XYZ exportados ao lado.

A classificação segue estritamente o que o ADTS declara:
  certificado   aresta com concordância de ramos verificada (``status`` iniciado por 'verified' ou 'certified')
  candidato     sela de índice 1 sem conectividade verificada
  inconclusivo  busca pendente, ramo não terminado ou classificação ausente
  rejeitado     estrutura examinada que não é sela de primeira ordem
"""
import csv
import json
from dataclasses import dataclass, field

import numpy as np

from ..core.model import OK, Calculation, Document, Frame, Path_, Property
from ..core.units import BOHR, HARTREE_KCAL

SCHEMA = 1


@dataclass
class Node:
    id: str
    energy: float | None
    frame: Frame | None
    label: str = ""
    role: str = "intermediário"     # reagente | produto | extremo | intermediário
    relative: float | None = None   # kcal/mol a partir do reagente, energia eletrônica
    thermo: dict = field(default_factory=dict)      # {"E", "E0", "H", "G"} em Eh, como gravados
    calc: object = None             # Calculation com os resultados deste ponto


@dataclass
class Edge:
    id: str
    a: int
    b: int
    energy: float | None
    frame: Frame | None
    status: str                     # certificado | candidato | inconclusivo | rejeitado | não informado
    declared: str = ""
    branches: list = field(default_factory=list)    # [Path_]
    info: dict = field(default_factory=dict)
    relative: float | None = None   # kcal/mol a partir do reagente
    thermo: dict = field(default_factory=dict)
    calc: object = None
    track: object = None            # Track do IRC desta sela, de um mínimo ao outro


@dataclass(eq=False)
class Track:
    """Caminho contínuo entre mínimos, só com pontos calculados. Uma geometria que o arquivo não traz é ``None`` em ``frames``."""
    id: str
    s: np.ndarray                   # distância ponderada pelas massas desde o início, u½·bohr
    relative: np.ndarray            # kcal/mol a partir do reagente
    frames: list
    marks: list                     # [(índice, nome, é sela)]
    energies: np.ndarray | None = None              # Eh
    steps: list = field(default_factory=list)       # [{"de", "ts", "para", "ida", "volta", "topo"}] em kcal/mol
    note: str = ""
    uv: np.ndarray | None = None    # posição no plano do mapa, quando o próprio arquivo a traz

    @property
    def barrier(self):
        return float(np.nanmax(self.relative) - self.relative[0])

    @property
    def complete(self):
        return all(f is not None for f in self.frames)


@dataclass
class Network:
    nodes: list
    edges: list
    routes: list                    # [{'id','nodes','edges','barrier','rank'}]
    candidates: list = field(default_factory=list)
    status: str = ""
    provenance: dict = field(default_factory=dict)
    truncated: bool = False
    notes: list = field(default_factory=list)       # observações do próprio ADTS sobre o resultado
    temperature: float | None = None                # K, das entalpias e energias livres em ``thermo``
    shown: float | None = None      # % da variação de forma no plano do mapa gravado no arquivo

    @property
    def tracks(self):
        """[(rota, Track)] das rotas que têm caminho contínuo."""
        return [(r, r["track"]) for r in self.routes if r.get("track") is not None]

    def profile(self, route):
        """Sequência [(rótulo, energia Eh, quadro, tipo)] de uma rota."""
        out = []
        for k, n in enumerate(route["nodes"]):
            node = self.nodes[n]
            out.append((node.label or node.id, node.energy, node.frame, "nó"))
            if k < len(route["edges"]):
                e = self.edges[route["edges"][k]]
                out.append((e.id, e.energy, e.frame, "sela"))
        return out


def looks_like(data):
    return isinstance(data, dict) and {"nodes", "edges", "pairs"} <= set(data)


def _status(text):
    t = (text or "").lower()
    if t.startswith(("verified", "certified")):
        return "certificado"
    if "not_index1" in t or "reject" in t:
        return "rejeitado"
    if "candidate" in t or "index1" in t or "not_verified" in t:
        return "candidato"
    return "inconclusivo"


def _elements(root, count):
    for f in [*sorted(root.rglob("geometry.xyz")), *sorted(root.rglob("final.xyz")), *sorted(root.glob("*.xyz")), *sorted(root.glob("*_caminhos/*.xyz")), *sorted(root.parent.glob("*.xyz"))]:
        L = f.read_text(encoding="utf-8", errors="replace").splitlines()
        if L and L[0].strip() == str(count):
            from .text import xyz_block
            z, _, _ = xyz_block(L, 2)
            if len(z) == count:
                return z, f.name
    return None, None


def read(path, progress):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not looks_like(data):
        raise ValueError("JSON sem a estrutura de rede do ADTS (nodes, edges, pairs)")
    version = data.get("schema_version", SCHEMA)
    if version > SCHEMA:
        raise ValueError(f"esquema ADTS {version} é mais novo que o suportado ({SCHEMA})")
    root = path.parent.parent if path.parent.name == "network" else path.parent
    n = len(data["nodes"][0]["x"]) if data["nodes"] else len(data["endpoints"][0]["x"])
    z, src = _elements(root, n)
    warnings = []
    if z is None:
        z = np.zeros(n, int)
        warnings.append("Nenhum XYZ exportado pelo ADTS foi encontrado ao lado da rede: os elementos são desconhecidos e aparecem como 'X'.")

    def frame(x, e, label):
        return Frame(z, np.asarray(x, float) * BOHR, energy=e, label=label)
    nodes = [Node(f"MIN_{i:03}", v.get("E"), frame(v["x"], v.get("E"), f"MIN_{i:03}")) for i, v in enumerate(data["nodes"])]
    ends = data.get("endpoints", [])
    for k, e in enumerate(ends):
        i = e.get("node")
        if i is not None and i < len(nodes):
            nodes[i].label = str(e.get("label", nodes[i].id))
            nodes[i].role = "reagente" if k == 0 else "produto" if k == len(ends) - 1 else "extremo"
    by_source, candidates = {}, []
    for pair in data["pairs"]:
        a, b = pair["endpoints"]
        for j, c in enumerate(pair.get("candidates", [])):
            kind = (c.get("classification") or {}).get("kind", "")
            st = "certificado" if c.get("verified") else "candidato" if kind == "index1" else "rejeitado" if kind else "inconclusivo"
            br = []
            for q, t in enumerate(c.get("branches", [])):
                fr = [frame(p["x"], p.get("E"), f"Ramo {q + 1}, ponto {m + 1}") for m, p in enumerate(t.get("path", []))]
                if fr:
                    br.append(Path_("irc", fr, np.arange(len(fr), dtype=float), "Ponto do ramo", np.array([p["E"] for p in t["path"]]),
                                    note=f"Ramo de descida nativo do ADTS ({t.get('status', 'sem estado')}); não é um IRC certificado."))
            edge = Edge(f"CAND_{a:03}_{b:03}_{j:03}", a, b, c.get("E"), frame(c["x"], c.get("E"), f"Candidato {a}–{b} #{j}"), st, kind, br,
                        {"frequências": (c.get("classification") or {}).get("freqs") or (c.get("classification") or {}).get("frequencies")})
            by_source[(a, b, j)] = edge
            candidates.append(edge)
    edges = []
    for i, v in enumerate(data["edges"]):
        s = by_source.get(tuple(v.get("source", ())))
        # 'nuclear_path_step_agreement': o ADTS só inclui na rede selas cujo candidato foi verificado nos dois sentidos.
        st = s.status if s and "agreement" in (v.get("status") or "") else _status(v.get("status"))
        edges.append(Edge(f"TS_{i:03}", *v["ends"], v.get("E"), frame(v["x"], v.get("E"), f"TS_{i:03}"), st,
                          v.get("status", ""), s.branches if s else [], dict(s.info) if s else {}))
        if s in candidates:
            candidates.remove(s)
    routes, truncated = [], False
    for r in data.get("rankings", []):
        truncated |= bool(r.get("truncated"))
        for rank, p in enumerate(r["paths"], 1):
            routes.append({"id": f"Rota {len(routes) + 1}", "nodes": p["nodes"], "edges": p["edges"], "barrier": p.get("barrier_kcal"), "rank": rank})
    man = root / "manifest.json"
    prov = {"arquivo": str(path), "esquema": version, "elementos de": src}
    if man.is_file():
        m = json.loads(man.read_text(encoding="utf-8"))
        prov.update(sessão=m.get("session"), estado=m.get("status"), arquivos=len(m.get("files", [])))
        prov["integridade"] = _verify(root, m)
    net = Network(nodes, edges, routes, candidates, str(data.get("status", "")), prov, truncated)
    c = Calculation("Rede reacional", "rede reacional", [*(x.frame for x in nodes), *(x.frame for x in edges)], line=1, network=net, status=OK)
    c.add("Estado da busca", net.status or None)
    c.add("Mínimos", len(nodes))
    c.add("Selas", len(edges))
    c.add("Rotas enumeradas", len(routes), note="enumeração truncada" if truncated else "")
    c.add("Proveniência", "; ".join(f"{k}: {v}" for k, v in prov.items() if v is not None))
    return Document(path, "ADTS", format="Rede ADTS", calculations=[c], warnings=warnings)


def _verify(root, manifest):
    import hashlib
    bad = 0
    for f in manifest.get("files", []):
        p = root / f["path"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
            bad += 1
    return "todos os arquivos conferem com o manifesto" if not bad else f"{bad} arquivo(s) ausentes ou alterados desde o manifesto"


def export_profile(path, net, route):
    rows = net.profile(route)
    ref = rows[0][1]
    with open(path, "w", newline="", encoding="utf-8") as st:
        w = csv.writer(st)
        w.writerow(["ponto", "tipo", "energia_Eh", "relativa_kcal_mol"])
        for label, e, _, kind in rows:
            w.writerow([label, kind, e, None if e is None else (e - ref) * HARTREE_KCAL])


def export_routes(path, routes):
    """``routes``: [(nome, [(ponto, nome, tipo, s, energia Eh, kcal/mol)])]. O que o arquivo de origem não traz fica em branco."""
    with open(path, "w", newline="", encoding="utf-8") as st:
        w = csv.writer(st)
        w.writerow(["rota", "ponto", "nome", "tipo", "s_u1/2_bohr", "energia_Eh", "relativa_a_R_kcal_mol"])
        for name, rows in routes:
            w.writerows([name, *r] for r in rows)


__all__ = ["Network", "Node", "Edge", "Track", "Property", "read", "export_profile", "export_routes"]
