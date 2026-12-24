"""Anéis e aromaticidade: HOMA e os pontos onde se calcula o NICS.

HOMA: T. M. Krygowski, J. Chem. Inf. Comput. Sci. 33, 70 (1993). 1 = aromático como o benzeno; 0 = sistema de Kekulé localizado.
NICS: P. v. R. Schleyer et al., J. Am. Chem. Soc. 118, 6317 (1996); NICS = −σ no centro do anel. NICS(1)zz: a 1 Å do plano, componente perpendicular.
"""
from dataclasses import dataclass

import numpy as np

# (Å⁻², Å) para cada par de elementos
HOMA = {(6, 6): (257.7, 1.388), (6, 7): (93.52, 1.334), (6, 8): (157.38, 1.265), (6, 15): (118.91, 1.698), (6, 16): (94.09, 1.677), (7, 7): (130.33, 1.309), (7, 8): (57.21, 1.248)}


@dataclass
class Ring:
    atoms: tuple                # em ordem ao longo do anel
    center: np.ndarray
    normal: np.ndarray
    planarity: float            # maior distância de um átomo ao plano médio, Å
    lengths: np.ndarray
    homa: float | None          # None quando falta parâmetro para alguma ligação
    alternation: float          # Å: diferença média entre ligações vizinhas


def rings(frame, bonds, largest=8):
    """Menores ciclos do grafo de ligações covalentes, até ``largest`` átomos."""
    import networkx as nx
    g = nx.Graph()
    z, x = frame.numbers, frame.coords
    g.add_edges_from((b.a, b.b) for b in bonds if b.kind in ("covalent", "aromatic"))
    out = []
    for ids in nx.minimum_cycle_basis(g) if g.number_of_edges() else []:
        if len(ids) > largest:
            continue
        path = [min(ids)]
        s = g.subgraph(ids)
        while len(path) < len(ids):
            path.append(min(k for k in s[path[-1]] if k not in path))
        p = x[path]
        c = p.mean(0)
        n = np.linalg.svd(p - c)[2][2]
        d = np.linalg.norm(p - np.roll(p, -1, 0), axis=1)
        par = [HOMA.get(tuple(sorted((int(z[a]), int(z[b]))))) for a, b in zip(path, path[1:] + path[:1])]
        homa = None if None in par else 1 - float(np.mean([a * (r - v) ** 2 for (a, r), v in zip(par, d)]))
        out.append(Ring(tuple(path), c, n, float(np.abs((p - c) @ n).max()), d, homa, float(np.abs(d - np.roll(d, -1)).mean())))
    return sorted(out, key=lambda r: (len(r.atoms), r.atoms))


def probes(rs):
    """Pontos do NICS(0) e do NICS(1) nos dois lados de cada anel, em Å: (anéis × 3, 3)."""
    return np.array([r.center + h * r.normal for r in rs for h in (0.0, 1.0, -1.0)]).reshape(-1, 3)


def nics(tensors, normals):
    """[(NICS(0), NICS(0)zz, NICS(1), NICS(1)zz)] em ppm, média dos dois lados do plano."""
    t = -np.asarray(tensors, float).reshape(-1, 3, 3, 3)
    iso = np.trace(t, axis1=2, axis2=3) / 3
    zz = np.einsum("ri,rkij,rj->rk", normals, t, normals)
    return [(float(a[0]), float(b[0]), float(a[1:].mean()), float(b[1:].mean())) for a, b in zip(iso, zz)]
