"""Percepção de ligações em camadas de evidência.

Precedência: correção do usuário > conectividade do arquivo > índices de Mayer/Wiberg > geometria.
A camada geométrica classifica o par pelo caráter químico dos átomos (covalente, coordenação, iônico,
metálico), aplica limites de coordenação e atribui ordens por emparelhamento de valências. Toda ligação
registra a origem. Ver docs/ciencia/ligacoes.md.
"""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from . import elements as el
from .geometry import angle
from .model import Bond

# Máximo de vizinhos covalentes; o excedente mais longo é rebaixado a contato.
_MAX_NEIGHBORS = {1: 1, 5: 4, 6: 4, 7: 4, 8: 3, 9: 1, 13: 6, 14: 6, 15: 6, 16: 6, 17: 4, 35: 5, 53: 7, 34: 6, 33: 6, 32: 6, 52: 6}
_TOL = 0.40


def _pair_class(a, b):
    ma, mb = a in el.METALS, b in el.METALS
    if not ma and not mb:
        return "covalent"
    if ma and mb:
        return "metallic"
    metal, other = (a, b) if ma else (b, a)
    if metal in el.ALKALI or metal in el.ALKALINE_EARTH:
        # Organolítios, Grignard e hidretos têm caráter covalente polar; com O, N e haletos o par é iônico.
        return "coordination" if other in (1, 5, 6, 14) and metal in (3, 4, 12) else "ionic"
    return "coordination"


def _cutoff_table(numbers):
    kinds = np.unique(numbers)
    table = np.zeros((119, 119))
    for a, b in product(kinds, kinds):
        s = el.COVALENT[a] + el.COVALENT[b]
        cls = _pair_class(int(a), int(b))
        if a == 0 or b == 0 or a in el.NOBLE and b in el.NOBLE:
            limit = 0.0
        elif cls == "covalent":
            limit = min(s + _TOL, 1.30 * s) if 1 not in (a, b) else s + 0.22
            if a == 1 and b == 1:
                limit = 0.90
        elif cls == "coordination":
            limit = s + (0.30 if 1 in (a, b) else 0.45)
        elif cls == "ionic":
            limit = s + (0.05 if 1 in (a, b) else 0.35)
        elif {int(a), int(b)} & (el.ALKALI | el.ALKALINE_EARTH):
            limit = 0.0         # cátions s próximos de outro metal não caracterizam ligação
        else:
            limit = 1.12 * s
        table[a, b] = limit
    return table


def _neighbors(numbers, coords, table, cancel=None):
    if len(numbers) < 2 or not table.any():
        return np.empty((0, 2), int), np.empty(0)
    pairs = cKDTree(coords).query_pairs(table.max(), output_type="ndarray")
    if cancel:
        cancel()
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    keep = (d <= table[numbers[pairs[:, 0]], numbers[pairs[:, 1]]]) & (d > 0.4)
    return pairs[keep], d[keep]


def _periodic_neighbors(frame, table):
    """Pares com translação de célula, sem duplicar i–j."""
    ranges = []
    cell, reach = frame.cell, table.max()
    inv = np.linalg.inv(cell)
    for k in range(3):
        height = 1 / np.linalg.norm(inv[:, k])
        ranges.append(range(-int(np.ceil(reach / height)), int(np.ceil(reach / height)) + 1) if frame.pbc[k] else (0,))
    # Átomos podem estar fora da célula: o deslocamento é relativo às coordenadas dadas.
    from .geometry import to_fractional
    base = np.floor(to_fractional(frame.coords, cell) + 1e-9) * np.asarray(frame.pbc)
    wrapped = frame.coords - base @ cell
    tree = cKDTree(wrapped)
    z = frame.numbers
    out, dist = [], []
    for s in product(*ranges):
        if s < (0, 0, 0):
            continue
        near = cKDTree(wrapped + np.asarray(s) @ cell).sparse_distance_matrix(tree, reach, output_type="ndarray")
        j, i, d = near["i"].astype(int), near["j"].astype(int), near["v"]
        keep = (d > 0.4) & (d <= table[z[i], z[j]]) & ((i < j) | (s != (0, 0, 0)))
        i, j, d = i[keep], j[keep], d[keep]
        order = np.lexsort((i, j))
        i, j = i[order], j[order]
        shift = (np.asarray(s) - base[j] + base[i]).astype(int)
        out += zip(i.tolist(), j.tolist(), map(tuple, shift.tolist()))
        dist.append(d[order])
    return out, np.concatenate(dist) if dist else np.array([])


def perceive(frame, *, charge=None, bond_orders=None, imaginary_mode=None, orders=True, cancel=None):
    """Lista de ``Bond`` para um quadro."""
    if frame.bonds is not None:
        return [Bond(**vars(b)) for b in frame.bonds]
    z, xyz = frame.numbers, frame.coords
    table = _cutoff_table(z)
    if frame.periodic:
        raw, dist = _periodic_neighbors(frame, table)
        pairs = [(i, j) for i, j, _ in raw]
        shifts = [s for _, _, s in raw]
    else:
        arr, dist = _neighbors(z, xyz, table, cancel)
        pairs = [(int(i), int(j)) for i, j in arr]
        shifts = [(0, 0, 0)] * len(pairs)
    bonds = [Bond(i, j, 1.0, _pair_class(int(z[i]), int(z[j])), shift=s) for (i, j), s in zip(pairs, shifts)]
    bonds = _prune(z, bonds, dist)
    electronic = _electronic(bond_orders, len(z))
    if electronic and not frame.periodic:
        bonds = _apply_indices(z, xyz, bonds, *electronic)
    elif orders and len(z) <= 5000:
        assign_orders(z, xyz, bonds, periodic=frame.periodic)
    if imaginary_mode is not None and not frame.periodic:
        _partial_bonds(z, xyz, bonds, np.asarray(imaginary_mode))
    return bonds


def _prune(z, bonds, dist):
    """Respeita a coordenação máxima dos não metais, removendo os pares relativamente mais longos."""
    near = {}
    ratio = [d / (el.COVALENT[z[b.a]] + el.COVALENT[z[b.b]]) for b, d in zip(bonds, dist)]
    for n, b in enumerate(bonds):
        near.setdefault(b.a, []).append(n)
        near.setdefault(b.b, []).append(n)
    drop = set()
    for i, items in near.items():
        zi = int(z[i])
        limit = _MAX_NEIGHBORS.get(zi)
        if limit is None or zi in el.METALS:
            continue
        cov = [n for n in items if bonds[n].kind == "covalent" and n not in drop]
        if zi == 1 and len(cov) > 1:
            # Hidrogênio em ponte entre dois boros (diborano) é uma ligação 3c–2e legítima.
            others = [z[bonds[n].b if bonds[n].a == i else bonds[n].a] for n in cov]
            limit = 2 if all(o in (5, 13) for o in others) else 1
        if len(cov) > limit:
            drop.update(sorted(cov, key=lambda n: ratio[n])[limit:])
    # Contato metal–metal por proximidade quando ambos partilham ligantes não é prova de ligação.
    ligands = {}
    for n, b in enumerate(bonds):
        if n not in drop and b.kind == "coordination":
            m, l = (b.a, b.b) if z[b.a] in el.METALS else (b.b, b.a)
            ligands.setdefault(m, set()).add(l)
    for n, b in enumerate(bonds):
        if b.kind == "metallic" and ligands.get(b.a, set()) & ligands.get(b.b, set()):
            b.kind, b.note = "contact", "contato metal–metal com ligante em ponte; ligação direta não demonstrada"
    return [b for n, b in enumerate(bonds) if n not in drop]


# Ordens de ligação ----------------------------------------------------------------------------------

def _capacity(zi, nb, z):
    """Ligações π que o átomo ainda comporta, dadas as ligações σ existentes."""
    s = len(nb)
    if zi == 6:
        return max(0, 4 - s)
    if zi == 7:
        if s == 3:      # N⁺ de nitro, N-óxido e iminio
            return 1 if any(z[j] == 8 for j in nb) else 0
        return max(0, 3 - s)
    if zi in (8,):
        return max(0, 2 - s)
    if zi in (16, 34, 52):
        return 1 if s == 1 else 0 if s == 2 else 1 if s == 3 else 2 if s == 4 else 0
    if zi in (15, 33):
        return max(0, 3 - s) if s < 3 else 1 if s == 4 else 0
    if zi in (5,):
        return 0
    if zi in (17, 35, 53) and s > 1:
        return {2: 1, 3: 2, 4: 3}.get(s, 0)
    if zi == 14:
        return 0
    return 0


def _small_rings(adj, sizes=(5, 6, 7)):
    rings, seen = [], set()
    for start in range(len(adj)):
        stack = [(start, (start,))]
        while stack:
            node, path = stack.pop()
            for nxt in adj[node]:
                if nxt == start and len(path) in sizes:
                    key = frozenset(path)
                    if key not in seen:
                        seen.add(key)
                        # Sem cordas: anéis fundidos não geram o contorno externo.
                        chords = sum(1 for p in path for q in adj[p] if q in key) // 2
                        if chords == len(path):
                            rings.append(path)
                elif nxt > start and nxt not in path and len(path) < max(sizes):
                    stack.append((nxt, path + (nxt,)))
    return rings


def _expected_single(a, b):
    return el.COVALENT[a] + el.COVALENT[b]


def assign_orders(z, xyz, bonds, periodic=False):
    """Ordens por emparelhamento máximo ponderado (Edmonds) entre átomos com valência π disponível.

    O peso favorece pares curtos em relação à soma dos raios. Anéis planares com 4n+2 elétrons π
    são marcados como aromáticos (ordem 1,5). Radicais e cargas não emparelhadas permanecem simples.
    """
    import networkx as nx

    n = len(z)
    cov = [b for b in bonds if b.kind == "covalent"]
    adj = [[] for _ in range(n)]
    for b in cov:
        b.order = 1.0
        adj[b.a].append(b.b)
        adj[b.b].append(b.a)
    if periodic:
        return
    cap = np.array([_capacity(int(z[i]), adj[i], z) if adj[i] else 0 for i in range(n)])
    # sp³ com hidrogênios ausentes (cristalografia): o ângulo e a distância impedem duplas espúrias.
    index = {(min(b.a, b.b), max(b.a, b.b)): b for b in cov}
    length = {k: np.linalg.norm(xyz[k[0]] - xyz[k[1]]) for k in index}
    allowed = {(6, 6): 1.455, (6, 7): 1.415, (6, 8): 1.33, (7, 7): 1.40, (7, 8): 1.36, (6, 16): 1.74, (6, 15): 1.76,
               (8, 16): 1.56, (8, 15): 1.60, (7, 16): 1.66, (7, 15): 1.62, (16, 16): 1.95, (15, 16): 2.02, (8, 17): 1.60,
               (8, 35): 1.75, (8, 53): 1.95, (8, 8): 1.33}
    for _ in range(2):
        g = nx.Graph()
        for (i, j), b in index.items():
            key = tuple(sorted((int(z[i]), int(z[j]))))
            if cap[i] > 0 and cap[j] > 0 and b.order < 3 and length[(i, j)] <= allowed.get(key, 0):
                if b.order == 2 and length[(i, j)] > {(6, 6): 1.29, (6, 7): 1.23, (6, 8): 1.17, (7, 7): 1.17}.get(key, 0):
                    continue
                g.add_edge(i, j, weight=10 + 20 * (_expected_single(*key) - length[(i, j)]))
        if not g.number_of_edges():
            break
        for comp in list(nx.connected_components(g)):
            for i, j in nx.max_weight_matching(g.subgraph(comp), maxcardinality=True):
                index[(min(i, j), max(i, j))].order += 1
                cap[i] -= 1
                cap[j] -= 1
    # S e P hipervalentes: completam duplas com oxigênios terminais.
    for i in range(n):
        while cap[i] > 0 and z[i] in (16, 15, 17, 35, 53, 34):
            ends = [j for j in adj[i] if z[j] in (8, 16) and len(adj[j]) == 1 and cap[j] > 0
                    and index[(min(i, j), max(i, j))].order == 1]
            if not ends:
                break
            j = min(ends, key=lambda q: length[(min(i, q), max(i, q))])
            index[(min(i, j), max(i, j))].order = 2.0
            cap[i] -= 1
            cap[j] -= 1
    hapto = {i for b in bonds if b.kind == "coordination" for i in (b.a, b.b) if z[i] == 6}
    _aromatic(z, xyz, index, adj, hapto)


def _aromatic(z, xyz, index, adj, hapto=()):
    order = {k: b.order for k, b in index.items()}

    def bo(i, j):
        return order[(min(i, j), max(i, j))]
    cand = [i for i in range(len(z)) if z[i] in (5, 6, 7, 8, 16, 34) and 2 <= len(adj[i]) <= 3]
    cs = set(cand)
    sub = [[j for j in adj[i] if j in cs] if i in cs else [] for i in range(len(z))]
    rings = []
    for ring in _small_rings(sub, (5, 6)):
        p = xyz[list(ring)]
        c = p - p.mean(0)
        if np.linalg.svd(c, compute_uv=False)[2] / np.sqrt(len(ring)) < 0.08:
            rings.append(ring)
    member = set().union(*[set(r) for r in rings]) if rings else set()
    for ring in rings:
        rs, electrons = set(ring), 0
        for i in ring:
            doubles = [j for j in adj[i] if bo(i, j) >= 2]
            if any(j in rs or j in member for j in doubles):
                electrons += 1
            elif doubles:                       # C=O exocíclico: orbital p vazio
                electrons += 0
            elif z[i] in (7, 8, 16, 34) or i in hapto:      # par livre, ou carbânion ligado a metal (ciclopentadienila)
                electrons += 2
            else:
                electrons = -99
        if electrons >= 6 and electrons % 4 == 2:
            for a, b in zip(ring, ring[1:] + ring[:1]):
                bond = index[(min(a, b), max(a, b))]
                bond.order, bond.kind = 1.5, "aromatic"


# Evidência eletrônica -------------------------------------------------------------------------------

def _electronic(bond_orders, n):
    for name in ("Mayer", "Wiberg"):
        prop = (bond_orders or {}).get(name)
        if prop is not None and prop.value and max(max(k) for k in prop.value) < n:
            return name, prop.value
    return None


def _apply_indices(z, xyz, bonds, name, values):
    geometric = {(min(b.a, b.b), max(b.a, b.b)): b for b in bonds}
    aromatic = {k: Bond(**vars(b)) for k, b in geometric.items()}
    assign_orders(z, xyz, list(aromatic.values()))
    out = []
    for (i, j), v in sorted(values.items()):
        key = (min(i, j), max(i, j))
        g = geometric.pop(key, None)
        cls = g.kind if g else _pair_class(int(z[key[0]]), int(z[key[1]]))
        if v < (0.20 if cls != "covalent" else 0.45):
            if g is None:
                continue
            kind = g.kind if g.kind != "covalent" else "partial"
            out.append(Bond(*key, 1.0, kind, name, f"{name} {v:.2f}"))
            continue
        if cls == "covalent":
            ar = aromatic.get(key)
            if ar is not None and ar.kind == "aromatic":
                out.append(Bond(*key, 1.5, "aromatic", name, f"{name} {v:.2f}"))
            else:
                ref = ar.order if ar is not None else 1.0
                # O índice é contínuo; o traço desenhado usa o inteiro mais próximo e guarda o valor.
                drawn = float(min(3, max(1, round(v))))
                drawn = ref if abs(v - ref) < 0.75 else drawn
                out.append(Bond(*key, drawn, "partial" if v < 0.7 and ref == 1 and z[key[0]] != 5 and z[key[1]] != 5
                                and 14 not in (z[key[0]], z[key[1]]) else "covalent", name, f"{name} {v:.2f}"))
        else:
            out.append(Bond(*key, 1.0, cls, name, f"{name} {v:.2f}"))
    for b in geometric.values():
        b.note = f"{name} não impresso (abaixo do limiar do programa)"
        out.append(b)
    return out


def _partial_bonds(z, xyz, bonds, mode):
    """Ligações em formação/quebra: pares alongados cuja distância varia fortemente no modo imaginário."""
    have = {(min(b.a, b.b), max(b.a, b.b)): b for b in bonds}
    disp = mode / (np.linalg.norm(mode) or 1)
    s = el.COVALENT[z]
    for i, j in cKDTree(xyz).query_pairs(3.2):
        d = np.linalg.norm(xyz[i] - xyz[j])
        ratio = d / (s[i] + s[j])
        key = (min(i, j), max(i, j))
        if not 1.10 <= ratio <= 1.75 or z[i] == z[j] == 1 and d > 1.3:
            continue
        rate = abs((disp[i] - disp[j]) @ (xyz[i] - xyz[j]) / d)
        if rate < 0.25:
            continue
        if key in have:
            have[key].kind, have[key].order = "partial", 1.0
            have[key].note = "varia no modo imaginário"
        else:
            bonds.append(Bond(*key, 1.0, "partial", "modo imaginário", "varia no modo imaginário"))


# Interações -----------------------------------------------------------------------------------------

def hydrogen_bonds(frame, bonds, max_ha=2.5, min_angle=120.0):
    """D–H···A com H···A ≤ 2,5 Å e ângulo ≥ 120° (IUPAC 2011; Steiner 2002); D e A em {N, O, F, S, Cl}."""
    z, xyz = frame.numbers, frame.coords
    donors = {}
    linked = set()
    for b in bonds:
        linked.add((b.a, b.b))
        linked.add((b.b, b.a))
        for h, d in ((b.a, b.b), (b.b, b.a)):
            if z[h] == 1 and z[d] in (7, 8, 9, 16) and b.kind != "hbond" and b.shift == (0, 0, 0):
                donors[h] = d
    acc = [i for i in range(len(z)) if z[i] in (7, 8, 9, 16, 17)]
    if not donors or not acc:
        return []
    tree, out = cKDTree(xyz[acc]), []
    for h, d in donors.items():
        for k in tree.query_ball_point(xyz[h], max_ha):
            a = acc[k]
            if a == d or (h, a) in linked or (a, d) in linked:
                continue
            if angle(xyz[d], xyz[h], xyz[a]) >= min_angle:
                dist = np.linalg.norm(xyz[h] - xyz[a])
                out.append(Bond(h, a, 0.0, "hbond", "geometria", f"H···A {dist:.2f} Å, {angle(xyz[d], xyz[h], xyz[a]):.0f}°"))
    return out


def contacts(frame, bonds, margin=0.0, limit=4000):
    """Contatos intermoleculares ou 1–5+ com distância menor que a soma dos raios de vdW."""
    z, xyz = frame.numbers, frame.coords
    n = len(z)
    if n < 2 or n > limit:
        return []
    adj = [set() for _ in range(n)]
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            adj[b.a].add(b.b)
            adj[b.b].add(b.a)
    near = []
    for i in range(n):
        shell, seen = {i}, {i}
        for _ in range(3):
            shell = {k for j in shell for k in adj[j]} - seen
            seen |= shell
        near.append(seen)
    out = []
    for i, j in cKDTree(xyz).query_pairs(2 * el.VDW[z].max() + margin):
        if j in near[i] or z[i] == 1 and z[j] == 1:
            continue
        d = np.linalg.norm(xyz[i] - xyz[j])
        if d < el.VDW[z[i]] + el.VDW[z[j]] + margin - 0.05:
            out.append(Bond(i, j, 0.0, "contact", "geometria", f"{d:.2f} Å < soma dos raios de vdW"))
    return out


def molecules(n, bonds):
    """Componentes conexas (listas de índices), ignorando contatos fracos."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            parent[find(b.a)] = find(b.b)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])
