"""Operações cristalográficas: supercélulas, dobra na célula, moléculas inteiras, planos e parâmetros."""
from dataclasses import replace
from itertools import product

import numpy as np

from ..core.elements import MASSES
from ..core.geometry import cell_parameters, to_cartesian, to_fractional
from ..core.model import Bonds
from ..core.units import NA


def _need(frame):
    if frame.cell is None:
        raise ValueError("a estrutura não tem célula unitária")


def parameters(frame):
    _need(frame)
    a, b, c, al, be, ga = cell_parameters(frame.cell)
    v = abs(float(np.linalg.det(frame.cell)))
    return {"a": a, "b": b, "c": c, "α": al, "β": be, "γ": ga, "Volume": v, "Densidade": float(MASSES[frame.numbers].sum() / NA / (v * 1e-24))}


def wrap(frame):
    """Leva todos os átomos para a célula [0, 1)."""
    _need(frame)
    f = to_fractional(frame.coords, frame.cell)
    f -= np.where(frame.pbc, np.floor(f + 1e-9), 0)
    return frame.copy(coords=to_cartesian(f, frame.cell), bonds=None)


def supercell(frame, na=1, nb=1, nc=1):
    _need(frame)
    n = (int(na), int(nb), int(nc))
    if min(n) < 1:
        raise ValueError("as repetições devem ser inteiros positivos")
    if len(frame.numbers) * np.prod(n) > 2_000_000:
        raise ValueError("supercélula com mais de 2 milhões de átomos")
    s = np.array(list(product(*map(range, n)))) @ frame.cell
    coords = (frame.coords[None] + s[:, None]).reshape(-1, 3)
    info = {k: v for k, v in frame.info.items() if k not in ("resíduos", "secundária", "rótulos")}
    for k in ("U", "U_calc"):               # elipsoides térmicos: as cópias por translação têm os mesmos
        if k in info:
            info[k] = np.tile(np.asarray(info[k], float), (len(s), 1, 1))
    return frame.copy(numbers=np.tile(frame.numbers, len(s)), coords=coords, cell=frame.cell * np.array(n)[:, None], bonds=None, energy=None,
                      label=f"Supercélula {n[0]}×{n[1]}×{n[2]}", info=info)


def _centers(numbers):
    """Centros cuja esfera de coordenação é completada na exibição: metais (exceto alcalinos e alcalinoterrosos), Si, Al e P."""
    from ..core import elements as el
    ok = (el.METALS - el.ALKALI - el.ALKALINE_EARTH) | {13, 14, 15}
    return [i for i, z in enumerate(numbers) if int(z) in ok]


def boundary(frame, tol=0.02, bonds=None):
    """Repete átomos em faces, arestas e vértices para exibir a célula completa. É só visual: ver ``info['imagens']``.

    Com ``bonds`` (ligações periódicas da estrutura já dobrada na célula), acrescenta os ligantes externos que completam
    a esfera de coordenação de todos os centros exibidos, e anota em ``info['coordenação']`` o número de vizinhos no cristal.
    """
    _need(frame)
    w = wrap(frame)
    f = to_fractional(w.coords, w.cell)
    src, sh = [], []
    for i, p in enumerate(f):
        opts = [(0, 1) if q < tol and pb else (0, -1) if q > 1 - tol and pb else (0,) for q, pb in zip(p, w.pbc)]
        for s in product(*opts):
            if any(s):
                src.append(i)
                sh.append(s)
    n = len(w.numbers)
    info = dict(w.info)
    if bonds is not None:
        near = [[] for _ in range(n)]
        for b in bonds:
            if b.kind in ("covalent", "aromatic", "coordination"):
                near[b.a].append((b.b, np.array(b.shift)))
                near[b.b].append((b.a, -np.array(b.shift)))
        have = {(i, 0, 0, 0) for i in range(n)} | {(i, *map(int, s)) for i, s in zip(src, sh)}
        centers = set(_centers(w.numbers))
        for i, *t in sorted(have):
            for j, s in near[i] if i in centers else ():
                k = (j, *(int(x) for x in s + t))
                if k not in have:
                    have.add(k)
                    src.append(j)
                    sh.append(k[1:])
        info["coordenação"] = [len(near[i]) for i in [*range(n), *src]]
    if not src:
        return w
    coords = np.vstack([w.coords, (f[src] + np.array(sh)) @ w.cell])
    for k in ("U", "U_calc"):
        if k in info and len(info[k]) == n:
            info[k] = np.concatenate([np.asarray(info[k], float), np.asarray(info[k], float)[src]])
    return w.copy(numbers=np.concatenate([w.numbers, w.numbers[src]]), coords=coords, info={**info, "imagens": list(range(n)) + src, "deslocamentos": [(0, 0, 0)] * n + sh})


def image_bonds(bonds, shown):
    """Ligações do cristal entre os átomos exibidos por ``boundary``: as mesmas da análise periódica, sem nova percepção."""
    where = {(i, *map(int, s)): k for k, (i, s) in enumerate(zip(shown.info["imagens"], shown.info["deslocamentos"]))}
    out, seen = [], set()
    for (i, *s), k in where.items():
        for b in bonds:
            if b.a == i:
                q = where.get((b.b, *(int(x + y) for x, y in zip(s, b.shift))))
                if q is not None and q != k and (min(k, q), max(k, q)) not in seen:
                    seen.add((min(k, q), max(k, q)))
                    out.append(replace(b, a=k, b=q, shift=(0, 0, 0)))
    return out


def reshift(frame, bonds, reference):
    """As ligações percebidas em ``reference``, com a translação de célula certa para outro quadro da mesma trajetória: o átomo que
    atravessou a borda reaparece do outro lado, e a ligação deve cruzá-la em vez de atravessar a caixa."""
    if not bonds or frame is reference or reference.cell is None:
        return bonds
    bonds = bonds if isinstance(bonds, Bonds) else Bonds(bonds)
    a, b = bonds.data[0].T
    f, g = to_fractional(frame.coords, frame.cell), to_fractional(reference.coords, reference.cell)
    turn = np.rint((f[b] - f[a]) - (g[b] - g[a])).astype(int) * np.asarray(frame.pbc, int)
    return bonds.moved(np.flatnonzero(turn.any(1)), bonds.data[1] - turn)


def whole_molecules(frame, bonds):
    """Reconstrói moléculas cortadas pelas faces, seguindo as translações registradas nas ligações."""
    _need(frame)
    n = len(frame.numbers)
    adj = [[] for _ in range(n)]
    for b in bonds:
        if b.kind in ("hbond", "contact", "ionic"):
            continue
        s = np.array(b.shift)
        adj[b.a].append((b.b, s))
        adj[b.b].append((b.a, -s))
    shift = [None] * n
    infinite = False
    for r in range(n):
        if shift[r] is not None:
            continue
        shift[r] = np.zeros(3, int)
        stack = [r]
        while stack:
            i = stack.pop()
            for j, s in adj[i]:
                if shift[j] is None:
                    shift[j] = shift[i] + s
                    stack.append(j)
                elif (shift[j] != shift[i] + s).any():
                    infinite = True         # rede estendida: não há molécula finita
    out = frame.copy(coords=frame.coords + np.array(shift) @ frame.cell, bonds=None)
    out.info["rede estendida"] = infinite
    return out


def plane_normal(cell, hkl):
    """Normal unitária e distância interplanar d_hkl (Å)."""
    if not any(hkl):
        raise ValueError("os índices de Miller não podem ser todos nulos")
    g = np.linalg.inv(cell).T
    v = np.asarray(hkl, float) @ g
    n = np.linalg.norm(v)
    return v / n, float(1 / n)


def bragg_angle(cell, hkl, wavelength=1.5406):
    """2θ (graus) da reflexão hkl; None quando λ > 2d."""
    d = plane_normal(cell, hkl)[1]
    s = wavelength / (2 * d)
    return None if s > 1 else float(2 * np.degrees(np.arcsin(s)))
