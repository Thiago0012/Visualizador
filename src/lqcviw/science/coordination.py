"""Esfera de coordenação: volume enterrado e mapa estérico, índices τ, medida contínua de forma, ângulo de cone. Parâmetros Sterimol.

Volume enterrado: Falivene et al., Nat. Chem. 11, 872 (2019): esfera de 3,5 Å, raios de Bondi × 1,17, sem hidrogênios.
τ₅: Addison et al., Dalton Trans. 1349 (1984). τ₄: Yang et al., Dalton Trans. 955 (2007). τ₄′: Okuniewski et al., Polyhedron 90, 47 (2015).
Medida contínua de forma: Pinsky e Avnir, Inorg. Chem. 37, 5575 (1998). Cone de Tolman: Chem. Rev. 77, 313 (1977).
"""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from ..core import elements as el

_T = 1 / np.sqrt(3)
_P = np.sqrt(3) / 2
# Vértices unitários; o centro é acrescentado no cálculo.
SHAPES = {
    2: {"Linear": [[0, 0, 1], [0, 0, -1]]},
    3: {"Trigonal plana": [[1, 0, 0], [-0.5, _P, 0], [-0.5, -_P, 0]], "Em T": [[1, 0, 0], [-1, 0, 0], [0, 1, 0]]},
    4: {"Tetraédrica": [[_T, _T, _T], [-_T, -_T, _T], [-_T, _T, -_T], [_T, -_T, -_T]], "Quadrada plana": [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]},
    5: {"Bipirâmide trigonal": [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.5, _P, 0], [-0.5, -_P, 0]],
        "Pirâmide quadrada (octaedro sem um vértice)": [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]},
    6: {"Octaédrica": [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        "Prisma trigonal": [[np.cos(a) * np.sqrt(4 / 7), np.sin(a) * np.sqrt(4 / 7), h * np.sqrt(3 / 7)] for h in (1, -1) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]},
}


def shape_measure(vectors, ideal):
    """S(Q) de 0 (forma perfeita) a 100, com o átomo central incluído. ``vectors``: ligante − metal."""
    q = np.vstack([np.zeros(3), np.asarray(vectors, float)])
    p = np.vstack([np.zeros(3), np.asarray(ideal, float)])
    q, p = q - q.mean(0), p - p.mean(0)
    n = len(vectors)
    perms = np.array(list(permutations(range(1, n + 1))))
    perms = np.hstack([np.zeros((len(perms), 1), int), perms])
    h = np.einsum("nki,kj->nij", q[perms], p)
    u, s, vt = np.linalg.svd(h)
    # Reflexão permitida: poliedros quirais e suas imagens têm a mesma medida.
    best = s.sum(1).max()
    return float(100 * (1 - best ** 2 / ((q ** 2).sum() * (p ** 2).sum())))


@dataclass
class Sphere:
    center: int
    ligands: tuple
    distances: np.ndarray
    angles: list                # [(i, j, graus)], do maior para o menor
    tau4: float | None
    tau4p: float | None
    tau5: float | None
    sigma: float | None         # Σ|90 − φ| dos 12 ângulos cis, em graus
    shapes: dict                # nome → S(Q)


def sphere(frame, bonds, center):
    """Geometria em torno de um átomo, com os vizinhos ligados. Ligantes η são contados átomo a átomo."""
    ids = tuple(sorted({b.b if b.a == center else b.a for b in bonds if center in (b.a, b.b) and b.kind not in ("contact", "hbond")}))
    if len(ids) < 2:
        raise ValueError("este átomo tem menos de dois vizinhos ligados")
    v = frame.coords[list(ids)] - frame.coords[center]
    d = np.linalg.norm(v, axis=1)
    c = np.clip((v / d[:, None]) @ (v / d[:, None]).T, -1, 1)
    ang = sorted(((ids[i], ids[j], float(np.degrees(np.arccos(c[i, j])))) for i in range(len(ids)) for j in range(i)), key=lambda t: -t[2])
    t4 = t4p = t5 = sig = None
    if len(ids) == 4:
        b, a = ang[0][2], ang[1][2]
        t0 = np.degrees(np.arccos(-1 / 3))
        t4 = (360 - a - b) / (360 - 2 * t0)
        t4p = (b - a) / (360 - t0) + (180 - b) / (180 - t0)
    elif len(ids) == 5:
        t5 = (ang[0][2] - ang[1][2]) / 60
    elif len(ids) == 6:
        sig = float(sum(abs(90 - q[2]) for q in ang[3:]))
    shapes = {n: shape_measure(v, p) for n, p in SHAPES.get(len(ids), {}).items()}
    return Sphere(center, ids, d, ang, t4, t4p, t5, sig, shapes)


@dataclass
class Buried:
    percent: float              # % da esfera
    quadrants: tuple            # %, NE, NO, SO, SE do mapa
    x: np.ndarray
    y: np.ndarray
    height: np.ndarray          # Å acima do metal; NaN onde não há ligante
    axes: np.ndarray            # linhas: x, y, z do mapa no referencial da molécula
    radius: float


def buried_volume(frame, center, exclude=(), axis=None, inplane=None, radius=3.5, scale=1.17, step=0.10, hydrogens=False):
    """%V enterrado na esfera em torno de ``center`` e mapa estérico visto do lado oposto ao ligante.

    ``exclude``: outros átomos ignorados (demais ligantes). ``axis``: átomos cujo centro define −z, isto é, o ligante fica embaixo do metal
    e quem olha está em +z. ``inplane``: átomo que define o plano xz.
    """
    z, x = frame.numbers, frame.coords
    skip = {center, *exclude}
    keep = [i for i in range(len(z)) if i not in skip and (hydrogens or z[i] != 1)]
    if not keep:
        raise ValueError("não sobrou nenhum átomo do ligante para medir")
    o = x[center]
    ref = list(axis) if axis else keep
    n = x[ref].mean(0) - o
    if np.linalg.norm(n) < 1e-3:
        raise ValueError("os átomos escolhidos para o eixo estão centrados no próprio metal")
    ez = -n / np.linalg.norm(n)
    p = x[inplane] - o if inplane is not None else np.array([1.0, 0, 0])
    p = p - (p @ ez) * ez
    if np.linalg.norm(p) < 0.1:
        p = np.eye(3)[np.argmin(np.abs(ez))]
        p = p - (p @ ez) * ez
    ex = p / np.linalg.norm(p)
    frame_axes = np.array([ex, np.cross(ez, ex), ez])
    q = (x[keep] - o) @ frame_axes.T
    r = el.VDW[z[keep]] * scale
    near = np.linalg.norm(q, axis=1) < radius + r
    q, r = q[near], r[near]
    k = int(np.ceil(radius / step))
    g = (np.arange(-k, k) + 0.5) * step
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    inside = X ** 2 + Y ** 2 + Z ** 2 <= radius ** 2
    full = np.zeros_like(inside)
    for c, a in zip(q, r):
        full |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= a * a
    full &= inside
    quad = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        m = inside & (X * sx > 0) & (Y * sy > 0)
        quad.append(100 * float(full[m].sum() / m.sum()))
    # Altura analítica da superfície de cada coluna, cortada pela esfera.
    G = np.linspace(-radius, radius, 2 * k + 1)
    U, V = np.meshgrid(G, G, indexing="ij")
    top = np.full(U.shape, -np.inf)
    for c, a in zip(q, r):
        h = a * a - (U - c[0]) ** 2 - (V - c[1]) ** 2
        top = np.where(h >= 0, np.maximum(top, c[2] + np.sqrt(np.maximum(h, 0))), top)
    lid = np.sqrt(np.maximum(radius ** 2 - U ** 2 - V ** 2, 0))
    height = np.where((U ** 2 + V ** 2 <= radius ** 2) & (top > -lid), np.minimum(top, lid), np.nan)
    return Buried(100 * float(full.sum() / inside.sum()), tuple(quad), G, G, height, frame_axes, radius)


def cone_angle(frame, bonds, metal, donor, distance=2.28):
    """(ângulo de cone de Tolman em graus, [semiângulo de cada substituinte]) com M–doador fixo em ``distance`` Å e raios de Bondi."""
    x, z = frame.coords, frame.numbers
    u = x[donor] - x[metal]
    apex = x[donor] - u / np.linalg.norm(u) * distance
    axis = u / np.linalg.norm(u)
    nb = {}
    for b in bonds:
        if b.kind in ("covalent", "aromatic"):
            nb.setdefault(b.a, set()).add(b.b)
            nb.setdefault(b.b, set()).add(b.a)
    roots = [i for i in nb.get(donor, ()) if i != metal]
    if not roots:
        raise ValueError("o doador não tem substituintes")
    half = []
    for r in roots:
        seen, todo = {donor, metal, r}, [r]
        group = [r]
        while todo:
            for j in nb.get(todo.pop(), ()):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
                    group.append(j)
        v = x[group] - apex
        d = np.linalg.norm(v, axis=1)
        a = np.degrees(np.arccos(np.clip(v @ axis / d, -1, 1)) + np.arcsin(np.minimum(el.VDW[z[group]] / d, 1)))
        half.append(float(min(a.max(), 180)))
    return 2 / len(half) * sum(half), half


@dataclass
class Sterimol:
    length: float               # L, Å, com os 0,40 Å da definição original
    narrow: float               # B1
    wide: float                 # B5
    directions: tuple           # (para o fim de L, para B1, para B5): vetores unitários na molécula
    base: np.ndarray            # origem das medidas: o átomo de base


def sterimol(frame, base, first, group, hydrogen=1.10):
    """Parâmetros Sterimol do substituinte ``group``, ligado por ``first`` ao átomo ``base``, com os raios de Bondi.

    L é a extensão ao longo da ligação; B1 e B5, a menor e a maior largura perpendiculares a ela (Verloop et al., 1976).
    ``hydrogen``: raio do H; Bondi usou 1,20 Å, e a revisão de Mantina et al. (2009), adotada pelos programas atuais, 1,10 Å.
    """
    o = frame.coords[base]
    u = frame.coords[first] - o
    if np.linalg.norm(u) < 1e-3:
        raise ValueError("os dois átomos estão na mesma posição")
    u = u / np.linalg.norm(u)
    group = [i for i in group if i != base]
    q, r = frame.coords[group] - o, np.where(frame.numbers[group] == 1, hydrogen, el.VDW[frame.numbers[group]])
    e1 = np.eye(3)[np.argmin(np.abs(u))]
    e1 = e1 - (e1 @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    p = np.c_[q @ e1, q @ e2]
    ray = np.linalg.norm(p, axis=1) + r
    k = int(ray.argmax())
    support = lambda a: (np.outer(np.cos(a), p[:, 0]) + np.outer(np.sin(a), p[:, 1]) + r).max(1)
    a, step = np.linspace(0, 2 * np.pi, 721), np.pi / 360
    best = a[support(a).argmin()]
    for _ in range(4):              # a largura em função do ângulo é o máximo de cossenos: refina em torno do menor valor da malha
        w = best + np.linspace(-step, step, 41)
        best, step = w[support(w).argmin()], step / 20
    d5 = p[k] / np.linalg.norm(p[k]) if np.linalg.norm(p[k]) > 1e-6 else np.array([1.0, 0])
    return Sterimol(float((q @ u + r).max()) + 0.40, float(support(np.array([best]))[0]), float(ray[k]), (u, np.cos(best) * e1 + np.sin(best) * e2, d5[0] * e1 + d5[1] * e2), o)
