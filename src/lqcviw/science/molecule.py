"""Propriedades da molécula isolada: inércia, dimensões, área e volume de van der Waals, simetria e padrão isotópico."""
from dataclasses import dataclass

import numpy as np

from ..core import elements as el

# Constantes CODATA 2018 (h e c exatas).
H = 6.62607015e-34
C_CM = 2.99792458e10
U = 1.66053906660e-27
ELECTRON = 5.48579909065e-4         # u
GHZ = H / (8 * np.pi ** 2 * U * 1e-20) / 1e9       # B = GHZ / I, com I em u·Å²


@dataclass
class Inertia:
    center: np.ndarray              # centro de massa, Å
    moments: np.ndarray             # Ia ≤ Ib ≤ Ic, u·Å²
    axes: np.ndarray                # linhas: eixos principais
    rotational: np.ndarray          # A ≥ B ≥ C, GHz; NaN quando o momento é nulo
    top: str


def inertia(frame, masses=None):
    """Momentos principais. Usa as massas dos isótopos mais abundantes, como na espectroscopia rotacional."""
    m = np.asarray(masses if masses is not None else el.ISOTOPE_MASSES[frame.numbers], float)
    c = m @ frame.coords / m.sum()
    x = frame.coords - c
    t = np.eye(3) * (m * (x ** 2).sum(1)).sum() - (x * m[:, None]).T @ x
    w, v = np.linalg.eigh(t)
    w = np.clip(w, 0, None)
    big = w[2]
    zero = w < max(1e-6, 1e-6 * big)
    b = np.where(zero, np.nan, GHZ / np.where(zero, 1, w))

    def same(a, d):
        return abs(a - d) <= 2e-3 * big
    if zero.all():
        top = "átomo"
    elif zero[0]:
        top = "linear"
    elif same(w[0], w[1]) and same(w[1], w[2]):
        top = "pião esférico"
    elif same(w[0], w[1]):
        top = "pião simétrico oblato"
    elif same(w[1], w[2]):
        top = "pião simétrico prolato"
    else:
        top = "pião assimétrico"
    return Inertia(c, w, v.T, b, top)


def dimensions(frame):
    """Comprimentos (Å) da caixa que contém as esferas de van der Waals, nos eixos principais da nuvem de átomos."""
    x = frame.coords - frame.coords.mean(0)
    v = np.linalg.svd(x, full_matrices=True)[2] if len(x) > 1 else np.eye(3)
    p, r = x @ v.T, el.VDW[frame.numbers][:, None]
    return np.sort((p + r).max(0) - (p - r).min(0))[::-1]


def surface(frame, probe=0.0, points=960):
    """Área (Å²) e volume (Å³) da união das esferas de van der Waals, aumentadas pelo raio da sonda.

    Pontos de Fibonacci em cada esfera (Shrake–Rupley); o volume vem do teorema da divergência nos pontos expostos.
    """
    from scipy.spatial import cKDTree
    k = np.arange(points) + 0.5
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / points
    s = np.sqrt(1 - z * z)
    unit = np.column_stack([np.cos(phi) * s, np.sin(phi) * s, z])
    x, r = frame.coords - frame.coords.mean(0), el.VDW[frame.numbers] + probe
    tree, top = cKDTree(x), r.max()
    area = volume = 0.0
    for i in range(len(x)):
        near = np.array([j for j in tree.query_ball_point(x[i], r[i] + top) if j != i], int)
        p = x[i] + unit * r[i]
        free = np.ones(points, bool)
        if len(near):
            d = ((p[:, None] - x[near]) ** 2).sum(2)
            free = (d >= r[near] ** 2).all(1)
        da = 4 * np.pi * r[i] ** 2 / points
        area += da * free.sum()
        volume += da * np.einsum("ij,ij->", p[free], unit[free]) / 3
    return float(area), float(volume)


# Simetria -------------------------------------------------------------------------------------------

def operations(frame, tolerance=0.05):
    """Operações de simetria da molécula: [(matriz ortogonal, permutação)] em torno do centro geométrico.

    A permutação p satisfaz x[p[i]] ≈ R·x[i]. Moléculas lineares têm infinitas operações e devolvem None.
    """
    from scipy.spatial import cKDTree
    z, x = frame.numbers, frame.coords - frame.coords.mean(0)
    n = len(z)
    r = np.linalg.norm(x, axis=1)
    if n < 2 or np.linalg.svd(x, compute_uv=False)[1] < tolerance:
        return None
    alike = [np.flatnonzero((z == z[i]) & (np.abs(r - r[i]) < 2 * tolerance)) for i in range(n)]
    off = [i for i in np.argsort([len(a) for a in alike], kind="stable") if r[i] > 4 * tolerance]
    a = off[0]
    # O segundo átomo de referência precisa fazer ângulo aberto com o primeiro para fixar a rotação.
    b = next((i for i in off if np.linalg.norm(np.cross(x[a], x[i])) > 0.3 * r[a] * r[i]), None)
    if b is None:
        b = max(off, key=lambda i: np.linalg.norm(np.cross(x[a], x[i])) / r[i])

    def basis(u, v, sign):
        e1 = u / np.linalg.norm(u)
        e3 = np.cross(u, v)
        e3 /= np.linalg.norm(e3)
        return np.array([e1, np.cross(e3, e1), sign * e3])
    ref, trees = basis(x[a], x[b], 1), {k: (np.flatnonzero(z == k), cKDTree(x[z == k])) for k in set(z.tolist())}
    found = {}
    for i in alike[a]:
        for j in alike[b]:
            if i == j or abs(x[i] @ x[j] - x[a] @ x[b]) > 4 * tolerance * max(r[a], r[b]) or np.linalg.norm(np.cross(x[i], x[j])) < 1e-6:
                continue
            for sign in (1, -1):
                rot = basis(x[i], x[j], sign).T @ ref
                for _ in range(2):                  # a segunda passagem usa a rotação ajustada por todos os átomos
                    y, perm, ok = x @ rot.T, np.zeros(n, int), True
                    for k, (ids, tree) in trees.items():
                        m = np.flatnonzero(z == k)
                        d, q = tree.query(y[m])
                        if d.max() > 3 * tolerance or len(set(q.tolist())) != len(q):
                            ok = False
                            break
                        perm[m] = ids[q]
                    if not ok:
                        break
                    u, _, vt = np.linalg.svd(x[perm].T @ x)
                    fix = np.diag([1, 1, sign * np.sign(np.linalg.det(u @ vt))])
                    rot = u @ fix @ vt
                if ok and np.linalg.norm(x @ rot.T - x[perm], axis=1).max() <= tolerance:
                    found.setdefault((sign, *perm.tolist()), (rot, perm))
    return list(found.values())


def point_group(ops):
    """Símbolo de Schoenflies a partir das operações: eixos próprios, reflexões, inversão e rotações impróprias."""
    if ops is None:
        return "linear"

    def order(rot, proper):
        t = np.clip((np.trace(rot) - (1 if proper else -1)) / 2, -1, 1)
        a = np.degrees(np.arccos(t))
        return 1 if a < 3 else min(range(2, 61), key=lambda k: (min(abs(a - 360 * q / k) for q in range(1, k)), k)) if a > 0 else 1

    def axis(rot, value):
        w, v = np.linalg.eig(rot)
        u = np.real(v[:, np.argmin(np.abs(w - value))])
        return u / np.linalg.norm(u)
    proper, mirrors, axes, inversion = [], [], [], False
    for rot, _ in ops:
        if np.linalg.det(rot) > 0:
            k = order(rot, True)
            proper.append(k)
            if k > 1:
                axes.append((k, axis(rot, 1)))
        else:
            t = np.trace(rot)
            if t < -2.9:
                inversion = True
            elif t > 0.9:
                mirrors.append(axis(rot, -1))
    size, rotations = len(ops), len(proper)
    if rotations == 1:
        return "Ci" if inversion else "Cs" if mirrors else "C1"
    top = max(k for k, _ in axes)
    many = {tuple(np.round(u * np.sign(u[np.argmax(np.abs(u))]), 1)) for k, u in axes if k == top} if top > 2 else set()
    if len(many) > 1:
        if rotations == 12:
            return "T" if size == 12 else "Th" if inversion else "Td"
        if rotations == 24:
            return "O" if size == 24 else "Oh"
        if rotations == 60:
            return "I" if size == 60 else "Ih"
    main = next(u for k, u in axes if k == top)
    if top == 2 and mirrors and rotations == 4 and size == 8 and not inversion:
        # D2d: o eixo principal é o contido nos dois planos diagonais.
        main = max((u for _, u in axes), key=lambda u: sum(abs(u @ m) < 0.1 for m in mirrors))
    horizontal = any(abs(m @ main) > 0.95 for m in mirrors)
    if rotations == top:
        if horizontal:
            return f"C{top}h"
        if len(mirrors) == top:
            return f"C{top}v"
        return f"S{2 * top}" if size == 2 * top else f"C{top}"
    if rotations == 2 * top:
        return f"D{top}h" if horizontal else f"D{top}d" if mirrors else f"D{top}"
    return f"ordem {size}"


def centrosymmetric(frame, tolerance=0.05):
    """Se a inversão pelo centro geométrico leva a molécula nela mesma; distingue D∞h de C∞v nas lineares."""
    x = frame.coords - frame.coords.mean(0)
    d = np.linalg.norm(x[:, None] + x, axis=2)
    d[frame.numbers[:, None] != frame.numbers] = np.inf
    return bool(d.min(1).max() < tolerance)


def symmetry_number(frame, tolerance=0.05):
    """Número de simetria rotacional σ: quantas rotações próprias levam a molécula nela mesma."""
    if len(frame.numbers) < 2:
        return 1
    ops = operations(frame, tolerance)
    if ops is None:
        return 2 if centrosymmetric(frame, tolerance) else 1
    return max(1, sum(np.linalg.det(rot) > 0 for rot, _ in ops))


def symmetrize(frame, tolerance=0.1):
    """Coordenadas com a simetria encontrada na tolerância imposta exatamente: (coordenadas, grupo, maior deslocamento em Å)."""
    ops = operations(frame, tolerance)
    if ops is None:
        raise ValueError("a molécula é linear dentro da tolerância; não há o que simetrizar")
    if len(ops) < 2:
        raise ValueError("nenhuma operação de simetria nesta tolerância")
    group = {tuple(p.tolist()) for _, p in ops}
    if any(tuple(p[q].tolist()) not in group for _, p in ops for _, q in ops):
        raise ValueError("as operações encontradas não formam um grupo; mude a tolerância")
    c = frame.coords.mean(0)
    x = frame.coords - c
    for _ in range(30):
        y = np.mean([x[p] @ rot for rot, p in ops], axis=0)
        done = np.abs(y - x).max() < 1e-12
        x = y
        new = []
        for rot, p in ops:
            u, _, vt = np.linalg.svd(x[p].T @ x)
            new.append((u @ np.diag([1, 1, np.sign(np.linalg.det(rot)) * np.sign(np.linalg.det(u @ vt))]) @ vt, p))
        ops = new
        if done:
            break
    return x + c, point_group(ops), float(np.linalg.norm(x + c - frame.coords, axis=1).max())


# Espectro de massas -----------------------------------------------------------------------------------

def isotope_pattern(counts, charge=0, merge=0.01, threshold=1e-4):
    """Padrão isotópico de uma composição {Z: n}: (m/z, intensidade relativa em %).

    Abundâncias e massas isotópicas do RDKit. Picos mais próximos que ``merge`` (u) são somados na massa média.
    """
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()

    def tidy(m, p):
        o = np.argsort(m)
        m, p = m[o], p[o]
        g = np.concatenate([[0], np.cumsum(np.diff(m) > 1e-5)])
        w = np.bincount(g, p)
        m = np.bincount(g, p * m) / np.where(w > 0, w, 1)
        keep = w > 1e-12 * w.max()
        return m[keep], w[keep]

    def mix(a, b):
        return tidy(np.add.outer(a[0], b[0]).ravel(), np.outer(a[1], b[1]).ravel())
    total = (np.zeros(1), np.ones(1))
    for z, n in counts.items():
        iso = [(pt.GetMassForIsotope(int(z), a), pt.GetAbundanceForIsotope(int(z), a)) for a in range(int(z), 3 * int(z) + 3)]
        iso = np.array([(m, p) for m, p in iso if p > 0 and m > 0])
        if not len(iso):
            raise ValueError(f"{el.SYMBOLS[z]} não tem abundância isotópica natural")
        base = (iso[:, 0], iso[:, 1] / iso[:, 1].sum())
        n = int(n)
        while n:
            if n & 1:
                total = mix(total, base)
            base, n = mix(base, base) if n > 1 else base, n >> 1
    m, p = total
    g = np.concatenate([[0], np.cumsum(np.diff(m) > merge)])
    w = np.bincount(g, p)
    m = np.bincount(g, p * m) / w
    keep = w >= threshold * w.max()
    m, w = m[keep], w[keep]
    return (m - charge * ELECTRON) / max(1, abs(charge)), 100 * w / w.max()


def dipole(calc):
    """Vetor dipolo em debye, do arquivo ou, na falta dele, da função de onda de uma espécie neutra. None quando não há."""
    from ..core.units import AU_DEBYE
    p = calc.props.get("Vetor dipolo")
    if p is not None:
        return np.asarray(p.value, float) * (1 if p.unit == "D" else AU_DEBYE)
    w = calc.wavefunction
    return np.asarray(w.dipole(), float) * AU_DEBYE if w is not None and not calc.charge else None
