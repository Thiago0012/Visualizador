"""Cargas ajustadas ao potencial eletrostático (CHELPG, Merz–Kollman e RESP) e extremos do potencial na superfície molecular."""
from dataclasses import dataclass

import numpy as np

from ..core import elements as el
from ..core.model import Property
from ..core.units import BOHR
from . import fields

# Raios de Merz e Kollman (Å), J. Comput. Chem. 11, 431 (1990), como usados no AMBER; os demais são os de van der Waals.
MK = {1: 1.20, 2: 1.20, 3: 1.37, 4: 1.45, 5: 1.45, 6: 1.50, 7: 1.50, 8: 1.40, 9: 1.35, 10: 1.30, 11: 1.57, 12: 1.36, 13: 1.24, 14: 1.17, 15: 1.80, 16: 1.75, 17: 1.70, 35: 2.30}
SCHEMES = {"CHELPG": "CHELPG (grade cúbica)", "MK": "Merz–Kollman (camadas)", "RESP": "RESP em dois estágios (campos de força)"}


def sphere(n):
    """``n`` pontos quase uniformes na esfera unitária (espiral de Fibonacci)."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def shells(coords, numbers, density=5.0):
    """Pontos (Å) nas camadas de 1,4; 1,6; 1,8 e 2,0 raios. ``density`` em pontos por Å²."""
    r = np.array([MK.get(int(z), el.VDW[z]) for z in numbers])
    out = []
    for f in (1.4, 1.6, 1.8, 2.0):
        for i, x in enumerate(coords):
            p = x + f * r[i] * sphere(max(12, int(4 * np.pi * (f * r[i]) ** 2 * density)))
            d = np.linalg.norm(p[:, None] - coords, axis=2)
            out.append(p[(d >= f * r - 1e-6).all(1)])
    return np.vstack(out)


def cube(coords, numbers, step=0.30, margin=2.8):
    """Grade de Breneman e Wiberg, J. Comput. Chem. 11, 361 (1990): fora dos raios de van der Waals e a até 2,8 Å de algum átomo."""
    from scipy.spatial import cKDTree
    lo, hi = coords.min(0) - margin, coords.max(0) + margin
    n = np.ceil((hi - lo) / step).astype(int) + 1
    lo = (lo + hi - (n - 1) * step) / 2
    p = np.stack(np.meshgrid(*(lo[k] + step * np.arange(n[k]) for k in range(3)), indexing="ij"), -1).reshape(-1, 3)
    p = p[cKDTree(coords).query(p)[0] <= margin]
    keep = np.ones(len(p), bool)
    for x, z in zip(coords, numbers):
        keep &= np.linalg.norm(p - x, axis=1) >= el.VDW[z]
    return p[keep]


def solve(a, v, total, groups, fixed=None, weight=0.0, tight=0.1, restrained=()):
    """Mínimos quadrados com carga total imposta, átomos equivalentes e restrição hiperbólica (Bayly et al., J. Phys. Chem. 97, 10269, 1993)."""
    n = a.shape[1]
    fixed = fixed or {}
    free = [g for g in groups if g[0] not in fixed]
    if not free:
        return np.array([fixed[i] for i in range(n)])
    m = np.zeros((n, len(free)))
    for k, g in enumerate(free):
        m[list(g), k] = 1
    q0 = np.zeros(n)
    for i, q in fixed.items():
        q0[i] = q
    h, b = a.T @ a, a.T @ (v - a @ q0)
    heavy = np.zeros(n)
    heavy[list(restrained)] = weight
    c = m.sum(0)
    q = q0.copy()
    for _ in range(200):
        r = heavy / np.sqrt(q * q + tight * tight)
        k = m.T @ (h + np.diag(r)) @ m
        s = np.block([[k, c[:, None]], [c[None], np.zeros((1, 1))]])
        x = np.linalg.lstsq(s, np.r_[m.T @ b, total - q0.sum()], rcond=1e-10)[0][:-1]
        new = q0 + m @ x
        if np.abs(new - q).max() < 1e-7:
            return new
        q = new
        if not weight:
            return q
    return q


def alkyl(frame, bonds):
    """[(carbono, hidrogênios)] dos CH₂ e CH₃ sp³, reajustados no segundo estágio do RESP."""
    near = {i: [] for i in range(len(frame.numbers))}
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            near[b.a].append(b.b)
            near[b.b].append(b.a)
    z = frame.numbers
    return [(i, tuple(j for j in near[i] if z[j] == 1)) for i in near if z[i] == 6 and len(near[i]) == 4 and sum(z[j] == 1 for j in near[i]) >= 2]


def fit(wfn, scheme, charge, frame, bonds, progress=None, cancel=None):
    """Propriedade com as cargas (e) do esquema pedido. ``charge``: carga total do sistema."""
    x, z = frame.coords, frame.numbers
    p = cube(x, z) if scheme == "CHELPG" else shells(x, z)
    if len(p) < 3 * len(z):
        raise ValueError("pontos insuficientes em torno da molécula para o ajuste")
    v = np.empty(len(p))
    size = 4000
    for k in range(0, len(p), size):
        v[k:k + size] = fields.potential(wfn, p[k:k + size] / BOHR, cancel)
        if progress:
            progress(min(1.0, (k + size) / len(p)))
    a = BOHR / np.linalg.norm(p[:, None] - x, axis=2)
    single = [(i,) for i in range(len(z))]
    if scheme != "RESP":
        q = solve(a, v, charge, single)
    else:
        heavy = [i for i in range(len(z)) if z[i] != 1]
        q = solve(a, v, charge, single, None, 0.0005, 0.1, heavy)
        groups = alkyl(frame, bonds)
        moving = {i for c, h in groups for i in (c, *h)}
        if moving:
            q = solve(a, v, charge, [(c,) for c, _ in groups] + [h for _, h in groups] + [(i,) for i in range(len(z)) if i not in moving],
                      {i: q[i] for i in range(len(z)) if i not in moving}, 0.001, 0.1, [c for c, _ in groups])
    err = a @ q - v
    rms, rel = float(np.sqrt((err ** 2).mean())), float(np.sqrt((err ** 2).sum() / (v ** 2).sum()))
    mu = (q @ (x - el.MASSES[z] @ x / el.MASSES[z].sum())) / BOHR
    note = f"{len(p)} pontos; erro RMS {1000 * rms:.2f}·10⁻³ ua ({100 * rel:.1f}%); dipolo das cargas {np.linalg.norm(mu) * 2.541746:.3f} D".replace(".", ",")
    return Property(q, "e", None, "derivado", note)


# Potencial na superfície ------------------------------------------------------------------------------------------------

@dataclass
class SurfacePotential:
    mesh: tuple                 # vértices (Å), normais, faces
    values: np.ndarray          # Eh/e em cada vértice
    maxima: list                # [(posição Å, V em Eh/e, átomo mais próximo)], do maior para o menor
    minima: list
    stats: dict                 # Murray e Politzer


def refine_surface(wfn, x, level, steps=3):
    """Leva os vértices (Å) à isosuperfície exata da densidade, ao longo do gradiente."""
    for _ in range(steps):
        rho, g, _ = fields.density_derivatives(wfn, x / BOHR, hessian=False)
        # Newton em ln ρ, que é quase linear na cauda da densidade
        d = np.log(np.maximum(rho, 1e-12) / level) * rho / np.maximum((g ** 2).sum(1), 1e-16)
        x = x - np.clip(d, -0.3, 0.3)[:, None] * g * BOHR
    return x


def surface_potential(wfn, frame, level=0.001, progress=None, cancel=None):
    """Potencial na isosuperfície da densidade, com máximos (como o σ-hole), mínimos (pares isolados e nuvens π) e estatística."""
    step = 0.20 if len(frame.numbers) < 40 else 0.28
    vol = fields.compute(wfn, "densidade", None, step, 3.2, None if progress is None else lambda f: progress(0.35 * f), cancel)
    mesh = fields.isosurface(vol, level)
    if mesh is None:
        raise ValueError("a isosuperfície da densidade não cabe na grade")
    x = refine_surface(wfn, mesh[0].astype(float), level)
    v = np.empty(len(x))
    for k in range(0, len(x), 2000):
        v[k:k + 2000] = fields.potential(wfn, x[k:k + 2000] / BOHR, cancel)
        if progress:
            progress(0.35 + 0.65 * min(1.0, (k + 2000) / len(x)))
    a, b, c = (x[mesh[2][:, k]] for k in range(3))
    tri = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    radii = np.array([el.VDW[z] for z in frame.numbers])
    place = lambda ids: [(x[i], float(v[i]), int((np.linalg.norm(frame.coords - x[i], axis=1) - radii).argmin())) for i in ids]
    w = np.bincount(mesh[2].ravel(), np.repeat(tri / 3, 3), len(x))
    return SurfacePotential((x.astype("f4"), mesh[1], mesh[2]), v, place(extrema(v, mesh[2])), place(extrema(-v, mesh[2])), statistics(v, w))


def extrema(v, faces, least=0.8 / 627.509474):
    """Vértices que são máximos de ``v`` na malha, do maior para o menor. Um máximo só conta se o caminho até outro mais alto desce mais que ``least`` (persistência)."""
    e = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    e = np.vstack([e, e[:, ::-1]])
    e = e[np.argsort(e[:, 0], kind="stable")]
    start = np.searchsorted(e[:, 0], np.arange(len(v) + 1)).tolist()
    to, val, root, out = e[:, 1].tolist(), v.tolist(), [-1] * len(v), []

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i in np.argsort(-v, kind="stable").tolist():
        r = sorted({find(j) for j in to[start[i]:start[i + 1]] if root[j] >= 0}, key=lambda j: -val[j])
        root[i] = r[0] if r else i          # a raiz de cada região é o seu máximo
        for j in r[1:]:
            if val[j] - val[i] > least:
                out.append(j)
            root[j] = r[0]
    out += [i for i in {find(i) for i in range(len(v)) if start[i + 1] > start[i]}]
    return sorted(out, key=lambda i: -val[i])


def statistics(v, w):
    """Descritores de Murray e Politzer: médias e variâncias das regiões positiva e negativa, equilíbrio ν, desvio Π e área polar."""
    s, p, n = w.sum(), v > 0, v < 0
    mean = lambda k: float(np.average(v[k], weights=w[k])) if w[k].sum() > 0 else 0.0
    mp, mn, m = mean(p), mean(n), float(np.average(v, weights=w))
    vp = float(np.average((v[p] - mp) ** 2, weights=w[p])) if w[p].sum() > 0 else 0.0
    vn = float(np.average((v[n] - mn) ** 2, weights=w[n])) if w[n].sum() > 0 else 0.0
    tot = vp + vn
    return {"area": float(s), "positive": float(w[p].sum() / s), "mean+": mp, "mean-": mn, "var+": vp, "var-": vn, "nu": vp * vn / tot ** 2 if tot else 0.0,
            "pi": float(np.average(np.abs(v - m), weights=w)), "polar": float(w[np.abs(v) > 10 / 627.509474].sum() / s)}
