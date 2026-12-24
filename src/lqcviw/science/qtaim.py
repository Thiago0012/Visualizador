"""Topologia da densidade eletrônica (QTAIM): pontos críticos e caminhos de ligação.

Busca de Newton em ∇ρ = 0 com Hessiana analítica, a partir de pontos entre pares, trios e quartetos de átomos próximos.
Classificação pela assinatura dos autovalores (Bader, Atoms in Molecules, 1990) e conferência de Poincaré–Hopf:
n_NCP − n_BCP + n_RCP − n_CCP = 1 para moléculas isoladas. Se a soma difere de 1, a busca é declarada incompleta.
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from ..core.model import Cancelled
from ..core.units import BOHR
from .fields import density_derivatives

NAMES = {(3, -3): "NCP", (3, -1): "BCP", (3, 1): "RCP", (3, 3): "CCP"}


@dataclass
class CriticalPoint:
    kind: str
    position: np.ndarray        # Å
    rho: float                  # e/bohr³
    laplacian: float            # e/bohr⁵
    eigenvalues: np.ndarray
    atoms: tuple = ()
    ellipticity: float | None = None
    energy: dict = field(default_factory=dict)      # G, V, H em Eh/bohr³
    path: np.ndarray | None = None                  # Å


@dataclass
class Topology:
    points: list
    complete: bool

    def of(self, kind):
        return [p for p in self.points if p.kind == kind]


def _energy_densities(wfn, p, rho, lap):
    """G (cinética lagrangiana) e V pela relação virial local: V = ∇²ρ/4 − 2G."""
    a = wfn.ao(p[None], 1)
    g = sum(0.5 * float(((a[k][0] @ c.T) ** 2) @ o) for c, o in zip(wfn.coefs, wfn.occ) for k in (1, 2, 3))
    v = lap / 4 - 2 * g
    return {"G": g, "V": v, "H": g + v}


def _newton(wfn, x, steps=60):
    x = x.copy()
    active = np.ones(len(x), bool)
    done = np.zeros(len(x), bool)
    for _ in range(steps):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        rho, g, h = density_derivatives(wfn, x[idx])
        norm = np.linalg.norm(g, axis=1)
        ok = norm < 1e-7
        done[idx[ok]] = True
        active[idx[ok | (rho < 1e-5)]] = False
        m = ~(ok | (rho < 1e-5))
        if not m.any():
            continue
        try:
            s = -np.linalg.solve(h[m], g[m][..., None])[..., 0]
        except np.linalg.LinAlgError:
            s = -np.einsum("ijk,ik->ij", np.linalg.pinv(h[m]), g[m])
        n = np.linalg.norm(s, axis=1)
        x[idx[m]] += s * np.minimum(1, 0.25 / np.maximum(n, 1e-12))[:, None]
    return x[done]


def _trace(wfn, start, direction, coords, step=0.04, limit=4000):
    """Sobe o gradiente de ρ até um núcleo (Runge–Kutta de 2ª ordem com passo fixo)."""
    p = start + 0.02 * direction
    out = [start, p]
    for _ in range(limit):
        d = np.linalg.norm(coords - p, axis=1)
        k = int(d.argmin())
        if d[k] < 0.12:
            out.append(coords[k])
            return np.array(out), k
        g = density_derivatives(wfn, p[None], False)[1][0]
        n = np.linalg.norm(g)
        if n < 1e-12:
            break
        q = p + 0.5 * step * g / n
        g = density_derivatives(wfn, q[None], False)[1][0]
        p = p + step * g / (np.linalg.norm(g) or 1)
        out.append(p)
    return np.array(out), None


def analyse(wfn, progress=None, cancel=None):
    R = wfn.coords
    n = len(R)
    dist = np.linalg.norm(R[:, None] - R, axis=2)
    near = 7.5
    seeds = []
    for i, j in combinations(range(n), 2):
        if dist[i, j] < near:
            seeds += [R[i] + t * (R[j] - R[i]) for t in (0.3, 0.5, 0.7)]
    for i, j, k in combinations(range(n), 3):
        if max(dist[i, j], dist[j, k], dist[i, k]) < 6.5:
            seeds.append((R[i] + R[j] + R[k]) / 3)
    # Centros de anéis e gaiolas maiores: médias de vizinhanças.
    for i in range(n):
        for r in (4.0, 5.5):
            seeds.append(R[dist[i] < r].mean(0))
    seeds.append(R.mean(0))
    seeds = np.unique(np.round(seeds, 3), axis=0)
    found = []
    chunk = 400
    for a in range(0, len(seeds), chunk):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        found.append(_newton(wfn, seeds[a:a + chunk]))
        if progress:
            progress(0.8 * min(1, (a + chunk) / len(seeds)))
    x = np.concatenate(found) if found else np.zeros((0, 3))
    pts = [CriticalPoint("NCP", R[i] * BOHR, float("nan"), float("nan"), np.full(3, np.nan), (i,)) for i in range(n)]
    seen = []
    for p in x:
        if np.linalg.norm(R - p, axis=1).min() < 0.15 or any(np.linalg.norm(p - q) < 0.02 for q in seen):
            continue
        seen.append(p)
        rho, _, h = density_derivatives(wfn, p[None])
        ev, vec = np.linalg.eigh(h[0])
        if np.abs(ev).min() < 1e-7:
            continue                    # ponto degenerado: não classificado
        kind = NAMES[(3, int(np.sign(ev).sum()))]
        lap = float(ev.sum())
        cp = CriticalPoint(kind, p * BOHR, float(rho[0]), lap, ev, energy=_energy_densities(wfn, p, rho[0], lap))
        if kind == "BCP":
            cp.ellipticity = float(ev[0] / ev[1] - 1)
            a, i = _trace(wfn, p, vec[:, 2], R)
            b, j = _trace(wfn, p, -vec[:, 2], R)
            if i is not None and j is not None:
                cp.atoms = (min(i, j), max(i, j))
            cp.path = np.concatenate([a[::-1], b[1:]]) * BOHR
        pts.append(cp)
    if progress:
        progress(1.0)
    c = {k: sum(p.kind == k for p in pts) for k in ("NCP", "BCP", "RCP", "CCP")}
    return Topology(pts, c["NCP"] - c["BCP"] + c["RCP"] - c["CCP"] == 1)
