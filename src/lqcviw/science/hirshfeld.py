"""Partição de Hirshfeld: cada ponto do espaço é dividido na proporção das densidades dos átomos livres.

F. L. Hirshfeld, Theor. Chim. Acta 44, 129 (1977). Átomos livres: densidades esféricas de HF com base ANO-RCC, gravadas em
data/atomos.npz por tools/densidades_atomicas.py. As cargas dependem pouco do método e da base, ao contrário das de Mulliken.
"""
from importlib.resources import files

import numpy as np

from ..core.model import Cancelled, Property
from .bader import _becke, quadrature

_ATOMS = None


def _atoms():
    global _ATOMS
    if _ATOMS is None:
        with (files("lqcviw") / "data" / "atomos.npz").open("rb") as f, np.load(f) as d:
            _ATOMS = np.log(d["r"].astype(float)), d["log_rho"].astype(float)
    return _ATOMS


def free_atoms(points, coords, numbers):
    """ρ de cada átomo livre em cada ponto, (pontos, átomos), em bohr."""
    from scipy.interpolate import CubicSpline
    x, table = _atoms()
    if max(numbers) > len(table):
        raise ValueError(f"a partição de Hirshfeld cobre os elementos até Z = {len(table)}")
    d = np.log(np.maximum(np.linalg.norm(points[:, None] - coords, axis=2), 1e-9))
    out = np.empty_like(d)
    for a, z in enumerate(numbers):
        y = table[z - 1]
        slope = (y[-1] - y[-4]) / (np.exp(x[-1]) - np.exp(x[-4]))
        far = d[:, a] > x[-1]
        out[:, a] = np.exp(CubicSpline(x, y)(np.clip(d[:, a], x[0], x[-1])))
        out[far, a] = np.exp(np.maximum(y[-1] + slope * (np.exp(d[far, a]) - np.exp(x[-1])), -700))
    return out


def integrate(wfn, densities, radial=60, degree=29, progress=None, cancel=None):
    """Integra cada coluna de ``densities(ao)`` em cada átomo. Retorna ((átomos, colunas), totais)."""
    R, z = wfn.coords, wfn.numbers
    n = len(R)
    _, size, shells = quadrature(R, z, radial, degree)
    out = 0.0
    step = max(1000, int(6e7 / max(1, wfn.nbf) / 8))
    for i in range(n):
        p, w = shells(i)
        for a in range(0, len(p), step):
            if cancel is not None and cancel():
                raise Cancelled("cálculo cancelado")
            q = p[a:a + step]
            v = w[a:a + step] * _becke(q, R, size)[:, i]
            q, v = q[v > 1e-14], v[v > 1e-14]
            if len(q):
                free = free_atoms(q, R, z)
                share = free / np.maximum(free.sum(1, keepdims=True), 1e-300)
                out = out + share.T @ (v[:, None] * densities(wfn.ao(q)))
        if progress:
            progress((i + 1) / n)
    return out, out.sum(0)


def charges(wfn, radial=60, degree=29, progress=None, cancel=None):
    """(cargas, populações de spin ou None, elétrons integrados)."""
    kinds = ("total", "spin") if wfn.unrestricted else ("total",)
    q, total = integrate(wfn, lambda phi: np.stack([np.einsum("ij,ij->i", phi @ wfn.dm(k), phi) for k in kinds], 1), radial, degree, progress, cancel)
    return wfn.nuclear - q[:, 0], q[:, 1] if wfn.unrestricted else None, float(total[0])


def properties(result):
    """(cargas, spins) como propriedades do documento."""
    q, s, total = result
    return Property(q, "e", None, "derivado", f"Elétrons integrados: {total:.4f}".replace(".", ",")), None if s is None else Property(s, "", None, "derivado")
