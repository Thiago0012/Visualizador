"""Constantes elásticas de sólidos: estabilidade, médias de Voigt, Reuss e Hill, anisotropia e propriedades por direção.

C em GPa na notação de Voigt (xx, yy, zz, yz, xz, xy), com deformações de cisalhamento de engenharia.
Estabilidade: C positiva-definida (Mouhat e Coudert, Phys. Rev. B 90, 224104, 2014).
Anisotropia universal: Aᵁ = 5 G_V/G_R + K_V/K_R − 6 (Ranganathan e Ostoja-Starzewski, Phys. Rev. Lett. 101, 055504, 2008).
"""
import re
from dataclasses import dataclass

import numpy as np

from ..core.units import AMU, KB, H

INDEX = ((0, 5, 4), (5, 1, 3), (4, 3, 2))


@dataclass
class Moduli:
    bulk: tuple                 # (Voigt, Reuss, Hill), GPa
    shear: tuple
    young: float
    poisson: float
    universal: float
    zener: float | None         # só para cristais cúbicos
    eigenvalues: np.ndarray

    @property
    def stable(self):
        return bool(self.eigenvalues[0] > 0)

    @property
    def pugh(self):
        return self.bulk[2] / self.shear[2]


def parse(text):
    """Matriz 6 × 6 de seis linhas completas ou de um triângulo (superior ou inferior). Aceita vírgula decimal e rótulos na primeira coluna."""
    rows = []
    for ln in text.splitlines():
        ln = ln.split("#")[0].replace("−", "-").strip()
        if ";" in ln:
            t = [q.replace(",", ".") for q in ln.split(";")]
        else:
            t = ln.replace(",", ".").split()
        v = []
        for k, q in enumerate(t):
            try:
                v.append(float(q))
            except ValueError:
                if k or re.fullmatch(r"[-+.\d]+", q):
                    raise ValueError(f"“{q.strip()}” não é um número") from None
        if v:
            rows.append(v)
    n = [len(r) for r in rows]
    c = np.zeros((6, 6))
    if n == [6] * 6:
        c = np.array(rows)
    elif n == [6, 5, 4, 3, 2, 1]:
        for i, r in enumerate(rows):
            c[i, i:] = c[i:, i] = r
    elif n == [1, 2, 3, 4, 5, 6]:
        for i, r in enumerate(rows):
            c[i, :i + 1] = c[:i + 1, i] = r
    else:
        raise ValueError("escreva seis linhas com seis valores, ou um triângulo de seis linhas")
    if np.abs(c - c.T).max() > max(1.0, 0.02 * np.abs(c).max()):
        raise ValueError("a matriz não é simétrica: confira os valores")
    return (c + c.T) / 2


def vasp(lines):
    """(C em GPa, linha) da última matriz TOTAL ELASTIC MODULI do OUTCAR, que está em kbar e na ordem XX YY ZZ XY YZ ZX."""
    i = max((k for k, ln in enumerate(lines) if ln.strip().startswith("TOTAL ELASTIC MODULI")), default=None)
    if i is None:
        return None
    rows = [ln.split() for ln in lines[i + 1:i + 12]]
    m = [r for r in rows if len(r) == 7 and r[0] in ("XX", "YY", "ZZ", "XY", "YZ", "ZX")]
    if len(m) != 6:
        return None
    o = [[r[0] for r in m].index(k) for k in ("XX", "YY", "ZZ", "YZ", "ZX", "XY")]
    c = np.array([[float(x) for x in r[1:]] for r in m])[np.ix_(o, o)] / 10
    return (c + c.T) / 2, i + 1


def moduli(c):
    w = np.linalg.eigvalsh(c)
    if abs(w).min() < 1e-9 * abs(w).max():
        raise ValueError("a matriz é singular: há uma deformação sem resposta elástica")
    s = np.linalg.inv(c)
    t = lambda m: (m[0, 0] + m[1, 1] + m[2, 2], m[0, 1] + m[0, 2] + m[1, 2], m[3, 3] + m[4, 4] + m[5, 5])
    a, b, d = t(c)
    kv, gv = (a + 2 * b) / 9, (a - b + 3 * d) / 15
    a, b, d = t(s)
    kr, gr = 1 / (a + 2 * b), 15 / (4 * a - 4 * b + 3 * d)
    k, g = (kv + kr) / 2, (gv + gr) / 2
    q = c[:3, :3]
    tol = 0.01 * abs(c).max()
    cubic = np.ptp(np.diag(q)) < tol and np.ptp([q[0, 1], q[0, 2], q[1, 2]]) < tol and np.ptp(np.diag(c)[3:]) < tol and abs(c[:3, 3:]).max() < tol and abs(c[3:, 3:] - np.diag(np.diag(c)[3:])).max() < tol
    z = 2 * c[3, 3] / (c[0, 0] - c[0, 1]) if cubic and abs(c[0, 0] - c[0, 1]) > 1e-9 else None
    return Moduli((kv, kr, k), (gv, gr, g), 9 * k * g / (3 * k + g), (3 * k - 2 * g) / (2 * (3 * k + g)), 5 * gv / gr + kv / kr - 6, z, w)


def _compliance4(c):
    s = np.linalg.inv(c)
    out = np.empty((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    p, q = INDEX[i][j], INDEX[k][m]
                    out[i, j, k, m] = s[p, q] / ((2 if p > 2 else 1) * (2 if q > 2 else 1))
    return out


def young(c, directions):
    """E(n) em GPa para vetores unitários (n, 3)."""
    n = np.asarray(directions, float)
    return 1 / np.einsum("ai,aj,ak,al,ijkl->a", n, n, n, n, _compliance4(c), optimize=True)


def compressibility(c, directions):
    """Compressibilidade linear β(n) em TPa⁻¹."""
    n = np.asarray(directions, float)
    return 1e3 * np.einsum("ai,aj,ijkk->a", n, n, _compliance4(c), optimize=True)


def shear(c, directions, count=72):
    """(G mínimo, G máximo, ν mínimo, ν máximo) sobre as direções transversais a cada vetor."""
    n = np.asarray(directions, float)
    ref = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
    a = np.cross(n, ref)
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(n, a)
    t = np.arange(count) * np.pi / count
    m = a[:, None] * np.cos(t)[None, :, None] + b[:, None] * np.sin(t)[None, :, None]
    s = _compliance4(c)
    nn = np.einsum("ai,aj->aij", n, n)
    g = 1 / (4 * np.einsum("ai,abj,ak,abl,ijkl->ab", n, m, n, m, s, optimize=True))
    e = np.einsum("aij,akl,ijkl->a", nn, nn, s, optimize=True)
    v = -np.einsum("aij,abk,abl,ijkl->ab", nn, m, m, s, optimize=True) / e[:, None]
    return g.min(1), g.max(1), v.min(1), v.max(1)


def sphere(n=40):
    c = np.linspace(-1, 1, n)
    p = np.arange(2 * n) * np.pi / n
    c, p = (q.ravel() for q in np.meshgrid(c, p, indexing="ij"))
    s = np.sqrt(1 - c * c)
    return np.column_stack([s * np.cos(p), s * np.sin(p), c])


def debye(m, density, atoms, mass):
    """(velocidade longitudinal, transversal e média em m/s, temperatura de Debye em K). ``density`` em g/cm³; ``mass`` em u por célula com ``atoms`` átomos."""
    if not m.stable:
        raise ValueError("cristal instável: não há velocidade do som real")
    r = density * 1e3
    k, g = m.bulk[2] * 1e9, m.shear[2] * 1e9
    vl, vt = np.sqrt((k + 4 * g / 3) / r), np.sqrt(g / r)
    vm = ((2 / vt ** 3 + 1 / vl ** 3) / 3) ** (-1 / 3)
    return float(vl), float(vt), float(vm), float(H / KB * (3 * atoms / (4 * np.pi) * r / (mass * AMU)) ** (1 / 3) * vm)
