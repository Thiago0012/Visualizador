"""Difração: raios X de pó em cristais, espalhamento por moléculas e aglomerados (raios X e elétrons) e grupo espacial.

O fator de espalhamento de cada átomo é a transformada de Fourier da sua densidade esférica (as mesmas da partição de Hirshfeld).
Dispersão anômala não é incluída.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.units import BOHR
from .hirshfeld import _atoms

WAVELENGTHS = {"Cu Kα": 1.54184, "Cu Kα₁": 1.540593, "Co Kα": 1.79026, "Mo Kα": 0.71073, "Cr Kα": 2.29100, "Fe Kα": 1.93735, "Ag Kα": 0.56087}


@lru_cache(maxsize=None)
def _table(z):
    from scipy.interpolate import CubicSpline
    lr, log = _atoms()
    if not 0 < z <= len(log):
        raise ValueError(f"não há densidade atômica para o número atômico {z}")
    x = np.linspace(np.log(1e-5), lr[-1], 6000)
    y = np.where(x < lr[0], log[z - 1][0] - 2 * z * (np.exp(x) - np.exp(lr[0])), CubicSpline(lr, log[z - 1])(np.maximum(x, lr[0])))      # cúspide junto ao núcleo
    r = np.exp(x)
    w = 4 * np.pi * r ** 3 * np.exp(y)
    w *= z / np.trapezoid(w, x)
    q = np.concatenate([np.linspace(0, 10, 500), np.linspace(10, 60, 500)[1:]])        # bohr⁻¹
    f = np.array([np.trapezoid(w * np.sinc(k * r / np.pi), x) for k in q])
    return CubicSpline(q, f)


def form_factor(z, q):
    """f(q) de raios X do átomo neutro, em elétrons; q = 4π sen θ/λ em Å⁻¹."""
    return _table(int(z))(np.minimum(np.asarray(q, float) * BOHR, 60.0))


@dataclass(eq=False)
class Powder:
    """Reflexões agrupadas por espaçamento."""
    two_theta: np.ndarray       # graus
    d: np.ndarray               # Å
    intensity: np.ndarray       # relativa, máximo 100
    hkl: list                   # (h, k, l) representativo
    multiplicity: list
    f2: np.ndarray              # |F|² médio da reflexão


def powder(frame, wavelength=1.54184, limits=(5.0, 90.0), b=0.5, occupancy=None):
    """Reflexões de pó com fator de Lorentz e polarização e fator térmico isotrópico ``b`` (Å²)."""
    if frame.cell is None or not np.all(frame.pbc):
        raise ValueError("a difração de pó exige um cristal periódico nas três direções")
    lo, hi = max(0.1, limits[0]), min(179.0, limits[1])
    if not lo < hi:
        raise ValueError("o intervalo de 2θ está vazio")
    cell = np.asarray(frame.cell, float)
    inv = np.linalg.inv(cell)                   # colunas: vetores recíprocos sem 2π
    smax = 2 * np.sin(np.radians(hi / 2)) / wavelength      # 1/d
    n = np.floor(smax * np.linalg.norm(cell, axis=1) + 1e-9).astype(int)
    if np.prod(2 * n + 1.0) > 6e6:
        raise ValueError("há reflexões demais neste intervalo: reduza o 2θ máximo ou use um comprimento de onda maior")
    h = np.stack(np.meshgrid(np.arange(0, n[0] + 1), np.arange(-n[1], n[1] + 1), np.arange(-n[2], n[2] + 1), indexing="ij"), -1).reshape(-1, 3)
    half = (h[:, 0] > 0) | (h[:, 0] == 0) & ((h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0))        # pares de Friedel
    h = h[half]
    s = np.linalg.norm(h @ inv.T, axis=1)
    keep = (s <= smax) & (s >= 2 * np.sin(np.radians(lo / 2)) / wavelength)
    h, s = h[keep], s[keep]
    if not len(h):
        raise ValueError("nenhuma reflexão neste intervalo de 2θ")
    order = np.argsort(s, kind="stable")
    h, s = h[order], s[order]
    x = np.asarray(frame.coords) @ inv
    z = np.asarray(frame.numbers)
    occ = np.ones(len(z)) if occupancy is None else np.asarray(occupancy, float)
    amp = np.zeros(len(h), complex)
    phase = [np.exp(2j * np.pi * np.outer(np.arange(-m, m + 1), x[:, k])) for k, m in enumerate(n)]
    where = [np.flatnonzero(h[:, 0] == k) for k in range(n[0] + 1)]
    for k in sorted(set(z.tolist()) - {0}):
        m = z == k
        f = form_factor(k, 2 * np.pi * s)
        for i, w in enumerate(where):           # para cada h, todos os (k, l) de uma vez
            if len(w):
                a = (phase[0][n[0] + i, m] * occ[m] * phase[1][:, m]) @ phase[2][:, m].T
                amp[w] += f[w] * a[h[w, 1] + n[1], h[w, 2] + n[2]]
    f2 = np.abs(amp) ** 2
    f2 *= np.exp(-b * s ** 2 / 2)               # |exp(−B s²/4)|²
    group = np.concatenate([[0], np.cumsum(np.diff(s) > 1e-5 * s[1:])])
    size = np.bincount(group)
    ds = np.bincount(group, s) / size
    total = 2 * np.bincount(group, f2)
    th = np.arcsin(np.clip(wavelength * ds / 2, 0, 1))
    y = total * (1 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * np.cos(th))
    if y.max() <= 0:
        raise ValueError("todas as reflexões do intervalo têm intensidade nula")
    y *= 100 / y.max()
    ok = y > 1e-3
    first = np.concatenate([[0], np.cumsum(size)[:-1]])
    pick = []
    for g in np.flatnonzero(ok):
        c = h[first[g]:first[g] + size[g]][f2[first[g]:first[g] + size[g]] > 1e-6 * total[g]]
        c = np.concatenate([c, -c])
        pick.append(tuple(int(v) for v in max(c.tolist(), key=lambda t: (sum(v >= 0 for v in t), t))))
    return Powder(np.degrees(2 * th[ok]), 1 / ds[ok], y[ok], pick, [2 * int(k) for k in size[ok]], (total / (2 * size))[ok])


def pattern(p, x, fwhm=0.15, eta=0.5):
    """Perfil pseudo-Voigt normalizado ao máximo de 100. ``eta``: fração lorentziana."""
    x, y = np.asarray(x, float), np.zeros(len(x))
    for t, i in zip(p.two_theta, p.intensity):
        u = (x - t) / (fwhm / 2)
        y += i * (eta / (1 + u * u) + (1 - eta) * np.exp(-np.log(2) * u * u))
    return y * 100 / y.max() if y.max() > 0 else y


def scherrer(size, two_theta, wavelength, k=0.9):
    """Largura (graus) de uma reflexão para cristalitos de ``size`` Å."""
    return float(np.degrees(k * wavelength / (size * np.cos(np.radians(two_theta / 2)))))


def _pairs(frame, limit):
    c, z = np.asarray(frame.coords, float), np.asarray(frame.numbers)
    if frame.cell is not None:
        raise ValueError("este espalhamento é o de moléculas isoladas: abra a molécula sem célula")
    if not 2 <= len(z) <= limit:
        raise ValueError(f"o cálculo aceita de 2 a {limit} átomos")
    if (z < 1).any():
        raise ValueError("a estrutura tem átomos sem elemento definido")
    i, j = np.triu_indices(len(z), 1)
    return z, i, j, np.linalg.norm(c[i] - c[j], axis=1)


def debye(frame, q, b=0.0, limit=3000):
    """Intensidade de raios X de moléculas orientadas ao acaso, pela fórmula de Debye (unidades de elétron²)."""
    z, i, j, r = _pairs(frame, limit)
    q = np.asarray(q, float)
    f = {k: form_factor(k, q) * np.exp(-b * (q / (4 * np.pi)) ** 2) for k in set(z.tolist())}
    out = sum(f[k] ** 2 * int((z == k).sum()) for k in f)
    lo, hi = np.minimum(z[i], z[j]), np.maximum(z[i], z[j])
    for k in f:
        for m in f:
            if k <= m and (use := (lo == k) & (hi == m)).any():
                out = out + 2 * f[k] * f[m] * _sinc(q, r[use])
    return out


def _sinc(q, r):
    """Σ sen(qr)/(qr), com as distâncias reunidas em classes de 0,0005 Å quando são muitas."""
    w = np.ones(len(r))
    if len(r) > 20000:
        k = np.round(r / 5e-4).astype(int)
        n = np.bincount(k)
        k = np.flatnonzero(n)
        r, w = k * 5e-4, n[k]
    out = np.zeros(len(q))
    for i in range(0, len(r), 4000):
        out += np.sinc(np.outer(q, r[i:i + 4000]) / np.pi) @ w[i:i + 4000]
    return out


def electrons(frame, s, amplitudes=0.05, limit=400):
    """Difração de elétrons em fase gasosa: intensidade molecular modificada sM(s), com s em Å⁻¹.

    Amplitudes pela fórmula de Mott–Bethe, (Z − f)/s², sem as fases de espalhamento. ``amplitudes``: amplitude quadrática média (Å) de cada
    par, um número ou um vetor na ordem de ``np.triu_indices``.
    """
    z, i, j, r = _pairs(frame, limit)
    s = np.asarray(s, float)
    g = {k: (k - form_factor(k, s)) / s ** 2 for k in set(z.tolist())}
    atomic = sum(g[k] ** 2 * int((z == k).sum()) for k in g)
    l2 = np.broadcast_to(np.asarray(amplitudes, float), r.shape) ** 2
    mol = np.zeros(len(s))
    for a, b, d, u in zip(z[i], z[j], r, l2):
        mol += 2 * g[int(a)] * g[int(b)] * np.exp(-u * s ** 2 / 2) * np.sin(s * d) / (s * d)
    return s * mol / atomic


def radial(s, sm, r, damping=0.003):
    """Curva de distribuição radial P(r)/r a partir de sM(s)."""
    return np.trapezoid(sm * np.exp(-damping * s ** 2) * np.sin(np.outer(r, s)), s, axis=1)


def mean_amplitudes(modes, frame, temperature=298.15):
    """Amplitude quadrática média (Å) de cada par, dos modos normais: ⟨(Δr)²⟩ ao longo da ligação média."""
    from ..core.elements import MASSES
    c, z = np.asarray(frame.coords, float), np.asarray(frame.numbers)
    i, j = np.triu_indices(len(z), 1)
    u = c[i] - c[j]
    u /= np.linalg.norm(u, axis=1)[:, None]
    m = MASSES[z]
    out = np.zeros(len(i))
    for v, d in zip(modes.freqs, modes.vectors):
        if v < 1:
            continue
        d = np.asarray(d) / np.sqrt((m[:, None] * np.asarray(d) ** 2).sum())           # coordenada normal com massa em u
        q2 = 16.857629 / v / np.tanh(1.4387769 * v / (2 * temperature))         # ħ/(4πc ν̃)·coth, em u Å²
        out += q2 * ((d[i] - d[j]) * u).sum(1) ** 2
    return np.sqrt(out)


# Grupo espacial ------------------------------------------------------------------------------------------------

@dataclass(eq=False)
class SpaceGroup:
    symbol: str
    number: int
    hall: str
    point: str
    operations: int
    wyckoff: list
    equivalent: np.ndarray
    kind: str


SYSTEMS = ((2, "triclínico"), (15, "monoclínico"), (74, "ortorrômbico"), (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"), (230, "cúbico"))


def _cell(frame):
    if frame.cell is None or not np.all(frame.pbc):
        raise ValueError("o grupo espacial exige um cristal periódico nas três direções")
    return np.asarray(frame.cell, float), np.asarray(frame.coords) @ np.linalg.inv(frame.cell), np.asarray(frame.numbers)


def _spglib():
    try:
        import spglib
    except ImportError as exc:
        raise ValueError("a determinação do grupo espacial precisa do spglib, que não está instalado") from exc
    return spglib


def space_group(frame, tol=0.01):
    """Grupo espacial pelas coordenadas, com tolerância em Å (spglib)."""
    lib, c = _spglib(), _cell(frame)
    try:
        d = lib.get_symmetry_dataset(c, symprec=tol)
    except Exception:           # o spglib usa exceções próprias, que mudam entre versões
        d = None
    if d is None:
        raise ValueError("o grupo espacial não foi encontrado com esta tolerância: há átomos sobrepostos ou a tolerância é grande demais")
    return SpaceGroup(d.international, int(d.number), d.hall, d.pointgroup, len(d.rotations), list(d.wyckoffs), np.asarray(d.equivalent_atoms),
                      next(n for top, n in SYSTEMS if d.number <= top))


def standard_cell(frame, tol=0.01, primitive=False):
    """Célula padrão, convencional ou primitiva, com as posições levadas à simetria exata."""
    lib, c = _spglib(), _cell(frame)
    r = lib.standardize_cell(c, to_primitive=primitive, no_idealize=False, symprec=tol)
    if r is None:
        raise ValueError("a célula padrão não foi encontrada com esta tolerância")
    cell, x, z = r
    return frame.copy(numbers=np.asarray(z), coords=np.asarray(x) @ cell, cell=np.asarray(cell), bonds=None, energy=None, label="Célula primitiva" if primitive else "Célula convencional", info={})
