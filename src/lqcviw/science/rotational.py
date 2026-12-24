"""Espectro rotacional puro de um rotor com ou sem distorção centrífuga simétrica.

Hamiltoniano de Watson com z = a: H = ½(B+C)J² + [A − ½(B+C)]Ja² + ¼(B−C)(J₊² + J₋²) − D_J J⁴ − D_JK J²Ja² − D_K Ja⁴.
Intensidades na convenção dos catálogos JPL e CDMS (nm²·MHz), sem estatística de spin nuclear.
"""
from dataclasses import dataclass

import numpy as np

from ..core.model import Cancelled

CM_GHZ = 29.9792458
KB_GHZ = 20.836619          # k_B/h, GHz/K
AU_D = 2.541746473


@dataclass(eq=False)
class Lines:
    freq: np.ndarray            # GHz
    intensity: np.ndarray       # nm²·MHz
    lower: np.ndarray           # energia do nível inferior, GHz
    strength: np.ndarray        # Sμ², D²
    labels: list                # [(J', Ka', Kc', J'', Ka'', Kc'')]
    partition: float
    j_max: int
    complete: bool              # a soma de estados convergiu dentro do limite de J


def levels(j, abc, distortion=(0.0, 0.0, 0.0), linear=False):
    """(energias em GHz, autovetores na base |J,K⟩ em colunas) em ordem crescente."""
    a, b, c = abc
    dj, djk, dk = distortion
    k = np.array([0]) if linear else np.arange(-j, j + 1)
    jj = j * (j + 1)
    h = np.diag((b + c) / 2 * (jj - k ** 2) + (0 if linear else a) * k ** 2 - dj * jj ** 2 - djk * jj * k ** 2 - dk * k ** 4.0).astype(float)
    if not linear and j:
        q = k[:-2]
        off = (b - c) / 4 * np.sqrt((jj - q * (q + 1.0)) * (jj - (q + 1) * (q + 2.0)))
        i = np.arange(len(q))
        h[i, i + 2] = h[i + 2, i] = off
    return np.linalg.eigh(h)


def _clebsch(j, k, q, up):
    """⟨J k 1 q | J+up, k+q⟩ para up = 0 ou 1."""
    if up:
        d = (2 * j + 1) * (2 * j + 2.0)
        return np.sqrt(np.clip({1: (j + k + 1) * (j + k + 2) / d, 0: 2 * (j - k + 1) * (j + k + 1) / d, -1: (j - k + 1) * (j - k + 2) / d}[q], 0, None))
    if j == 0:
        return np.zeros(len(k))
    d = 2.0 * j * (j + 1)
    return {1: -np.sqrt(np.clip((j + k + 1) * (j - k) / d, 0, None)), 0: k / np.sqrt(j * (j + 1.0)), -1: np.sqrt(np.clip((j - k + 1) * (j + k) / d, 0, None))}[q]


def _strengths(j, up, low, high, mu):
    """Sμ² (D²) entre os autovetores de J (colunas de ``low``) e os de J + up (``high``)."""
    n, m = low.shape[0], high.shape[0]
    linear = n == 1 and m == 1
    k = np.array([0]) if linear else np.arange(-j, j + 1)
    a, b, c = mu
    out = np.zeros((m, n), complex)
    for q, w in ((0, a), (1, -(b + 1j * c) / np.sqrt(2)), (-1, (b - 1j * c) / np.sqrt(2))):
        if not w or linear and q:
            continue
        to = k + q + (0 if linear else j + up)
        ok = (to >= 0) & (to < m)
        t = np.zeros((m, n))
        t[to[ok], np.flatnonzero(ok)] = _clebsch(j, k, q, up)[ok]
        out += w * (high.T @ t @ low)
    return (2 * j + 1) * np.abs(out) ** 2


def _name(j, i, linear):
    return (j, 0, j) if linear else (j, (i + 1) // 2, j - i // 2)


def check(abc, mu, linear=False):
    """Constantes prontas para o cálculo; ValueError quando não há espectro a calcular."""
    abc = np.asarray(abc, float)
    if linear:
        abc = np.array([0.0, abc[1], abc[1]])
    elif not np.isfinite(abc).all() or not abc[0] >= abc[1] >= abc[2] > 0:
        raise ValueError("as constantes rotacionais devem obedecer a A ≥ B ≥ C > 0")
    if not np.isfinite(abc[1]) or abc[1] <= 0:
        raise ValueError("a constante rotacional B precisa ser positiva")
    if not np.any(np.abs(mu) > 1e-6):
        raise ValueError("sem momento dipolar permanente não há espectro rotacional puro")
    return abc


def spectrum(abc, mu, temperature=298.15, distortion=(0.0, 0.0, 0.0), window=(0.0, 1000.0), linear=False, j_limit=90, cut=1e-5, progress=None, cancel=None):
    """Transições de absorção. ``abc`` em GHz, ``mu`` em debye nos eixos a, b, c, ``distortion`` em GHz; ``cut`` relativo à mais intensa."""
    abc = check(abc, mu, linear)
    kt = KB_GHZ * temperature
    # Estados acima de 14 kT não pesam na soma. O menor nível de cada J é próximo de C·J(J+1).
    need = int(np.ceil(np.sqrt(14 * kt / abc[2]))) + 2
    top = min(need, j_limit)
    states, q = [], 0.0
    for j in range(top + 2):
        e, v = levels(j, abc, distortion, linear)
        if len(states) and distortion != (0.0, 0.0, 0.0) and e[0] < states[-1][0][0] and j > 3:
            top = j - 2             # a série de potências da distorção deixou de valer
            break
        states.append((e, v))
        if j <= top:
            q += (2 * j + 1) * np.exp(-e / kt).sum()
    rows = []
    for j in range(min(top, len(states) - 2) + 1):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        for up in (0, 1):
            (e0, v0), (e1, v1) = states[j], states[j + up]
            s = _strengths(j, up, v0, v1, mu)
            nu = e1[:, None] - e0[None]
            a, b = np.nonzero((s > 1e-12) & (nu > 1e-9) if up == 0 else s > 1e-12)
            f = nu[a, b]
            lo = np.where(f > 0, e0[b], e1[a])
            f = np.abs(f)
            on = (f >= window[0]) & (f <= window[1])
            if not on.any():
                continue
            a, b, f, lo, rev = a[on], b[on], f[on], lo[on], nu[a, b][on] < 0
            i = 4.16231e-5 * f * 1e3 * s[a, b] * (np.exp(-lo / kt) - np.exp(-(lo + f) / kt)) / q
            rows.append((f, i, lo, s[a, b], np.stack([np.full(len(a), j + up), a, np.full(len(a), j), b, rev], 1)))
        if progress:
            progress((j + 1) / (top + 1))
    if not rows:
        return Lines(*(np.zeros(0) for _ in range(4)), [], q, top, need <= j_limit)
    f, i, lo, s = (np.concatenate([r[k] for r in rows]) for k in range(4))
    ids = np.concatenate([r[4] for r in rows])
    keep = i > cut * i.max()
    order = np.flatnonzero(keep)[np.argsort(f[keep], kind="stable")]
    labels = []
    for ju, a, jl, b, rev in ids[order].tolist():
        u, d = _name(ju, a, linear), _name(jl, b, linear)
        labels.append((*d, *u) if rev else (*u, *d))
    return Lines(f[order], i[order], lo[order], s[order], labels, q, top, need <= j_limit and top >= need)


def merge(lines, tol=1e-6):
    """Soma linhas de mesma frequência, como os pares ±K: [(índices)]."""
    if not len(lines.freq):
        return []
    cut = np.flatnonzero(np.diff(lines.freq) > tol * np.maximum(lines.freq[1:], 1)) + 1
    return np.split(np.arange(len(lines.freq)), cut)


def profile(lines, x, fwhm):
    """Curva com perfil gaussiano em ``x`` (GHz); a altura de uma linha isolada é a sua intensidade."""
    y = np.zeros(len(x))
    s = fwhm / 2.3548200450309493
    for f, i in zip(lines.freq, lines.intensity):
        a, b = np.searchsorted(x, (f - 6 * s, f + 6 * s))
        y[a:b] += i * np.exp(-0.5 * ((x[a:b] - f) / s) ** 2)
    return y


def dipole_in_axes(mu, inertia):
    """Dipolo nos eixos principais a, b, c."""
    return inertia.axes @ np.asarray(mu, float)
