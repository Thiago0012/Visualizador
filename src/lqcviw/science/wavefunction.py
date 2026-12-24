"""Função de onda em base gaussiana: avaliação de AOs, sobreposição, densidades e análises populacionais.

Unidades atômicas internas (bohr). Ordem canônica: pura m = −l…+l (p: x, y, z); cartesiana lexical (xx, xy, xz, …).
Fundamentos: Szabo & Ostlund (1996), ap. A; Schlegel & Frisch, IJQC 54, 83 (1995); Obara & Saika, JCP 84, 3963 (1986).
Ver docs/ciencia/funcao_de_onda.md.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial, pi, sqrt

import numpy as np

from ..core.units import BOHR


def cartesian_powers(l):
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


def _df(n):
    out = 1
    while n > 1:
        out *= n
        n -= 2
    return out


@lru_cache
def solid_harmonics(l):
    """Matriz (2l+1, ncart) dos harmônicos sólidos reais sobre monômios x^i y^j z^k.

    Normalizada para que cada função tenha a norma do harmônico esférico real multiplicado por r^l.
    """
    powers = {p: k for k, p in enumerate(cartesian_powers(l))}
    if l == 1:
        out = np.eye(3) * sqrt(3 / (4 * pi))
        return out
    out = np.zeros((2 * l + 1, len(powers)))
    for m in range(-l, l + 1):
        am = abs(m)
        norm = sqrt((2 * l + 1) / (4 * pi) * factorial(l - am) / factorial(l + am) * (2 if m else 1))
        # Π_l^m(z, r²) = Σ_k (−1)^k 2^−l C(l,k) C(2l−2k,l) (l−2k)!/(l−2k−m)! r^{2k} z^{l−2k−m}
        for k in range((l - am) // 2 + 1):
            c0 = (-1) ** k * 2.0 ** -l * comb(l, k) * comb(2 * l - 2 * k, l) * factorial(l - 2 * k) / factorial(l - 2 * k - am)
            for a in range(k + 1):              # r^{2k} = Σ x^{2a} y^{2b} z^{2c}
                for b in range(k - a + 1):
                    cc = k - a - b
                    c1 = c0 * factorial(k) / (factorial(a) * factorial(b) * factorial(cc))
                    for p in range(am + 1):     # (x+iy)^m = Σ C(m,p) x^p (iy)^{m−p}
                        q = am - p
                        real = q % 2 == 0
                        if real != (m >= 0):
                            continue
                        sign = (-1) ** (q // 2)
                        key = (2 * a + p, 2 * b + q, l - 2 * k - am + 2 * cc)
                        out[m + l, powers[key]] += norm * c1 * comb(am, p) * sign
    return out


@dataclass
class Shell:
    atom: int
    l: int
    exps: np.ndarray
    coefs: np.ndarray        # sobre primitivas radiais normalizadas (r^l e^{-αr²})
    pure: bool = True

    @property
    def size(self):
        return 2 * self.l + 1 if self.pure else (self.l + 1) * (self.l + 2) // 2


def radial_norm(a, l):
    """Norma de r^l exp(−a r²): ∫ N² r^{2l+2} e^{−2ar²} dr = 1."""
    return np.sqrt(2 * (2 * a) ** (l + 1.5) / _gamma_half(l))


def _gamma_half(l):         # Γ(l + 3/2)
    return sqrt(pi) * _df(2 * l + 1) / 2 ** (l + 1)


class Wavefunction:
    """Base + coeficientes. ``coef[spin]`` tem forma (nmo, nbf) na ordem canônica."""

    def __init__(self, numbers, coords_ang, shells, coefs, energies, occupations, source="", ecp=None):
        self.numbers = np.asarray(numbers)
        self.coords = np.asarray(coords_ang, float) / BOHR
        self.shells, self.source = shells, source
        self.coefs, self.energies, self.occ = coefs, energies, occupations
        self.nuclear = np.asarray(ecp if ecp is not None else numbers, float)   # carga nuclear efetiva
        self.offsets = np.cumsum([0] + [s.size for s in shells])
        self.nbf = int(self.offsets[-1])
        self.convention = ""
        self.symmetries = [None] * len(coefs)
        for s in shells:
            self._normalize(s)
        self._cart_scale = {}
        self._S = None
        self.density_override = None

    @property
    def unrestricted(self):
        return len(self.coefs) == 2

    @property
    def atom_of_ao(self):
        return np.repeat([s.atom for s in self.shells], [s.size for s in self.shells])

    @staticmethod
    def _normalize(s):
        p = s.exps[:, None] + s.exps
        n = radial_norm(s.exps, s.l)
        ovl = n[:, None] * n * _gamma_half(s.l) / (2 * p ** (s.l + 1.5))
        s.coefs = s.coefs / np.sqrt(s.coefs @ ovl @ s.coefs)

    def _angular(self, s):
        """Transformação de monômios cartesianos para as funções da camada (norma unitária)."""
        key = (s.l, s.pure)
        if key not in self._cart_scale:
            if s.pure:
                t = solid_harmonics(s.l)
            else:
                # ⟨x^i y^j z^k⟩ normalizado individualmente: N² = (2l+1)!!/(4π (2i−1)!!(2j−1)!!(2k−1)!!)
                t = np.diag([sqrt(_df(2 * s.l + 1) / (4 * pi * _df(2 * i - 1) * _df(2 * j - 1) * _df(2 * k - 1)))
                             for i, j, k in cartesian_powers(s.l)])
            self._cart_scale[key] = t
        return self._cart_scale[key]

    # Avaliação ------------------------------------------------------------------------------------

    def ao(self, points, deriv=0, tol=1e-9):
        """AOs em pontos (bohr). Retorna (npts, nbf), ou lista [φ, φx, φy, φz, φxx, φxy, φxz, φyy, φyz, φzz]."""
        ncomp = {0: 1, 1: 4, 2: 10}[deriv]
        out = np.zeros((ncomp, len(points), self.nbf))
        by_atom = {}
        for k, s in enumerate(self.shells):
            by_atom.setdefault(s.atom, []).append((s, self.offsets[k]))
        for atom, items in by_atom.items():
            d = points - self.coords[atom]
            r2 = np.einsum("ij,ij->i", d, d)
            lmax = max(s.l for s, _ in items) + deriv
            pw = np.ones((lmax + 1, 3, len(d)))
            for n in range(1, lmax + 1):
                pw[n] = pw[n - 1] * d.T
            for s, off in items:
                amin = s.exps.min()
                # Além deste raio a camada é desprezível frente a tol.
                rc2 = (-np.log(tol) + (s.l + deriv) * 2.0 + 4) / amin
                idx = np.flatnonzero(r2 < rc2)
                if not len(idx):
                    continue
                full = len(idx) == len(d)
                rr = r2 if full else r2[idx]
                p = pw if full else pw[:, :, idx]
                c = s.coefs * radial_norm(s.exps, s.l)
                e = np.exp(-np.outer(rr, s.exps))
                r0 = e @ c
                r1 = e @ (-2 * s.exps * c) if deriv else None
                rad2 = e @ (4 * s.exps ** 2 * c) if deriv > 1 else None
                powers = cartesian_powers(s.l)
                t = self._angular(s)
                cart = np.zeros((ncomp, len(rr), len(powers)))

                def mono(i, j, k):
                    return p[i, 0] * p[j, 1] * p[k, 2]
                for q, ijk in enumerate(powers):
                    base = mono(*ijk)
                    cart[0, :, q] = base * r0
                    if not deriv:
                        continue
                    for ax in range(3):
                        up = list(ijk)
                        up[ax] += 1
                        v = mono(*up) * r1
                        if ijk[ax]:
                            dn = list(ijk)
                            dn[ax] -= 1
                            v = v + ijk[ax] * mono(*dn) * r0
                        cart[1 + ax, :, q] = v
                    if deriv < 2:
                        continue
                    for n, (a, b) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
                        m = list(ijk)
                        if a == b:
                            la = m[a]
                            up = m.copy()
                            up[a] += 2
                            v = mono(*up) * rad2 + (2 * la + 1) * base * r1
                            if la > 1:
                                dn = m.copy()
                                dn[a] -= 2
                                v = v + la * (la - 1) * mono(*dn) * r0
                        else:
                            la, lb = m[a], m[b]
                            pp = m.copy()
                            pp[a] += 1
                            pp[b] += 1
                            v = mono(*pp) * rad2
                            if la:
                                w = m.copy()
                                w[a] -= 1
                                w[b] += 1
                                v = v + la * mono(*w) * r1
                            if lb:
                                w = m.copy()
                                w[a] += 1
                                w[b] -= 1
                                v = v + lb * mono(*w) * r1
                            if la and lb:
                                w = m.copy()
                                w[a] -= 1
                                w[b] -= 1
                                v = v + la * lb * mono(*w) * r0
                        cart[4 + n, :, q] = v
                for n in range(ncomp):
                    val = cart[n] @ t.T
                    if full:
                        out[n, :, off:off + s.size] = val
                    else:
                        out[n][idx[:, None], np.arange(off, off + s.size)] = val
        return out[0] if deriv == 0 else out

    # Sobreposição ---------------------------------------------------------------------------------

    def overlap(self):
        """S analítica por recorrência de Obara–Saika, vetorizada por classe de momento angular."""
        if self._S is not None:
            return self._S
        S = np.zeros((self.nbf, self.nbf))
        groups = {}
        for k, s in enumerate(self.shells):
            groups.setdefault((s.l, s.pure), []).append(k)

        def prims(keys):
            sh = [self.shells[k] for k in keys]
            a = np.concatenate([s.exps for s in sh])
            c = np.concatenate([s.coefs * radial_norm(s.exps, s.l) for s in sh])
            r = np.repeat([self.coords[s.atom] for s in sh], [len(s.exps) for s in sh], axis=0)
            st = np.cumsum([0] + [len(s.exps) for s in sh])[:-1]
            return a, c, r, st
        keys = list(groups)
        for x, ka in enumerate(keys):
            aa, ca, ra, sa = prims(groups[ka])
            for kb in keys[x:]:
                ab, cb, rb, sb = prims(groups[kb])
                la, lb = ka[0], kb[0]
                block = np.zeros((len(groups[ka]), len(groups[kb]), (la + 1) * (la + 2) // 2, (lb + 1) * (lb + 2) // 2))
                p = aa[:, None] + ab
                mu = aa[:, None] * ab / p
                pref = ca[:, None] * cb
                tab = []
                for ax in range(3):
                    d = ra[:, ax][:, None] - rb[:, ax]
                    pa = -ab / p * d
                    pb = aa[:, None] / p * d
                    t = np.zeros((la + 1, lb + 1) + p.shape)
                    t[0, 0] = np.sqrt(pi / p) * np.exp(-mu * d * d)
                    for i in range(la + 1):
                        if i:
                            t[i, 0] = pa * t[i - 1, 0] + (i - 1) / (2 * p) * (t[i - 2, 0] if i > 1 else 0)
                        for j in range(1, lb + 1):
                            t[i, j] = pb * t[i, j - 1] + (i * t[i - 1, j - 1] if i else 0) / (2 * p) + \
                                ((j - 1) * t[i, j - 2] if j > 1 else 0) / (2 * p)
                    tab.append(t)
                for q, (i, j, k) in enumerate(cartesian_powers(la)):
                    for w, (l, m, n) in enumerate(cartesian_powers(lb)):
                        v = pref * tab[0][i, l] * tab[1][j, m] * tab[2][k, n]
                        block[:, :, q, w] = np.add.reduceat(np.add.reduceat(v, sa, axis=0), sb, axis=1)
                ta = self._angular(self.shells[groups[ka][0]])
                tb = self._angular(self.shells[groups[kb][0]])
                block = np.einsum("aq,xyqw,bw->xyab", ta, block, tb, optimize=True)
                ia = self.offsets[groups[ka]][:, None] + np.arange(ta.shape[0])
                ib = self.offsets[groups[kb]][:, None] + np.arange(tb.shape[0])
                val = block.transpose(0, 2, 1, 3).reshape(ia.size, ib.size)
                S[np.ix_(ia.ravel(), ib.ravel())] = val
                S[np.ix_(ib.ravel(), ia.ravel())] = val.T
        self._S = S
        return S

    def orthonormality(self):
        """max |C S Cᵀ − 1| sobre todos os orbitais."""
        S = self.overlap()
        return max(float(np.abs(c @ S @ c.T - np.eye(len(c))).max()) for c in self.coefs)

    # Matrizes densidade ---------------------------------------------------------------------------

    def dm(self, kind="total"):
        """Matriz densidade AO: total ou de spin."""
        if self.density_override and kind in self.density_override:
            return self.density_override[kind]
        parts = [(c.T * o) @ c for c, o in zip(self.coefs, self.occ)]
        if kind == "spin":
            if len(parts) == 1:
                raise ValueError("densidade de spin nula: função de onda de camada fechada")
            return parts[0] - parts[1]
        return parts[0] if len(parts) == 1 else parts[0] + parts[1]

    @property
    def electrons(self):
        return float(sum(o.sum() for o in self.occ))

    # Análises -------------------------------------------------------------------------------------

    def mulliken(self):
        pop = np.einsum("ij,ji->i", self.dm(), self.overlap())
        return self.nuclear - np.bincount(self.atom_of_ao, pop, len(self.numbers))

    def lowdin(self):
        w, v = np.linalg.eigh(self.overlap())
        half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        pop = np.einsum("ij,jk,ki->i", half, self.dm(), half)
        return self.nuclear - np.bincount(self.atom_of_ao, pop, len(self.numbers))

    def mayer(self):
        """Índice de Mayer (CPL 97, 270, 1983): B_AB = Σ (PS)(PS) + (PˢS)(PˢS)."""
        S, at = self.overlap(), self.atom_of_ao
        g = np.eye(len(self.numbers))[at]
        ps = self.dm() @ S
        m = g.T @ (ps * ps.T) @ g
        if self.unrestricted:
            q = self.dm("spin") @ S
            m += g.T @ (q * q.T) @ g
        return m

    def wiberg_lowdin(self):
        """Índice de Wiberg em base de Löwdin: Σ |P'_μν|². Não é o Wiberg–NAO do programa NBO."""
        w, v = np.linalg.eigh(self.overlap())
        half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        g = np.eye(len(self.numbers))[self.atom_of_ao]
        out = 0
        for c, o in zip(self.coefs, self.occ):
            p = half @ ((c.T * o) @ c) @ half
            out = out + g.T @ (p * p) @ g * (2 if self.unrestricted else 1)
        return out

    def dipole(self):
        """Momento dipolar (ua) relativo à origem do arquivo, por integração analítica via deslocamento de Obara–Saika."""
        P = self.dm()
        mu = self.nuclear @ self.coords
        for ax in range(3):
            mu[ax] -= np.einsum("ij,ij->", P, self._moment(ax))
        return mu

    def _moment(self, ax):
        # ⟨a|x|b⟩ = ⟨a+1_x|b⟩ + A_x⟨a|b⟩, com a+1 avaliado por diferenciação da base cartesiana elevada.
        up = []
        for s in self.shells:
            up.append(Shell(s.atom, s.l + 1, s.exps, s.coefs * radial_norm(s.exps, s.l) / radial_norm(s.exps, s.l + 1), False))
        S = self.overlap()
        out = S * self.coords[self.atom_of_ao, ax][:, None]
        return out + self._cross_overlap(up, ax)

    def _cross_overlap(self, up, ax):
        out = np.zeros((self.nbf, self.nbf))
        for i, (s, u) in enumerate(zip(self.shells, up)):
            pw, hi = cartesian_powers(s.l), {p: k for k, p in enumerate(cartesian_powers(s.l + 1))}
            sel = np.zeros((len(pw), len(hi)))
            for q, p in enumerate(pw):
                r = list(p)
                r[ax] += 1
                sel[q, hi[tuple(r)]] = 1
            t = self._angular(s) @ sel
            for j, b in enumerate(self.shells):
                raw = _cart_overlap(u, b, self.coords)
                out[self.offsets[i]:self.offsets[i + 1], self.offsets[j]:self.offsets[j + 1]] = t @ raw @ self._angular(b).T
        return out


def _cart_overlap(sa, sb, xyz):
    """Sobreposição entre monômios contraídos (sem normalização angular)."""
    a, b = sa.exps[:, None], sb.exps[None]
    p = a + b
    pref = np.outer(sa.coefs * radial_norm(sa.exps, sa.l), sb.coefs * radial_norm(sb.exps, sb.l))
    d3 = xyz[sa.atom] - xyz[sb.atom]
    tab = []
    for d in d3:
        pa, pb = -b / p * d, a / p * d
        t = np.zeros((sa.l + 1, sb.l + 1) + p.shape)
        t[0, 0] = np.sqrt(pi / p) * np.exp(-a * b / p * d * d)
        for i in range(sa.l + 1):
            if i:
                t[i, 0] = pa * t[i - 1, 0] + ((i - 1) * t[i - 2, 0] if i > 1 else 0) / (2 * p)
            for j in range(1, sb.l + 1):
                t[i, j] = pb * t[i, j - 1] + (i * t[i - 1, j - 1] if i else 0) / (2 * p) + ((j - 1) * t[i, j - 2] if j > 1 else 0) / (2 * p)
        tab.append(t)
    return np.array([[(pref * tab[0][i, l] * tab[1][j, m] * tab[2][k, n]).sum() for l, m, n in cartesian_powers(sb.l)]
                     for i, j, k in cartesian_powers(sa.l)])
