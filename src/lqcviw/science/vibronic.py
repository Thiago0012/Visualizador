"""Estrutura vibracional de bandas eletrônicas: osciladores deslocados ou, com as frequências dos dois estados, Franck–Condon com Duschinsky.

Osciladores deslocados: mesmas frequências e modos nos dois estados.

ΔQ é a diferença entre as duas geometrias projetada nos modos normais; S = ωΔQ²/2ħ (Huang–Rhys) e λ = Σ S ħω.
Perfil no domínio do tempo (Lax, J. Chem. Phys. 20, 1752, 1952): L(ω) = FT exp{Σ S [(n̄+1)(e^{−iωt} − 1) + n̄(e^{iωt} − 1)]}.

Duschinsky: Q_i = J Q_f + K. O perfil é a transformada de Fourier de Tr[ρ_i e^{iH_i t} e^{−iH_f t}], com os propagadores de Mehler dos dois
estados integrados analiticamente (forma equivalente em A. Baiardi, J. Bloino e V. Barone, J. Chem. Theory Comput. 9, 4097, 2013).
Nenhum dos dois inclui Herzberg–Teller nem anarmonicidade.
"""
from dataclasses import dataclass, replace

import numpy as np

from ..core.elements import ISOTOPE_MASSES
from ..core.geometry import kabsch
from ..core.units import AMU, C, H
from .spectra import HCK


@dataclass
class Coupling:
    freqs: np.ndarray           # cm⁻¹, só modos reais
    modes: list                 # índice de cada modo no cálculo de frequências
    delta: np.ndarray           # deslocamento adimensional
    captured: float             # fração do deslocamento descrita pelos modos
    skipped: int

    @property
    def huang_rhys(self):
        return self.delta ** 2 / 2

    @property
    def reorganization(self):
        """λ em cm⁻¹."""
        return float(self.huang_rhys @ self.freqs)


def placed(calc):
    """Modos normais de um cálculo com a geometria a que pertencem, ou None."""
    m = calc.modes
    if m is None or m.vectors is None or getattr(m, "phonon", False):
        return None
    return m if m.frame is not None else replace(m, frame=calc.frames[-1])


def coupling(modes, other):
    """Deslocamento entre ``modes.frame`` e a geometria ``other`` (mesma ordem de átomos)."""
    f = modes.frame
    if modes.vectors is None or f is None:
        raise ValueError("o arquivo de frequências não traz os modos normais")
    if len(f.numbers) != len(other.numbers) or (f.numbers != other.numbers).any():
        raise ValueError("as duas geometrias precisam ter os mesmos átomos, na mesma ordem")
    m = ISOTOPE_MASSES[f.numbers]
    r, t, _ = kabsch(other.coords, f.coords, m)
    d = ((other.coords @ r.T + t - f.coords) * np.sqrt(m)[:, None]).ravel()        # √u·Å
    k = [i for i, v in enumerate(modes.freqs) if v > 0]
    L = np.asarray(modes.vectors)[k] * np.sqrt(m)[None, :, None]
    L = L.reshape(len(k), -1)
    L /= np.linalg.norm(L, axis=1)[:, None]
    q = L @ d
    nu = np.asarray(modes.freqs, float)[k]
    # Δ = ΔQ √(ω/ħ), com ω = 2πcν̃
    delta = q * 1e-10 * np.sqrt(AMU) * np.sqrt(4 * np.pi ** 2 * C * 100 * nu / H)
    total = float(d @ d)
    return Coupling(nu, k, delta, float(q @ q) / total if total > 1e-12 else 1.0, len(modes.freqs) - len(k))


def lineshape(c, fwhm=300.0, temperature=298.15, step=2.0):
    """(deslocamento em relação à 0–0 em cm⁻¹, perfil com área 1). Positivo no sentido da absorção."""
    if fwhm < 4 * step:
        step = fwhm / 4
    s, nu = c.huang_rhys, c.freqs
    n = 1 / np.expm1(np.maximum(HCK * nu / max(temperature, 1e-3), 1e-9))
    width = np.sqrt((s * nu ** 2 * (2 * n + 1)).sum())
    span = 2 * (c.reorganization + 10 * width + 10 * fwhm)
    N = int(2 ** np.ceil(np.log2(max(1024, 2 * span / step))))
    if N > 2 ** 21:
        raise ValueError("deslocamento grande demais para o modelo harmônico: confira se as geometrias correspondem à mesma molécula na mesma conformação")
    t = np.fft.fftfreq(N, step) * 2 * np.pi         # rad·cm
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    g = -0.5 * (sigma * t) ** 2
    e = np.zeros(N, complex)
    for S, w, q in zip(s, nu, n):
        if S > 1e-8:
            p = np.exp(-1j * w * t)
            e += S * ((q + 1) * (p - 1) + q * (p.conj() - 1))
    # a transformada direta com sinal +i equivale à inversa do NumPy
    y = np.fft.ifft(np.exp(g + e)).real / step
    x = np.fft.fftfreq(N, 1 / (N * step))
    o = np.argsort(x)
    return x[o], np.maximum(y[o], 0)


@dataclass(eq=False)
class Duschinsky:
    """Q_i = J Q_f + K, do estado inicial para o final; K em unidades em que H = ½(P² + ν̃²Q²), em cm⁻¹."""
    initial: np.ndarray         # cm⁻¹
    final: np.ndarray
    J: np.ndarray
    K: np.ndarray
    captured: float             # fração do deslocamento descrita pelos modos
    imaginary: int              # frequências imaginárias tomadas em módulo

    @property
    def zero_point(self):
        """Energia de ponto zero do estado final menos a do inicial, cm⁻¹."""
        return float((self.final.sum() - self.initial.sum()) / 2)

    @property
    def reorganization(self):
        """Relaxação no estado final depois de uma transição vertical do mínimo do inicial, cm⁻¹."""
        q = np.linalg.solve(self.J, -self.K)
        return float(0.5 * (self.final ** 2 * q ** 2).sum())

    @property
    def mixing(self):
        """Quanto cada modo final se espalha pelos iniciais: 1 − maior quadrado da coluna de J."""
        return 1 - (self.J ** 2).max(0)


def duschinsky(initial, final):
    """Relação entre os modos normais de dois estados (``Modes`` com geometria), depois de sobrepor as geometrias."""
    f, g = initial.frame, final.frame
    if initial.vectors is None or final.vectors is None or f is None or g is None:
        raise ValueError("falta um dos conjuntos de modos normais")
    if len(f.numbers) != len(g.numbers) or (f.numbers != g.numbers).any():
        raise ValueError("as duas geometrias precisam ter os mesmos átomos, na mesma ordem")
    if len(initial.freqs) != len(final.freqs):
        raise ValueError("os dois estados têm números diferentes de modos: confira se as duas análises vibracionais são completas")
    sm = np.sqrt(ISOTOPE_MASSES[f.numbers])
    r, t, _ = kabsch(g.coords, f.coords, sm ** 2)

    def basis(m, rot):
        L = np.asarray(m.vectors, float) @ rot.T * sm[None, :, None]
        L = L.reshape(len(L), -1)
        return L / np.linalg.norm(L, axis=1)[:, None]
    a, b = basis(initial, np.eye(3)), basis(final, r)
    d = ((g.coords @ r.T + t - f.coords) * sm[:, None]).ravel()
    J, q = a @ b.T, a @ d
    if abs(np.linalg.det(J)) < 0.5:
        raise ValueError("os modos dos dois estados não descrevem o mesmo espaço: confira a ordem dos átomos e a conformação")
    vi, vf = (np.abs(np.asarray(m.freqs, float)) for m in (initial, final))
    if min(vi.min(), vf.min()) < 1e-3:
        raise ValueError("há modos de frequência nula nas análises vibracionais")
    total = float(d @ d)
    return Duschinsky(vi, vf, J, q * 1e-10 * np.sqrt(AMU * 4 * np.pi ** 2 * C * 100 / H), float(q @ q) / total if total > 1e-12 else 1.0,
                      int((np.asarray(initial.freqs) < 0).sum() + (np.asarray(final.freqs) < 0).sum()))


def _correlation(d, t, temperature):
    """Tr[ρ_i e^{iH_i t} e^{−iH_f t}] sem as energias eletrônicas; ``t`` crescente a partir de 0, em rad·cm."""
    beta = HCK / max(temperature, 1e-3)
    vi, vf, J, K = d.initial, d.final, d.J, d.K
    n, w, out = len(vi), np.empty(len(t), complex), np.empty(len(t), complex)
    size = max(1, int(4e6 / n ** 2))
    for a in range(0, len(t), size):
        s = t[a:a + size, None]
        # Estado inicial, com tempo complexo β − it. As exponenciais decrescentes evitam estouro.
        e = np.exp(-vi * (beta - 1j * s))
        tanh = (1 - e) / (1 + e)
        Di, Ci = vi * tanh, vi / tanh
        half = vf * s / 2
        tan = 1j * np.tan(half)
        JD = np.einsum("km,tk,kn->tmn", J, Di, J, optimize=True)
        JC = np.einsum("km,tk,kn->tmn", J, Ci, J, optimize=True)
        k = np.arange(n)
        JD[:, k, k] += vf * tan
        JC = JC * tan[:, :, None]
        JC[:, k, k] += vf
        lin = (Di * K) @ J
        expo = -(Di * K * K).sum(1) + (lin * np.linalg.solve(JD, lin[:, :, None])[:, :, 0]).sum(1)
        su, lu = np.linalg.slogdet(JD)
        sv, lv = np.linalg.slogdet(JC)
        # a_i/Z_i²: ν/sinh(ντ)·4 senh²(βν/2), sem a fase do ponto zero, que entra em separado
        pre = np.log(2 * vi) - np.log(1 - e * e) + 2 * np.log(-np.expm1(-beta * vi))
        cos = np.log(vf / 2) - 2 * np.log(np.abs(np.cos(half)))
        w[a:a + size] = (pre + cos).sum(1) - lu - lv - np.log(su) - np.log(sv)
        out[a:a + size] = expo
    # A raiz quadrada segue a fase contínua a partir de t = 0.
    root = w.real / 2 + 0.5j * np.unwrap(w.imag)
    return np.exp(root - root[0] + out - out[0] + 0.5j * vi.sum() * t)


def duschinsky_lineshape(d, fwhm=300.0, temperature=298.15):
    """(energia em relação à 0–0 em cm⁻¹, perfil com área 1), positivo no sentido em que o estado final ganha vibração."""
    beta = HCK / max(temperature, 1e-3)
    # Média e variância exatas de H_f − H_i no estado inicial, para escolher a janela.
    q2 = 1 / (2 * d.initial * np.tanh(np.maximum(beta * d.initial / 2, 1e-9)))
    Ji = np.linalg.inv(d.J)
    F = Ji.T @ (d.final[:, None] ** 2 * Ji)
    grad = F @ d.K
    G = F - np.diag(d.initial ** 2)
    mean = 0.5 * (np.diag(G) @ q2 + d.K @ F @ d.K) - d.zero_point
    var = (grad ** 2) @ q2 + 0.5 * np.einsum("ij,i,j->", G ** 2, q2, q2)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    span = 2 * (abs(mean) + 12 * np.sqrt(var) + 12 * sigma + 2 * max(d.initial.max(), d.final.max()))
    dt, top = 2 * np.pi / span, 6 / sigma
    m = int(np.ceil(top / dt)) + 1
    if m * len(d.initial) ** 2 > 6e8:
        raise ValueError("cálculo grande demais: aumente a largura da banda ou use os osciladores deslocados")
    t = np.arange(m) * dt
    c = _correlation(d, t, temperature) * np.exp(-0.5 * (sigma * t) ** 2) * np.exp(1j * d.zero_point * t)
    c[0] /= 2
    N = int(2 ** np.ceil(np.log2(max(m, 12 * span / fwhm))))
    y = np.fft.fftshift(np.fft.ifft(c, N).real) * N * dt / np.pi
    x = np.fft.fftshift(np.fft.fftfreq(N, 1 / span))
    return x, np.maximum(y, 0)


def bands(c, origin, fwhm=300.0, temperature=298.15, back=None):
    """{absorção, emissão: (cm⁻¹, intensidade normalizada)}. ``origin``: transição 0–0 em cm⁻¹.

    ``c``: Coupling, ou Duschinsky do estado de baixo para o de cima, com ``back`` no sentido contrário.
    """
    up = duschinsky_lineshape(c, fwhm, temperature) if isinstance(c, Duschinsky) else lineshape(c, fwhm, temperature)
    down = duschinsky_lineshape(back, fwhm, temperature) if back is not None else up
    out = {}
    for name, e, y, power in (("absorção", origin + up[0], up[1], 1), ("emissão", (origin - down[0])[::-1], down[1][::-1], 3)):
        v = y * np.maximum(e, 0) ** power
        k = v > 1e-5 * v.max()
        lo, hi = np.flatnonzero(k)[[0, -1]]
        out[name] = (e[lo:hi + 1], v[lo:hi + 1] / v.max())
    return out
