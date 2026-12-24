"""Respostas ao campo elétrico: polarizabilidade α e primeira hiperpolarizabilidade estática β, em ua.

β totalmente simétrico (Kleinman), na convenção de série de Taylor μ_i = μ⁰_i + α_ij F_j + ½ β_ijk F_j F_k.
O Gaussian imprime β com o sinal oposto a essa definição; os leitores o invertem.
    β_i = Σ_j β_ijj,   β_tot = |β|,   β∥ = (3/5) Σ_i μ_i β_i / |μ|,
    β_HRS = √(⟨β²_ZZZ⟩ + ⟨β²_XZZ⟩), a média sobre orientações do espalhamento hiper-Rayleigh com luz polarizada (Verbiest et al., 1997).
"""
from itertools import permutations

import numpy as np

GAUSSIAN = "; sinal oposto ao impresso, para seguir a definição β = ∂²μ/∂F²"
ORDER = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1), (0, 0, 2), (0, 1, 2), (1, 1, 2), (0, 2, 2), (1, 2, 2), (2, 2, 2))     # xxx xxy xyy yyy xxz xyz yyz xzz yzz zzz


def unpack(values):
    """Tensor 3 × 3 × 3 a partir dos dez componentes únicos na ordem do Gaussian."""
    b = np.zeros((3, 3, 3))
    for t, v in zip(ORDER, values):
        for p in set(permutations(t)):
            b[p] = v
    return b


def anisotropy(alpha):
    w = np.linalg.eigvalsh(alpha)
    return float(np.sqrt(((w[0] - w[1]) ** 2 + (w[1] - w[2]) ** 2 + (w[2] - w[0]) ** 2) / 2))


def vector(beta):
    return np.einsum("ijj->i", beta)


def hrs(beta):
    """(β_HRS, razão de despolarização ⟨β²_ZZZ⟩/⟨β²_XZZ⟩). Quadratura exata para o polinômio de grau 6 nas rotações."""
    c, w = np.polynomial.legendre.leggauss(6)
    t = np.arange(8) * np.pi / 4
    s = np.sqrt(1 - c * c)
    zz = xz = 0.0
    for ci, si, wi in zip(c, s, w):
        for p in t:
            z = np.array([si * np.cos(p), si * np.sin(p), ci])
            e1 = np.array([ci * np.cos(p), ci * np.sin(p), -si])
            e2 = np.array([-np.sin(p), np.cos(p), 0.0])
            v = np.einsum("ijk,j,k->i", beta, z, z)
            zz += wi * (v @ z) ** 2
            xz += wi * ((v @ e1) ** 2 + (v @ e2) ** 2) / 2      # média do terceiro ângulo
    zz, xz = zz / 16, xz / 16
    return float(np.sqrt(zz + xz)), float(zz / xz) if xz > 1e-12 else None


def describe(calc, alpha=None, beta=None, dipole=None, line=None, remark=""):
    """Acrescenta as propriedades escalares e os tensores ao cálculo."""
    if alpha is not None:
        calc.add("Tensor de polarizabilidade", np.asarray(alpha, float), "bohr³", line)
        calc.add("Polarizabilidade isotrópica", float(np.trace(alpha) / 3), "bohr³", line)
        calc.add("Anisotropia da polarizabilidade", anisotropy(alpha), "bohr³", line)
    if beta is not None:
        beta = np.where(np.abs(beta) < 1e-6, 0.0, beta)
        v = vector(beta)
        h, r = hrs(beta)
        note = "estática, simetria de Kleinman" + remark
        calc.add("Hiperpolarizabilidade β total", float(np.linalg.norm(v)), "ua", line, note=f"{note}; 1 ua = 8,6392·10⁻³³ esu")
        calc.add("Vetor de hiperpolarizabilidade", v, "ua", line, note=note)
        if dipole is not None and np.linalg.norm(dipole) > 1e-4:
            calc.add("Hiperpolarizabilidade β∥", float(0.6 * v @ dipole / np.linalg.norm(dipole)), "ua", line, note=f"{note}, projetada no dipolo")
        calc.add("Hiperpolarizabilidade β HRS", h, "ua", line, note=note)
        if r is not None and h > 0.1:
            calc.add("Razão de despolarização HRS", r, "", line)
