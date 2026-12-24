"""Parâmetros de deslocamento atômico: elipsoides térmicos medidos (CIF, PDB) ou calculados dos modos normais.

U é a matriz das médias ⟨u uᵀ⟩ (Å²) em eixos cartesianos. Convenções: R. W. Grosse-Kunstleve e P. D. Adams, J. Appl. Cryst. 35, 477 (2002).
Dos modos: U_i = Σ_k ħ/(4πc ν̃_k) coth(hcν̃_k/2k_BT) l_ik l_ikᵀ, com l normalizado para massa em u.
"""
from dataclasses import dataclass

import numpy as np

from ..core.elements import ISOTOPE_MASSES

KEYS = {"U": "do arquivo", "U_calc": "calculados dos modos"}


def from_cif(values, cell, kind="U"):
    """U cartesiano de (U11, U22, U33, U12, U13, U23) na convenção do CIF (eixos recíprocos unitários). ``kind``: U, B ou beta."""
    v = np.asarray(values, float)
    m = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
    cell = np.asarray(cell, float)
    if kind == "beta":
        return cell.T @ (m / (2 * np.pi ** 2)) @ cell
    if kind == "B":
        m = m / (8 * np.pi ** 2)
    a = cell.T * np.linalg.norm(np.linalg.inv(cell), axis=0)        # colunas a_k·|a*_k|
    return a @ m @ a.T


def rotate(u, w, cell):
    """U de um átomo gerado pela operação de simetria de parte rotacional ``w`` (coordenadas fracionárias)."""
    r = cell.T @ np.asarray(w, float) @ np.linalg.inv(cell.T)
    return r @ u @ r.T


def from_modes(modes, numbers, temperature=298.15, cutoff=10.0, masses=None):
    """U (N, 3, 3) dos modos normais. Modos abaixo de ``cutoff`` (cm⁻¹) e imaginários ficam de fora."""
    if modes is None or modes.vectors is None:
        raise ValueError("o arquivo não traz os vetores dos modos normais")
    if temperature < 0:
        raise ValueError("a temperatura não pode ser negativa")
    m = np.asarray(ISOTOPE_MASSES[np.asarray(numbers)] if masses is None else masses, float)
    out = np.zeros((len(m), 3, 3))
    for v, d in zip(modes.freqs, np.asarray(modes.vectors, float)):
        if v < max(cutoff, 1e-3):
            continue
        norm = float((m[:, None] * d ** 2).sum())
        if norm < 1e-12:
            continue
        q2 = 16.857629 / v / (np.tanh(1.4387769 * v / (2 * temperature)) if temperature > 0 else 1.0)
        out += q2 / norm * d[:, :, None] * d[:, None, :]
    return out


def values(frame, key="U"):
    """Matrizes de ``frame``, ou None. Uma lista que não corresponde aos átomos é ignorada."""
    u = frame.info.get(key) if frame is not None else None
    if u is None:
        return None
    u = np.asarray(u, float)
    return u if u.shape == (len(frame.numbers), 3, 3) and np.isfinite(u).any() else None


@dataclass(eq=False)
class Principal:
    values: np.ndarray      # (N, 3) valores principais, crescentes, Å²
    axes: np.ndarray        # (N, 3, 3) eixos nas colunas
    good: np.ndarray        # (N,) positiva definida
    known: np.ndarray       # (N,) informada

    @property
    def ueq(self):
        return self.values.mean(1)


def principal(u):
    u = np.asarray(u, float)
    known = np.isfinite(u).all((1, 2))
    w, v = np.linalg.eigh(np.where(known[:, None, None], (u + np.transpose(u, (0, 2, 1))) / 2, 0))
    good = known & (w[:, 0] > 1e-7)
    v[np.linalg.det(v) < 0, :, 0] *= -1
    w[~known] = np.nan
    return Principal(w, v, good, known)


def probability_scale(p):
    """Fator que leva o desvio quadrático médio à superfície que contém a probabilidade ``p`` (0 a 1): 1,5382 para 50 %."""
    from scipy.stats import chi2
    if not 0 < p < 1:
        raise ValueError("a probabilidade deve ficar entre 0 e 1")
    return float(np.sqrt(chi2.ppf(p, 3)))


def rigid_bonds(frame, u, bonds):
    """Teste da ligação rígida de Hirshfeld: [(a, b, distância, z²_a, z²_b, |Δ|)] em Å e Å².

    Entre átomos de massa parecida, os deslocamentos ao longo da ligação devem ser quase iguais: |Δ| até 0,001 Å² em medidas
    muito boas (F. L. Hirshfeld, Acta Cryst. A32, 239, 1976). Pares com hidrogênio não entram.
    """
    out, x = [], frame.coords
    for b in bonds:
        if b.kind not in ("covalent", "aromatic", "coordination") or 1 in (frame.numbers[b.a], frame.numbers[b.b]):
            continue
        d = x[b.b] - x[b.a]
        if frame.cell is not None:
            d = d + np.asarray(b.shift) @ frame.cell
        r = np.linalg.norm(d)
        za, zb = (float(d @ u[i] @ d) / r ** 2 for i in (b.a, b.b))
        if np.isfinite(za + zb):
            out.append((b.a, b.b, float(r), za, zb, abs(za - zb)))
    return out
