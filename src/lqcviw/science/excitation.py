"""Análise de uma excitação a partir das amplitudes ocupado → virtual: buraco, elétron, orbitais naturais de transição e transferência de carga.

Com T a matriz ocupado × virtual de norma 1, a densidade do buraco é C_o T Tᵀ C_oᵀ e a do elétron, C_v Tᵀ T C_vᵀ. A decomposição em valores
singulares de T dá os orbitais naturais de transição (Martin, J. Chem. Phys. 118, 4775, 2003). Os números de transferência de carga
Ω_AB = Σ_{μ∈A, ν∈B} |S^½ C_o T C_vᵀ S^½|²_μν somam a parcela do elétron que sai de A e chega a B (Plasser e Lischka, J. Chem. Theory Comput. 8,
2777, 2012), aqui em base de Löwdin.
"""
import copy
from dataclasses import dataclass

import numpy as np

from ..core.units import BOHR


@dataclass(eq=False)
class Excitation:
    hole: np.ndarray            # fração por átomo, soma 1
    electron: np.ndarray
    transfer: np.ndarray        # Ω_AB, soma 1
    centroids: tuple            # posições médias do buraco e do elétron, Å
    pairs: object               # Wavefunction com os pares naturais: buraco e partícula alternados, ocupação = peso
    weights: list               # por spin, pesos dos pares
    dipole: np.ndarray          # momento de dipolo de transição (ua), sem o fator de spin
    norm: float                 # parcela da excitação que o arquivo imprime
    density: object             # Wavefunction auxiliar com as densidades "buraco" e "elétron"

    @property
    def distance(self):
        return float(np.linalg.norm(self.centroids[1] - self.centroids[0]))

    @property
    def participation(self):
        """Número efetivo de pares naturais: 1 quando um só par descreve a excitação."""
        w = np.concatenate(self.weights)
        return float(1 / (w ** 2).sum())

    def charge_transfer(self, groups=None):
        """Parcela da excitação em que buraco e elétron estão em átomos (ou grupos de átomos) diferentes."""
        o = self.transfer
        if groups is not None:
            g = np.asarray(groups)
            return float(o[g[:, None] != g[None]].sum())
        return float(o.sum() - np.trace(o))


def analyse(wfn, amplitudes, closed=None):
    """``amplitudes``: [(spin, ocupado, virtual, coeficiente)] com sinal. ``closed``: os orbitais α e β são os mesmos."""
    closed = not wfn.unrestricted if closed is None else closed
    norm = sum(c * c for *_, c in amplitudes)
    if not norm > 0.05:
        raise ValueError("o arquivo não traz os coeficientes desta excitação")
    if max(max(i, a) for _, i, a, _ in amplitudes) >= min(len(c) for c in wfn.coefs):
        raise ValueError("a função de onda não tem todos os orbitais desta excitação")
    f = 1 / np.sqrt(norm)
    S = wfn.overlap()
    w, v = np.linalg.eigh(S)
    half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    at, n = np.eye(len(wfn.numbers))[wfn.atom_of_ao], len(wfn.numbers)
    dh, de, omega = np.zeros_like(S), np.zeros_like(S), np.zeros((n, n))
    r = [wfn._moment(k) for k in range(3)]
    mu = np.zeros(3)
    coefs, occ, weights = [], [], []
    for s, C in enumerate(wfn.coefs):
        mine = [(i, a, c * f) for q, i, a, c in amplitudes if q == s or closed]
        if not mine:
            coefs.append(np.zeros((0, wfn.nbf)))
            occ.append(np.zeros(0))
            weights.append(np.zeros(0))
            continue
        io, iv = sorted({i for i, _, _ in mine}), sorted({a for _, a, _ in mine})
        T = np.zeros((len(io), len(iv)))
        for i, a, c in mine:
            T[io.index(i), iv.index(a)] += c
        co, cv = C[io], C[iv]
        M = co.T @ T @ cv
        dh += co.T @ T @ T.T @ co
        de += cv.T @ T.T @ T @ cv
        omega += at.T @ (half @ M @ half) ** 2 @ at
        mu += [float((M * q).sum()) for q in r]
        u, sv, vt = np.linalg.svd(T, full_matrices=False)
        keep = sv ** 2 > 1e-6
        pair = np.empty((2 * int(keep.sum()), wfn.nbf))
        pair[0::2], pair[1::2] = (u.T @ co)[keep], (vt @ cv)[keep]
        coefs.append(pair)
        occ.append(np.repeat(sv[keep] ** 2, 2))
        weights.append(sv[keep] ** 2)
    pick = lambda d: np.einsum("ij,ji->i", half @ d, half) @ at
    center = lambda d: np.array([(d * q).sum() for q in r]) * BOHR
    pairs = _derived(wfn, coefs, occ)
    aux = _derived(wfn, wfn.coefs, wfn.occ)
    aux.density_override = {"total": dh}
    other = _derived(wfn, wfn.coefs, wfn.occ)
    other.density_override = {"total": de}
    return Excitation(pick(dh), pick(de), omega, (center(dh), center(de)), pairs, weights, mu, float(norm), (aux, other))


def _derived(w, coefs, occ):
    q = copy.copy(w)
    q.coefs, q.occ, q.energies = coefs, occ, [np.zeros(len(c)) for c in coefs]
    q.symmetries, q.density_override = [None] * len(coefs), None
    return q


def oscillator_strength(x, energy, closed):
    """f = ⅔ ΔE |μ|² (ua). Em camada fechada, o singleto leva √2 no dipolo."""
    return float(2 / 3 * energy * (x.dipole ** 2).sum() * (2 if closed else 1))
