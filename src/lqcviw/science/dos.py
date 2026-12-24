"""Composição de orbitais e densidade de estados total (DOS), projetada (PDOS) e de sobreposição (OPDOS).

Mulliken:  c_i(A) = Σ_{μ∈A} C_μi (S C)_μi                       (R. S. Mulliken, J. Chem. Phys. 23, 1833, 1955)
Löwdin:    c_i(A) = Σ_{μ∈A} [(S^½ C)_μi]²                        (P.-O. Löwdin, J. Chem. Phys. 18, 365, 1950)
DOS(E) = Σ_i g(E − ε_i);   PDOS_A(E) = Σ_i c_i(A) g(E − ε_i)
OPDOS_AB(E) = Σ_i 2 Σ_{μ∈A,ν∈B} C_μi S_μν C_νi g(E − ε_i)       (R. Hoffmann, Rev. Mod. Phys. 60, 601, 1988)

A soma de c_i(A) sobre todos os átomos é 1 para cada orbital. Em moléculas a DOS é só o alargamento de níveis discretos.
"""
import numpy as np

from ..core.elements import SYMBOLS
from ..core.units import HARTREE_EV
from .spectra import profile

SHELL = "spdfghi"


def ao_contributions(wfn, spin=0, method="lowdin"):
    """Contribuição de cada função de base em cada orbital: (nmo, nbf)."""
    c, S = wfn.coefs[spin], wfn.overlap()
    if method == "mulliken":
        return c * (c @ S)
    w, v = np.linalg.eigh(S)
    return (c @ ((v * np.sqrt(np.clip(w, 0, None))) @ v.T)) ** 2


def groups(wfn, by="element", selection=()):
    """{nome: máscara das funções de base}, por elemento, elemento e camada, átomo ou seleção."""
    at = wfn.atom_of_ao
    l = np.repeat([s.l for s in wfn.shells], [s.size for s in wfn.shells])
    z = wfn.numbers[at]
    if by == "selection":
        m = np.isin(at, list(selection))
        return {"Seleção": m, "Restante": ~m} if m.any() and not m.all() else {"Todos": np.ones(len(at), bool)}
    if by == "atom":
        return {f"{SYMBOLS[wfn.numbers[a]]}{a + 1}": at == a for a in (sorted(selection) or range(len(wfn.numbers)))}
    out = {}
    for e in sorted(set(wfn.numbers.tolist()), key=lambda q: -q):
        if by == "element":
            out[SYMBOLS[e]] = z == e
        else:
            for k in sorted(set(l[z == e].tolist())):
                out[f"{SYMBOLS[e]} {SHELL[k]}"] = (z == e) & (l == k)
    return out


def composition(wfn, spin, mo, method="lowdin", threshold=0.01):
    """[(átomo, camada, fração)] de um orbital, em ordem decrescente e acima de ``threshold``."""
    c, S = wfn.coefs[spin][mo], wfn.overlap()
    if method == "mulliken":
        p = c * (S @ c)
    else:
        w, v = np.linalg.eigh(S)
        p = (v @ (np.sqrt(np.clip(w, 0, None)) * (v.T @ c))) ** 2
    at = wfn.atom_of_ao
    l = np.repeat([s.l for s in wfn.shells], [s.size for s in wfn.shells])
    tot = {}
    for a, k, q in zip(at, l, p):
        tot[int(a), int(k)] = tot.get((int(a), int(k)), 0) + float(q)
    return sorted(((a, SHELL[k], q) for (a, k), q in tot.items() if abs(q) >= threshold), key=lambda t: -abs(t[2]))


def curve(energies, weights, x, fwhm=0.5, shape="gauss"):
    """Curva em estados/eV sobre ``x`` (eV)."""
    e = np.asarray(energies) * HARTREE_EV
    near = (e > x[0] - 20 * fwhm) & (e < x[-1] + 20 * fwhm)
    g = np.zeros_like(x)
    for a, b in zip(e[near], np.asarray(weights)[near]):
        if b:
            g += b * profile(x - a, fwhm, shape)
    return g


def overlap_population(wfn, spin, a, b):
    """2 Σ_{μ∈A,ν∈B} C_μi S_μν C_νi para cada orbital i. Positivo: ligante; negativo: antiligante."""
    c, S = wfn.coefs[spin], wfn.overlap()
    return 2 * np.einsum("im,mn,in->i", c[:, a], S[np.ix_(a, b)], c[:, b], optimize=True)
