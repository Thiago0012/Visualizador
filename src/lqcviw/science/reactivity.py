"""Reatividade na DFT conceitual: índices globais e funções de Fukui.

Índices: Parr e Pearson, J. Am. Chem. Soc. 105, 7512 (1983), com η = I − A; Parr, Szentpály e Liu, J. Am. Chem. Soc. 121, 1922 (1999);
Gázquez, Cedillo e Vela, J. Phys. Chem. A 111, 1966 (2007). Fukui condensada: Yang e Mortier, J. Am. Chem. Soc. 108, 5708 (1986).
Descritor dual: Morell, Grand e Toro-Labbé, J. Phys. Chem. A 109, 205 (2005).
"""
from dataclasses import dataclass

import numpy as np

from .hirshfeld import integrate


@dataclass
class Reactivity:
    """Resultado de três cálculos na mesma geometria, com N, N + 1 e N − 1 elétrons. Energias em Eh."""
    ionization: float
    affinity: float
    fukui: np.ndarray           # (átomos, 2): f+ e f−
    note: str = ""


def koopmans(orbitals):
    """(I, A) ≈ (−E do HOMO, −E do LUMO), ou None quando falta algum dos dois."""
    if orbitals.fractional:
        return None
    occ, vir = [], []
    for s in (False, True):
        e, h = orbitals.spin(s)[0], orbitals.homo(s)
        if e is None:
            continue
        if h is not None:
            occ.append(float(e[h]))
        k = 0 if h is None else h + 1
        if k < len(e):
            vir.append(float(e[k]))
    return (-max(occ), -min(vir)) if occ and vir else None


def indices(i, a):
    """{nome: (valor em Eh ou Eh⁻¹, símbolo, dimensão)}; dimensão 1 = energia, −1 = inverso, 0 = número."""
    hard = i - a
    if hard <= 0:
        raise ValueError("a energia de ionização não supera a afinidade eletrônica; os índices não se aplicam")
    mu = -(i + a) / 2
    return {
        "Energia de ionização": (i, "I", 1), "Afinidade eletrônica": (a, "A", 1),
        "Potencial químico": (mu, "μ", 1), "Eletronegatividade": (-mu, "χ", 1), "Dureza": (hard, "η = I − A", 1), "Maciez": (1 / hard, "S = 1/η", -1),
        "Eletrofilicidade": (mu ** 2 / (2 * hard), "ω", 1), "Poder doador": ((3 * i + a) ** 2 / (16 * hard), "ω⁻", 1), "Poder aceitador": ((i + 3 * a) ** 2 / (16 * hard), "ω⁺", 1),
        "Carga máxima recebida": (-mu / hard, "ΔN máx.", 0),
    }


def frontier(wfn):
    """((spin, HOMO), (spin, LUMO)): o ocupado mais alto e o virtual mais baixo entre os dois spins."""
    occ, vir = [], []
    for s, (e, o) in enumerate(zip(wfn.energies, wfn.occ)):
        o = np.asarray(o) > 1e-3
        if o.any():
            k = int(np.flatnonzero(o)[-1])
            occ.append((float(e[k]), s, k))
        if (~o).any():
            k = int(np.flatnonzero(~o)[0])
            vir.append((float(e[k]), s, k))
    if not occ or not vir:
        raise ValueError("faltam orbitais ocupados ou virtuais para a função de Fukui")
    return max(occ)[1:], min(vir)[1:]


def fukui_frontier(wfn, progress=None, cancel=None):
    """(átomos, 2) com f+ ≈ |LUMO|² e f− ≈ |HOMO|² divididas entre os átomos por Hirshfeld. Cada coluna soma 1."""
    (sh, h), (sl, u) = frontier(wfn)
    f, _ = integrate(wfn, lambda phi: np.stack([(phi @ wfn.coefs[sl][u]) ** 2, (phi @ wfn.coefs[sh][h]) ** 2], 1), progress=progress, cancel=cancel)
    return f
