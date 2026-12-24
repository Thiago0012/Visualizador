"""Contas curtas da química teórica: equilíbrio, potencial de redução, pKa e transferência de elétrons."""
import numpy as np

from ..core.units import HARTREE_EV, HARTREE_KCAL, KB, R, H
from .thermo import EH

SHE = {"4.28 V (Kelly, Cramer e Truhlar, 2006)": 4.28, "4.44 V (IUPAC, Trasatti, 1986)": 4.44}
# G do próton em água, 298,15 K, 1 mol/L: −6,28 (gás a 1 atm) + 1,89 (1 atm → 1 mol/L) − 265,9 (hidratação; Tissandier et al., 1998)
PROTON = (-6.28 + 1.89 - 265.9) / HARTREE_KCAL
EV = 1.602176634e-19


def equilibrium(dg, temperature):
    """K a partir de ΔG (Eh)."""
    return float(np.exp(-dg * EH / (R * temperature)))


def reduction_potential(g_ox, g_red, electrons, reference, protons=0, ph=0.0, temperature=298.15):
    """E (V) contra o eletrodo de referência para Ox + n e⁻ (+ m H⁺) → Red. Energias livres em Eh; com prótons, usa o próton em água a 1 mol/L."""
    if electrons < 1:
        raise ValueError("o número de elétrons deve ser pelo menos 1")
    dg = g_red - g_ox - protons * PROTON
    return float(-dg * HARTREE_EV / electrons - reference - protons / electrons * np.log(10) * KB * temperature / EV * ph)


def pka(g_acid, g_base, temperature=298.15):
    """pKa direto de HA → A⁻ + H⁺ com o próton experimental em água. Energias livres em solução, estado padrão de 1 mol/L, em Eh."""
    return float((g_base + PROTON - g_acid) * EH / (R * temperature * np.log(10)))


def pka_relative(g_acid, g_base, g_ref_acid, g_ref_base, pka_ref, temperature=298.15):
    """pKa pela troca de próton com um ácido de referência, HA + Ref⁻ → A⁻ + HRef."""
    return float(pka_ref + (g_base + g_ref_acid - g_acid - g_ref_base) * EH / (R * temperature * np.log(10)))


def marcus(coupling_cm, reorganization_ev, dg_ev, temperature=298.15):
    """(k em s⁻¹, barreira em eV) da teoria de Marcus não adiabática."""
    if reorganization_ev <= 0:
        raise ValueError("a energia de reorganização deve ser positiva")
    v = coupling_cm * H * 299792458.0 * 100
    lam, kt = reorganization_ev * EV, KB * temperature
    barrier = (dg_ev + reorganization_ev) ** 2 / (4 * reorganization_ev)
    return float(4 * np.pi ** 2 / H * v * v / np.sqrt(4 * np.pi * lam * kt) * np.exp(-barrier * EV / kt)), float(barrier)


def outer_reorganization(r1, r2, distance, optical, static, charge=1.0):
    """λ externa (eV) pelo modelo de duas esferas; raios e distância em Å."""
    if min(r1, r2, distance) <= 0 or min(optical, static) < 1:
        raise ValueError("raios, distância e constantes dielétricas inválidos")
    return float(14.3996454784 * charge ** 2 * (1 / (2 * r1) + 1 / (2 * r2) - 1 / distance) * (1 / optical - 1 / static))
