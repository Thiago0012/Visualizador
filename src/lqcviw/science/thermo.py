"""Termoquímica de gás ideal: translação, rotor rígido, vibrações harmônicas e correções de baixa frequência.

Fundamentos: McQuarrie, Statistical Mechanics. Quase-RRHO: Grimme, Chem. Eur. J. 18, 9955 (2012), rotor livre com
peso 1/(1+(ω₀/ω)⁴). Truhlar: Ribeiro et al., JPCB 115, 14556 (2011), frequências abaixo de ω₀ elevadas a ω₀ na entropia.
Frequências imaginárias nunca entram nas somas vibracionais.
"""
from dataclasses import dataclass

import numpy as np

from ..core.elements import ISOTOPE_MASSES
from ..core.geometry import principal_axes
from ..core.units import AMU, ATM, C, H, HARTREE_KJ, KB, NA, R

EH = HARTREE_KJ * 1000          # J/mol por Eh
METHODS = {"rrho": "RRHO (harmônico)", "grimme": "Quase-RRHO de Grimme", "truhlar": "Quase-harmônico de Truhlar"}


@dataclass
class Thermo:
    temperature: float
    pressure: float             # atm; None em solução 1 mol/L
    zpe: float                  # Eh
    e_therm: float              # correção U − E_el, inclui ZPE
    h_corr: float
    s_trans: float              # J/(mol K)
    s_rot: float
    s_vib: float
    s_elec: float
    g_corr: float
    method: str
    sigma: int
    skipped: int                # frequências imaginárias excluídas
    note: str = ""

    @property
    def s(self):
        return self.s_trans + self.s_rot + self.s_vib + self.s_elec


def is_linear(coords, masses):
    _, val, _ = principal_axes(coords, masses)
    return len(masses) > 1 and val[0] < 1e-3 * max(val[-1], 1e-9)


def ideal_gas(frame, freqs, multiplicity=1, temperature=298.15, pressure=1.0, sigma=1, method="rrho", cutoff=100.0,
              masses=None, scale=1.0, concentration=None):
    """Correções térmicas. ``concentration`` (mol/L) substitui a pressão como estado padrão."""
    T = float(temperature)
    if T <= 0 or sigma < 1 or (concentration is None and pressure <= 0) or (concentration is not None and concentration <= 0):
        raise ValueError("temperatura, estado padrão e número de simetria devem ser positivos")
    m = np.asarray(ISOTOPE_MASSES[frame.numbers] if masses is None else masses, float)
    if (m <= 0).any():
        raise ValueError("há átomos sem massa definida")
    nu = np.asarray(freqs, float) * scale
    skipped = int((nu < 0).sum())
    nu = nu[nu > 0]
    M = m.sum() * AMU
    v = R * T / (pressure * ATM) if concentration is None else 1e-3 / concentration      # m³/mol
    q_t = (2 * np.pi * M * KB * T / H ** 2) ** 1.5 * v / NA
    s_t = R * (np.log(q_t) + 2.5)
    atom = len(m) == 1
    s_r = u_r = 0.0
    inertia = None
    if not atom:
        _, val, _ = principal_axes(frame.coords, m)
        inertia = val * AMU * 1e-20
        if is_linear(frame.coords, m):
            q_r = 8 * np.pi ** 2 * inertia[-1] * KB * T / (sigma * H ** 2)
            s_r, u_r = R * (np.log(q_r) + 1), R * T
        else:
            q_r = np.sqrt(np.pi) / sigma * np.prod(np.sqrt(8 * np.pi ** 2 * inertia * KB * T / H ** 2))
            s_r, u_r = R * (np.log(q_r) + 1.5), 1.5 * R * T
    theta = H * C * 100 * nu / KB
    zpe = 0.5 * R * theta.sum()
    x = theta / T
    u_v = R * (theta / np.expm1(x)).sum() if len(nu) else 0.0

    def s_harm(t):
        return R * (t / np.expm1(t) - np.log1p(-np.exp(-t)))
    if method == "truhlar":
        s_v = s_harm(H * C * 100 * np.maximum(nu, cutoff) / KB / T).sum()
    elif method == "grimme" and not atom:
        mu = H / (8 * np.pi ** 2 * C * 100 * nu)
        b = inertia.mean()
        mu = mu * b / (mu + b)
        s_free = R * (0.5 + np.log(np.sqrt(8 * np.pi ** 3 * mu * KB * T / H ** 2)))
        w = 1 / (1 + (cutoff / nu) ** 4)
        s_v = (w * s_harm(x) + (1 - w) * s_free).sum()
    else:
        s_v = s_harm(x).sum() if len(nu) else 0.0
    s_e = R * np.log(max(1, multiplicity))
    u = zpe + u_v + u_r + 1.5 * R * T
    h = u + R * T
    s = s_t + s_r + s_v + s_e
    return Thermo(T, None if concentration else pressure, zpe / EH, u / EH, h / EH, s_t, s_r, float(s_v), s_e, (h - T * s) / EH, method, sigma,
                  skipped, f"estado padrão de {concentration:g} mol/L" if concentration else f"gás ideal a {pressure:g} atm")


def standard_state_shift(temperature=298.15):
    """RT ln(V₁atm/1 L) em Eh por molécula: converte G de 1 atm para 1 mol/L (≈ 1,89 kcal/mol a 298 K)."""
    return R * temperature * np.log(R * temperature / ATM * 1000) / EH


def boltzmann(energies_eh, temperature=298.15, degeneracies=None):
    """Populações normalizadas. Use energias livres para populações termodinâmicas."""
    e = np.asarray(energies_eh, float)
    g = np.ones(len(e)) if degeneracies is None else np.asarray(degeneracies, float)
    w = g * np.exp(-(e - e.min()) * EH / (R * temperature))
    return w / w.sum()


def eyring(dg_eh, temperature=298.15, kappa=1.0):
    """k = κ (k_B T/h) exp(−ΔG‡/RT) em s⁻¹ (unimolecular, ou pseudo-unimolecular no estado padrão de ΔG‡)."""
    return kappa * KB * temperature / H * np.exp(-dg_eh * EH / (R * temperature))


def wigner(imaginary_cm, temperature=298.15):
    """Coeficiente de transmissão de Wigner. Confiável apenas quando κ ≲ 2."""
    u = H * C * 100 * abs(imaginary_cm) / (KB * temperature)
    return 1 + u * u / 24


def compatibility(calcs):
    """Motivos pelos quais as energias destes cálculos não devem ser subtraídas. Lista vazia: nada detectado."""
    out = []
    levels = {c.level for c in calcs}
    if None in levels:
        out.append("há cálculos sem nível de teoria identificado")
    if len(levels - {None}) > 1:
        out.append("níveis de teoria diferentes: " + "; ".join(sorted(l for l in levels if l)))
    progs = {c.value("Programa") for c in calcs} - {None}
    if len(progs) > 1:
        out.append("programas diferentes (grades e aproximações podem não coincidir): " + ", ".join(sorted(progs)))
    temps = {round(t, 2) for t in (c.value("Temperatura") for c in calcs) if t is not None}
    if len(temps) > 1:
        out.append("temperaturas diferentes: " + ", ".join(f"{t:g} K" for t in sorted(temps)))
    if any(c.status == "falhou" for c in calcs):
        out.append("há cálculos com terminação anormal")
    return out


QUANTITIES = {"E": "Energia eletrônica", "E+ZPE": "E + ZPE", "H": "Entalpia H", "G": "Energia livre G"}


def quantity(calc, name):
    """Valor em Eh ou None quando o arquivo não o contém."""
    if name == "E":
        return calc.energy
    if name == "E+ZPE":
        z = calc.value("Energia de ponto zero")
        return None if z is None or calc.energy is None else calc.energy + z
    return calc.value(QUANTITIES[name])


def reaction(terms, name="G"):
    """Σ ν·X para [(coeficiente, cálculo)] (produtos positivos). Verifica o balanço de massa e carga.

    Retorna (valor Eh, avisos). Lança ValueError se falta a grandeza ou se a equação não está balanceada.
    """
    from collections import Counter
    from fractions import Fraction
    balance, charge, unknown, total = Counter(), Fraction(0), False, 0.0
    for nu, c in terms:
        v = quantity(c, name)
        if v is None:
            raise ValueError(f"'{c.title}' não contém {QUANTITIES[name]}")
        total += nu * v
        for z in c.frames[-1].numbers:
            balance[int(z)] += Fraction(nu).limit_denominator(1000)
        if c.charge is None:
            unknown = True
        else:
            charge += Fraction(nu).limit_denominator(1000) * c.charge
    if any(balance.values()):
        raise ValueError("a equação não conserva os átomos")
    if not unknown and charge:
        raise ValueError("a equação não conserva a carga")
    warn = compatibility([c for _, c in terms])
    if unknown:
        warn.append("há cálculos sem carga informada: a conservação de carga não foi verificada")
    return float(total), warn
