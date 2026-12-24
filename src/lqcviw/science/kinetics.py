"""Cinética pela teoria do estado de transição: túnel, constantes em função da temperatura, efeito isotópico e ciclos catalíticos.

Túnel de Eckart: Eckart, Phys. Rev. 35, 1303 (1930); Johnston e Heicklen, J. Phys. Chem. 66, 532 (1962).
Efeito isotópico: razão entre as constantes de TST com a mesma hessiana e massas diferentes (Bigeleisen e Mayer, J. Chem. Phys. 15, 261, 1947).
Amplitude energética: Kozuch e Shaik, Acc. Chem. Res. 44, 101 (2011).
"""
from dataclasses import dataclass

import numpy as np

from ..core.elements import ISOTOPE_MASSES
from ..core.units import C, H, HARTREE_CM, KB, R
from .molecule import symmetry_number
from .thermo import EH, eyring, ideal_gas, wigner
from .vibrations import modes_from_hessian

TUNNEL = {"none": "sem correção", "wigner": "Wigner", "eckart": "Eckart"}
# Isótopos usuais em marcação: rótulo → (número atômico, massa em u; AME2020).
ISOTOPES = {"D (²H)": (1, 2.01410177784), "T (³H)": (1, 3.01604928132), "¹¹C": (6, 11.01143260), "¹³C": (6, 13.00335483534), "¹⁴C": (6, 14.0032419884), "¹⁵N": (7, 15.00010889827), "¹⁷O": (8, 16.99913175595), "¹⁸O": (8, 17.99915961214),
            "³³S": (16, 32.971458862), "³⁴S": (16, 33.967866965), "³⁷Cl": (17, 36.965902573), "⁸¹Br": (35, 80.916288)}


def eckart(imaginary_cm, forward, reverse, temperature=298.15):
    """κ de Eckart para a barreira assimétrica. ``forward`` e ``reverse`` são barreiras E + ZPE, em Eh."""
    nu, t = abs(float(imaginary_cm)), float(temperature)
    if forward <= 0 or reverse <= 0:
        raise ValueError("o túnel de Eckart exige barreiras positivas nos dois sentidos, com energia de ponto zero")
    if nu <= 0:
        raise ValueError("o estado de transição não tem frequência imaginária")
    v1, v2, kt = forward * HARTREE_CM, reverse * HARTREE_CM, KB * t / (H * C * 100)     # cm⁻¹
    a1, a2 = 2 * np.pi * v1 / nu, 2 * np.pi * v2 / nu
    s = 2 / (1 / np.sqrt(a1) + 1 / np.sqrt(a2))
    d2 = a1 * a2 - np.pi ** 2 / 4
    low = max(0.0, v1 - v2)
    x, w = np.polynomial.legendre.leggauss(80)

    def p(e):
        a, b = s * np.sqrt(e / v1 * a1), s * np.sqrt(np.maximum((e / v1 - 1) * a1 + a2, 0))
        d = 2 * np.sqrt(abs(d2))
        # Divide numerador e denominador por exp(a + b): sem estouro para barreiras altas.
        m = a + b
        lc = (np.exp(d - m) + np.exp(-d - m)) / 2 if d2 > 0 else np.cos(d) * np.exp(-m)
        top = (np.exp(np.abs(a - b) - m) + np.exp(-np.abs(a - b) - m)) / 2 + lc
        return 1 - top / ((1 + np.exp(-2 * m)) / 2 + lc)
    # Painéis estreitos em torno do topo e cauda de 40 kT acima dele.
    edges = np.unique(np.concatenate([np.linspace(low, max(v1, low), 41), max(v1, low) + kt * np.linspace(0, 40, 41)]))
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        e = (hi - lo) / 2 * x + (hi + lo) / 2
        total += (hi - lo) / 2 * float(w @ (p(e) * np.exp((v1 - e) / kt)))
    return total / kt


@dataclass
class Species:
    """Ponto estacionário com o necessário para a termoquímica em qualquer temperatura."""
    name: str
    frame: object
    energy: float               # Eh
    freqs: np.ndarray
    multiplicity: int = 1
    sigma: int = 1
    hessian: np.ndarray | None = None
    masses: np.ndarray | None = None

    @classmethod
    def of(cls, calc, name="", symmetry=False):
        """A partir de um cálculo lido. ValueError diz o que falta. ``symmetry`` usa o número de simetria da geometria."""
        if calc.energy is None:
            raise ValueError(f"{name or calc.title}: sem energia eletrônica")
        f = calc.frames[-1] if calc.modes is None or calc.modes.frame is None else calc.modes.frame
        if calc.modes is None and len(f.numbers) > 1:
            raise ValueError(f"{name or calc.title}: sem frequências")
        h = calc.value("Hessiana")
        h = np.asarray(h, float) if h is not None and np.shape(h) == (3 * len(f.numbers),) * 2 else None
        return cls(name or calc.title, f, calc.energy, np.zeros(0) if calc.modes is None else np.asarray(calc.modes.freqs, float), calc.multiplicity or 1, symmetry_number(f) if symmetry else 1, h)

    @property
    def imaginary(self):
        return float(min(self.freqs)) if len(self.freqs) and min(self.freqs) < 0 else None

    def zero(self, scale=1.0):
        """E + ZPE, em Eh."""
        return self.energy + 0.5 * float(self.freqs[self.freqs > 0].sum()) * scale / HARTREE_CM

    def thermo(self, t, scale=1.0, method="rrho", cutoff=100.0):
        return ideal_gas(self.frame, self.freqs, self.multiplicity, t, sigma=self.sigma, method=method, cutoff=cutoff, masses=self.masses, scale=scale, concentration=1.0)

    def labelled(self, atoms, mass):
        """Mesma superfície de energia com outra massa nos átomos dados."""
        if self.hessian is None:
            raise ValueError(f"{self.name}: o arquivo não traz a hessiana, necessária para trocar as massas")
        m = np.array(ISOTOPE_MASSES[self.frame.numbers] if self.masses is None else self.masses, float)
        m[list(atoms)] = mass
        return Species(self.name, self.frame, self.energy, modes_from_hessian(self.hessian, self.frame, m).freqs, self.multiplicity, self.sigma, self.hessian, m)

    def reference(self):
        """Frequências refeitas a partir da hessiana: o par leve e pesado usa a mesma projeção."""
        return self.labelled([], 0.0)


@dataclass
class Rate:
    temperature: float
    dh: float           # Eh
    ds: float           # J/(mol K)
    dg: float           # Eh, estado padrão de 1 mol/L
    kappa: float
    k: float            # s⁻¹ ou L mol⁻¹ s⁻¹


def tunnelling(kind, reactants, ts, products, t, scale=1.0):
    if kind == "none":
        return 1.0
    nu = ts.imaginary
    if nu is None:
        raise ValueError(f"{ts.name}: não tem frequência imaginária")
    if kind == "wigner":
        return wigner(nu * scale, t)
    if not products:
        raise ValueError("o túnel de Eckart precisa também dos produtos")
    top = ts.zero(scale)
    return eckart(nu * scale, top - sum(s.zero(scale) for s in reactants), top - sum(s.zero(scale) for s in products), t)


def rate(reactants, ts, t, products=(), kind="none", scale=1.0, method="rrho", cutoff=100.0):
    """Constante direta, com 1 mol/L como estado padrão."""
    count = sum(np.bincount(s.frame.numbers, minlength=120) for s in reactants)
    if np.any(count != np.bincount(ts.frame.numbers, minlength=120)):
        raise ValueError("os reagentes e o estado de transição não têm os mesmos átomos")
    if products and np.any(sum(np.bincount(s.frame.numbers, minlength=120) for s in products) != count):
        raise ValueError("os produtos e o estado de transição não têm os mesmos átomos")
    q, r = ts.thermo(t, scale, method, cutoff), [s.thermo(t, scale, method, cutoff) for s in reactants]
    e = ts.energy - sum(s.energy for s in reactants)
    dg = e + q.g_corr - sum(x.g_corr for x in r)
    kappa = tunnelling(kind, reactants, ts, products, t, scale)
    return Rate(t, e + q.h_corr - sum(x.h_corr for x in r), q.s - sum(x.s for x in r), dg, kappa, float(eyring(dg, t, kappa)))


def arrhenius(temperatures, constants):
    """(Ea em Eh, ln A, R²) do ajuste linear de ln k contra 1/T."""
    x, y = 1 / np.asarray(temperatures, float), np.log(np.asarray(constants, float))
    if len(x) < 2:
        raise ValueError("são necessárias ao menos duas temperaturas")
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    total = ((y - y.mean()) ** 2).sum()
    return -b * R / EH, float(a), float(1 - (res ** 2).sum() / total) if total > 0 else 1.0


def isotope_effect(reactants, ts, labels, mass, t, products=(), kind="none", scale=1.0):
    """(k leve / k pesado, κ leve / κ pesado). ``labels``: índices dos átomos trocados em cada espécie, na ordem reagentes, TS, produtos."""
    species = [*reactants, ts, *products]
    if len(labels) != len(species):
        raise ValueError("informe os átomos trocados em cada espécie")
    n = sum(len(a) for a in labels[:len(reactants)])
    if n != len(labels[len(reactants)]) or products and n != sum(len(a) for a in labels[len(reactants) + 1:]):
        raise ValueError("o número de átomos trocados deve ser o mesmo nos reagentes, no estado de transição e nos produtos")
    if not n:
        raise ValueError("escolha ao menos um átomo para trocar")
    for s, a in zip(species, labels):
        if any(i < 0 or i >= len(s.frame.numbers) for i in a):
            raise ValueError(f"{s.name}: átomo inexistente")
    k = len(reactants)
    light = [s.reference() for s in species]
    heavy = [s.labelled(a, mass) for s, a in zip(species, labels)]
    a, b = (rate(q[:k], q[k], t, q[k + 1:], kind, scale) for q in (light, heavy))
    return a.k / b.k, a.kappa / b.kappa


def energetic_span(kinds, energies, temperature=298.15):
    """TOF de um ciclo catalítico em regime estacionário.

    ``kinds``: "mínimo" ou "sela" de cada etapa, na ordem do ciclo; ``energies``: energias livres em Eh. A última etapa é o
    catalisador regenerado depois de uma volta: fecha o ciclo e fixa ΔG da reação.
    Retorna (TOF em s⁻¹, amplitude em Eh, etapa do intermediário determinante, etapa do TS determinante, {etapa: grau de controle}).
    """
    g = np.asarray(energies, float)
    dg = float(g[-1] - g[0])
    t = np.array([k for k, q in enumerate(kinds[:-1]) if q == "sela"], int)
    i = np.array([k for k, q in enumerate(kinds[:-1]) if q != "sela"], int)
    if not len(t) or not len(i) or kinds[-1] == "sela":
        raise ValueError("o ciclo precisa começar e terminar em um mínimo e ter ao menos um estado de transição")
    if dg >= 0:
        raise ValueError("a reação do ciclo precisa ser exergônica para ter TOF líquido")
    rt = R * temperature / EH
    # TS depois do intermediário na mesma volta: T − I; antes dele: T − I + ΔG da reação.
    span = g[t][:, None] - g[i][None, :] + np.where(t[:, None] > i[None, :], 0.0, dg)
    top = span.max()
    w = np.exp((span - top) / rt)
    tof = KB * temperature / H * -np.expm1(dg / rt) * np.exp(-top / rt) / w.sum()
    a, b = np.unravel_index(np.argmax(span), span.shape)
    control = {int(k): float(v) for k, v in zip(i, w.sum(0) / w.sum())} | {int(k): float(v) for k, v in zip(t, w.sum(1) / w.sum())}
    return float(tof), float(top), int(i[b]), int(t[a]), control
