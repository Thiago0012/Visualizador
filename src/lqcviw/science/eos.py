"""Equação de estado de sólidos: energia em função do volume, módulo de compressão e pressão de transição entre fases.

Birch–Murnaghan de terceira ordem (Phys. Rev. 71, 809, 1947), Murnaghan (PNAS 30, 244, 1944) e Vinet (J. Phys. C 19, L467, 1986). A transição é o ponto
em que as entalpias H = E + PV das duas fases, por fórmula, ficam iguais. Energias em eV, volumes em Å³, pressões em GPa.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares

GPA = 160.2176634       # eV/Å³ em GPa
MODELS = {"bm": "Birch–Murnaghan (3ª ordem)", "murnaghan": "Murnaghan", "vinet": "Vinet"}


def energy(model, v, e0, v0, b0, bp):
    """E(V) em eV, com B₀ em eV/Å³."""
    v = np.asarray(v, float)
    if model == "bm":
        x = (v0 / v) ** (2 / 3) - 1
        return e0 + 9 * v0 * b0 / 16 * (x ** 3 * bp + x ** 2 * (2 - 4 * x))
    if model == "murnaghan":
        return e0 + b0 * v / bp * ((v0 / v) ** bp / (bp - 1) + 1) - v0 * b0 / (bp - 1)
    n = (v / v0) ** (1 / 3)
    return e0 + 2 * b0 * v0 / (bp - 1) ** 2 * (2 - (5 + 3 * bp * (n - 1) - 3 * n) * np.exp(-1.5 * (bp - 1) * (n - 1)))


def pressure(model, v, v0, b0, bp):
    """P(V) = −dE/dV, na unidade de B₀."""
    y = (v0 / np.asarray(v, float)) ** (1 / 3)
    if model == "bm":
        return 1.5 * b0 * (y ** 7 - y ** 5) * (1 + 0.75 * (bp - 4) * (y ** 2 - 1))
    if model == "murnaghan":
        return b0 / bp * (y ** (3 * bp) - 1)
    return 3 * b0 * y ** 2 * (1 - 1 / y) * np.exp(1.5 * (bp - 1) * (1 - 1 / y))


@dataclass
class Fit:
    model: str
    v: np.ndarray
    e: np.ndarray
    e0: float
    v0: float
    b0: float           # eV/Å³
    bp: float
    rms: float          # eV

    @property
    def bulk(self):
        return self.b0 * GPA

    @property
    def inside(self):
        """O mínimo está dentro dos volumes calculados."""
        return self.v.min() < self.v0 < self.v.max()

    def curve(self, v):
        return energy(self.model, v, self.e0, self.v0, self.b0, self.bp)

    def pressure(self, v):
        return pressure(self.model, v, self.v0, self.b0, self.bp) * GPA

    @property
    def range(self):
        """Pressões cobertas pelos volumes calculados, em GPa."""
        return float(self.pressure(self.v.max())), float(self.pressure(self.v.min()))

    def volume(self, p):
        lo, hi = self.v.min(), self.v.max()
        a, b = self.range
        if not a <= p <= b:
            raise ValueError("pressão fora da faixa calculada")
        return float(brentq(lambda v: self.pressure(v) - p, lo, hi, xtol=1e-10))

    def enthalpy(self, p):
        v = self.volume(p)
        return float(self.curve(v)) + p / GPA * v


def fit(v, e, model="bm"):
    v, e = np.asarray(v, float), np.asarray(e, float)
    o = np.argsort(v)
    v, e = v[o], e[o]
    if len(np.unique(np.round(v, 6))) < 5:
        raise ValueError("são precisos pelo menos 5 volumes diferentes")
    if v.min() <= 0:
        raise ValueError("há um volume negativo ou nulo")
    a, b, c = np.polyfit(v - v.mean(), e, 2)
    if a <= 0:
        raise ValueError("a energia não tem mínimo nesta faixa de volumes")
    v0 = float(np.clip(v.mean() - b / (2 * a), 0.7 * v.min(), 1.4 * v.max()))
    s = max(np.ptp(e), 1e-8)
    r = least_squares(lambda p: (energy(model, v, p[0] * s + e.min(), p[1] * v0, p[2] * 2 * a * v0, p[3]) - e) / s, [0.0, 1.0, 1.0, 4.0],
                      bounds=([-np.inf, 0.3, 1e-4, 1.01], [np.inf, 3.0, 1e3, 40.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
    p = r.x
    return Fit(model, v, e, p[0] * s + e.min(), p[1] * v0, p[2] * 2 * a * v0, p[3], float(np.sqrt(np.mean((r.fun * s) ** 2))))


def transition(a, b):
    """Pressão em que as duas fases têm a mesma entalpia, em GPa, ou None na faixa comum aos dois cálculos."""
    lo, hi = max(a.range[0], b.range[0]), min(a.range[1], b.range[1])
    if hi <= lo:
        return None
    d = lambda p: a.enthalpy(p) - b.enthalpy(p)
    x = np.linspace(lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo), 200)
    y = np.array([d(p) for p in x])
    k = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
    return None if not len(k) else float(brentq(d, x[k[0]], x[k[0] + 1]))


def parse(text):
    """Fases em blocos: uma linha com o nome e, opcional, as fórmulas por célula (``diamante ; 2``), depois ``volume energia`` por linha.

    Devolve [(nome, fórmulas, volumes, energias)], nas unidades escritas.
    """
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        ln = raw.split("#")[0].replace("−", "-").strip()
        if not ln:
            continue
        parts = [q.strip() for q in ln.split(";")] if ";" in ln else ln.split()
        try:
            f = [float(q.replace(",", ".")) for q in parts if q]
        except ValueError:
            name, z = parts[0] if ";" in ln else ln, 1.0
            if ";" in ln and len(parts) > 1 and parts[1]:
                try:
                    z = float(parts[1].replace(",", "."))
                except ValueError:
                    raise ValueError(f"linha {n}: depois do nome da fase vai o número de fórmulas por célula") from None
                if z <= 0:
                    raise ValueError(f"linha {n}: o número de fórmulas precisa ser positivo")
            out.append((name, z, [], []))
            continue
        if len(f) != 2:
            raise ValueError(f"linha {n}: são esperados dois números, volume e energia")
        if not out:
            out.append(("Fase 1", 1.0, [], []))
        out[-1][2].append(f[0])
        out[-1][3].append(f[1])
    out = [q for q in out if q[2]]
    if not out:
        raise ValueError("escreva um par de volume e energia por linha")
    return out
