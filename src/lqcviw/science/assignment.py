"""Deslocamentos de RMN calculados contra os experimentais: regressão, erros e probabilidade DP4 entre candidatos.

DP4 (Smith e Goodman, J. Am. Chem. Soc. 132, 12946, 2010): os deslocamentos calculados são corrigidos pela reta que os liga aos
experimentais, e a probabilidade de cada erro vem de uma distribuição de média zero. Os desvios-padrão são os da distribuição
normal do programa dos autores (PyDP4, Goodman-lab).
"""
import re
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from ..core.elements import SYMBOLS

SIGMA = {6: 2.269372270818724, 1: 0.18731058105269952}


@dataclass(eq=False)
class Fit:
    """δ_calc = inclinação · δ_exp + intercepto. ``scaled``: δ calculado corrigido pela reta."""
    slope: float
    intercept: float
    r2: float
    scaled: np.ndarray
    errors: np.ndarray

    @property
    def mae(self):
        return float(np.abs(self.errors).mean())

    @property
    def rmsd(self):
        return float(np.sqrt((self.errors ** 2).mean()))

    @property
    def worst(self):
        return float(np.abs(self.errors).max())


def parse(text, numbers):
    """Linhas ``átomos ; δ``; vários átomos na mesma linha são equivalentes. Retorna [(Z, átomos a partir de 0, δ)]."""
    out, seen = [], set()
    for n, ln in enumerate(text.splitlines(), 1):
        ln = ln.split("#")[0].strip()
        if not ln or ln[-1] in ";:=":           # sem valor medido: ainda não preenchida
            continue
        m = re.fullmatch(r"(.+?)\s*(?:;|:|=|\t|\s)\s*([+−-]?\d+(?:[.,]\d+)?)\s*(?:ppm)?", ln)
        if m is None:
            raise ValueError(f"linha {n}: escreva os átomos e o deslocamento, como C1 ; 128,5")
        atoms = []
        for t in re.split(r"[\s,]+", m[1].strip()):
            q = re.fullmatch(r"([A-Za-z]{0,2})(\d+)(?:[-–](\d+))?", t)
            if q is None:
                raise ValueError(f"linha {n}: átomo não reconhecido: {t}")
            for i in range(int(q[2]), int(q[3] or q[2]) + 1):
                if not 1 <= i <= len(numbers):
                    raise ValueError(f"linha {n}: a estrutura não tem o átomo {i}")
                if q[1] and SYMBOLS[numbers[i - 1]].lower() != q[1].lower():
                    raise ValueError(f"linha {n}: o átomo {i} é {SYMBOLS[numbers[i - 1]]}, não {q[1]}")
                atoms.append(i - 1)
        if len({int(numbers[i]) for i in atoms}) != 1:
            raise ValueError(f"linha {n}: os átomos equivalentes precisam ser do mesmo elemento")
        if seen & set(atoms):
            raise ValueError(f"linha {n}: um átomo aparece em duas linhas")
        seen |= set(atoms)
        out.append((int(numbers[atoms[0]]), atoms, float(m[2].replace(",", ".").replace("−", "-"))))
    return out


def calculated(shieldings, rows, references):
    """δ calculado de cada linha experimental: média das blindagens dos átomos equivalentes, δ = σ_ref − σ."""
    s = {a: v for a, v, *_ in shieldings}
    out = []
    for z, atoms, _ in rows:
        if any(i not in s for i in atoms):
            raise ValueError(f"o cálculo não traz a blindagem de {SYMBOLS[z]}{next(i for i in atoms if i not in s) + 1}")
        out.append(references.get(z, 0.0) - float(np.mean([s[i] for i in atoms])))
    return np.array(out)


def fit(calc, exp):
    calc, exp = np.asarray(calc, float), np.asarray(exp, float)
    if len(calc) < 3 or np.ptp(exp) < 1e-6:
        raise ValueError("a regressão exige pelo menos três deslocamentos diferentes do mesmo elemento")
    a, b = np.polyfit(exp, calc, 1)
    if abs(a) < 1e-6:
        raise ValueError("os deslocamentos calculados não acompanham os experimentais")
    s = (calc - b) / a
    return Fit(float(a), float(b), float(np.corrcoef(calc, exp)[0, 1] ** 2), s, s - exp)


def dp4(errors, sigma=None):
    """Probabilidade de cada candidato. ``errors``: por candidato, {Z: erros corrigidos}. Retorna {Z ou None (todos): frações}."""
    sigma = sigma or SIGMA
    logs = [{z: float(np.sum(norm.logsf(np.abs(e) / sigma[z]) + np.log(2))) for z, e in c.items() if z in sigma} for c in errors]
    out = {}
    for z in sorted({z for c in logs for z in c}, reverse=True):
        v = np.array([c.get(z, 0.0) for c in logs])
        w = np.exp(v - v.max())
        out[z] = w / w.sum()
    v = np.array([sum(c.values()) for c in logs])
    w = np.exp(v - v.max())
    out[None] = w / w.sum()
    return out
