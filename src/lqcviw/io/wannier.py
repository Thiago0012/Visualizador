"""Saída do Wannier90 (.wout): célula, átomos, centros e espalhamentos das funções de Wannier."""
import re

import numpy as np

from ..core.elements import atomic_number
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame
from ..core.units import BOHR
from .text import read_lines


def read(path, progress):
    L = read_lines(path)
    i = next((k for k, ln in enumerate(L) if "Lattice Vectors" in ln), None)
    if i is None:
        raise ValueError("o arquivo termina antes da célula")
    scale = BOHR if "Bohr" in L[i] else 1.0
    cell = np.array([[float(v) for v in ln.split()[1:4]] for ln in L[i + 1:i + 4]]) * scale
    z, x = [], []
    for ln in L[i:]:
        if m := re.match(r"\s*\|\s*([A-Za-z]{1,2})\S*\s+\d+((?:\s+-?\d+\.\d+){3})\s*\|", ln):
            z.append(atomic_number(m[1].capitalize()))
            x.append(np.array(m[2].split(), float) @ cell)
        elif z and "K-POINT" in ln:
            break
    if not z:
        raise ValueError("a saída não lista os átomos")
    c = Calculation("Estrutura", "geometria", [Frame(z, np.array(x), cell, (True,) * 3, label="Estrutura", line=i + 1)], line=1)
    doc = Document(path, "Wannier90", format="Saída do Wannier90 (.wout)", calculations=[c])
    ends = [k for k, ln in enumerate(L) if re.match(r"\s*Final State", ln)]
    cycles = [k for k, ln in enumerate(L) if re.match(r"\s*(Initial State|Cycle:)", ln)]
    c.status = OK if any("All done" in ln for ln in L[-60:]) else INCOMPLETE
    k = (ends or cycles or [None])[-1]
    if k is None:
        return doc
    centres = []
    for ln in L[k + 1:]:
        m = re.match(r"\s*WF centre and spread\s+\d+\s+\(\s*(-?[\d.]+),\s*(-?[\d.]+),\s*(-?[\d.]+)\s*\)\s+(-?[\d.]+)", ln)
        if not m:
            break
        centres.append([float(v) for v in m.groups()])
    if not centres:
        return doc
    centres = np.array(centres) * [scale, scale, scale, scale ** 2]
    w = Calculation("Centros das funções de Wannier", "geometria", line=k + 1, status=c.status)
    w.frames = [Frame([*z, *[0] * len(centres)], np.vstack([x, centres[:, :3]]), cell, (True,) * 3, label="Centros, marcados com X", line=k + 1)]
    note = "" if ends else "último ciclo escrito, sem o estado final"
    if note:
        w.warnings.append("A minimização não chegou ao fim. Os centros são os do último ciclo escrito.")
    w.add("Espalhamento total", float(centres[:, 3].sum()), "Å²", k + 1, note=note)
    for q, name in (("Omega I ", "Espalhamento invariante (ΩI)"), ("Omega D ", "Espalhamento diagonal (ΩD)"), ("Omega OD", "Espalhamento fora da diagonal (ΩOD)")):
        for n, ln in enumerate(L[k:k + len(centres) + 12] if ends else [], k + 1):
            if m := re.search(q + r"\s*=\s*(-?[\d.]+)", ln):
                w.add(name, float(m[1]) * scale ** 2, "Å²", n)
    for n, s in enumerate(centres[:, 3], 1):
        w.add(f"Espalhamento da função {n}", float(s), "Å²", k + 1 + n)
    doc.calculations.append(w)
    return doc
