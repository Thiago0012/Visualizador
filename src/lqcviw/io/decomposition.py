"""Decomposição da energia impressa na saída: SAPT do Psi4 e análise de Morokuma–Ziegler do ADF.

SAPT: B. Jeziorski, R. Moszynski e K. Szalewicz, Chem. Rev. 94, 1887 (1994).
ADF: F. M. Bickelhaupt e E. J. Baerends, Rev. Comput. Chem. 15, 1 (2000).
"""
import re

from .report import Table

_SAPT = re.compile(r"^(\s+)(\S.*?)\s+(-?\d+\.\d+)\s+\[mEh\]\s+(-?\d+\.\d+)\s+\[kcal/mol\]")
_ADF = re.compile(r"^\s*([A-Z].*?):\s+(-?\d+\.\d+)\s+-?\d+\.\d+\s+(-?\d+\.\d+)\s+-?\d+\.\d+\s*$")
MAIN = {"Electrostatics": "Eletrostática", "Exchange": "Troca", "Induction": "Indução", "Dispersion": "Dispersão"}
BOND = {"Pauli Repulsion (Delta E^Pauli)": "Repulsão de Pauli", "Electrostatic Interaction": "Eletrostática", "Total Orbital Interactions": "Interação orbital", "Dispersion Energy": "Dispersão", "Total Bonding Energy": "Energia de ligação total"}


def sapt(lines):
    """(método, tabela) da última análise SAPT, ou None."""
    i = max((k for k, ln in enumerate(lines) if ln.strip() == "SAPT Results"), default=None)
    if i is None:
        return None
    t = Table("sapt", "Decomposição da interação (SAPT)", ["Termo", "kcal/mol", "mEh"], note="Interação entre os dois fragmentos, sem erro de superposição de base. Os termos recuados compõem o grupo acima.")
    method, total = None, None
    for j in range(i + 1, min(i + 120, len(lines))):
        if "Special recipe" in lines[j]:
            break
        m = _SAPT.match(lines[j])
        if not m:
            continue
        name = m[2]
        if name.startswith("Total SAPT"):
            method, total = name[6:], float(m[4])
        label = MAIN.get(name, name)
        t.add([label if len(m[1]) <= 4 else "    " + label, float(m[4]), float(m[3])], j + 1)
        if name in MAIN:
            t.bars.append((label, float(m[4])))
    if total is None or not t.bars:
        return None
    t.bars.append(("Total", total))
    return method, t


def bonding(lines):
    """Tabela da decomposição da energia de ligação do ADF em relação aos fragmentos, ou None."""
    i = max((k for k, ln in enumerate(lines) if ln.startswith("Total Bonding Energy:")), default=None)
    if i is None:
        return None
    a = next((k for k in range(i, max(0, i - 80), -1) if lines[k].strip() == "Pauli Repulsion"), None)
    if a is None:
        return None
    t = Table("eda", "Decomposição da energia de ligação (ADF)", ["Termo", "kcal/mol", "Eh"], note="Em relação aos fragmentos do cálculo. Quando os fragmentos são átomos esféricos, os termos são enormes e não descrevem uma ligação química.")
    seen = set()
    for j in range(a, i + 1):
        m = _ADF.match(lines[j])
        if not m or (m[1], m[2]) in seen:
            continue
        seen.add((m[1], m[2]))
        label = BOND.get(m[1], m[1])
        t.add([label, float(m[3]), float(m[2])], j + 1)
        if m[1] in BOND and label not in [b[0] for b in t.bars]:
            t.bars.append((label, float(m[3])))
    return t if len(t.bars) >= 3 else None
