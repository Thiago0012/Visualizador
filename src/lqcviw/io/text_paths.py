"""Caminhos de reação em saídas de texto que o cclib não monta: IRC do Psi4 e do Q-Chem."""
import re

import numpy as np

from ..core.model import Frame, Path_
from .text import read_lines, xyz_block


def find(path, package):
    """``Path_`` com geometria e energia de cada ponto aceito, ou None quando a saída não é de um IRC."""
    if package == "Psi4":
        return _psi4(read_lines(path))
    if package in ("QChem", "Q-Chem"):
        return _qchem(read_lines(path))
    return None


def _psi4(L):
    """Blocos ``**** Point n on IRC path``: n negativo no sentido contrário, 0 na sela."""
    rows = {}
    for i, ln in enumerate(L):
        m = re.match(r"@IRC\s+\*+ Point\s+(-?\d+) on IRC path", ln)
        if not m:
            continue
        e = s = None
        for j in range(i + 1, min(i + 10, len(L))):
            t = L[j].replace("@IRC", " ")
            if "Final energy:" in t:
                e = float(t.split(":")[1])
            elif "Arc path distance:" in t:
                s = float(t.split(":")[1])
            elif "Cartesian Geometry (in Angstrom)" in t:
                k = j + 1
                while k < len(L) and len(L[k].replace("@IRC", " ").split()) == 4:
                    k += 1
                z, x, _ = xyz_block([q.replace("@IRC", " ") for q in L[j + 1:k]], 0)
                n = int(m[1])
                if e is not None and s is not None and len(z):
                    rows[n] = (np.copysign(s, n) if n else 0.0, e, Frame(z, x, energy=e, label=_label(n), line=i + 1))
                break
    return _path(rows, "Comprimento de arco do IRC (Psi4)")


def _qchem(L):
    """Linhas ``Step n E= … S_tot= …``. A geometria do ponto é a última calculada antes da linha: a que vem depois já é a tentativa seguinte.

    Cada sentido recomeça no passo 1, na sela, e o sinal vem em ``ISign``.
    """
    ways, last, energy = [], None, None
    for i, ln in enumerate(L):
        if "Standard Nuclear Orientation (Angstroms)" in ln:
            last = i + 3
        elif "Total energy in the final basis set" in ln:
            energy = float(ln.split("=")[1].split()[0])
        elif "In first_irc_step: ISign" in ln and ways:
            ways[-1][0] = 1 if float(ln.split("=")[1]) > 0 else -1
        elif last is not None and energy is not None and ln.startswith(" Step ") and "S_tot=" in ln:
            m = re.match(r" Step\s+(\d+)\s+E=\s*(-?\d+\.\d+).*S_tot=\s*(\d+\.\d+)", ln)
            if not m or abs(float(m[2]) - energy) > 2e-6:       # a geometria não é a deste ponto: melhor sem caminho do que com o errado
                return None
            k = last
            while k < len(L) and len(L[k].split()) == 5:
                k += 1
            z, x, _ = xyz_block([" ".join(q.split()[1:]) for q in L[last:k]], 0)
            n = int(m[1])
            if n == 1:
                ways.append([1, []])
            elif not ways or n != len(ways[-1][1]) + 1:
                return None
            ways[-1][1].append((float(m[3]), energy, Frame(z, x, energy=energy, line=i + 1)))
    rows = {}
    for sign, way in ways:
        if sign in {np.sign(k) for k in rows} or way[0][0] != 0 or rows and (abs(rows[0][1] - way[0][1]) > 1e-5 or np.abs(rows[0][2].coords - way[0][2].coords).max() > 1e-3):
            continue                    # o mesmo sentido repetido, ou outra sela: vale o primeiro
        for k, (s, e, f) in enumerate(way):
            rows.setdefault(sign * k, (sign * s, e, f))
            f.label = _label(sign * k)
    return _path(rows, "Distância ao longo do caminho (Q-Chem)") if rows else None


def _label(n):
    return "Estado de transição" if n == 0 else f"Ponto {n}".replace("-", "−")


def _path(rows, label):
    if len(rows) < 2:
        return None
    q = [rows[k] for k in sorted(rows)]
    if any(not np.array_equal(f.numbers, q[0][2].numbers) for *_, f in q):
        return None
    x = np.array([r[0] for r in q])
    ts = int(np.argmin(np.abs(x)))
    return Path_("irc", [r[2] for r in q], x, label, np.array([r[1] for r in q]), ts if x[ts] == 0 else None)
