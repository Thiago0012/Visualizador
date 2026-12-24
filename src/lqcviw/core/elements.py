"""Tabela periódica: símbolos, massas (IUPAC), raios covalentes (Cordero 2008), raios de vdW e cores."""
import json
from importlib.resources import files

import numpy as np

_ROWS = json.loads((files("lqcviw") / "data" / "elements.json").read_text(encoding="utf-8"))
SYMBOLS = [r[0] for r in _ROWS]
NAMES = [r[1] for r in _ROWS]
MASSES = np.array([r[2] for r in _ROWS], float)
COVALENT = np.array([r[3] for r in _ROWS], float)
VDW = np.array([r[4] for r in _ROWS], float)
COLORS = np.array([[int(r[5][i:i + 2], 16) / 255 for i in (0, 2, 4)] for r in _ROWS], np.float32)
# Massa do isótopo mais abundante, a convenção de Gaussian e ORCA em análises vibracionais.
ISOTOPE_MASSES = np.array(json.loads((files("lqcviw") / "data" / "isotopes.json").read_text(encoding="utf-8")), float)
NUMBER = {s: i for i, s in enumerate(SYMBOLS)}
NUMBER.update({s.upper(): i for i, s in enumerate(SYMBOLS)})
NUMBER.update({"D": 1, "T": 1, "Bq": 0, "XX": 0})

ALKALI = frozenset((3, 11, 19, 37, 55, 87))
ALKALINE_EARTH = frozenset((4, 12, 20, 38, 56, 88))
D_BLOCK = frozenset((*range(21, 31), *range(39, 49), *range(72, 81), *range(104, 113)))
F_BLOCK = frozenset((*range(57, 72), *range(89, 104)))
P_METALS = frozenset((31, 49, 50, 81, 82, 83, 84, 113, 114, 115, 116))
METALS = ALKALI | ALKALINE_EARTH | D_BLOCK | F_BLOCK | P_METALS
HALOGENS = frozenset((9, 17, 35, 53, 85))
NOBLE = frozenset((2, 10, 18, 36, 54, 86, 118))

_PAULING = {1: 2.20, 3: .98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 11: .93, 12: 1.31, 13: 1.61,
            14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 19: .82, 20: 1.0, 31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55,
            35: 2.96, 37: .82, 38: .95, 50: 1.96, 51: 2.05, 52: 2.1, 53: 2.66, 55: .79, 56: .89}


def electronegativity(z):
    """Eletronegatividade de Pauling, ou None quando não tabelada aqui."""
    return _PAULING.get(int(z))


def atomic_number(label):
    """Converte 'C', 'CL', 'C12', '6' ou 'Fe2+' em número atômico; lança ValueError se desconhecido."""
    text = str(label).strip()
    if text.isdigit():
        z = int(text)
        if z < len(SYMBOLS):
            return z
        raise ValueError(f"número atômico inválido: {label}")
    alpha = ""
    for ch in text:
        if not ch.isalpha():
            break
        alpha += ch
    for size in (2, 1):
        key = alpha[:size].capitalize()
        if len(key) == size and key in NUMBER and (size == 1 or len(alpha) <= 2 or alpha[1].islower()):
            return NUMBER[key]
    if alpha.capitalize() in NUMBER:
        return NUMBER[alpha.capitalize()]
    raise ValueError(f"elemento desconhecido: {label}")


def formula(numbers):
    """Fórmula na ordem de Hill."""
    from collections import Counter
    count = Counter(SYMBOLS[int(z)] for z in numbers)
    order = ([s for s in ("C", "H") if s in count] if "C" in count else [])
    order += sorted(s for s in count if s not in order)
    return "".join(s + (str(count[s]) if count[s] > 1 else "") for s in order)
