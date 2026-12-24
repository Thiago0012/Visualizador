"""Fórmula estrutural 2D sobre a projeção atual: rótulos de átomos e grupos, sem alterar a estrutura.

Os hidrogênios omitidos do desenho são contados no rótulo do átomo a que estão ligados (OH, NH₂, CH₃).
"""
from collections import Counter

import numpy as np

from ..core import elements as el

HYDROGENS = {"all": "todos", "polar": "exceto os ligados a C", "none": "nenhum"}
CARBONS = {"none": "nenhum", "ch3": "CH₃", "ch2": "CH₃ e CH₂", "all": "todos"}
LINKS = ("covalent", "aromatic", "partial", "coordination", "ionic", "metallic")


def shown_hydrogens(numbers, bonds, mode):
    """Máscara dos átomos visíveis. H em ponte, H₂ e H sem ligação permanecem em qualquer modo."""
    z = np.asarray(numbers)
    keep = np.ones(len(z), bool)
    if mode == "all" or not (z == 1).any():
        return keep
    near = {}
    for b in bonds:
        if b.kind in LINKS:
            for i, j in ((b.a, b.b), (b.b, b.a)):
                if z[i] == 1:
                    near.setdefault(i, []).append(j)
    for i, js in near.items():
        if len(js) == 1 and z[js[0]] != 1 and (mode == "none" or z[js[0]] == 6):
            keep[i] = False
    return keep


def labels(numbers, bonds, visible, carbons="none", groups=False):
    """Rótulos por átomo e átomos absorvidos por um rótulo de grupo.

    Cada rótulo é uma lista de pares (símbolo, quantidade); o primeiro é o átomo na posição do rótulo.
    """
    z = np.asarray(numbers)
    near = [[] for _ in z]
    for b in bonds:
        if b.kind in LINKS:
            near[b.a].append(b.b)
            near[b.b].append(b.a)
    # Só H omitido pela escolha de hidrogênios entra na contagem; átomo escondido por quem usa, não.
    count = [sum(z[j] == 1 and not visible[j] for j in js) for js in near]
    heavy = [[j for j in js if visible[j]] for js in near]
    out, absorbed = {}, set()
    if groups:
        for c in range(len(z)):
            if not visible[c] or z[c] in el.METALS or z[c] == 1:
                continue
            ends = [j for j in heavy[c] if len(heavy[j]) == 1 and z[j] not in (1, 6) and z[j] not in el.METALS]
            if len(ends) < 2 or len(heavy[c]) - len(ends) != 1:
                continue
            tally = Counter(int(z[j]) for j in ends)
            out[c] = [(el.SYMBOLS[z[c]], 1)] + ([("H", count[c])] if count[c] else []) + [(el.SYMBOLS[k], n) for k, n in sorted(tally.items(), key=lambda t: el.SYMBOLS[t[0]])]
            extra = sum(count[j] for j in ends)
            if extra:
                out[c].append(("H", extra))
            absorbed.update(ends)
    for i in range(len(z)):
        if not visible[i] or i in out or i in absorbed:
            continue
        h = count[i]
        if z[i] == 6 and heavy[i] and not (carbons == "all" or carbons in ("ch3", "ch2") and h >= 3 or carbons == "ch2" and h == 2):
            continue
        out[i] = [(el.SYMBOLS[z[i]], 1)] + ([("H", h)] if h else [])
    return out, absorbed


def ink(color, background):
    """Cor do elemento escurecida ou clareada até ser legível como texto sobre o fundo."""
    c, b = np.asarray(color, float)[:3], np.asarray(background, float)

    def lum(v):
        v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return float(v @ (0.2126, 0.7152, 0.0722))
    lb = lum(b)
    goal = np.zeros(3) if lb > 0.18 else np.ones(3)
    for t in np.linspace(0, 1, 21):
        q = c * (1 - t) + goal * t
        a, d = lum(q), lb
        if (max(a, d) + 0.05) / (min(a, d) + 0.05) >= 4.5:
            return tuple(q)
    return tuple(goal)
