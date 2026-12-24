"""Cruzamento entre sistemas: níveis de singletos e tripletos e constante de velocidade não adiabática.

k = (2π/ħ) |V|² (4πλk_BT)^-½ exp[−(ΔE + λ)²/(4λk_BT)] (Marcus). |V|² soma as três componentes do tripleto quando ele é o estado
final e é a média delas quando ele é o inicial, em equilíbrio térmico.
"""
import re
from dataclasses import dataclass

from ..core.units import EV_CM
from .calculators import marcus


@dataclass(eq=False)
class Crossing:
    triplet: int
    singlet: int                # 0: estado fundamental
    coupling: float             # √Σ|⟨T_m|H_SO|S⟩|², cm⁻¹
    gap: float | None           # E(T) − E(S), eV
    rate: float | None          # s⁻¹


def levels(t):
    """({raiz: energia} dos singletos, dos tripletos), em cm⁻¹, na ordem em que o programa os numera."""
    s, trip = {}, {}
    for e, name in zip(t.energies, t.labels or [""] * len(t.energies)):
        m = re.search(r"->\s*\d+-(\d+)", name)
        to = trip if (m and m[1] == "3" or "proibida por spin" in name) else s
        to[len(to) + 1] = float(e)
    return s, trip


def crossings(t, reorganization, temperature=298.15, floor=0.0):
    """[Crossing] dos pares do arquivo, no sentido S_n → T_m, e T_m → S₀ para o estado fundamental."""
    s, trip = levels(t)
    s[0], out = 0.0, []
    for a, b, v in t.couplings or ():
        gap = (trip[a] - s[b]) / EV_CM if a in trip and b in s else None
        k = None
        if gap is not None:
            k = marcus(v if b else v / 3 ** 0.5, reorganization, gap if b else -gap, temperature)[0]
        if v >= floor:
            out.append(Crossing(a, b, v, gap, k))
    return out
