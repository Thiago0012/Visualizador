"""Distorção e interação ao longo de um caminho: ΔE = ΔE_distorção(A) + ΔE_distorção(B) + ΔE_interação."""
from dataclasses import dataclass

import numpy as np

from ..core.units import HARTREE_KCAL


@dataclass(eq=False)
class Strain:
    """Energias em Eh. ``parts``: (2, n); ``references``: energia de cada fragmento isolado."""
    fragments: list
    complex: np.ndarray
    parts: np.ndarray
    references: np.ndarray
    relaxed: bool = True

    def terms(self):
        """(total, distorção de cada fragmento (2, n), interação) em kcal/mol."""
        bend = (self.parts - self.references[:, None]) * HARTREE_KCAL
        inter = (self.complex - self.parts.sum(0)) * HARTREE_KCAL
        return bend.sum(0) + inter, bend, inter
