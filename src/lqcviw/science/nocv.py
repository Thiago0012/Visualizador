"""Canais da interação entre dois fragmentos (NOCV): pares de orbitais, energia e densidade transferida de cada um."""
import copy
from dataclasses import dataclass

import numpy as np


@dataclass
class Channels:
    pairs: list                 # [(ν em elétrons, energia em Eh, spin ou None, elétrons ganhos pelo primeiro fragmento)]
    orbital: float              # Eh, E[P] − E[P₀]
    frozen: float               # Eh, E[P₀] − E(fragmentos)
    fragments: list             # átomos de cada fragmento
    path: object = None         # nocv.molden

    def wavefunction(self):
        """Orbitais dos pares, um conjunto por spin."""
        if self.path is None or not self.path.is_file():
            raise ValueError("falta o arquivo nocv.molden, gravado junto do resultado")
        if getattr(self, "_wfn", None) is None:
            from ..io.wfn import read_molden
            self._wfn = read_molden(self.path, lambda _: None).calculations[0].wavefunction
            if self._wfn is None or sum(len(c) for c in self._wfn.coefs) != 2 * len(self.pairs):
                self._wfn = None
                raise ValueError("o nocv.molden não corresponde a este resultado")
        return self._wfn

    def place(self, k):
        """(spin, posição do orbital que perde carga) do par ``k``; o que ganha é o seguinte."""
        s = self.pairs[k][2]
        return s or 0, 2 * sum(q[2] == s for q in self.pairs[:k])

    def deformation(self, k):
        """Função de onda fictícia cuja densidade é Δρ do par ``k``: ν(|ψ₊|² − |ψ₋|²)."""
        w, (s, i) = self.wavefunction(), self.place(k)
        q = copy.copy(w)
        q.coefs, q.occ, q.energies = [w.coefs[s][i:i + 2]], [np.asarray(w.occ[s])[i:i + 2]], [np.zeros(2)]
        q.symmetries, q.density_override = [None], None
        return q
