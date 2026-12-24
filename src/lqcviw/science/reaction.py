"""Perfis de reação: barreiras, extremos, modelos de interpolação e comparação de mecanismos."""
from dataclasses import dataclass, field

import numpy as np

from ..core.units import ENERGY
from .thermo import QUANTITIES, compatibility, quantity


@dataclass
class Step:
    label: str
    energy: float | None        # Eh
    kind: str = "mínimo"        # mínimo | sela
    calc: object = None
    frame: object = None


@dataclass
class Mechanism:
    name: str
    steps: list = field(default_factory=list)
    quantity: str = "E"

    def relative(self, unit="kcal/mol", reference=0):
        """Energias relativas; None onde o valor não existe."""
        r = self.steps[reference].energy
        k = ENERGY[unit]
        return [None if s.energy is None or r is None else (s.energy - r) * k for s in self.steps]

    def barriers(self, unit="kcal/mol"):
        """[(rótulo da sela, direta, reversa)] em relação aos mínimos adjacentes do diagrama."""
        k, out = ENERGY[unit], []
        for i, s in enumerate(self.steps):
            if s.kind != "sela" or s.energy is None:
                continue
            a = self.steps[i - 1].energy if i else None
            b = self.steps[i + 1].energy if i + 1 < len(self.steps) else None
            out.append((s.label, None if a is None else (s.energy - a) * k, None if b is None else (s.energy - b) * k))
        return out

    def span(self, unit="kcal/mol"):
        """Maior subida líquida (sela j − mínimo i, i < j): barreira efetiva sem supor ciclo catalítico."""
        best = None
        for j, s in enumerate(self.steps):
            if s.kind != "sela" or s.energy is None:
                continue
            for p in self.steps[:j]:
                if p.kind == "mínimo" and p.energy is not None and (best is None or s.energy - p.energy > best[0]):
                    best = (s.energy - p.energy, p.label, s.label)
        return None if best is None else (best[0] * ENERGY[unit], best[1], best[2])


def from_calculations(name, calcs, q="E"):
    """Monta um diagrama; uma sela é reconhecida somente quando há exatamente uma frequência imaginária."""
    steps = [Step(c.title, quantity(c, q), "sela" if c.is_ts else "mínimo", c, c.frames[-1] if c.frames else None) for c in calcs]
    warn = compatibility(calcs)
    warn += [f"'{c.title}' não contém {QUANTITIES[q]}" for c in calcs if quantity(c, q) is None]
    warn += [f"'{c.title}': sem frequências, a natureza do ponto não está verificada" for c in calcs if c.modes is None]
    return Mechanism(name, steps, q), warn


def path_summary(path, unit="kcal/mol"):
    """Barreira direta/reversa e ΔE de um caminho discreto; o máximo é o maior ponto calculado, não interpolado."""
    if path.energies is None or len(path.energies) < 2:
        return {}
    e = np.asarray(path.energies, float) * ENERGY[unit]
    k = int(np.nanargmax(e))
    interior = 0 < k < len(e) - 1
    return {"máximo": k, "interior": interior, "direta": float(e[k] - e[0]), "reversa": float(e[k] - e[-1]), "ΔE": float(e[-1] - e[0])}


def arc_length(frames):
    """Comprimento de arco cartesiano acumulado (Å) entre quadros sobrepostos sequencialmente."""
    from ..core.geometry import kabsch
    s = [0.0]
    for a, b in zip(frames, frames[1:]):
        r, t, _ = kabsch(b.coords, a.coords)
        s.append(s[-1] + float(np.linalg.norm(b.coords @ r.T + t - a.coords)))
    return np.array(s)


def bond_changes(first, last, bonds_first, bonds_last):
    """Ligações formadas e rompidas entre dois quadros, conforme a percepção geométrica de cada extremo."""
    def key(bs):
        return {(min(b.a, b.b), max(b.a, b.b)) for b in bs if b.kind not in ("hbond", "contact")}
    a, b = key(bonds_first), key(bonds_last)
    return sorted(b - a), sorted(a - b)
