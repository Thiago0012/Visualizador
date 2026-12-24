"""Ensembles de confôrmeros: RMSD com simetria, agrupamento, duplicatas e populações."""
from dataclasses import dataclass

import numpy as np

from ..core.geometry import kabsch
from ..core.model import Cancelled
from ..core.units import HARTREE_KCAL, HARTREE_CM
from ..core.elements import MASSES
from ..core.geometry import principal_axes
from .thermo import boltzmann


@dataclass
class Conformer:
    index: int
    energy: float | None        # Eh
    relative: float | None      # kcal/mol
    population: float | None
    rmsd: float                 # ao mais estável, Å
    cluster: int


def symmetry_maps(numbers, bonds, limit=200, heavy=True):
    """Permutações topologicamente equivalentes (automorfismos do grafo), limitadas a ``limit``."""
    import networkx as nx
    keep = [i for i, z in enumerate(numbers) if z != 1 or not heavy]
    if not keep:
        keep = list(range(len(numbers)))
    g = nx.Graph()
    s = set(keep)
    hyd = {i: 0 for i in keep}
    for b in bonds:
        if b.kind in ("hbond", "contact"):
            continue
        if b.a in s and b.b in s:
            g.add_edge(b.a, b.b)
        elif b.a in s and numbers[b.b] == 1:
            hyd[b.a] += 1
        elif b.b in s and numbers[b.a] == 1:
            hyd[b.b] += 1
    for i in keep:
        g.add_node(i, z=(int(numbers[i]), hyd[i]))
    gm = nx.isomorphism.GraphMatcher(g, g, node_match=lambda a, b: a["z"] == b["z"])
    out = []
    for m in gm.isomorphisms_iter():
        out.append([m[i] for i in keep])
        if len(out) >= limit:
            break
    return np.array(keep), np.array(out)


def best_rmsd(a, b, maps):
    """RMSD mínimo de sobreposição entre as permutações equivalentes."""
    keep, perms = maps
    q = b[keep]
    return min(kabsch(a[p], q)[2] for p in perms)


def rotational_constants(numbers, coords):
    """A ≥ B ≥ C em cm⁻¹ (massas médias)."""
    _, val, _ = principal_axes(coords, MASSES[numbers])
    return 16.857629206 / np.maximum(val, 1e-9)


def analyse(frames, bonds, threshold=0.5, temperature=298.15, window=None, heavy=True, cancel=None):
    """Ordena por energia, agrupa pelo líder (o mais estável de cada grupo) e calcula populações de Boltzmann.

    ``threshold`` em Å; ``window`` em kcal/mol. As populações usam as energias fornecidas, sem correção térmica.
    """
    n0 = frames[0].numbers
    if any(len(f.numbers) != len(n0) or (f.numbers != n0).any() for f in frames):
        raise ValueError("os confôrmeros devem ter os mesmos átomos na mesma ordem")
    e = [f.energy for f in frames]
    known = all(v is not None for v in e)
    order = sorted(range(len(frames)), key=lambda i: e[i]) if known else list(range(len(frames)))
    if known and window is not None:
        order = [i for i in order if (e[i] - e[order[0]]) * HARTREE_KCAL <= window]
    maps = symmetry_maps(n0, bonds, heavy=heavy)
    leaders, out = [], []
    pop = boltzmann([e[i] for i in order], temperature) if known else [None] * len(order)
    for k, i in enumerate(order):
        if cancel is not None and cancel():
            raise Cancelled("análise cancelada")
        x = frames[i].coords
        cl = None
        for c, j in enumerate(leaders):
            if best_rmsd(x, frames[j].coords, maps) <= threshold:
                cl = c
                break
        if cl is None:
            cl = len(leaders)
            leaders.append(i)
        out.append(Conformer(i, e[i], (e[i] - e[order[0]]) * HARTREE_KCAL if known else None, pop[k],
                             best_rmsd(x, frames[order[0]].coords, maps), cl))
    return out


def duplicates(frames, bonds, energy_tol=0.05, rmsd_tol=0.125, rot_tol=0.01):
    """Índices repetidos: ΔE (kcal/mol), constantes rotacionais e RMSD de átomos pesados, como na lógica do CREGEN."""
    maps = symmetry_maps(frames[0].numbers, bonds)
    rot = [rotational_constants(f.numbers, f.coords) for f in frames]
    drop = []
    for j in range(len(frames)):
        for i in range(j):
            if i in drop:
                continue
            a, b = frames[i].energy, frames[j].energy
            if a is not None and b is not None and abs(a - b) * HARTREE_KCAL > energy_tol:
                continue
            if np.abs(rot[i] / rot[j] - 1).max() > rot_tol:
                continue
            if best_rmsd(frames[j].coords, frames[i].coords, maps) < rmsd_tol:
                drop.append(j)
                break
    return drop


__all__ = ["analyse", "duplicates", "best_rmsd", "symmetry_maps", "rotational_constants", "Conformer", "HARTREE_CM"]
