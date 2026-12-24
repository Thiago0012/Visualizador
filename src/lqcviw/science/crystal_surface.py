"""Superfície de Hirshfeld de uma molécula no cristal, d_norm, curvaturas e impressão digital.

M. A. Spackman e D. Jayatilaka, CrystEngComm 11, 19 (2009); J. J. McKinnon, D. Jayatilaka e M. A. Spackman, Chem. Commun. 3814 (2007).
A superfície é o lugar em que a soma das densidades atômicas livres da molécula iguala a soma das de todo o resto do cristal, w = 1/2.
    d_norm = (di − ri)/ri + (de − re)/re,   com di e de as distâncias aos núcleos mais próximos dentro e fora.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..core.bonding import molecules
from ..core.elements import SYMBOLS, VDW
from ..core.model import Cancelled
from ..core.units import BOHR
from ..io.volume import Volume
from .crystal import whole_molecules
from .fields import isosurface
from .hirshfeld import _atoms

CUTOFF = 9.5 * BOHR     # Å: alcance da densidade de um átomo livre
# Raios de Bondi com o H de Rowland e Taylor (1996), os usuais em d_norm. Os demais elementos usam a tabela geral.
RADII = {1: 1.09, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 34: 1.90, 35: 1.85, 53: 1.98}
# Distâncias X–H médias por difração de nêutrons (Å): os raios X encurtam a ligação.
NEUTRON = {5: 1.180, 6: 1.083, 7: 1.009, 8: 0.983}
MAPS = {"dnorm": "d_norm", "di": "di (Å)", "de": "de (Å)", "shape": "Índice de forma", "curved": "Curvatura (curvedness)"}


@dataclass(eq=False)
class HirshfeldSurface:
    mesh: tuple                 # vértices (Å), normais, faces
    volume: Volume              # ln(ρ da molécula / ρ do resto): zero na superfície
    di: np.ndarray
    de: np.ndarray
    inner: np.ndarray           # átomo interno mais próximo de cada vértice (índice no Frame)
    outer: np.ndarray           # idem para o externo
    dnorm: np.ndarray
    shape: np.ndarray
    curved: np.ndarray
    area: float                 # Å²
    enclosed: float             # Å³
    contacts: list              # [(par, fração da área, fração de dentro para fora como escrito)]
    neighbours: list            # [(átomo, translação da célula)] das imagens externas que tocam a superfície
    samples: tuple = field(repr=False, default=())  # (di, de, peso, par) para a impressão digital

    @property
    def globularity(self):
        return float((36 * np.pi * self.enclosed ** 2) ** (1 / 3) / self.area)

    def fingerprint(self, pair=None, width=0.02, low=0.4, high=3.0):
        """(centros, matriz [de, di] com a % da área em cada célula). ``pair`` limita a um par de elementos."""
        di, de, w, kind = self.samples
        ok = np.ones(len(di), bool) if pair is None else kind == pair
        edges = np.arange(low, high + width / 2, width)
        h = np.histogram2d(de[ok], di[ok], [edges, edges], weights=w[ok])[0] * 100 / w.sum()
        return (edges[1:] + edges[:-1]) / 2, h


def radius(z):
    return RADII.get(int(z), float(VDW[int(z)]))


def pair_name(a, b):
    """Par sem ordem, com H por último exceto em H···H, como na literatura: O···H, C···H, C···C."""
    a, b = sorted((int(a), int(b)), key=lambda z: (z == 1, z != 6, -z))
    return f"{SYMBOLS[a]}···{SYMBOLS[b]}"


def neutron_hydrogens(coords, numbers, bonds):
    """Coordenadas com cada H terminal levado à distância média de nêutrons, na direção da ligação."""
    out = np.array(coords, float)
    near = {}
    for i, j in bonds:
        for h, x in ((i, j), (j, i)):
            if numbers[h] == 1:
                near.setdefault(h, []).append(x)
    for h, xs in near.items():
        if len(xs) == 1 and int(numbers[xs[0]]) in NEUTRON:
            d = out[h] - out[xs[0]]
            out[h] = out[xs[0]] + d * NEUTRON[int(numbers[xs[0]])] / np.linalg.norm(d)
    return out


def _curvatures(volume, points):
    """Curvaturas principais (Å⁻¹, positivas em regiões convexas) da superfície de nível que passa por ``points``."""
    from scipy.ndimage import map_coordinates, spline_filter
    s = volume.axes[0, 0]
    g = spline_filter(np.asarray(volume.values, float), order=3)
    p = (points - volume.origin) / s

    def at(d):
        return map_coordinates(g, (p + d).T, order=3, mode="nearest", prefilter=False)
    e = np.eye(3)
    f0 = at(np.zeros(3))
    up, dn = [at(v) for v in e], [at(-v) for v in e]
    grad = np.stack([(a - b) / 2 for a, b in zip(up, dn)], -1) / s
    hess = np.empty((len(p), 3, 3))
    for a in range(3):
        hess[:, a, a] = up[a] + dn[a] - 2 * f0
        for b in range(a):
            hess[:, a, b] = hess[:, b, a] = (at(e[a] + e[b]) + at(-e[a] - e[b]) - at(e[a] - e[b]) - at(e[b] - e[a])) / 4
    hess /= s * s
    size = np.maximum(np.linalg.norm(grad, axis=1), 1e-12)
    n = -grad / size[:, None]               # para fora: o campo é positivo na molécula
    t = np.eye(3) - n[:, :, None] * n[:, None, :]
    w = np.linalg.eigvalsh(-t @ hess @ t / size[:, None, None])
    # Um dos três autovalores é o nulo, na direção da normal: descarta-se o de menor módulo.
    k = np.take_along_axis(w, np.sort(np.argsort(np.abs(w), axis=1)[:, 1:], axis=1), 1)
    return k[:, 1], k[:, 0]


def surface(frame, bonds, atoms, step=None, neutron=True, progress=None, cancel=None):
    """Superfície de Hirshfeld da molécula formada pelos índices ``atoms`` do cristal ``frame``, com as ligações periódicas ``bonds``."""
    from scipy.spatial import cKDTree
    if frame.cell is None or not all(frame.pbc):
        raise ValueError("a superfície de Hirshfeld exige um cristal, com periodicidade em três direções")
    z = np.asarray(frame.numbers, int)
    x, table = _atoms()
    if z.min() < 1 or z.max() > len(table):
        raise ValueError(f"as densidades atômicas cobrem os elementos de Z = 1 a {len(table)}")
    whole = whole_molecules(frame, bonds)
    if whole.info["rede estendida"]:
        raise ValueError("as ligações formam uma rede estendida: não há molécula finita para envolver")
    if any(o is not None and o < 0.999 for o in frame.info.get("ocupação") or ()):
        raise ValueError("há átomos com ocupação parcial: escolha antes uma das posições da desordem")
    strong = [(b.a, b.b) for b in bonds if b.kind not in ("hbond", "contact", "ionic")]
    xyz = np.asarray(whole.coords, float)
    if neutron:
        xyz = neutron_hydrogens(xyz, z, strong)
    atoms = np.array(sorted(set(map(int, atoms))))
    close = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) if len(z) <= 1500 else None
    if close is not None and len(z) > 1 and close[np.triu_indices(len(z), 1)].min() < 0.5:
        raise ValueError("há átomos sobrepostos no arquivo, provavelmente desordem: remova a posição alternativa")
    s = step or max(0.12, min(0.25, 0.12 * (len(atoms) / 40) ** (1 / 3)))
    margin = 3.0
    while True:
        lo = xyz[atoms].min(0) - margin
        shape = tuple(int(v) for v in np.ceil((np.ptp(xyz[atoms], axis=0) + 2 * margin) / s) + 1)
        if np.prod(shape) > 30_000_000:
            raise ValueError("molécula grande demais para esta qualidade de superfície")
        hi = lo + (np.array(shape) - 1) * s
        ax = [lo[k] + np.arange(shape[k]) * s for k in range(3)]
        # Imagens cuja densidade alcança a caixa
        inv = np.linalg.inv(frame.cell)
        corners = np.array(list(product(*zip(lo - CUTOFF, hi + CUTOFF))))
        fr = corners @ inv
        fa = xyz @ inv
        a = np.floor(fr.min(0) - fa.max(0)).astype(int)
        b = np.ceil(fr.max(0) - fa.min(0)).astype(int)
        t = np.array(list(product(*(range(a[k], b[k] + 1) for k in range(3)))))
        pos = (xyz[None] + (t @ frame.cell)[:, None]).reshape(-1, 3)
        idx = np.tile(np.arange(len(z)), len(t))
        shift = np.repeat(t, len(z), axis=0)
        inside = np.repeat(~t.any(1), len(z)) & np.isin(idx, atoms)
        ok = ((pos > lo - CUTOFF) & (pos < hi + CUTOFF)).all(1)
        pos, idx, inside, shift = pos[ok], idx[ok], inside[ok], shift[ok]
        r = np.arange(0, CUTOFF / BOHR + 0.01, 0.002)
        prof = {q: np.exp(np.interp(np.log(np.maximum(r, np.exp(x[0]))), x, table[q - 1])).astype(np.float32) for q in set(z.tolist())}
        rho = np.zeros((2, *shape), np.float32)
        for n, (p, i, m) in enumerate(zip(pos, idx, inside)):
            if cancel is not None and n % 20 == 0 and cancel():
                raise Cancelled("cálculo cancelado")
            sl = tuple(slice(*np.searchsorted(ax[k], (p[k] - CUTOFF, p[k] + CUTOFF))) for k in range(3))
            d = [(ax[k][sl[k]] - p[k]) ** 2 for k in range(3)]
            if all(len(v) for v in d):
                q = np.sqrt(d[0][:, None, None] + d[1][:, None] + d[2]) / (0.002 * BOHR)
                pr = prof[int(z[i])]
                k = q.astype(np.int32)
                rho[0 if m else 1][sl] += np.where(k < len(pr), pr[np.minimum(k, len(pr) - 1)], 0)
            if progress:
                progress(0.85 * (n + 1) / len(pos))
        # Piso maior do lado de fora: um vazio sem densidade alguma conta como exterior.
        v = Volume(lo, np.eye(3) * s, np.log((rho[0] + 1e-12) / (rho[1] + 1e-9)), "ln(ρ molécula/ρ cristal)", "", ("Superfície de Hirshfeld",))
        edge = max(v.values.take(k, axis=q).max() for q in range(3) for k in (0, -1))
        if edge < 0:
            break
        if margin > 8:
            raise ValueError("a molécula não está cercada por outras: a superfície de Hirshfeld não se fecha")
        margin += 2.5
    vert, normal, faces = isosurface(v, 0.0)
    p = vert.astype(float)
    ti, te = cKDTree(pos[inside]), cKDTree(pos[~inside])
    ii, ie = idx[inside], idx[~inside]
    rad = np.array([radius(q) for q in z])

    def nearest(q):
        (a, i), (b, j) = ti.query(q), te.query(q)
        return a, b, ii[i], j
    di, de, ai, je = nearest(p)
    ae, outside = ie[je], shift[~inside]
    k1, k2 = _curvatures(v, p)
    A, B, C = (p[faces[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    enclosed = abs(float(np.einsum("ij,ij", A, np.cross(B, C)))) / 6
    # Nove pontos por triângulo: a impressão digital não depende do tamanho da malha.
    bary = np.array([(i + e, j + e, 3 - i - j - 2 * e) for e, lim in ((1 / 3, 3), (2 / 3, 2)) for i in range(lim) for j in range(lim - i)]) / 3
    pts = np.einsum("bk,kfx->bfx", bary, np.stack([A, B, C])).reshape(-1, 3)
    sdi, sde, si, se = nearest(pts)
    weight = np.tile(area / len(bary), len(bary))
    code = z[si] * 1000 + z[ie[se]]
    names, frac = np.empty(len(code), object), {}
    for c in np.unique(code):
        m = code == c
        n = pair_name(c // 1000, c % 1000)
        names[m] = n
        f = frac.setdefault(n, [0.0, 0.0])
        w = float(weight[m].sum() / area.sum())
        f[0] += w
        if n.startswith(SYMBOLS[c // 1000] + "·"):
            f[1] += w
    if progress:
        progress(1.0)
    return HirshfeldSurface((vert, normal, faces), v, di, de, ai, ae, (di - rad[ai]) / rad[ai] + (de - rad[ae]) / rad[ae],
                            2 / np.pi * np.arctan2(k1 + k2, np.maximum(k1 - k2, 1e-9)), 2 / np.pi * np.log(np.maximum(np.sqrt((k1 ** 2 + k2 ** 2) / 2), 1e-6)),
                            float(area.sum()), enclosed, sorted(((n, *f) for n, f in frac.items()), key=lambda r: -r[1]),
                            [(int(ie[k]), tuple(map(int, outside[k]))) for k in np.unique(je)], (sdi, sde, weight, names))


def cluster(frame, bonds, atoms, neighbours):
    """Aglomerado finito: a molécula central, primeiro, e as moléculas inteiras vizinhas que a tocam. ``info['centro']`` conta os átomos centrais."""
    whole = whole_molecules(frame, bonds)
    group = {i: m for m in components(len(frame.numbers), bonds) for i in m}
    atoms = sorted(map(int, atoms))
    ids, moves, seen = list(atoms), [(0, 0, 0)] * len(atoms), set()
    for i, t in neighbours:
        m = group[i]
        if (m[0], t) not in seen:
            seen.add((m[0], t))
            ids += m
            moves += [t] * len(m)
    out = frame.copy(numbers=frame.numbers[ids], coords=whole.coords[ids] + np.array(moves) @ frame.cell, cell=None, pbc=(False,) * 3, bonds=None, energy=None,
                     label="Aglomerado", info={"centro": len(atoms)})
    return out, len(seen)


def components(n, bonds):
    """Moléculas e íons do cristal: contatos fracos e pares iônicos não unem."""
    return sorted((sorted(m) for m in molecules(n, [b for b in bonds if b.kind != "ionic"])), key=lambda m: m[0])
