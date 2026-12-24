"""Construção: direções livres por geometria ideal, hidrogênios, fragmentos e complexos de coordenação."""
import json
from functools import lru_cache
from importlib.resources import files
from itertools import permutations

import numpy as np

from ..core import elements as el
from ..core.geometry import perpendicular, rotation
from ..core.model import Bond

_T = 1 / np.sqrt(3)
_S = np.sqrt(3) / 2
GEOMETRIES = {
    "linear": ("Linear", [[1, 0, 0], [-1, 0, 0]]),
    "trigonal": ("Trigonal plana", [[1, 0, 0], [-0.5, _S, 0], [-0.5, -_S, 0]]),
    "tetraédrica": ("Tetraédrica", [[_T, _T, _T], [-_T, -_T, _T], [-_T, _T, -_T], [_T, -_T, -_T]]),
    "quadrado": ("Quadrado planar", [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]),
    "bipirâmide": ("Bipirâmide trigonal", [[1, 0, 0], [-0.5, _S, 0], [-0.5, -_S, 0], [0, 0, 1], [0, 0, -1]]),
    "pirâmide": ("Pirâmide quadrada", [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
    "octaédrica": ("Octaédrica", [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]),
    "prisma": ("Prisma trigonal", [[np.cos(t) * .756, np.sin(t) * .756, z * .655] for z in (1, -1) for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)]),
}
VALENCE = {1: (1,), 5: (3,), 6: (4,), 7: (3,), 8: (2,), 9: (1,), 14: (4,), 15: (3, 5), 16: (2, 4, 6), 17: (1,), 32: (4,), 33: (3, 5), 34: (2, 4, 6), 35: (1,), 50: (4,), 53: (1,)}


def bond_length(z1, z2, order=1.0):
    """Comprimento inicial de desenho: soma de raios covalentes, encurtada pela ordem. Não é um valor calculado."""
    base = el.COVALENT[z1] + el.COVALENT[z2]
    if 1 in (z1, z2):
        other = z2 if z1 == 1 else z1
        return {6: 1.09, 7: 1.01, 8: 0.96, 16: 1.34, 14: 1.48, 15: 1.42, 5: 1.19, 1: 0.74}.get(int(other), base)
    return base * {1.0: 1.0, 1.5: 0.925, 2.0: 0.885, 3.0: 0.80}.get(float(order), 1.0)


def _fit(ideal, unit):
    """Rotação própria que melhor leva um subconjunto ordenado de ``ideal`` aos vetores ``unit``."""
    best = None
    for p in permutations(range(len(ideal)), len(unit)):
        a = ideal[list(p)]
        u, _, vt = np.linalg.svd(a.T @ unit)
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1
        r = vt.T @ np.diag([1, 1, d]) @ u.T
        err = ((a @ r.T - unit) ** 2).sum()
        if best is None or err < best[0] - 1e-9:
            best = (err, r, [k for k in range(len(ideal)) if k not in p])
    return best


def free_directions(center, neighbors, others, count, geometry):
    """``count`` direções livres ao redor de ``center`` para a geometria ideal, evitando choques com ``others``."""
    ideal = np.array(GEOMETRIES[geometry][1], float)
    unit = np.array([(p - center) / np.linalg.norm(p - center) for p in neighbors if np.linalg.norm(p - center) > 1e-6])
    if len(unit) + count > len(ideal):
        raise ValueError("não há posições livres para essa geometria")
    if not len(unit):
        return ideal[:count]
    _, r, rest = _fit(ideal, unit)
    d = (ideal @ r.T)[rest]
    if len(unit) == 1:
        far = np.array([p for p in others if 1e-6 < np.linalg.norm(p - center) < 5]).reshape(-1, 3)
        best = max(range(0, 360, 10), key=lambda t: _clear(center, d[:count] @ rotation(unit[0], t).T, far))
        d = d @ rotation(unit[0], best).T
    elif len(rest) > count:
        far = np.array([p for p in others if 1e-6 < np.linalg.norm(p - center) < 5]).reshape(-1, 3)
        d = d[np.argsort([-_clear(center, v[None], far) for v in d], kind="stable")]
    return d[:count]


def _clear(center, dirs, far):
    return 0.0 if not len(far) else round(float(np.linalg.norm((center + dirs)[:, None] - far, axis=2).min()), 6)


def _state(i, numbers, bonds):
    near, total, multi = [], 0.0, 0
    for b in bonds:
        if i in (b.a, b.b) and b.kind not in ("hbond", "contact", "coordination", "ionic", "metallic"):
            o = b.b if b.a == i else b.a
            near.append(o)
            total += b.order
            multi += b.order >= 2
    arom = any(b.kind == "aromatic" and i in (b.a, b.b) for b in bonds)
    trip = any(b.order >= 2.5 and i in (b.a, b.b) for b in bonds)
    return near, total, "linear" if trip or multi > 1 else "trigonal" if multi or arom or numbers[i] == 5 else "tetraédrica"


def missing_hydrogens(i, numbers, bonds):
    vals = VALENCE.get(int(numbers[i]))
    if not vals or numbers[i] == 1:
        return 0
    _, total, _ = _state(i, numbers, bonds)
    v = next((q for q in vals if q >= total - 0.3), None)
    return 0 if v is None else max(0, int(np.floor(v - total + 0.3)))


def add_hydrogens(numbers, coords, bonds, atoms=None):
    """Completa valências neutras usuais. Centros carregados, radicais e metais precisam de ajuste manual."""
    z, x, bs = list(numbers), [np.array(p, float) for p in coords], [Bond(**vars(b)) for b in bonds]
    n0, added = len(z), 0
    for i in (range(n0) if atoms is None else atoms):
        k = missing_hydrogens(i, z, bs)
        if not k:
            continue
        near, _, geo = _state(i, z, bs)
        room = len(GEOMETRIES[geo][1]) - len(near)
        k = min(k, room)
        if k <= 0:
            continue
        for d in free_directions(x[i], [x[j] for j in near], x, k, geo):
            z.append(1)
            x.append(x[i] + d * bond_length(z[i], 1))
            bs.append(Bond(i, len(z) - 1, 1.0, source="usuário"))
            added += 1
    return np.array(z), np.array(x).reshape(-1, 3), bs, added


@lru_cache
def library():
    """Fragmentos: {nome: {grupo, z, x, b, a}} com ``a`` = átomo de conexão (posição 0) e vetor de saída em ``v``."""
    return json.loads((files("lqcviw") / "data" / "fragments.json").read_text(encoding="utf-8"))


def fragment(name):
    f = library()[name]
    return np.array(f["z"]), np.array(f["x"], float), [Bond(a, b, o, k, "usuário") for a, b, o, k in f["b"]], np.array(f.get("v") or [0, 0, 1.0])


def substituent(name):
    """Fragmento pronto para ligar: átomo de conexão na posição 0. Moléculas completas e anéis cedem um hidrogênio."""
    z, x, b, v = fragment(name)
    if "v" in library()[name]:
        return z, x, b, v
    h = next(((i, q.b if q.a == i else q.a) for i in range(len(z)) if z[i] == 1 for q in b if i in (q.a, q.b)), None)
    if h is None:
        raise ValueError(f"{name} não tem hidrogênio para substituir; insira-o solto")
    i, c = h
    order = [c] + [k for k in range(len(z)) if k not in (c, i)]
    new = {o: k for k, o in enumerate(order)}
    return z[order], x[order], [Bond(new[q.a], new[q.b], q.order, q.kind, q.source) for q in b if i not in (q.a, q.b)], x[i] - x[c]


def _rotate_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = a @ b
    if c > 1 - 1e-10:
        return np.eye(3)
    if c < -1 + 1e-10:
        return rotation(perpendicular(a), 180)
    return rotation(np.cross(a, b), np.degrees(np.arccos(np.clip(c, -1, 1))))


def attach(numbers, coords, bonds, name, site):
    """Liga um fragmento ao átomo ``site``. Um hidrogênio terminal é substituído; caso contrário usa-se uma posição livre."""
    z, x, bs = list(numbers), np.array(coords, float), [Bond(**vars(b)) for b in bonds]
    near = [b.b if b.a == site else b.a for b in bs if site in (b.a, b.b) and b.kind not in ("hbond", "contact")]
    fz, fx, fb, v = substituent(name)
    remove = None
    if z[site] == 1 and len(near) == 1:
        remove, site = site, near[0]
        d = x[remove] - x[site]
    else:
        nb, _, geo = _state(site, z, bs)
        full = len(nb) >= len(GEOMETRIES[geo][1])
        if full:
            geo = "octaédrica"
        d = free_directions(x[site], [x[j] for j in nb], x, 1, geo)[0]
    d = d / np.linalg.norm(d)
    r0 = _rotate_to(v, -d)
    base = x[site] + d * bond_length(z[site], fz[0])
    y = (fx - fx[0]) @ r0.T
    rest = np.array([p for i, p in enumerate(x) if i not in (remove, site)]).reshape(-1, 3)
    if len(rest) and len(fz) > 1:
        t = max(range(0, 360, 10), key=lambda a: round(float(np.linalg.norm((base + (y @ rotation(d, a).T)[1:])[:, None] - rest, axis=2).min()), 6))
        y = y @ rotation(d, t).T
    n = len(z)
    z = np.concatenate([z, fz])
    x = np.vstack([x, base + y])
    bs += [Bond(b.a + n, b.b + n, b.order, b.kind, "usuário") for b in fb] + [Bond(site, n, 1.0, source="usuário")]
    if remove is not None:
        z, x, bs = remove_atoms(z, x, bs, [remove])
    return z, x, bs


def remove_atoms(numbers, coords, bonds, ids):
    drop = set(ids)
    keep = [i for i in range(len(numbers)) if i not in drop]
    new = {o: k for k, o in enumerate(keep)}
    bs = [Bond(new[b.a], new[b.b], b.order, b.kind, b.source, b.note, b.shift) for b in bonds if b.a in new and b.b in new]
    return np.asarray(numbers)[keep], np.asarray(coords)[keep].reshape(-1, 3), bs


def complex_(metal, geometry, ligands):
    """Complexo com ligantes monodentados da biblioteca. Distâncias M–L iniciais = soma de raios covalentes."""
    dirs = np.array(GEOMETRIES[geometry][1], float)
    if len(ligands) != len(dirs):
        raise ValueError(f"a geometria {GEOMETRIES[geometry][0].lower()} exige {len(dirs)} ligantes")
    z, x, bs = [int(metal)], [np.zeros(3)], []
    for d, name in zip(dirs, ligands):
        fz, fx, fb, v = fragment(name)
        base = d * (el.COVALENT[metal] + el.COVALENT[fz[0]]) * 0.98
        y = (fx - fx[0]) @ _rotate_to(v, -d).T
        if len(fz) > 2:
            far = np.array(x)
            t = max(range(0, 360, 10), key=lambda a: round(float(np.linalg.norm((base + (y @ rotation(d, a).T)[1:])[:, None] - far, axis=2).min()), 6))
            y = y @ rotation(d, t).T
        n = len(z)
        z += [int(q) for q in fz]
        x += list(base + y)
        bs += [Bond(b.a + n, b.b + n, b.order, b.kind, "usuário") for b in fb] + [Bond(0, n, 1.0, "coordination", "usuário")]
    return np.array(z), np.array(x), bs
