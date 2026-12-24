"""Zona de Brillouin, caminhos de pontos k e superfície de Fermi (arquivos BXSF).

Pontos especiais e caminhos: W. Setyawan e S. Curtarolo, Comput. Mater. Sci. 49, 299 (2010), pela implementação do ASE.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..core.model import ReadError
from ..io.text import num, read_lines
from ..io.volume import Volume

FORMATS = {"vasp": "VASP (KPOINTS)", "qe": "Quantum ESPRESSO", "siesta": "SIESTA", "abinit": "ABINIT", "list": "Lista de pontos"}


def reciprocal(cell):
    """Vetores recíprocos (linhas), com o fator 2π."""
    c = np.asarray(cell, float)
    if abs(np.linalg.det(c)) < 1e-9:
        raise ValueError("a célula tem volume nulo")
    return 2 * np.pi * np.linalg.inv(c).T


@dataclass(eq=False)
class Zone:
    """Primeira zona de Brillouin: polígonos das faces e os semiespaços n·k ≤ d que a delimitam."""
    faces: list
    normals: np.ndarray
    distances: np.ndarray

    @property
    def points(self):
        return np.concatenate(self.faces)

    @property
    def radius(self):
        return float(np.linalg.norm(self.points, axis=1).max())

    def contains(self, k, tol=1e-9):
        return (np.asarray(k) @ self.normals.T <= self.distances + tol).all(-1)


def _reduced(b):
    """Base curta equivalente: sem ela, poucas camadas de vizinhos não bastam em células muito oblíquas."""
    b = np.array(b, float)
    for _ in range(100):
        n = np.linalg.norm(b, axis=1)
        b = b[np.argsort(n)]
        best = min((np.linalg.norm(b[2] + i * b[0] + j * b[1]), 0, i, j) for i in range(-2, 3) for j in range(-2, 3))
        c = b.copy()
        c[2] = b[2] + best[2] * b[0] + best[3] * b[1]
        c[1] = c[1] - round(float(c[1] @ c[0] / (c[0] @ c[0]))) * c[0]
        if np.linalg.norm(c, axis=1).sum() > n.sum() - 1e-12:
            return b
        b = c
    return b


def zone(b):
    from scipy.spatial import Voronoi
    r = _reduced(b)
    size = np.linalg.norm(r, axis=1).max()
    g = np.array(list(product(range(-2, 3), repeat=3))) @ r / size
    zero = len(g) // 2
    v = Voronoi(g)
    faces, normals, dist = [], [], []
    for (p, q), ids in zip(v.ridge_points, v.ridge_vertices):
        if zero not in (p, q) or -1 in ids:
            continue
        o = g[q if p == zero else p]
        n = o / np.linalg.norm(o)
        x = v.vertices[ids]
        area = 0.5 * np.linalg.norm(sum(np.cross(x[i] - x[0], x[i + 1] - x[0]) for i in range(1, len(x) - 1)))
        if area < 1e-8:
            continue
        faces.append(x * size)
        normals.append(n)
        dist.append(np.linalg.norm(o) / 2 * size)
    return Zone(faces, np.array(normals), np.array(dist))


@dataclass(eq=False)
class KPath:
    lattice: str                # nome da rede de Bravais
    points: dict                # rótulo → frações da base recíproca da célula dada
    path: str                   # "GXWKG,UX"

    def segments(self):
        """[[rótulos de um trecho contínuo]]"""
        return parse(self.path, self.points)


NAMES = {"CUB": "cúbica simples", "FCC": "cúbica de faces centradas", "BCC": "cúbica de corpo centrado", "TET": "tetragonal simples", "BCT": "tetragonal de corpo centrado", "ORC": "ortorrômbica simples",
         "ORCF": "ortorrômbica de faces centradas", "ORCI": "ortorrômbica de corpo centrado", "ORCC": "ortorrômbica de base centrada", "HEX": "hexagonal", "RHL": "romboédrica", "MCL": "monoclínica simples",
         "MCLC": "monoclínica de base centrada", "TRI": "triclínica"}


def parse(path, points):
    import re
    out = []
    for part in re.split(r"[,|;\s]+", path.strip()):
        names = re.findall(r"[A-ZΓ][0-9']*", part.replace("Γ", "G"))
        if "".join(names) != part.replace("Γ", "G"):
            raise ValueError(f"não entendi o trecho “{part}” do caminho")
        for n in names:
            if n not in points:
                raise ValueError(f"o ponto {n} não existe nesta rede: use {', '.join(points)}")
        if len(names) < 2:
            raise ValueError("cada trecho do caminho precisa de dois pontos ou mais")
        out.append(names)
    return out


def standard_path(cell):
    from ase.cell import Cell
    c = Cell(np.asarray(cell, float))
    try:
        lat = c.get_bravais_lattice(eps=2e-4)
        b = c.bandpath(npoints=0, eps=2e-4)
    except Exception as exc:
        raise ValueError(f"não foi possível classificar a rede desta célula ({exc})") from exc
    return KPath(NAMES.get(lat.name, lat.name), {k: np.asarray(v, float) for k, v in b.special_points.items()}, b.path)


def sample(kp, b, n=40):
    """(frações, distância acumulada em Å⁻¹, [(índice, rótulo)]) com ``n`` pontos no trecho mais longo e os demais em proporção."""
    seg = kp.segments()
    longest = max(np.linalg.norm((kp.points[q] - kp.points[p]) @ b) for s in seg for p, q in zip(s, s[1:]))
    ks, d, ticks, at = [], [], [], 0.0
    for s in seg:
        if ticks:
            ticks[-1] = (ticks[-1][0], ticks[-1][1] + "|" + s[0])
        else:
            ticks.append((0, s[0]))
        ks.append(kp.points[s[0]])
        d.append(at)
        for p, q in zip(s, s[1:]):
            length = np.linalg.norm((kp.points[q] - kp.points[p]) @ b)
            m = max(2, round(n * length / longest))
            for i in range(1, m + 1):
                ks.append(kp.points[p] + (kp.points[q] - kp.points[p]) * i / m)
                d.append(at + length * i / m)
            at += length
            ticks.append((len(ks) - 1, q))
    return np.array(ks), np.array(d), ticks


def write(kp, b, kind, n=40):
    """Texto do caminho na sintaxe de cada programa."""
    seg, f = kp.segments(), lambda v: "  ".join(f"{x + 0.0:11.8f}" for x in v)
    if kind == "vasp":
        out = [f"Caminho {kp.path}, rede {kp.lattice}", str(n), "Line-mode", "Reciprocal"]
        for s in seg:
            for p, q in zip(s, s[1:]):
                out += [f"{f(kp.points[p])}   {p.replace('G', 'GAMMA')}", f"{f(kp.points[q])}   {q.replace('G', 'GAMMA')}", ""]
        return "\n".join(out)
    if kind == "qe":
        rows = [(kp.points[p], n if i + 1 < len(s) else 1 if j + 1 < len(seg) else 0, p) for j, s in enumerate(seg) for i, p in enumerate(s)]
        return "\n".join(["K_POINTS crystal_b", str(len(rows)), *(f"{f(k)}  {m:3d}  ! {p}" for k, m, p in rows)]) + "\n"
    if kind == "siesta":
        out = ["BandLinesScale ReciprocalLatticeVectors", "%block BandLines"]
        for s in seg:
            out += [f"{1 if i == 0 else n:4d}  {f(kp.points[p])}  {p.replace('G', chr(92) + 'Gamma')}" for i, p in enumerate(s)]
        return "\n".join([*out, "%endblock BandLines"]) + "\n"
    if kind == "abinit":
        if len(seg) > 1:
            head = f"# {len(seg)} trechos: um conjunto de dados para cada um\nndtset {len(seg)}\n"
        else:
            head = ""
        out = []
        for j, s in enumerate(seg):
            t = str(j + 1) if len(seg) > 1 else ""
            out.append(f"kptopt{t} -{len(s) - 1}\nndivk{t} {' '.join([str(n)] * (len(s) - 1))}\nkptbounds{t}\n" + "\n".join(f"  {f(kp.points[p])}  # {p}" for p in s))
        return head + "\n".join(out) + "\n"
    ks, d, ticks = sample(kp, b, n)
    lab = dict(ticks)
    return "\n".join(f"{f(k)}  {x:10.6f}  {lab.get(i, '')}".rstrip() for i, (k, x) in enumerate(zip(ks, d))) + "\n"


# Superfície de Fermi --------------------------------------------------------------------------------

@dataclass(eq=False)
class BandGrid:
    """Energias em uma malha periódica do espaço recíproco. ``values``: (banda, i, j, k), sem repetir a face final."""
    vectors: np.ndarray
    values: np.ndarray
    labels: list
    fermi: float
    origin: np.ndarray

    def filling(self, energy):
        """Fração da zona ocupada em cada banda."""
        return (self.values < energy).reshape(len(self.values), -1).mean(1)

    def crossing(self, energy):
        v = self.values.reshape(len(self.values), -1)
        return np.flatnonzero((v.min(1) < energy) & (v.max(1) > energy))


def read_bxsf(path):
    L = read_lines(path)
    fermi, i = None, 0
    while i < len(L) and "BEGIN_BANDGRID_3D" not in L[i].upper().replace("BLOCK_", "BLOCK"):
        if "fermi" in L[i].lower() and ":" in L[i]:
            fermi = num(L[i].split(":")[1].split()[0])
        i += 1
    if i >= len(L):
        raise ReadError("o arquivo não tem o bloco BANDGRID_3D do formato BXSF")
    try:
        nb = int(L[i + 1].split()[0])
        n = [int(v) for v in L[i + 2].split()[:3]]
        origin = np.array([float(v) for v in L[i + 3].split()[:3]])
        vec = np.array([[float(v) for v in L[i + 4 + k].split()[:3]] for k in range(3)])
        size = n[0] * n[1] * n[2]
        if nb < 1 or min(n) < 3 or nb * size > 4e8:
            raise ReadError("a malha do arquivo BXSF tem dimensões inválidas")
        i += 7
        bands, labels, now = [], [], None
        for ln in L[i:]:
            s = ln.strip()
            if s.upper().startswith("BAND"):
                labels.append(s.split(":")[-1].strip() or str(len(labels) + 1))
                now = []
                bands.append(now)
            elif s.upper().startswith("END"):
                break
            elif s and now is not None:
                now += [float(v) for v in s.replace("D", "E").split()]
    except (ValueError, IndexError) as exc:
        raise ReadError(f"arquivo BXSF fora do padrão ({exc})") from exc
    bands = [b for b in bands if b]
    if not bands or any(len(b) != size for b in bands):
        raise ReadError("arquivo BXSF incompleto: faltam valores em alguma banda")
    v = np.array(bands).reshape(len(bands), *n)
    if not np.isfinite(v).all():
        raise ReadError("arquivo BXSF com valores inválidos")
    return BandGrid(vec, v[:, :-1, :-1, :-1], labels, fermi if fermi is not None else 0.0, origin)


def clip(points, extra, faces, normals, distances):
    """Corta uma malha pelos semiespaços n·x ≤ d. ``extra``: atributos por vértice, interpolados nas arestas cortadas."""
    x = np.hstack([points, extra])
    for n, d in zip(normals, distances):
        if not len(faces):
            break
        s = x[:, :3] @ n - d
        inside = s <= 0
        c = inside[faces].sum(1)
        keep = [faces[c == 3]]
        new, at = [], len(x)
        for want in (1, 2):
            f = faces[c == want]
            if not len(f):
                continue
            lone = np.argmax(inside[f] == (want == 1), axis=1)      # o vértice diferente dos outros dois vem primeiro
            f = np.take_along_axis(f, (lone[:, None] + np.arange(3)) % 3, 1)
            cut = []
            for k in (1, 2):
                a, b = f[:, 0], f[:, k]
                t = (s[a] / (s[a] - s[b]))[:, None]
                new.append(x[a] + t * (x[b] - x[a]))
                cut.append(np.arange(at, at + len(f)))
                at += len(f)
            if want == 1:
                keep.append(np.stack([f[:, 0], cut[0], cut[1]], 1))
            else:
                keep += [np.stack([cut[0], f[:, 1], f[:, 2]], 1), np.stack([cut[0], f[:, 2], cut[1]], 1)]
        x = np.vstack([x, *new])
        faces = np.concatenate(keep)
    used, inv = np.unique(faces, return_inverse=True)
    return x[used, :3], x[used, 3:], inv.reshape(-1, 3)


def fermi_surface(grid, band, energy, zone_, points=72):
    """(vértices, normais, |∇E|, faces) da superfície E = ``energy`` dentro da primeira zona; None quando a banda não a cruza."""
    from scipy.ndimage import map_coordinates, spline_filter

    from .fields import isosurface
    lo, hi = zone_.points.min(0), zone_.points.max(0)
    step = float((hi - lo).max() / points)
    lo = lo - 1.5 * step
    shape = tuple(np.ceil((hi - lo) / step).astype(int) + 3)
    e = grid.values[band]
    c = spline_filter(e, order=3, mode="grid-wrap")
    ijk = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1).reshape(-1, 3)
    fr = (lo + ijk * step - grid.origin) @ np.linalg.inv(grid.vectors) * np.array(e.shape)
    v = map_coordinates(c, fr.T, order=3, mode="grid-wrap", prefilter=False).reshape(shape)
    iso = isosurface(Volume(lo, np.eye(3) * step, v - energy, "energia", ""), 0.0)
    if iso is None:
        return None
    x, n, f = iso
    g = np.stack(np.gradient(v, step), 0)
    speed = np.linalg.norm([map_coordinates(q, ((x - lo) / step).T, order=1) for q in g], axis=0)
    p, a, f = clip(x.astype(float), np.column_stack([n, speed]), f, zone_.normals, zone_.distances)
    if not len(f):
        return None
    m = a[:, :3] / np.maximum(np.linalg.norm(a[:, :3], axis=1), 1e-12)[:, None]
    return p, m, a[:, 3], f


__all__ = ["BandGrid", "FORMATS", "KPath", "Zone", "clip", "fermi_surface", "parse", "read_bxsf", "reciprocal", "sample", "standard_path", "write", "zone"]
