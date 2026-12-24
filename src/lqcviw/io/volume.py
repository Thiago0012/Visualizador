"""Campos escalares em grade regular (eventualmente oblíqua) e formato Gaussian CUBE."""
from dataclasses import dataclass, field

import numpy as np

from ..core.model import Calculation, Document, Frame, ReadError
from ..core.units import BOHR


@dataclass(eq=False)
class Volume:
    origin: np.ndarray      # Å
    axes: np.ndarray        # vetores de passo (linhas), Å
    values: np.ndarray      # (nx, ny, nz)
    quantity: str = "campo"  # orbital | densidade | densidade de spin | potencial eletrostático | ...
    unit: str = ""
    comments: tuple = ()
    labels: list = field(default_factory=list)
    others: list = field(default_factory=list)   # demais campos do mesmo arquivo
    closed: bool = False    # grade periódica que repete a primeira face na última (XSF)

    @property
    def shape(self):
        return self.values.shape

    @property
    def voxel(self):
        """Volume do elemento em bohr³."""
        return abs(np.linalg.det(self.axes)) / BOHR ** 3

    @property
    def signed(self):
        return bool(self.values.min() < -1e-6 * max(1e-30, self.values.max()))

    def integral(self):
        v = self.values[:-1, :-1, :-1] if self.closed else self.values
        return float(v.sum() * self.voxel)

    def points(self):
        g = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"), -1).reshape(-1, 3)
        return self.origin + g @ self.axes

    def sample(self, xyz):
        """Interpolação trilinear; NaN fora da grade."""
        from scipy.ndimage import map_coordinates
        ijk = np.linalg.solve(self.axes.T, (np.asarray(xyz) - self.origin).T)
        return map_coordinates(self.values, ijk, order=1, mode="constant", cval=np.nan)

    def same_grid(self, other):
        return self.shape == other.shape and np.allclose(self.origin, other.origin, atol=1e-4) and np.allclose(self.axes, other.axes, atol=1e-5)


def read_dx(path, progress=lambda *_: None):
    """Grade OpenDX (APBS, VMD, Chimera). O formato não guarda átomos."""
    import re
    counts, origin, delta, title, values = None, None, [], [], []
    with open(path, encoding="utf-8", errors="replace") as st:
        for ln in st:
            f = ln.split()
            if not f:
                continue
            if ln.startswith("#"):
                title.append(ln[1:].strip())
            elif "gridpositions" in ln:
                counts = [int(v) for v in f[-3:]]
            elif f[0] == "origin":
                origin = np.array([float(v) for v in f[1:4]])
            elif f[0] == "delta":
                delta.append([float(v) for v in f[1:4]])
            elif "data follows" in ln:
                n = int(re.search(r"items\s+(\d+)", ln)[1])
                while len(values) < n:
                    ln = st.readline()
                    if not ln:
                        break
                    values += ln.split()
                break
    if counts is None or origin is None or len(delta) != 3 or not values:
        raise ReadError("grade OpenDX incompleta ou em formato binário")
    if len(values) != np.prod(counts):
        raise ReadError(f"grade OpenDX truncada: {len(values)} de {int(np.prod(counts))} valores")
    t = " ".join(title)
    kt = "kt/e" in t.lower()
    q, _ = _quantity([t])
    v = Volume(origin, np.array(delta), np.array(values, float).reshape(counts), q, "", (path.name if hasattr(path, "name") else str(path),))
    if q == "potencial eletrostático" and kt:       # kT/e a 298,15 K, a temperatura padrão do APBS, para Eh/e
        v.values = v.values * 9.4418e-4
        v.unit = "Eh/e"
        v.comments += ("convertido de kT/e a 298,15 K",)
    else:
        v.unit = "conforme o arquivo"
    return v


def read_grid(path, progress=lambda *_: None):
    """(campo, estrutura ou None) de CUBE, OpenDX, XSF e das grades do VASP."""
    from pathlib import Path

    from .registry import load
    path = Path(path)
    if path.suffix.lower() == ".dx":
        return read_dx(path, progress), None
    c = load(path, progress).calculations[0]
    if c.volume is None:
        raise ReadError("o arquivo não contém uma grade de valores")
    return c.volume, c.frames[0]


def _quantity(comments):
    t = " ".join(comments).lower()
    if "spin" in t and "dens" in t:
        return "densidade de spin", "e/bohr³"
    if "potential" in t or "potencial" in t or "esp" in t.split():
        return "potencial eletrostático", "Eh/e"
    if "elf" in t.split():
        return "ELF", ""
    if "dens" in t:
        return "densidade", "e/bohr³"
    if "mo" in t.split() or "orbital" in t or "homo" in t or "lumo" in t or "mos" in t.split():
        return "orbital", "bohr⁻³ᐟ²"
    return "campo", ""


def read_cube(path, progress):
    with open(path, encoding="utf-8", errors="replace") as st:
        comments = (st.readline().strip(), st.readline().strip())
        shape, axes = [], []
        try:
            f = st.readline().split()
            nat = int(f[0])
            org = np.array([float(v) for v in f[1:4]])
            nval = int(f[4]) if len(f) > 4 else 1
            for _ in range(3):
                f = st.readline().split()
                shape.append(int(f[0]))
                axes.append([float(v) for v in f[1:4]])
        except (IndexError, ValueError):
            raise ReadError("este arquivo não é um CUBE válido: o cabeçalho da grade não foi encontrado") from None
        # Contagem negativa significa Å na especificação original do CUBE.
        scale = BOHR if shape[0] > 0 else 1.0
        shape = [abs(n) for n in shape]
        if np.prod(shape, dtype=float) > 4e8:
            raise ValueError("grade CUBE grande demais (> 400 milhões de pontos)")
        z, xyz = [], []
        for _ in range(abs(nat)):
            f = st.readline().split()
            z.append(int(f[0]))
            xyz.append([float(v) for v in f[2:5]])
        labels = []
        if nat < 0:
            f = st.readline().split()
            nval = int(f[0])
            labels = f[1:]
            while len(labels) < nval:
                labels += st.readline().split()
        progress(0.2)
        data = np.array(st.read().replace("D", "E").split(), dtype=float)
    want = int(np.prod(shape)) * nval
    if data.size < want:
        raise ValueError(f"CUBE truncado: {data.size} de {want} valores")
    data = data[:want].reshape(*shape, nval)
    q, unit = _quantity(comments)
    if nat < 0:
        q, unit = "orbital", "bohr⁻³ᐟ²"
    vols = [Volume(org * scale, np.array(axes) * scale, data[..., k].copy(), q, unit, comments, [labels[k]] if labels else [])
            for k in range(nval)]
    vols[0].others = vols[1:]
    fr = Frame(z, np.array(xyz).reshape(-1, 3) * scale, label="Geometria do CUBE", line=3)
    c = Calculation(f"{q.capitalize()} (CUBE)", "campo volumétrico", [fr], line=1, volume=vols[0])
    c.add("Título", " | ".join(t for t in comments if t))
    c.add("Grade", " × ".join(map(str, shape)))
    c.add("Integral na grade", vols[0].integral(), "e" if "densidade" in q else "", origin="derivado")
    progress(1.0)
    return Document(path, "", format="Gaussian CUBE", calculations=[c])


def write_cube(path, volume, frame, title=None):
    o, a, v = volume.origin / BOHR, volume.axes / BOHR, volume.values
    c = title or f"LQCViw: {volume.quantity}"
    ascii_names = {"densidade": "electron density", "densidade de spin": "spin density", "potencial eletrostático": "electrostatic potential",
                   "orbital": "molecular orbital"}
    with open(path, "w", encoding="utf-8") as st:
        st.write(f"{c}\n{ascii_names.get(volume.quantity, volume.quantity)} [{volume.unit}]\n")
        st.write(f"{len(frame.numbers):5d}{o[0]:12.6f}{o[1]:12.6f}{o[2]:12.6f}\n")
        for n, r in zip(v.shape, a):
            st.write(f"{n:5d}{r[0]:12.6f}{r[1]:12.6f}{r[2]:12.6f}\n")
        for z, p in zip(frame.numbers, frame.coords / BOHR):
            st.write(f"{z:5d}{float(z):12.6f}{p[0]:12.6f}{p[1]:12.6f}{p[2]:12.6f}\n")
        for plane in v:
            for row in plane:
                for k in range(0, len(row), 6):
                    st.write("".join(f"{x:13.5E}" for x in row[k:k + 6]) + "\n")
