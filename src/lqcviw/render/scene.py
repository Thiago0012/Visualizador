"""Construção da cena: traduz estrutura química e estilo em primitivas (arrays) para o renderizador.

Não altera dados químicos. Raios e cores de desenho são independentes dos raios covalentes e de vdW.
"""
from dataclasses import dataclass, field

import numpy as np

from ..core import elements as el
from ..core.geometry import perpendicular
from ..core.model import Bonds
from .formula import shown_hydrogens

REPRESENTATIONS = {"ballstick": "Bolas e bastões", "stick": "Bastões", "wire": "Arame", "cpk": "Preenchimento (CPK)", "spheres": "Esferas", "formula": "Fórmula 2D", "hidden": "Oculto"}


@dataclass
class Style:
    representation: str = "ballstick"
    atom_scale: float = 0.20            # fração do raio de vdW em bolas e bastões
    bond_radius: float = 0.060
    stick_radius: float = 0.10
    wire_radius: float = 0.022
    two_color: bool = True
    bond_color: tuple = (0.62, 0.65, 0.69)
    multiple_bonds: bool = True
    hydrogens: str = "all"              # all | polar (sem os ligados a C) | none
    same_size: bool = False             # todas as esferas do modelo de bolas com o mesmo raio
    weak: str = "dash"                  # contatos e ligações de H: dash (traços) | bead (contas)
    vdw_shell: bool = False             # esferas de van der Waals translúcidas sobre o modelo
    formula_carbons: str = "none"       # rótulos de carbono na fórmula 2D: none | ch3 | ch2 | all
    formula_groups: bool = False        # grupos terminais condensados: NO2, CF3, CO2H
    formula_color: bool = True
    palette: str = "LQC"
    flat: bool = False                  # cor chapada, sem iluminação
    show_hbonds: bool = True
    show_contacts: bool = False
    mark_inferred: bool = False
    background: tuple = (1.0, 1.0, 1.0)
    ambient: float = 0.42
    diffuse: float = 0.62
    specular: float = 0.30
    shininess: float = 60.0
    fog: float = 0.35
    ao: float = 0.55
    outline: float = 0.0
    show_cell: bool = True
    show_axes: bool = True
    polyhedra: bool = False
    polyhedra_alpha: float = 0.45
    ribbon: bool = False
    element_colors: dict = field(default_factory=dict)
    element_scale: dict = field(default_factory=dict)

    def copy(self):
        d = dict(vars(self))
        d["element_colors"], d["element_scale"] = dict(self.element_colors), dict(self.element_scale)
        return Style(**d)

    def to_dict(self):
        """Só tipos do JSON, para gravar nas preferências."""
        d = dict(vars(self))
        d["element_colors"] = {str(k): [float(x) for x in v] for k, v in self.element_colors.items()}
        d["element_scale"] = {str(k): float(v) for k, v in self.element_scale.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        """Aceita aparências de outras versões: chaves desconhecidas são ignoradas e as ausentes usam o padrão."""
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("element_colors", "element_scale"):
            d[k] = {int(z): tuple(v) if isinstance(v, (list, tuple)) else float(v) for z, v in d.get(k, {}).items()}
        for k in ("background", "bond_color"):
            if k in d:
                d[k] = tuple(float(x) for x in d[k])
        if d.get("representation", "ballstick") not in REPRESENTATIONS or d.get("palette", "LQC") not in PALETTES:
            raise ValueError("aparência com modelo ou paleta desconhecidos")
        return cls(**d)


def _hex(**colors):
    return {el.NUMBER[k]: tuple(int(v[i:i + 2], 16) / 255 for i in (0, 2, 4)) for k, v in colors.items()}


# Diferenças em relação às cores do LQCViw; elementos ausentes mantêm a cor do LQCViw.
PALETTES = {
    "LQC": {},
    "LQC para fundo escuro": _hex(C="a6acb5", H="f4f4f4"),
    "CPK clássica": _hex(H="ffffff", C="c8c8c8", N="8f8fff", O="f00000", F="daa520", Na="0000ff", Mg="228b22", Al="808090", Si="daa520", P="ffa500", S="ffc832",
                         Cl="00ff00", Ca="808090", Ti="808090", Cr="808090", Mn="808090", Fe="ffa500", Ni="a52a2a", Cu="a52a2a", Zn="a52a2a", Br="a52a2a",
                         Ag="808090", I="a020f0", Ba="ffa500", Au="daa520", He="ffc0cb", Li="b22222", B="00ff00"),
    "Carbono ciano": _hex(H="f4f4f4", C="1fc7c7", N="3a50ff", O="ff2a2a", S="ffe135", P="ffb000", F="d8c878", Cl="38d838", Br="b0582a", I="b048d8"),
    "Carbono verde": _hex(H="f4f4f4", C="3fbf4f", N="3a50ff", O="ff2a2a", S="ffe135", P="ff9a1f", F="9ae0d8", Cl="a8f060", Br="b0582a", I="b048d8"),
    "Sóbria": _hex(H="ececec", C="4a4e55", N="4a6da8", O="b9483f", S="cfa93a", P="c57f3c", F="86a97a", Cl="5f9a5f", Br="8f5340", I="75538f"),
    "Tons de cinza": None,
}
_GRAYS = {1: 0.97, 6: 0.30, 7: 0.62, 8: 0.80}


def element_palette(name):
    """Cores (Z, 3) do conjunto nomeado."""
    base = el.COLORS.copy()
    colors = PALETTES.get(name, {})
    if colors is None:
        g = np.clip(0.25 + 0.65 * base @ np.array([0.299, 0.587, 0.114], "f4"), 0, 1)
        for z, v in _GRAYS.items():
            g[z] = v
        return np.repeat(g[:, None], 3, axis=1).astype("f4")
    for z, c in colors.items():
        base[z] = c
    return base


_INK = dict(representation="formula", flat=True, ao=0.0, fog=0.0)
_DARK = (0.05, 0.06, 0.08)

# Esquemas completos: cada um parte de Style() e muda só o que está escrito aqui.
SCHEMES = {
    "Básicos": {
        "LQC padrão": {},
        "Básico escuro": dict(palette="LQC para fundo escuro", background=_DARK, ambient=0.40, diffuse=0.70, specular=0.45, ao=0.35, atom_scale=0.23, bond_radius=0.070, weak="bead"),
        "Simples": dict(same_size=True, atom_scale=0.16, multiple_bonds=False, bond_radius=0.045, specular=0.10),
        "Átomos grandes": dict(atom_scale=0.36, bond_radius=0.10, specular=0.40),
        "Bastões": dict(representation="stick", stick_radius=0.14),
        "Bastões finos": dict(representation="stick", stick_radius=0.055),
        "Arame": dict(representation="wire", ao=0.0),
        "Fosco": dict(ambient=0.50, diffuse=0.55, specular=0.0, ao=0.75),
        "Brilhante": dict(ambient=0.32, diffuse=0.70, specular=0.65, shininess=90.0, ao=0.45),
    },
    "Cores CPK": {
        "CPK, fundo escuro": dict(palette="CPK clássica", background=_DARK, specular=0.50, atom_scale=0.24, bond_radius=0.075, ao=0.35),
        "CPK, fundo branco": dict(palette="CPK clássica", specular=0.40, atom_scale=0.24, bond_radius=0.075, fog=0.15),
        "Preenchimento (CPK)": dict(representation="cpk", palette="CPK clássica", specular=0.25, ao=0.80),
        "Superfície de van der Waals": dict(representation="stick", stick_radius=0.08, vdw_shell=True, ao=0.20),
    },
    "Publicação": {
        "Publicação 1 (cores e contorno)": dict(flat=True, outline=0.9, ao=0.0, fog=0.0, atom_scale=0.22, bond_radius=0.065),
        "Publicação 2 (tons de cinza)": dict(palette="Tons de cinza", flat=True, outline=0.95, ao=0.0, fog=0.0, atom_scale=0.22, bond_radius=0.055, two_color=False, bond_color=(0.93, 0.93, 0.93)),
        "Publicação 3 (sóbrio, sombreado)": dict(palette="Sóbria", ambient=0.62, diffuse=0.42, specular=0.05, outline=0.6, ao=0.35, fog=0.15, two_color=False, bond_color=(0.80, 0.81, 0.83)),
        "Publicação 4 (sem H em C)": dict(palette="Sóbria", hydrogens="polar", representation="stick", stick_radius=0.10, ambient=0.60, diffuse=0.45, specular=0.05, outline=0.6, ao=0.35, fog=0.15),
    },
    "Fórmula 2D": {
        "2D 1 (todos os H)": dict(_INK, formula_carbons="all"),
        "2D 2 (sem H ligados a C)": dict(_INK, hydrogens="polar"),
        "2D 3 (esquelética)": dict(_INK, hydrogens="none"),
        "2D 4 (grupos como NO₂ e CF₃)": dict(_INK, hydrogens="none", formula_groups=True, formula_carbons="ch3"),
        "2D 5 (com CH₃ e CH₂)": dict(_INK, hydrogens="none", formula_groups=True, formula_carbons="ch2"),
        "2D 6 (grupos e todos os C)": dict(_INK, hydrogens="none", formula_groups=True, formula_carbons="all"),
        "2D 7 (esquelética com todos os C)": dict(_INK, hydrogens="none", formula_carbons="all"),
        "2D em preto": dict(_INK, hydrogens="none", formula_groups=True, formula_color=False),
    },
    "À moda de outros programas": {
        "À moda do GaussView": dict(background=(0.22, 0.22, 0.42), palette="CPK clássica", atom_scale=0.27, bond_radius=0.105, two_color=False, bond_color=(0.72, 0.72, 0.74), specular=0.45, ao=0.30, multiple_bonds=False),
        "À moda do HyperChem": dict(background=(0.0, 0.0, 0.0), palette="Carbono ciano", representation="stick", stick_radius=0.045, ao=0.0, fog=0.25),
        "À moda do Spartan": dict(atom_scale=0.17, bond_radius=0.115, palette="LQC", two_color=False, bond_color=(0.66, 0.68, 0.71), specular=0.55, ao=0.35, multiple_bonds=True),
        "À moda do PyMOL": dict(background=(0.0, 0.0, 0.0), palette="Carbono verde", representation="stick", stick_radius=0.13, specular=0.45, ao=0.40, hydrogens="polar"),
    },
}
PRESETS = {name: d for group in SCHEMES.values() for name, d in group.items()}


# O que mostrar é escolha do documento e não muda com o esquema visual.
CONTENT = ("show_hbonds", "show_contacts", "mark_inferred", "show_cell", "show_axes", "polyhedra", "ribbon")


def scheme(name, extra=None):
    """Estilo completo de um esquema. ``extra``: esquemas gravados pelo usuário, {nome: dicionário}."""
    return Style.from_dict(extra[name]) if extra and name in extra else Style(**PRESETS[name])


def scheme_name(style, extra=None):
    """Nome do esquema igual a ``style``, sem contar o conteúdo exibido, ou None quando foi personalizado."""
    def key(s):
        return {k: v for k, v in s.to_dict().items() if k not in CONTENT}
    now = key(style)
    return next((n for n in [*(extra or {}), *PRESETS] if key(scheme(n, extra)) == now), None)


@dataclass
class AtomOverrides:
    """Ajustes por átomo; None significa usar o estilo global."""
    colors: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)
    alpha: dict = field(default_factory=dict)
    representation: dict = field(default_factory=dict)


@dataclass
class Mesh:
    vertices: np.ndarray
    normals: np.ndarray
    colors: np.ndarray      # (n, 4)
    faces: np.ndarray


@dataclass
class Scene:
    sph_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), "f4"))
    sph_r: np.ndarray = field(default_factory=lambda: np.zeros(0, "f4"))
    sph_c: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), "f4"))
    halo_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), "f4"))
    halo_r: np.ndarray = field(default_factory=lambda: np.zeros(0, "f4"))
    halo_c: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), "f4"))
    cyl: np.ndarray = field(default_factory=lambda: np.zeros((0, 15), "f4"))   # a, b, raio, cor a, cor b
    meshes: list = field(default_factory=list)
    lines: list = field(default_factory=list)      # [(pontos (2n,3), cor)]
    pick_radius: np.ndarray | None = None           # raio para seleção, por átomo


def element_color(style, z):
    c = style.element_colors.get(int(z))
    return np.asarray(c, "f4") if c is not None else element_palette(style.palette)[z]


def atom_radii(style, numbers, rep="ballstick"):
    v = el.VDW[numbers]
    if rep == "cpk":
        r = v.copy()
    elif rep == "spheres":
        r = el.COVALENT[numbers] * 0.95
    elif rep == "stick":
        r = np.full(len(numbers), style.stick_radius)
    elif rep == "formula":
        r = np.full(len(numbers), 0.30)          # só para seleção: o desenho é vetorial
    elif rep == "ballstick" and style.same_size:
        r = np.full(len(numbers), style.atom_scale * 1.7)
    elif rep in ("wire", "hidden"):
        r = np.full(len(numbers), style.wire_radius if rep == "wire" else 0.0)
    else:
        r = style.atom_scale * np.where(numbers == 1, 1.02, np.clip(v, 1.45, 2.25))
    for z, s in style.element_scale.items():
        r = np.where(numbers == int(z), r * s, r)
    return r


def _bond_normals(coords, bonds, everything):
    """Direção do deslocamento das linhas múltiplas: no plano médio dos vizinhos, estável na rotação."""
    near = {}
    if all(b.order <= 1 or b.kind == "hbond" for b in bonds):
        return {}
    for b in everything:
        if b.kind in ("covalent", "aromatic", "partial", "coordination"):
            near.setdefault(b.a, []).append(b.b)
            near.setdefault(b.b, []).append(b.a)
    out = {}
    for k, b in enumerate(bonds):
        if b.order <= 1 or b.kind == "hbond":
            continue
        axis = coords[b.b] - coords[b.a]
        n = np.linalg.norm(axis)
        if n < 1e-6:
            continue
        axis = axis / n
        plane, side = np.zeros(3), np.zeros(3)
        for i, o in ((b.a, b.b), (b.b, b.a)):
            for j in near.get(i, []):
                if j == o:
                    continue
                v = coords[j] - coords[i]
                v = v - (v @ axis) * axis
                m = np.linalg.norm(v)
                if m > 0.15:
                    v = v / m
                    side += v
                    plane += v if plane @ v >= 0 else -v
        if np.linalg.norm(plane) < 1e-3:
            plane = perpendicular(axis)
        out[k] = (plane / np.linalg.norm(plane), side)
    return out


def _ring_side(coords, b, rings):
    r = rings.get((min(b.a, b.b), max(b.a, b.b)))
    return None if r is None else r - (coords[b.a] + coords[b.b]) / 2


def aromatic_centers(bonds, coords):
    from ..core.bonding import _small_rings
    adj = [[] for _ in range(len(coords))]
    for b in bonds:
        if b.kind == "aromatic":
            adj[b.a].append(b.b)
            adj[b.b].append(b.a)
    out = {}
    for ring in _small_rings(adj, (5, 6)):
        c = coords[list(ring)].mean(0)
        for i, j in zip(ring, ring[1:] + ring[:1]):
            out.setdefault((min(i, j), max(i, j)), c)
    return out


def build(frame, bonds, style=None, overrides=None, selection=(), highlight=(), colors=None, hidden=None, partial_reveal=None, thermal=None):
    """Monta a cena. ``colors``: (N, 3) para coloração por propriedade. ``thermal``: Thermal, elipsoides no lugar das esferas."""
    st, ov = style or Style(), overrides or AtomOverrides()
    z, x = frame.numbers, frame.coords
    n = len(z)
    reps = np.array([st.representation] * n, dtype=object)
    for i, r in ov.representation.items():
        if i < n:
            reps[i] = r
    visible = shown_hydrogens(z, bonds, st.hydrogens)
    if hidden is not None:
        visible &= ~np.asarray(hidden)
    visible &= reps != "hidden"
    palette = element_palette(st.palette)
    for k, c in st.element_colors.items():
        palette[int(k)] = c
    col = palette[z].astype("f4") if colors is None else np.asarray(colors, "f4").copy()
    alpha = np.ones(n, "f4")
    for i, c in ov.colors.items():
        if i < n:
            col[i] = c
    for i, a in ov.alpha.items():
        if i < n:
            alpha[i] = a
    radius = np.zeros(n)
    for rep in set(reps):
        m = reps == rep
        radius[m] = atom_radii(st, z[m], rep)
    for i, s in ov.scale.items():
        if i < n:
            radius[i] *= s
    rgba = np.column_stack([col, alpha]).astype("f4")
    sc = Scene()
    balls = visible & (reps != "formula")
    if thermal is not None and len(thermal.semi) == n:
        own = np.flatnonzero(balls & (thermal.semi[:, 0] > 0))
        sc.meshes += ellipsoids(x[own], thermal.semi[own], thermal.axes[own], rgba[own], thermal.style)
        balls[own] = False
        radius[own] = thermal.semi[own].max(1)
        if len(own):                # bastões mais finos que os elipsoides, para não os esconder
            top = max(0.012, 0.5 * float(np.quantile(thermal.semi[own, 0], 0.2)))
            st = st.copy()
            st.bond_radius, st.stick_radius, st.wire_radius = (min(q, top) for q in (st.bond_radius, st.stick_radius, st.wire_radius))
    show = np.flatnonzero(balls)
    sc.sph_pos, sc.sph_r, sc.sph_c = x[show].astype("f4"), radius[show].astype("f4"), rgba[show]
    sc.pick_radius = np.where(visible, np.maximum(radius, 0.22), 0)
    sc.cyl = _bonds(st, frame, bonds, visible, reps, rgba, sc)
    if st.vdw_shell and visible.any():
        v = np.flatnonzero(visible)
        sc.sph_pos = np.concatenate([sc.sph_pos, x[v].astype("f4")])
        sc.sph_r = np.concatenate([sc.sph_r, el.VDW[z[v]].astype("f4")])
        sc.sph_c = np.concatenate([sc.sph_c, np.column_stack([col[v], np.full(len(v), 0.16, "f4")]).astype("f4")])
    if len(selection):
        s = np.array([i for i in selection if i < n and visible[i]], int)
        sc.halo_pos, sc.halo_r = x[s].astype("f4"), (radius[s] + 0.10).astype("f4")
        sc.halo_c = np.tile(np.array([0.10, 0.47, 0.96, 0.38], "f4"), (len(s), 1))
    if len(highlight):
        s = np.array([i for i in highlight if i < n], int)
        sc.halo_pos = np.concatenate([sc.halo_pos, x[s].astype("f4")])
        sc.halo_r = np.concatenate([sc.halo_r, (radius[s] + 0.13).astype("f4")])
        sc.halo_c = np.concatenate([sc.halo_c, np.tile(np.array([0.98, 0.62, 0.08, 0.40], "f4"), (len(s), 1))])
    if frame.cell is not None and st.show_cell:
        sc.lines.append((cell_edges(frame.cell), (0.25, 0.32, 0.42, 1.0)))
    if st.polyhedra:
        sc.meshes += polyhedra(frame, bonds, palette, st.polyhedra_alpha)
    if st.ribbon and "resíduos" in frame.info:
        sc.meshes += ribbon(frame)
    return sc


def _bonds(st, frame, bonds, visible, reps, rgba, sc):
    x, cell, rows = frame.coords, frame.cell, []
    if not len(bonds):
        return np.zeros((0, 15), "f4")
    fast, everything = np.zeros((0, 15), "f4"), bonds
    if len(bonds) > 400:
        fast, bonds = _simple_bonds(st, x, bonds, visible, reps, rgba, cell)
        if not bonds:
            return fast
    normals = _bond_normals(x, bonds, everything) if st.multiple_bonds else {}
    rings = aromatic_centers(bonds, x) if st.multiple_bonds and any(b.kind == "aromatic" for b in bonds) else {}
    flat = np.array([*st.bond_color, 1.0], "f4")

    def add(a, b, r, ca, cb):
        rows.append((*a, *b, r, *ca, *cb))

    beads = []

    def weak(a, b, r, c, step, fill):
        """Interação fraca: traços ou contas, conforme o estilo."""
        if st.weak != "bead":
            dashed(a, b, r, c, step, fill)
            return
        k = max(2, int(round(np.linalg.norm(b - a) / 0.17)))
        beads.extend((a + (b - a) * (q + 0.5) / k, r * 1.5, c) for q in range(k))

    def dashed(a, b, r, c, step=0.20, fill=0.55, cb=None):
        d = np.linalg.norm(b - a)
        k = max(2, int(round(d / step)))
        u = (b - a) / k
        for q in range(k):
            s = a + u * (q + (1 - fill) / 2)
            col = c if cb is None or q < k / 2 else cb
            add(s, s + u * fill, r, col, col)
    for k, b in enumerate(bonds):
        if not (visible[b.a] and visible[b.b]):
            continue
        ra, rb = reps[b.a], reps[b.b]
        if {ra, rb} <= {"cpk", "spheres"} or "formula" in (ra, rb) and b.kind not in ("hbond", "contact"):
            continue
        pa, pb = x[b.a], x[b.b]
        ca, cb = (rgba[b.a], rgba[b.b]) if st.two_color or "stick" in (ra, rb) or "wire" in (ra, rb) else (flat, flat)
        if b.shift != (0, 0, 0):
            # Ligação que cruza a célula: dois meios-segmentos, um em cada borda.
            s = np.asarray(b.shift) @ cell
            mid = (pb + s - pa) / 2
            if b.kind in ("hbond", "contact"):
                if st.show_hbonds if b.kind == "hbond" else st.show_contacts:
                    col = np.array([0.18, 0.50, 0.78, 1] if b.kind == "hbond" else [0.55, 0.58, 0.63, 1], "f4")
                    weak(pa, pa + mid, 0.025, col, 0.26, 0.45)
                    weak(pb, pb - mid, 0.025, col, 0.26, 0.45)
                continue
            r = st.wire_radius if "wire" in (ra, rb) else st.bond_radius * (0.72 if b.kind in ("coordination", "metallic") else 1)
            if b.kind == "ionic":
                dashed(pa, pa + mid, r * 0.42, ca, 0.26, 0.5)
                dashed(pb, pb - mid, r * 0.42, cb, 0.26, 0.5)
                continue
            add(pa, pa + mid, r, ca, ca)
            add(pb, pb - mid, r, cb, cb)
            continue
        wire = "wire" in (ra, rb)
        r = st.wire_radius if wire else st.stick_radius if "stick" in (ra, rb) else st.bond_radius
        if b.kind == "hbond":
            if st.show_hbonds:
                weak(pa, pb, 0.028 if not wire else 0.015, np.array([0.18, 0.50, 0.78, 1], "f4"), 0.24, 0.5)
            continue
        if b.kind == "contact":
            if st.show_contacts:
                weak(pa, pb, 0.022 if not wire else 0.012, np.array([0.55, 0.58, 0.63, 1], "f4"), 0.28, 0.35)
            continue
        if b.kind == "ionic":
            dashed(pa, pb, r * 0.42, ca, 0.26, 0.5, cb)
            continue
        if b.kind == "partial":
            dashed(pa, pb, r * 0.75, ca, 0.24, 0.6, cb)
            continue
        if st.mark_inferred and b.inferred:
            dashed(pa, pb, r * 0.8, ca, 0.34, 0.78, cb)
            continue
        if b.kind in ("coordination", "metallic"):
            add(pa, pb, r * (0.72 if not wire else 1), ca, cb)
            continue
        if k not in normals or "stick" in (ra, rb) and b.order == 1:
            add(pa, pb, r, ca, cb)
            continue
        nrm, side = normals[k]
        gap = 0.16 if not wire else 0.10
        thin = r * 0.62 if not wire else r
        if "stick" in (ra, rb):
            gap, thin = st.stick_radius * 1.25, st.stick_radius * 0.55
        if b.kind == "aromatic":
            v = _ring_side(x, b, rings)
            v = nrm if v is None else v / np.linalg.norm(v)
            add(pa, pb, thin * 1.15, ca, cb)
            u = pb - pa
            dashed(pa + u * 0.17 + v * gap * 1.25, pb - u * 0.17 + v * gap * 1.25, thin * 0.72, ca, 0.22, 0.6, cb)
        elif b.order >= 2.5:
            for q in (-1, 0, 1):
                add(pa + nrm * gap * 0.98 * q, pb + nrm * gap * 0.98 * q, thin * 0.82, ca, cb)
        elif b.order >= 1.5:
            for q in (-0.5, 0.5):
                add(pa + nrm * gap * 1.12 * q, pb + nrm * gap * 1.12 * q, thin, ca, cb)
        else:
            add(pa, pb, r, ca, cb)
    if beads:
        p, r, c = zip(*beads)
        sc.sph_pos = np.concatenate([sc.sph_pos, np.array(p, "f4")])
        sc.sph_r = np.concatenate([sc.sph_r, np.array(r, "f4")])
        sc.sph_c = np.concatenate([sc.sph_c, np.array(c, "f4")])
    return np.concatenate([fast, np.array(rows, "f4").reshape(-1, 15)])


def _simple_bonds(st, x, bonds, visible, reps, rgba, cell):
    """Ligações simples de sistemas grandes, em bloco; devolve também as que exigem tratamento individual."""
    one, bare = not st.multiple_bonds, ("coordination", "metallic")
    if st.mark_inferred:
        return np.zeros((0, 15), "f4"), bonds
    pairs, shift, order, kind = (bonds if isinstance(bonds, Bonds) else Bonds(bonds)).data
    weak = np.isin(kind, bare)
    simple = weak | np.isin(kind, ("covalent", "aromatic")) & (one | (order <= 1.2) | shift.any(1))
    rest = [bonds[k] for k in np.flatnonzero(~simple)]
    if not simple.any():
        return np.zeros((0, 15), "f4"), rest
    (a, c), weak, shift = pairs[simple].T, weak[simple], shift[simple]
    kinds = {k: reps == k for k in ("cpk", "spheres", "stick", "wire", "formula")}
    full = kinds["cpk"] | kinds["spheres"]
    keep = visible[a] & visible[c] & ~(full[a] & full[c]) & ~kinds["formula"][a] & ~kinds["formula"][c]
    a, c, weak, shift = a[keep], c[keep], weak[keep], shift[keep]
    cross = shift.any(1)
    wire, stick = kinds["wire"][a] | kinds["wire"][c], kinds["stick"][a] | kinds["stick"][c]
    r = np.where(wire, st.wire_radius, np.where(stick & ~cross, st.stick_radius, st.bond_radius)) * np.where(weak & ~wire, 0.72, 1.0)
    ca, cb = rgba[a], rgba[c]
    if not st.two_color:
        flat = np.array([*st.bond_color, 1.0], "f4")
        m = ~(wire | stick)
        ca, cb = ca.copy(), cb.copy()
        ca[m] = cb[m] = flat
    out = [np.column_stack([x[a], x[c], r, ca, cb])[~cross]]
    if cross.any():         # ligação que cruza a célula: dois meios-segmentos, um em cada borda
        pa, pb, r, ca, cb = x[a[cross]], x[c[cross]], r[cross], ca[cross], cb[cross]
        mid = (pb + shift[cross] @ cell - pa) / 2
        out += [np.column_stack([pa, pa + mid, r, ca, ca]), np.column_stack([pb, pb - mid, r, cb, cb])]
    return np.concatenate(out).astype("f4"), rest


# Complementos ---------------------------------------------------------------------------------------

def cell_edges(cell, origin=(0, 0, 0)):
    o = np.asarray(origin, float)
    pts = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for p in (0, 1):
            for q in (0, 1):
                s = o + p * cell[j] + q * cell[k]
                pts += [s, s + cell[i]]
    return np.array(pts, "f4")


@dataclass(eq=False)
class Thermal:
    """Elipsoides térmicos: semieixos (N, 3) em Å, zero onde o átomo fica como esfera, e eixos nas colunas de (N, 3, 3)."""
    semi: np.ndarray
    axes: np.ndarray
    style: str = "octante"      # octante | anéis | liso


def _unit_sphere(m):
    """Esfera unitária com divisões que coincidem com os planos principais: (vértices, faces)."""
    t, p = np.linspace(0, np.pi, 2 * m + 1), np.linspace(0, 2 * np.pi, 4 * m + 1)
    v = np.stack([np.outer(np.sin(t), np.cos(p)), np.outer(np.sin(t), np.sin(p)), np.outer(np.cos(t), np.ones_like(p))], -1).reshape(-1, 3)
    w = len(p)
    a = (np.arange(len(t) - 1)[:, None] * w + np.arange(w - 1)).ravel()
    return v, np.concatenate([np.column_stack([a, a + w, a + 1]), np.column_stack([a + 1, a + w, a + w + 1])])


def ellipsoids(centers, semi, axes, rgba, style="octante"):
    """Malhas dos elipsoides, com as três elipses principais e, em ``octante``, um oitavo recortado que mostra os planos internos."""
    n = len(centers)
    if not n:
        return []
    m = 10 if n <= 300 else 6 if n <= 1500 else 4 if n <= 5000 else 3
    v, f = _unit_sphere(m)
    mid = v[f].mean(1)
    if style == "octante":
        f = f[~(mid > 1e-9).all(1)]
    parts = [(v, v.copy(), f, 1.0)]
    k = 4 * m
    if style == "octante":          # três quartos de disco que fecham o recorte
        t = np.linspace(0, np.pi / 2, m + 1)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            q = np.zeros((m + 2, 3))
            q[1:, a], q[1:, b] = np.cos(t), np.sin(t)
            nor = np.zeros_like(q)
            nor[:, c] = 1
            parts.append((q, nor, np.column_stack([np.zeros(m, int), np.arange(1, m + 1), np.arange(2, m + 2)]), 0.62))
    if style != "liso":             # faixas estreitas sobre as elipses principais
        t = np.linspace(0, 2 * np.pi, k + 1)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            q = np.zeros((2, k + 1, 3))
            q[:, :, a], q[:, :, b] = np.cos(t), np.sin(t)
            q[0, :, c], q[1, :, c] = -0.045, 0.045
            q = q.reshape(-1, 3) * 1.012
            i = np.arange(k)
            parts.append((q, q.copy(), np.concatenate([np.column_stack([i, i + 1, i + k + 1]), np.column_stack([i + 1, i + k + 2, i + k + 1])]), 0.0))
    V, N, F, S, off = [], [], [], [], 0
    for q, nor, faces, shade in parts:
        V.append(q)
        N.append(nor)
        F.append(faces + off)
        S.append(np.full(len(q), shade))
        off += len(q)
    V, N, F, S = np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(S)
    vert = np.einsum("nij,nvj->nvi", axes, V[None] * semi[:, None]) + np.asarray(centers)[:, None]
    nor = np.einsum("nij,nvj->nvi", axes, N[None] / semi[:, None])
    nor /= np.linalg.norm(nor, axis=2)[:, :, None]
    col = np.repeat(np.asarray(rgba, float)[:, None], len(V), axis=1)
    col[:, :, :3] = col[:, :, :3] * S[None, :, None] + 0.12 * (1 - S[None, :, None])
    faces = (F[None] + (np.arange(n) * len(V))[:, None, None]).reshape(-1, 3)
    out = Mesh(vert.reshape(-1, 3).astype("f4"), nor.reshape(-1, 3).astype("f4"), col.reshape(-1, 4).astype("f4"), faces.astype("i4"))
    return [out]


def merge(meshes):
    if not meshes:
        return None
    off, V, N, C, F = 0, [], [], [], []
    for m in meshes:
        V.append(m.vertices)
        N.append(m.normals)
        C.append(m.colors)
        F.append(m.faces + off)
        off += len(m.vertices)
    return Mesh(np.concatenate(V), np.concatenate(N), np.concatenate(C), np.concatenate(F))


def arrow(start, vector, color, radius=0.055, head=0.24, sides=20):
    """Seta: retorna (linha de cilindro, malha do cone)."""
    a, v = np.asarray(start, float), np.asarray(vector, float)
    length = np.linalg.norm(v)
    if length < 1e-6:
        return None, None
    u = v / length
    h = min(head, 0.45 * length, 8 * radius)
    neck = a + u * (length - h)
    p = perpendicular(u)
    q = np.cross(u, p)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.outer(np.cos(t), p) + np.outer(np.sin(t), q)
    r = min(radius * 2.5, 0.4 * h)
    base = neck + ring * r
    slope = ring * h + u * r
    slope /= np.linalg.norm(slope, axis=1)[:, None]
    tip = np.tile(a + v, (sides, 1))
    vert = np.concatenate([base, tip, base, [neck]])
    nor = np.concatenate([slope, slope, np.tile(-u, (sides + 1, 1))])
    k = np.arange(sides)
    k1 = (k + 1) % sides
    faces = np.concatenate([np.column_stack([k, k1, sides + k]), np.column_stack([2 * sides + k1, 2 * sides + k, np.full(sides, 3 * sides)])])
    rgba = np.array([*color[:3], 1.0], "f4")
    return (*a, *neck, radius, *rgba, *rgba), Mesh(vert.astype("f4"), nor.astype("f4"), np.tile(rgba, (len(vert), 1)), faces.astype("i4"))


def add_arrows(scene, starts, vectors, color, radius=0.055, threshold=0.05):
    rows, cones = [], []
    for s, v in zip(starts, vectors):
        if np.linalg.norm(v) < threshold:
            continue
        c, m = arrow(s, v, color, radius)
        rows.append(c)
        cones.append(m)
    if rows:
        scene.cyl = np.concatenate([scene.cyl, np.array(rows, "f4")])
        scene.meshes.append(merge(cones))


def polyhedra(frame, bonds, palette, alpha):
    """Casco convexo dos ligantes ao redor de centros metálicos, Si, Al, P e similares com 4 ou mais vizinhos."""
    from scipy.spatial import ConvexHull, QhullError
    z, x = frame.numbers, frame.coords
    near = {}
    for b in bonds:
        if b.kind in ("hbond", "contact", "metallic"):
            continue
        s = np.asarray(b.shift) @ frame.cell if frame.cell is not None else np.zeros(3)
        near.setdefault(b.a, []).append((b.b, x[b.b] + s))
        near.setdefault(b.b, []).append((b.a, x[b.a] - s))
    out = []
    full = frame.info.get("coordenação")        # número de vizinhos no cristal: centros cortados pela borda não têm poliedro
    for i, lig in near.items():
        if full is not None and i < len(full) and len(lig) < full[i]:
            continue
        if z[i] not in el.METALS and z[i] not in (13, 14, 15, 5, 32, 33, 34, 16) or len(lig) < 4:
            continue
        if any(z[j] in (1, 6) for j, _ in lig) and z[i] not in el.METALS:
            continue
        p = np.array([q for _, q in lig])
        try:
            hull = ConvexHull(p)
        except QhullError:
            continue            # ligantes coplanares: não há poliedro
        c = p.mean(0)
        v, nn, f = [], [], []
        for s in hull.simplices:
            t = p[s]
            nr = np.cross(t[1] - t[0], t[2] - t[0])
            nr /= np.linalg.norm(nr) or 1
            if nr @ (t[0] - c) < 0:
                t, nr = t[::-1], -nr
            f.append([len(v), len(v) + 1, len(v) + 2])
            v += list(t)
            nn += [nr] * 3
        rgba = np.tile(np.array([*palette[z[i]], alpha], "f4"), (len(v), 1))
        out.append(Mesh(np.array(v, "f4"), np.array(nn, "f4"), rgba, np.array(f, "i4")))
    m = merge(out)
    return [m] if m is not None else []


def ribbon(frame, steps=8, sides=12):
    """Fita de proteínas: spline de Catmull–Rom pelos Cα, seção elíptica orientada pelo grupo C=O.

    Hélices e folhas são as declaradas em HELIX/SHEET ou, sem esses registros, as do critério de Kabsch e Sander.
    """
    res, sec, own = frame.info["resíduos"], frame.info.get("secundária") or [], {}
    if not sec:
        from ..science import protein
        bb = protein.backbone(frame)
        if bb is not None:
            own = {q[1:]: protein.RIBBON.get(k, "C") for q, k in zip(bb.names, protein.secondary(frame, bb))}
    chains, cur = [], {}
    for i, (name, _, ch, rid, _) in enumerate(res):
        if name in ("CA", "O", "C"):
            cur.setdefault((ch, rid), {})[name] = i
    prev = None
    for (ch, rid), a in cur.items():
        if "CA" not in a or frame.numbers[a["CA"]] != 6:
            continue
        p = frame.coords[a["CA"]]
        if prev is None or prev[0] != ch or np.linalg.norm(p - prev[1]) > 4.5:
            chains.append([])
        o = frame.coords[a["O"]] - frame.coords[a["C"]] if "O" in a and "C" in a else np.array([0, 0, 1.0])
        num = int("".join(t for t in rid if t.isdigit() or t == "-") or 0)
        kind = own.get((ch, rid)) or next((s[0] for s in sec if s[1] == ch and s[2].lstrip("-").isdigit() and s[3].lstrip("-").isdigit() and int(s[2]) <= num <= int(s[3])), "C")
        chains[-1].append((p, o, kind))
        prev = (ch, p)
    size = {"H": (1.15, 0.26), "E": (1.05, 0.24), "C": (0.28, 0.28)}
    tint = {"H": (0.80, 0.27, 0.33), "E": (0.93, 0.70, 0.22), "C": (0.55, 0.62, 0.70)}
    out = []
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for c in chains:
        if len(c) < 3:
            continue
        P = np.array([q[0] for q in c])
        O = np.array([q[1] for q in c])
        for k in range(1, len(O)):
            if O[k] @ O[k - 1] < 0:
                O[k] *= -1
        W = np.array([size[q[2]] for q in c])
        K = np.array([tint[q[2]] for q in c])
        E = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
        pts, tan, ori, wid, col = [], [], [], [], []
        for k in range(len(P) - 1):
            p0, p1, p2, p3 = E[k:k + 4]
            for s in np.linspace(0, 1, steps, endpoint=k == len(P) - 2):
                pts.append(0.5 * (2 * p1 + (p2 - p0) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * s ** 3))
                tan.append(0.5 * ((p2 - p0) + 2 * (2 * p0 - 5 * p1 + 4 * p2 - p3) * s + 3 * (3 * p1 - p0 - 3 * p2 + p3) * s ** 2))
                g = s * s * (3 - 2 * s)
                ori.append(O[k] * (1 - g) + O[k + 1] * g)
                wid.append(W[k] * (1 - g) + W[k + 1] * g)
                col.append(K[k] if s < 0.5 else K[k + 1])
        pts, tan, ori, wid, col = map(np.array, (pts, tan, ori, wid, col))
        tan /= np.linalg.norm(tan, axis=1)[:, None]
        u = ori - (ori * tan).sum(1)[:, None] * tan
        u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
        v = np.cross(tan, u)
        ct, stn = np.cos(t), np.sin(t)
        ring = u[:, None] * (wid[:, :1] * ct)[:, :, None] + v[:, None] * (wid[:, 1:] * stn)[:, :, None]
        nor = u[:, None] * (ct / wid[:, :1])[:, :, None] + v[:, None] * (stn / wid[:, 1:])[:, :, None]
        nor /= np.linalg.norm(nor, axis=2)[:, :, None]
        m = len(pts)
        a = (np.arange(m - 1)[:, None] * sides + np.arange(sides)).ravel()
        b = (np.arange(m - 1)[:, None] * sides + (np.arange(sides) + 1) % sides).ravel()
        faces = np.concatenate([np.column_stack([a, b, a + sides]), np.column_stack([b, b + sides, a + sides])])
        rgba = np.repeat(np.column_stack([col, np.ones(m)]), sides, axis=0)
        out.append(Mesh((pts[:, None] + ring).reshape(-1, 3).astype("f4"), nor.reshape(-1, 3).astype("f4"), rgba.astype("f4"), faces.astype("i4")))
    m = merge(out)
    return [m] if m is not None else []


def plane_mesh(cell, hkl, color=(0.20, 0.55, 0.85), alpha=0.35):
    """Plano (hkl) recortado pela célula: h·x + k·y + l·z = 1 e múltiplos que a atravessam."""
    from itertools import combinations
    h = np.asarray(hkl, float)
    if not h.any():
        raise ValueError("(0 0 0) não define um plano")
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    edges = [(a, b) for a, b in combinations(range(8), 2) if np.abs(corners[a] - corners[b]).sum() == 1]
    out = []
    lo, hi = (corners @ h).min(), (corners @ h).max()
    for d in range(int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9)) + 1):
        pts = []
        for a, b in edges:
            fa, fb = corners[a] @ h - d, corners[b] @ h - d
            if abs(fa) < 1e-9:
                pts.append(corners[a])
            if abs(fb) < 1e-9:
                pts.append(corners[b])
            if fa * fb < -1e-12:
                pts.append(corners[a] + (corners[b] - corners[a]) * fa / (fa - fb))
        if not pts:
            continue
        p = np.unique(np.round(pts, 9), axis=0)
        if len(p) < 3:
            continue
        x = p @ cell
        n = np.linalg.inv(cell) @ h
        n = n / np.linalg.norm(n)
        c = x.mean(0)
        e1 = perpendicular(n)
        e2 = np.cross(n, e1)
        x = x[np.argsort(np.arctan2((x - c) @ e2, (x - c) @ e1))]
        faces = np.array([[0, k, k + 1] for k in range(1, len(x) - 1)], "i4")
        out.append(Mesh(x.astype("f4"), np.tile(n, (len(x), 1)).astype("f4"), np.tile(np.array([*color, alpha], "f4"), (len(x), 1)), faces))
    return out
