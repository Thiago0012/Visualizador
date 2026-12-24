"""Exportação de estruturas. A gravação é atômica: o destino só é substituído após a escrita completa."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..core.elements import SYMBOLS
from ..core.geometry import cell_parameters, to_fractional
from ..core.units import BOHR, HARTREE_EV


def atomic_write(path, text):
    path = Path(path)
    data = text if isinstance(text, bytes) else text.encode("utf-8")
    with NamedTemporaryFile("wb", dir=path.parent, prefix=".lqcviw-", delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.chmod(tmp.name, 0o644)
            os.replace(tmp.name, path)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise


def xyz_rows(frame, fmt="{:<3s} {:16.8f} {:16.8f} {:16.8f}"):
    return [fmt.format(SYMBOLS[z], *p) for z, p in zip(frame.numbers, frame.coords)]


def xyz(frames, bonds=None):
    out = []
    for f in frames:
        c = f.label or f.formula
        if f.cell is not None:
            c = 'Lattice="' + " ".join(f"{v:.8f}" for v in f.cell.ravel()) + '" Properties=species:S:1:pos:R:3 pbc="' + \
                " ".join("T" if p else "F" for p in f.pbc) + '"'
            if f.energy is not None:
                c += f" energy={f.energy * HARTREE_EV:.8f}"
        elif f.energy is not None:
            c += f"  E = {f.energy:.10f} Eh"
        out += [str(len(f.numbers)), c.replace("\n", " "), *xyz_rows(f)]
    return "\n".join(out) + "\n"


def mol(frame, bonds):
    keep = [b for b in bonds or [] if b.kind not in ("hbond", "contact") and b.shift == (0, 0, 0)]
    n, m = len(frame.numbers), len(keep)
    if n > 999 or m > 999:
        return _mol3000(frame, keep)
    L = [frame.label or frame.formula, "  LQCViw", "", f"{n:3d}{m:3d}  0  0  0  0  0  0  0  0999 V2000"]
    L += [f"{p[0]:10.4f}{p[1]:10.4f}{p[2]:10.4f} {SYMBOLS[z]:<3s} 0  0  0  0  0  0  0  0  0  0  0  0" for z, p in zip(frame.numbers, frame.coords)]
    for b in keep:
        t = 4 if b.kind == "aromatic" else max(1, min(3, round(b.order)))
        L.append(f"{b.a + 1:3d}{b.b + 1:3d}{t:3d}  0")
    return "\n".join(L + ["M  END"]) + "\n"


def _mol3000(frame, bonds):
    L = [frame.label or frame.formula, "  LQCViw", "", "  0  0  0     0  0            999 V3000", "M  V30 BEGIN CTAB", f"M  V30 COUNTS {len(frame.numbers)} {len(bonds)} 0 0 0", "M  V30 BEGIN ATOM"]
    L += [f"M  V30 {i + 1} {SYMBOLS[z]} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0" for i, (z, p) in enumerate(zip(frame.numbers, frame.coords))]
    L += ["M  V30 END ATOM", "M  V30 BEGIN BOND"]
    L += [f"M  V30 {k + 1} {4 if b.kind == 'aromatic' else max(1, min(3, round(b.order)))} {b.a + 1} {b.b + 1}" for k, b in enumerate(bonds)]
    return "\n".join(L + ["M  V30 END BOND", "M  V30 END CTAB", "M  END"]) + "\n"


def sdf(frames, bond_lists):
    return "".join(mol(f, b) + (f">  <Energia_Eh>\n{f.energy:.10f}\n\n" if f.energy is not None else "") + "$$$$\n" for f, b in zip(frames, bond_lists))


def pdb(frames, bonds=None):
    L = []
    if frames[0].cell is not None:
        a, b, c, al, be, ga = cell_parameters(frames[0].cell)
        L.append(f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{al:7.2f}{be:7.2f}{ga:7.2f} P 1           1")
    for k, f in enumerate(frames):
        if len(frames) > 1:
            L.append(f"MODEL     {k + 1:4d}")
        res = f.info.get("resíduos")
        for i, (z, p) in enumerate(zip(f.numbers, f.coords)):
            s = SYMBOLS[z]
            name, rn, ch, rid, het = res[i] if res and len(res) == len(f.numbers) else (f"{s}{i + 1}"[:4], "UNL", "A", "1", True)
            name = name if len(name) == 4 or len(s) == 2 else " " + name
            L.append(f"{'HETATM' if het else 'ATOM  '}{(i + 1) % 100000:5d} {name:<4s} {rn[:3]:>3s} {ch[:1] or ' '}{rid[-4:]:>4s}    "
                     f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {s.upper():>2s}")
        if len(frames) > 1:
            L.append("ENDMDL")
    if bonds and len(frames) == 1 and len(frames[0].numbers) < 99999:
        near = {}
        for b in bonds:
            if b.kind not in ("hbond", "contact"):
                near.setdefault(b.a + 1, []).append(b.b + 1)
                near.setdefault(b.b + 1, []).append(b.a + 1)
        for a in sorted(near):
            for k in range(0, len(near[a]), 4):
                L.append(f"CONECT{a:5d}" + "".join(f"{q:5d}" for q in near[a][k:k + 4]))
    return "\n".join(L + ["END"]) + "\n"


def cif(frame):
    if frame.cell is None:
        raise ValueError("CIF requer uma célula unitária")
    p = cell_parameters(frame.cell)
    keys = ["_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"]
    L = ["data_lqcviw", *[f"{k} {v:.6f}" for k, v in zip(keys, p)], "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1",
         "loop_", "_symmetry_equiv_pos_as_xyz", "'x,y,z'", "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    for i, (z, f) in enumerate(zip(frame.numbers, to_fractional(frame.coords, frame.cell))):
        L.append(f"{SYMBOLS[z]}{i + 1} {SYMBOLS[z]} {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}")
    return "\n".join(L) + "\n"


def poscar(frame):
    if frame.cell is None:
        raise ValueError("POSCAR requer uma célula unitária")
    order = np.argsort(frame.numbers, kind="stable")
    z = frame.numbers[order]
    kinds, counts = np.unique(z, return_counts=True)
    L = [frame.label or frame.formula, "1.0", *["  ".join(f"{v:18.10f}" for v in r) for r in frame.cell],
         "  ".join(SYMBOLS[k] for k in kinds), "  ".join(map(str, counts)), "Direct"]
    L += ["  ".join(f"{v:16.10f}" for v in r) for r in to_fractional(frame.coords[order], frame.cell)]
    return "\n".join(L) + "\n"


def coord(frame):
    L = ["$coord"] + ["{:20.12f} {:20.12f} {:20.12f}  {}".format(*(p / BOHR), SYMBOLS[z].lower()) for z, p in zip(frame.numbers, frame.coords)]
    return "\n".join(L + ["$end"]) + "\n"


EXPORTERS = {"XYZ (*.xyz)": ".xyz", "MOL (*.mol)": ".mol", "SDF (*.sdf)": ".sdf", "PDB (*.pdb)": ".pdb", "CIF (*.cif)": ".cif",
             "POSCAR (*.vasp)": ".vasp", "Turbomole/xTB coord (*.coord)": ".coord"}


def export(path, frames, bond_lists):
    """Grava um ou vários quadros conforme a extensão."""
    ext = Path(path).suffix.lower()
    f, b = frames[-1], bond_lists[-1]
    text = {".xyz": lambda: xyz(frames), ".mol": lambda: mol(f, b), ".sdf": lambda: sdf(frames, bond_lists), ".pdb": lambda: pdb(frames, b),
            ".cif": lambda: cif(f), ".vasp": lambda: poscar(f), ".coord": lambda: coord(f)}.get(ext)
    if text is None:
        raise ValueError(f"extensão não suportada para exportação: {ext or '(vazia)'}")
    atomic_write(path, text())
