"""Trajetórias binárias (DCD, XTC, TRR, TNG, NetCDF do Amber), lidas com a biblioteca chemfiles.

Quase todas guardam só coordenadas e célula. Os elementos vêm de uma topologia: a estrutura indicada pelo usuário ou uma da
mesma pasta com o mesmo número de átomos. Sem topologia segura a leitura para e pergunta (``NeedsTopology``): nada é suposto.
"""
import struct
import warnings
from pathlib import Path

import numpy as np

from ..core.elements import atomic_number
from ..core.model import Calculation, Document, Frame, Path_, ReadError

KINDS = {".dcd": "DCD", ".xtc": "XTC", ".trr": "TRR", ".tng": "TNG", ".nc": "Amber NetCDF", ".ncdf": "Amber NetCDF"}
PROGRAMS = {"XTC": "GROMACS", "TRR": "GROMACS", "TNG": "GROMACS", "Amber NetCDF": "Amber"}
TOPOLOGIES = (".pdb", ".ent", ".gro", ".tpr", ".psf", ".prmtop", ".parm7", ".top", ".mol2", ".xyz", ".extxyz", ".cif", ".mol", ".sdf", ".data", ".lmp", ".crd", ".dms")
MAX_BYTES = 1_500_000_000       # memória das coordenadas; acima disso os quadros são lidos com salto
AKMA_PS = 0.04888821            # unidade de tempo do CHARMM/NAMD


class NeedsTopology(ReadError):
    def __init__(self, path, atoms, why):
        super().__init__(f"{why} Este formato guarda só as coordenadas de {atoms} átomos. Indique um arquivo de estrutura do mesmo sistema (PDB, GRO, TPR, PSF, PRMTOP, XYZ, dados do LAMMPS…) "
                         "ou deixe-o na mesma pasta, com o mesmo nome.")
        self.path, self.atoms = Path(path), atoms


def looks_like(head):
    """Formato binário reconhecido pela assinatura, ou None."""
    if head[4:8] in (b"CORD", b"VELD") or head[8:12] == b"CORD":
        return "DCD"
    magic = head[:4]
    if magic in (b"\0\0\x07\xcb", b"\0\0\x07\xe7"):
        return "XTC"
    if magic in (b"\0\0\x07\xc9", b"\xc9\x07\0\0"):
        return "TRR"
    if magic[:3] == b"CDF" and (b"AMBER" in head or b"cell_lengths" in head):
        return "Amber NetCDF"
    if b"GENERAL INFO" in head[:200]:
        return "TNG"
    return None


# Topologias -------------------------------------------------------------------------------------------

def _prmtop(path):
    """Elementos e resíduos de um PRMTOP do Amber."""
    sec, fmt, key = {}, {}, None
    for ln in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
        if ln.startswith("%FLAG"):
            key = ln.split()[1]
            sec[key] = []
        elif ln.startswith("%FORMAT"):
            w = ln.split("(")[1].split(")")[0].lower()
            fmt[key] = int("".join(c for c in w[w.index(next(c for c in w if c.isalpha())) + 1:].split(".")[0]))
        elif key and not ln.startswith("%"):
            w = fmt[key]
            sec[key] += [ln[i:i + w].strip() for i in range(0, len(ln.rstrip("\n")), w)]
    n = int(sec["POINTERS"][0])
    if "ATOMIC_NUMBER" in sec:
        z = [int(v) for v in sec["ATOMIC_NUMBER"][:n]]
        z = [max(0, v) for v in z]              # −1 e 0 marcam sítios virtuais
    else:
        z = _by_mass([float(v) for v in sec["MASS"][:n]])
    first = [int(v) - 1 for v in sec["RESIDUE_POINTER"] if v]
    res = np.searchsorted(first, np.arange(n), side="right")
    return z, [(sec["ATOM_NAME"][i], sec["RESIDUE_LABEL"][r - 1], "", str(r), False) for i, r in enumerate(res)]


def _by_mass(masses):
    from ..core.elements import MASSES
    m = np.asarray(masses, float)
    z = np.abs(MASSES[1:] - m[:, None]).argmin(1) + 1
    z[m < 1e-3] = 0                             # sítio virtual
    bad = (np.abs(MASSES[z] - m) > 0.3) & (z > 0)
    if bad.any():
        raise ReadError(f"a massa {m[bad][0]:g} da topologia não corresponde a um elemento (átomo unido ou hidrogênio com massa repartida)")
    return z


def topology(path):
    """(números atômicos, resíduos) de um arquivo de estrutura ou topologia; número 0 marca um sítio virtual."""
    path = Path(path)
    if path.suffix.lower() in (".gz", ".bz2", ".xz"):
        from tempfile import TemporaryDirectory

        from .registry import unpacked
        with TemporaryDirectory(prefix="lqcviw-") as d:
            inner = Path(d) / path.stem
            inner.write_bytes(unpacked(path))
            return topology(inner)
    ext = path.suffix.lower()
    head = open(path, "rb").read(200)
    if head.startswith(b"%VERSION") or b"%FLAG" in head:
        return _prmtop(path)
    if ext in (".psf", ".tpr"):
        import chemfiles
        with _quiet(), chemfiles.Trajectory(str(path)) as t:
            fr = t.read()
        atoms = [fr.atoms[i] for i in range(len(fr.atoms))]
        z = _by_mass([a.mass for a in atoms])
        res = [None] * len(atoms)
        for r in (fr.topology.residues[i] for i in range(len(fr.topology.residues))):
            for i in r.atoms:
                res[i] = (atoms[i].name, r.name, "", str(r.id if r.id is not None else ""), False)
        return z, res if all(r is not None or not z[i] for i, r in enumerate(res)) else None
    from .registry import load
    c, f = load(path).first_structure()
    if f is None:
        raise ReadError("o arquivo indicado não contém uma estrutura")
    z, res = f.numbers, f.info.get("resíduos")
    if "virtuais" in f.info:
        real = ~f.info["virtuais"]
        full = np.zeros(len(real), int)
        full[real] = z
        if res:
            it = iter(res)
            res = [next(it) if r else None for r in real]
        z = full
    return z, res


class _quiet(warnings.catch_warnings):
    def __enter__(self):
        super().__enter__()
        warnings.simplefilter("ignore")


def _suffix(p):
    """Extensão, sem a da compactação: ``.gro`` em ``sistema.gro.gz``."""
    return (Path(p.stem).suffix if p.suffix.lower() in (".gz", ".bz2", ".xz") else p.suffix).lower()


def find_topology(path, atoms, cancelled=None):
    """``atoms`` é o número de átomos, ou uma função que diz se um número serve. Topologia da mesma pasta: a de mesmo nome ou, se todas as compatíveis concordam nos elementos, a primeira."""
    path = Path(path)
    near = sorted((p for p in path.parent.iterdir() if _suffix(p) in TOPOLOGIES and p != path and p.is_file() and p.stat().st_size < 300_000_000),
                  key=lambda p: (p.stem != path.stem, not path.stem.startswith(p.stem), TOPOLOGIES.index(_suffix(p)), p.name))[:30]
    fits = []
    for p in near:
        if cancelled is not None and cancelled():
            break
        try:
            z, res = topology(p)
        except Exception:       # arquivo de outra natureza: não serve de topologia
            continue
        if atoms(len(z)) if callable(atoms) else len(z) == atoms:
            if p.stem == path.stem:
                return p, z, res
            fits.append((p, np.asarray(z), res))
    if fits and all(np.array_equal(f[1], fits[0][1]) for f in fits):
        return fits[0]
    if fits:
        n = len(fits[0][1])
        raise NeedsTopology(path, n, f"Há {len(fits)} estruturas compatíveis na pasta, com elementos diferentes.")
    return None


# Trajetórias ------------------------------------------------------------------------------------------

def _dcd_time(path):
    """(primeiro passo, passos por quadro, ps por passo) do cabeçalho DCD; ps é None se o arquivo não o informa."""
    with open(path, "rb") as st:
        h = st.read(92)
    end = "<" if struct.unpack("<i", h[:4])[0] in (84, 164) else ">"
    if h[4:8] not in (b"CORD", b"VELD"):
        return None
    k = struct.unpack(end + "20i", h[8:88])
    # CHARMM (versão ≠ 0) grava o passo em precisão simples; X-PLOR, em dupla.
    dt = struct.unpack(end + "f", h[44:48])[0] if k[19] else struct.unpack(end + "d", h[44:52])[0]
    ok = np.isfinite(dt) and 1e-6 < dt * AKMA_PS < 1
    return k[1], max(1, k[2]), dt * AKMA_PS if ok else None


def read(path, progress, kind, top=None):
    import chemfiles
    path = Path(path)
    warn = []
    with _quiet():
        try:
            t = chemfiles.Trajectory(str(path), "r", "" if path.suffix.lower() in KINDS and path.suffix.lower() != ".ncdf" else
                                     {"DCD": "DCD", "XTC": "XTC", "TRR": "TRR", "TNG": "TNG"}.get(kind, "Amber NetCDF"))
        except chemfiles.ChemfilesError as exc:
            raise ReadError(f"{kind}: {exc}") from exc
        with t:
            total = t.nsteps
            if not total:
                raise ReadError("a trajetória não tem quadros completos")
            first = t.read_step(0)
            n = len(first.positions)
            z = res = None
            if top is not None:
                z, res = topology(top)
                if len(z) != n:
                    raise ReadError(f"a estrutura {Path(top).name} tem {len(z)} átomos e a trajetória tem {n}")
            else:
                got = find_topology(path, n, progress.cancelled)
                if got is not None:
                    top, z, res = got
                elif kind == "TNG":
                    try:
                        z = [atomic_number(first.atoms[i].type) for i in range(n)]
                    except (ValueError, KeyError):
                        z = None
                if z is None:
                    raise NeedsTopology(path, n, "Não há na pasta uma estrutura com esse número de átomos.")
            step = max(1, -(-total * n * 24 // MAX_BYTES))
            clock = _dcd_time(path) if kind == "DCD" else None
            stamps = None
            if kind == "Amber NetCDF":
                try:
                    from scipy.io import netcdf_file
                    with netcdf_file(str(path), mmap=False) as nc:
                        stamps = np.array(nc.variables["time"][:], float)
                except (KeyError, ValueError, TypeError, OSError):
                    pass
            frames, times = [], []
            real = np.asarray(z) > 0
            if not real.any():          # modelo sem elementos (grão grosso, caminhada aleatória): tudo aparece como X
                real[:] = True
            z = np.asarray(z)[real]
            if not real.all():
                warn.append(f"{int((~real).sum())} sítios virtuais (sem massa, como o MW da água TIP4P) não são átomos e não são mostrados.")
                res = [r for r, a in zip(res, real) if a] if res else None
            info = {"resíduos": res} if res else {}
            for k in range(0, total, step):
                progress((k + 1) / total)
                try:
                    f = t.read_step(k)
                except chemfiles.ChemfilesError:
                    warn.append(f"O quadro {k + 1} de {total} está incompleto ou não tem coordenadas: foram lidos os {len(frames)} anteriores.")
                    break
                x = np.array(f.positions)
                if len(x) != n or not np.isfinite(x).all():
                    warn.append(f"O quadro {k + 1} está corrompido: foram lidos os {len(frames)} anteriores.")
                    break
                cell = np.array(f.cell.matrix).T if f.cell.volume > 1e-6 else None
                fr = Frame(z, x[real], cell, (cell is not None,) * 3, label=f"Quadro {k + 1}", info=dict(info))
                if f.has_velocities():
                    fr.velocities = np.array(f.velocities)[real]
                if clock:
                    tm = (clock[0] + k * clock[1]) * clock[2] if clock[2] else None
                elif stamps is not None and k < len(stamps):
                    tm = float(stamps[k])
                else:
                    tm = f["time"] if "time" in f.list_properties() else None
                if tm is not None:
                    fr.info["tempo_ps"] = float(tm)
                times.append(tm)
                frames.append(fr)
    if not frames:
        raise ReadError("a trajetória não tem quadros legíveis")
    if step > 1:
        warn.append(f"Trajetória grande: foi lido 1 quadro a cada {step} ({len(frames)} de {total}) para caber na memória.")
    c = Calculation("Trajetória", "trajetória", frames, line=None)
    timed = None not in times and (len(times) == 1 or np.all(np.diff(times) > 0))
    x = np.array(times, float) if timed else np.arange(0, len(frames)) * float(step) + 1
    if len(frames) > 1:
        c.path = Path_("md", frames, x, "Tempo (ps)" if timed else "Quadro", None)
    if kind == "DCD" and timed:
        c.path and setattr(c.path, "note", "Tempo calculado do cabeçalho DCD, em unidades AKMA (CHARMM, NAMD, OpenMM). O LAMMPS grava essas informações em outra convenção.")
    doc = Document(path, PROGRAMS.get(kind, ""), format=f"{kind} com elementos de {Path(top).name}" if top is not None else kind, calculations=[c], warnings=warn, text=False)
    doc.topology = str(top) if top is not None else None
    return doc
