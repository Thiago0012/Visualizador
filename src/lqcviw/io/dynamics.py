"""Coordenadas e trajetórias de dinâmica molecular em texto, HDF5 e SQLite: Amber (mdcrd, inpcrd), CHARMM (CARD), NAMD (coor),
DL_POLY (CONFIG, HISTORY), GROMOS (trc), GROMACS (tpr), H5MD, MDTraj e Desmond (dms).

Os formatos que só guardam posições pedem a topologia do mesmo modo que as trajetórias binárias (ver ``trajectory``).
"""
import json
import re
from itertools import islice
from pathlib import Path

import numpy as np

from ..core.elements import NUMBER, SYMBOLS, atomic_number
from ..core.geometry import cell_from_parameters
from ..core.model import Calculation, Document, Frame, Path_, ReadError
from .lammps import by_mass
from .text import read_lines
from .trajectory import MAX_BYTES, NeedsTopology, find_topology, topology

AMBER_VELOCITY = 20.455         # Å/ps por unidade de velocidade do Amber


def element(name, mass=None):
    """Número atômico da massa, quando há; senão do rótulo. 0 para partículas que não são um elemento."""
    z = by_mass(mass) if mass else 0
    if z:
        return z
    a = re.match(r"[A-Za-z]*", str(name)).group()
    if a[:2] in NUMBER:
        return NUMBER[a[:2]]
    if a.upper() in ("CL", "NA", "MG", "ZN", "BR", "LI", "FE", "CU", "SI", "AL", "AR"):
        return NUMBER[a.capitalize()]
    try:
        return atomic_number(a[:1])
    except ValueError:
        return 0


def _elements(path, fits, top, progress):
    """(elementos, resíduos, caminho) da estrutura indicada ou de uma vizinha; ``fits`` diz se um número de átomos serve."""
    if top is not None:
        z, res = topology(top)
        if not fits(len(z)):
            raise ReadError(f"a estrutura {Path(top).name} tem {len(z)} átomos, e o arquivo não corresponde a esse número")
        return np.asarray(z), res, Path(top)
    got = find_topology(path, fits, progress.cancelled)
    return (np.asarray(got[1]), got[2], got[0]) if got else None


def _document(path, title, program, z, res, quads, top=None, warnings=(), axis="Quadro", **kw):
    """Documento a partir de quadros (posições Å, célula, tempo ps ou passo, velocidades Å/ps), sem os sítios virtuais."""
    z, warn = np.asarray(z, int), list(warnings)
    real = z > 0 if top is not None and (z > 0).any() else np.ones(len(z), bool)
    if not real.all():
        warn.append(f"{int((~real).sum())} sítios virtuais (sem massa, como o MW da água TIP4P) não são átomos e não são mostrados.")
        res = [r for r, a in zip(res, real) if a] if res else None
    elif (z == 0).any():
        warn.append(f"{int((z == 0).sum())} partículas não correspondem a um elemento e aparecem como X (grão grosso ou rótulo próprio do modelo).")
    frames = []
    for k, (x, cell, t, v) in enumerate(quads):
        f = Frame(z[real], np.asarray(x, float)[real], cell, (cell is not None,) * 3 if kw.get("pbc") is None else kw["pbc"], label=f"Quadro {k + 1}")
        if res:
            f.info["resíduos"] = res
        if v is not None:
            f.velocities = np.asarray(v, float)[real]
        if t is not None and axis == "Tempo (ps)":
            f.info["tempo_ps"] = float(t)
        frames.append(f)
    if not frames:
        raise ReadError("o arquivo não tem quadros completos")
    many = len(frames) > 1
    c = Calculation("Trajetória" if many else "Estrutura", "trajetória" if many else "estrutura", frames, line=None)
    if many:
        t = [q[2] for q in quads]
        ok = None not in t and np.all(np.diff(t) > 0)
        c.path = Path_("md", frames, np.array(t if ok else range(1, len(frames) + 1), float), axis if ok else "Quadro", None)
    doc = Document(path, program, format=title + (f" com elementos de {top.name}" if top is not None else ""), calculations=[c], warnings=warn, text=kw.get("text", True))
    doc.topology = str(top) if top is not None else None
    return doc


def _stride(total, n, warnings):
    step = max(1, -(-total * n * 24 // MAX_BYTES))
    if step > 1:
        warnings.append(f"Trajetória grande: foi lido 1 quadro a cada {step} ({len(range(0, total, step))} de {total}) para caber na memória.")
    return step


def _fixed(lines, width):
    """Números de campos de largura fixa, que podem estar colados."""
    return np.array([ln[k:k + width] for ln in lines for k in range(0, len(ln.rstrip()), width)], float)


# Amber ------------------------------------------------------------------------------------------------

def looks_like_mdcrd(h, p):
    L = h.splitlines()
    return len(L) > 2 and bool(re.fullmatch(r"([ \d-]{4}\.\d{3}){10}\s*", L[1])) and bool(re.fullmatch(r"([ \d-]{4}\.\d{3}){1,10}\s*", L[2]))


def read_mdcrd(path, progress, top=None):
    L = [ln.rstrip() for ln in read_lines(path)[1:]]
    while L and not L[-1]:
        L.pop()

    def shape(n):
        """(linhas por quadro, com célula?) para ``n`` átomos, ou None. As linhas incompletas mostram onde cada quadro termina."""
        per, rest = -(-3 * n // 10), (3 * n) % 10 or 10
        if n < 1 or per > len(L) or len(L[per - 1]) != 8 * rest or any(len(q) != 80 for q in L[:min(per - 1, 200)]):
            return None
        for box in (True, False):
            q = per + box
            k = max(1, len(L) // q)
            if box and (len(L) < q or len(L[per]) != 24):
                continue
            if all(len(L[j * q + per - 1]) == 8 * rest for j in range(k)) and all(len(L[j * q + per]) == 24 for j in range(k) if box):
                return q, box
        return None
    got = _elements(path, lambda n: shape(n) is not None, top, progress)
    if got is None:
        raise NeedsTopology(path, "?", "Não há na pasta uma topologia do Amber (PRMTOP) que corresponda a esta trajetória.")
    z, res, where = got
    n = len(z)
    q, box = shape(n)
    warn, quads = [], []
    total = len(L) // q
    if len(L) % q:
        warn.append("O último quadro está incompleto e foi ignorado.")
    for k in range(0, total, _stride(total, n, warn)):
        progress((k + 1) / total)
        part = L[k * q:(k + 1) * q]
        x = _fixed(part[:q - box], 8).reshape(-1, 3)
        quads.append((x, np.diag(_fixed(part[-1:], 8)) if box else None, None, None))
    if box:
        warn.append("O mdcrd guarda só os lados da célula: ela é mostrada com ângulos retos. Se a caixa for um octaedro truncado, use o NetCDF.")
    return _document(path, "Trajetória do Amber (mdcrd)", "Amber", z, res, quads, where, warn)


def looks_like_inpcrd(h, p):
    L = h.splitlines()
    return len(L) > 2 and bool(re.fullmatch(r"\s*\d+(\s+[-+.\dE]+){0,2}\s*", L[1])) and bool(re.fullmatch(r"([ \d-]{4}\.\d{7}){3}(([ \d-]{4}\.\d{7}){3})?\s*", L[2]))


def read_inpcrd(path, progress, top=None):
    L = [ln.rstrip() for ln in read_lines(path)]
    while L and not L[-1]:
        L.pop()
    head = L[1].split()
    n, per = int(head[0]), -(-int(head[0]) // 2)
    body = L[2:]
    if len(body) < per:
        raise ReadError("o arquivo termina antes do último átomo")
    x = _fixed(body[:per], 12).reshape(-1, 3)
    v = _fixed(body[per:2 * per], 12).reshape(-1, 3) * AMBER_VELOCITY if len(body) >= 2 * per and per > 1 else None
    rest = body[(2 if v is not None else 1) * per:]
    b = _fixed(rest[:1], 12) if rest else []
    cell = cell_from_parameters(*(list(b[:3]) + (list(b[3:6]) if len(b) == 6 else [90.0] * 3))) if len(b) in (3, 6) and min(b[:3]) > 1 else None
    got = _elements(path, lambda k: k == n, top, progress)
    if got is None:
        raise NeedsTopology(path, n, "Não há na pasta uma topologia do Amber (PRMTOP) com esse número de átomos.")
    return _document(path, "Coordenadas do Amber", "Amber", got[0], got[1], [(x, cell, None, v)], got[2])


# CHARMM e NAMD ----------------------------------------------------------------------------------------

def looks_like_card(h, p):
    L = [ln for ln in h.splitlines()[:200] if not ln.startswith("*")]
    return h.startswith("*") and len(L) > 1 and bool(re.fullmatch(r"\s*\d+(\s+EXT)?\s*", L[0])) and len(L[1].split()) >= 7 and L[1].split()[0] == "1"


def read_card(path, progress, top=None):
    from .structures import residue_elements
    L = [ln for ln in read_lines(path) if not ln.startswith("*")]
    ext = "EXT" in L[0]
    n = int(L[0].split()[0])
    # Colunas do formato CARD: resíduo, nome e coordenadas; o estendido (EXT) é mais largo.
    a = dict(res=(20, 30), name=(30, 40), x=(40, 60, 80), w=20, id=(112, 120)) if ext else dict(res=(10, 15), name=(15, 20), x=(20, 30, 40), w=10, id=(56, 60))
    rows = L[1:n + 1]
    if len(rows) < n:
        raise ReadError(f"o arquivo termina no átomo {len(rows)} de {n}")
    x = np.array([[ln[k:k + a["w"]] for k in a["x"]] for ln in rows], float)
    seg = (102, 110) if ext else (51, 55)
    res = [(ln[slice(*a["name"])].strip(), ln[slice(*a["res"])].strip(), ln[slice(*seg)].strip(), ln[slice(*a["id"])].strip(), False) for ln in rows]
    got = _elements(path, lambda k: k == n, top, progress)
    if got is not None:
        return _document(path, "Coordenadas do CHARMM", "CHARMM", got[0], res if got[1] is None else got[1], [(x, None, None, None)], got[2])
    return _document(path, "Coordenadas do CHARMM", "CHARMM", residue_elements([(q[0], q[1]) for q in res]), res, [(x, None, None, None)])


def looks_like_coor(head, path):
    """Binário do NAMD: número de átomos e três precisões duplas por átomo. O arquivo de velocidades é igual por dentro."""
    if len(head) < 28 or Path(path).suffix.lower() not in (".coor", ".namdbin"):
        return False
    return any(int(np.frombuffer(head[:4], e + "i4")[0]) * 24 + 4 == Path(path).stat().st_size for e in "<>")


def read_coor(path, progress, top=None):
    raw = Path(path).read_bytes()
    e = "<" if int(np.frombuffer(raw[:4], "<i4")[0]) * 24 + 4 == len(raw) else ">"
    x = np.frombuffer(raw[4:], e + "f8").reshape(-1, 3)
    n = len(x)
    got = _elements(path, lambda k: k == n, top, progress)
    if got is None:
        raise NeedsTopology(path, n, "Não há na pasta um PSF ou PDB com esse número de átomos.")
    return _document(path, "Coordenadas do NAMD", "NAMD", got[0], got[1], [(x, None, None, None)], got[2], text=False)


# DL_POLY ----------------------------------------------------------------------------------------------

def _floats(ln, n):
    w = ln.split()
    if len(w) < n:
        return None
    try:
        return [float(v) for v in w[:n]]
    except ValueError:
        return None


def looks_like_dlpoly(h, p):
    L = h.splitlines()
    if len(L) < 5:
        return False
    w = L[1].split()
    if not 2 <= len(w) <= 5 or not all(re.fullmatch(r"\d+", q) for q in w[:2]) or int(w[0]) > 2 or int(w[1]) > 7:
        return False
    if L[2].startswith("timestep"):
        return True
    k = 2 + (3 if int(w[1]) else 0)
    return len(L) > k + 1 and all(_floats(q, 3) for q in L[2:k]) and bool(re.match(r"[A-Za-z]\S{0,7}(\s+\d+)?(\s|$)", L[k])) and _floats(L[k + 1], 3) is not None


def _field_masses(path):
    """{rótulo: massa} do arquivo FIELD da mesma pasta."""
    p, out = Path(path).with_name("FIELD"), {}
    if p.is_file():
        for ln in read_lines(p):
            w = ln.split()
            if len(w) >= 3 and re.match(r"[A-Za-z]", w[0]) and re.fullmatch(r"\d*\.\d*(E[-+]?\d+)?", w[1], re.I) and re.fullmatch(r"[-+]?\d*\.?\d*(E[-+]?\d+)?", w[2], re.I):
                out.setdefault(w[0], float(w[1]))
    return out


def read_dlpoly(path, progress):
    size, warn, quads, first = max(1, Path(path).stat().st_size), [], [], None
    with open(path, "rb") as st:
        def rd():
            return st.readline().decode("latin-1")
        title = rd().strip()
        w = rd().split()
        level, imcon = int(w[0]), int(w[1])
        at = st.tell()
        history = rd().startswith("timestep")
        st.seek(at)
        masses, step_by, seen, kinds = {} if history else _field_masses(path), 1, 0, {}

        def cell_of(kind):
            if not kind:
                return None
            m = np.array([_floats(rd(), 3) for _ in range(3)], float)
            return m if kind in (1, 2, 3, 6) else None
        while True:
            t = None
            if history:
                q = rd().split()
                if not q:
                    break
                n, imcon = int(q[2]), int(q[4])
                here = st.tell()             # o conteúdo do quadro mostra se há célula e o que vem com cada átomo
                peek = [rd().split() for _ in range(8)]
                st.seek(here)
                imcon = 0 if peek[0] and re.match(r"[A-Za-z]", peek[0][0]) else imcon or 3
                peek = peek[3 if imcon else 0:]
                level = next((k for k, r in enumerate(peek[1:]) if not r or not re.match(r"[-+.\d]", r[0])), 3) - 1
                t = float(q[6]) if len(q) > 6 else int(q[1]) * float(q[5]) if len(q) > 5 else None
                cell = cell_of(imcon)
                seen += 1
                body = list(islice(st, n * (2 + level)))
                if len(body) < n * (2 + level):
                    warn.append("O último quadro está incompleto e foi ignorado.")
                    break
                if (seen - 1) % step_by:
                    continue
            else:
                cell = cell_of(imcon)
                body = [ln for ln in st if ln.strip()]
                n = len(body) // (2 + level)
            rows = [ln.split() for ln in body[::2 + level]]
            names = [r[0].decode("latin-1") for r in rows]
            order = np.argsort([int(r[1]) for r in rows], kind="stable") if all(len(r) > 1 and r[1].isdigit() for r in rows) else np.arange(n)
            x = np.array(b" ".join(body[1::2 + level]).split(), float).reshape(-1, 3)[order]
            v = np.array(b" ".join(body[2::3 if level == 1 else 4]).split(), float).reshape(-1, 3)[order] if level else None
            if cell is not None:        # a origem do DL_POLY é o centro da célula
                x = x + cell.sum(0) / 2
            if first is None:
                for r, s in zip(rows, names):
                    if s not in kinds:
                        kinds[s] = element(s, float(r[2]) if history and len(r) > 2 else masses.get(s))
                first = np.array([kinds[s] for s in names])[order]
                res = [(names[i], "", "", "", False) for i in order]
                if history and st.tell() > at:
                    step_by = max(1, int(np.ceil((size - at) / (st.tell() - at) * n * 24 / MAX_BYTES)))
            quads.append((x, cell, t, v))
            progress(st.tell() / size)
            if not history:
                break
    if imcon in (4, 5, 7):
        warn.append("A célula deste cálculo não é um paralelepípedo (octaedro truncado, dodecaedro ou prisma) e não é desenhada.")
    if step_by > 1:
        warn.append(f"Trajetória grande: foi lido 1 quadro a cada {step_by} ({len(quads)} de {seen}) para caber na memória.")
    if first is None:
        raise ReadError("o arquivo não tem quadros completos")
    doc = _document(path, "HISTORY do DL_POLY" if history else "CONFIG do DL_POLY", "DL_POLY", first, None, quads, None, warn, "Tempo (ps)",
                    pbc=(True, True, False) if imcon == 6 else None)
    for f in doc.calculations[0].frames:
        f.info["comentário"] = title
        f.info["rótulos"] = [r[0] for r in res]
    return doc


# GROMOS -----------------------------------------------------------------------------------------------

def looks_like_gromos(h, p):
    return h.lstrip().startswith("TITLE") and bool(re.search(r"^(POSITIONRED|POSITION)\s*$", h, re.M))


def _blocks(path):
    name, rows = None, []
    with open(path, encoding="latin-1") as st:
        for ln in st:
            t = ln.split("#")[0].strip() if name != "TITLE" else ln.strip()
            if name is None:
                name = t or None
            elif t == "END":
                yield name, rows
                name, rows = None, []
            elif t:
                rows.append(t)


def read_gromos(path, progress, top=None):
    from .structures import residue_elements
    quads, t, names, warn = [], None, None, []
    for name, rows in _blocks(path):
        if name == "TIMESTEP":
            t = float(rows[0].split()[1])
        elif name in ("POSITIONRED", "POSITION"):
            q = [r.split() for r in rows]
            quads.append([np.array([r[-3:] for r in q], float) * 10, None, t, None])
            if name == "POSITION":
                names = [(r[2], r[1], "", r[0], False) for r in q]
        elif name == "GENBOX" and quads:
            kind, v = int(rows[0].split()[0]), [[float(c) for c in r.split()] for r in rows[1:]]
            if kind in (1, 2):
                quads[-1][1] = cell_from_parameters(*(10 * np.array(v[0])), *v[1])
            elif kind == -1:
                warn = ["A célula é um octaedro truncado e não é desenhada."]
        progress()
    if not quads:
        raise ReadError("o arquivo não tem posições")
    n = len(quads[0][0])
    whole = [q for q in quads if len(q[0]) == n]
    if len(whole) < len(quads):
        warn.append(f"{len(quads) - len(whole)} quadros com número de átomos diferente do primeiro foram ignorados.")
    got = _elements(path, lambda k: k == n, top, progress)
    if got is not None:
        return _document(path, "Trajetória do GROMOS", "GROMOS", got[0], got[1], whole, got[2], warn, "Tempo (ps)")
    if names is None:
        raise NeedsTopology(path, n, "Não há na pasta uma estrutura com esse número de átomos.")
    return _document(path, "Coordenadas do GROMOS", "GROMOS", residue_elements([q[:2] for q in names]), names, whole, None, warn, "Tempo (ps)")


# Binários com estrutura própria -----------------------------------------------------------------------

def read_chemfiles(kind, title, program):
    """Leitor de um formato que a biblioteca chemfiles abre com os átomos incluídos (TPR, MMTF)."""
    def read(path, progress):
        import chemfiles

        from .trajectory import _quiet
        with _quiet():
            try:
                with chemfiles.Trajectory(str(path), "r", kind) as t:
                    f = t.read()
            except (chemfiles.ChemfilesError, MemoryError) as exc:
                hint = ". Este leitor vai até o GROMACS 2024; converta com “gmx editconf -f arquivo.tpr -o arquivo.gro”" if kind == "TPR" else ""
                raise ReadError(f"não foi possível ler este {title}{hint}") from exc
        x = np.array(f.positions)
        if not len(x) or not np.isfinite(x).all() or len(x) > 1 and not np.ptp(x, 0).any():
            raise ReadError(f"{title}: o arquivo não tem as posições dos átomos")
        atoms = [f.atoms[i] for i in range(len(x))]
        tpr = kind == "TPR"
        z = [by_mass(a.mass) if tpr else a.atomic_number or element(a.type) for a in atoms]
        res = [(a.name, "", "", "", False) for a in atoms]
        for r in (f.topology.residues[i] for i in range(len(f.topology.residues))):
            for i in r.atoms:
                res[i] = (atoms[i].name, r.name, "", str(r.id if r.id is not None else ""), False)
        cell = np.array(f.cell.matrix).T if f.cell.volume > 1.5 else None
        virtual = np.array([a.mass < 1e-3 for a in atoms]) if tpr else np.zeros(len(x), bool)
        keep = np.flatnonzero(~virtual) if not virtual.all() else np.arange(len(x))
        warn = [f"{int(virtual.sum())} sítios virtuais (sem massa) não são átomos e não são mostrados."] if len(keep) < len(x) else []
        return _document(path, title, program, np.array(z)[keep], [res[i] for i in keep], [(x[keep], cell, None, None)], None, warn, pbc=(False,) * 3, text=False)
    return read


def is_dynamics_hdf5(path):
    """'h5md', 'mdtraj' ou None."""
    import h5py
    try:
        with h5py.File(path, "r") as h:
            if "particles" in h and "h5md" in h:
                return "h5md"
            return "mdtraj" if "coordinates" in h and "topology" in h else None
    except OSError:
        return None


_LENGTH = {"nm": 10.0, "Angstrom": 1.0, "angstrom": 1.0, "A": 1.0, "Å": 1.0, "pm": 0.01, "bohr": 0.529177210903, "a0": 0.529177210903}
_TIME = {"ps": 1.0, "fs": 1e-3, "ns": 1e3}


def _unit(item, table, default):
    u = item.attrs.get("unit", item.attrs.get("units"))
    u = u.decode() if isinstance(u, bytes) else u
    return (default, False) if u is None else (table.get(str(u), default), str(u) in table)


def read_h5md(path, progress, top=None):
    import h5py
    warn = []
    with h5py.File(path, "r") as h:
        group = next((g for g in h["particles"].values() if "position" in g), None)
        if group is None:
            raise ReadError("o arquivo H5MD não tem posições")
        p = group["position"]
        value = p["value"] if isinstance(p, h5py.Group) else p
        scale, known = _unit(value, _LENGTH, 1.0)
        if not known:
            warn.append("O arquivo não informa a unidade das posições: foram lidas como ångström.")
        total, n = value.shape[:2]
        if value.shape[2] != 3:
            raise ReadError("só há suporte a posições em três dimensões")
        edges = group["box/edges"] if "box/edges" in group else None
        edges = edges["value"] if isinstance(edges, h5py.Group) else edges
        when, axis = None, "Quadro"
        if isinstance(p, h5py.Group) and "time" in p and p["time"].shape == (total,):
            f, ok = _unit(p["time"], _TIME, 1.0)
            when, axis = p["time"][:] * f, "Tempo (ps)" if ok else "Quadro"
        quads = []
        for k in range(0, total, _stride(total, n, warn)):
            progress((k + 1) / total)
            cell = None
            if edges is not None:
                e = np.asarray(edges[k] if edges.ndim > 1 and len(edges) == total and edges.shape[1:] in ((3,), (3, 3)) else edges, float) * scale
                cell = np.diag(e) if e.shape == (3,) else e if e.shape == (3, 3) else None
                cell = cell if cell is not None and abs(np.linalg.det(cell)) > 1e-3 else None
            quads.append((value[k] * scale, cell, None if when is None else float(when[k]), None))
        z = res = None

        def fixed(name):
            q = group.get(name)
            q = q["value"][0] if isinstance(q, h5py.Group) and "value" in q else q[()] if isinstance(q, h5py.Dataset) else None
            return np.ravel(q) if q is not None and np.size(q) == n else None
        m = fixed("mass")
        if m is not None:
            z = np.array([by_mass(float(v)) for v in m])
    if z is None or not z.any():
        got = _elements(path, lambda k: k == n, top, progress)
        if got is None:
            raise NeedsTopology(path, n, "O H5MD não informa os elementos, e não há na pasta uma estrutura com esse número de átomos.")
        z, res, where = got
        return _document(path, "H5MD", "", z, res, quads, where, warn, axis, text=False)
    return _document(path, "H5MD", "", z, None, quads, None, warn, axis, text=False)


def read_mdtraj(path, progress):
    import h5py
    with h5py.File(path, "r") as h:
        raw = h["topology"][0]
        tree = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        z, res = {}, {}
        for c in tree["chains"]:
            for r in c["residues"]:
                for a in r["atoms"]:
                    s = a.get("element", "")
                    z[a["index"]] = NUMBER.get(s.capitalize(), 0) if s else 0
                    res[a["index"]] = (a["name"], r["name"], "", str(r.get("resSeq", "")), False)
        x, warn, quads = h["coordinates"], [], []
        n = x.shape[1]
        if sorted(z) != list(range(n)):
            raise ReadError("a topologia do arquivo não corresponde às coordenadas")
        boxed = "cell_lengths" in h and "cell_angles" in h
        for k in range(0, len(x), _stride(len(x), n, warn)):
            progress((k + 1) / len(x))
            quads.append((x[k] * 10, cell_from_parameters(*(h["cell_lengths"][k] * 10.0), *h["cell_angles"][k]) if boxed and h["cell_lengths"][k].min() > 0.1 else None,
                          float(h["time"][k]) if "time" in h else None, None))
    return _document(path, "Trajetória do MDTraj", "MDTraj", [z[i] for i in range(n)], [res[i] for i in range(n)], quads, None, warn, "Tempo (ps)", text=False)


def is_dms(path):
    import sqlite3
    from contextlib import closing
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as c:
            return {"particle"} <= {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    except sqlite3.Error:
        return False


def read_dms(path, progress):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as c:
        rows = c.execute("select anum, x, y, z, name, resname, chain, resid, mass from particle order by id").fetchall()
        try:
            cell = np.array(c.execute("select x, y, z from global_cell order by id").fetchall(), float)
        except sqlite3.Error:
            cell = None
    if not rows:
        raise ReadError("o arquivo não tem átomos")
    if not any(r[0] for r in rows):         # há conversores que deixam o número atômico zerado
        rows = [(by_mass(r[8] or 0), *r[1:]) for r in rows]
    keep = [r for r in rows if r[0] and 0 < r[0] < len(SYMBOLS)] or rows
    warn = [f"{len(rows) - len(keep)} sítios virtuais não são átomos e não são mostrados."] if len(keep) < len(rows) else []
    ok = cell is not None and cell.shape == (3, 3) and abs(np.linalg.det(cell)) > 1.5
    return _document(path, "DMS (Desmond)", "Desmond", [r[0] for r in keep], [(str(r[4]).strip(), r[5], r[6] or "", str(r[7]), False) for r in keep],
                     [([r[1:4] for r in keep], cell if ok else None, None, None)], None, warn, pbc=(False,) * 3, text=False)
