"""Arquivos de ABINIT, DFTB+, CP2K, Elk e NWChem lidos diretamente. Cada leitor foi conferido com cálculos feitos com o próprio programa."""
import re

import numpy as np

from ..core.elements import SYMBOLS, atomic_number
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Orbitals, Path_, Property, ReadError
from ..core.units import BOHR, HARTREE_EV
from .periodic import FULL, Bands, StateDensity, _with_path
from .solid import _document, _floats
from .inputs import zmatrix_variables
from .inputs import atoms as zmatrix_frames
from .text import num, read_lines

XC_ABINIT = {1: "LDA (Teter)", 7: "LDA (PW92)", 11: "PBE", 14: "revPBE", 15: "RPBE"}


def _near(path, names):
    """Primeiro arquivo existente da mesma pasta, na ordem dada."""
    return next((path.with_name(n) for n in names if path.with_name(n) != path and path.with_name(n).is_file() and path.with_name(n).stat().st_size), None)


def _cell(abc, angles):
    """Vetores da célula com a em x e b no plano xy."""
    a, b, g = np.cos(np.radians(angles))
    s = np.sqrt(1 - g * g)
    return np.array([[1, 0, 0], [g, s, 0], [b, (a - b * g) / s, np.sqrt(max(0, 1 - b * b - ((a - b * g) / s) ** 2))]]) * np.asarray(abc, float)[:, None]


# ABINIT ---------------------------------------------------------------------------------------------------------------

def looks_like_abinit(h):
    return bool(re.search(r"\.Version\s+\S+\s+of ABINIT", h[:3000]))


def read_abinit(path, progress):
    """Saída principal (.abo) do ABINIT 9 ou mais novo: um cálculo por conjunto de dados (dataset)."""
    L = read_lines(path)
    v = re.search(r"\.Version\s+(\S+)\s+of ABINIT", "\n".join(L[:20]))
    doc = Document(path, "ABINIT", v[1] if v else "", "Saída ABINIT")
    starts = [i for i, ln in enumerate(L) if ln.startswith("== DATASET")]
    done = any("Calculation completed" in ln for ln in L[-60:])
    for n, (a, b) in enumerate(zip(starts, starts[1:] + [len(L)])):
        progress(a / len(L))
        c = Calculation(line=a + 1, end_line=b, status=OK if done or n + 1 < len(starts) else INCOMPLETE)
        frames, cyc, scf, i = [], [], [], a
        while i < b:
            ln = L[i]
            if ln.startswith("--- !ResultsGS"):
                f, fermi, i = _results(L, i + 1, b)
                if f is not None:
                    frames.append(f)
                    c.add("Energia de Fermi", None if fermi is None else fermi * HARTREE_EV, "eV", f.line, note="convertida de Eh")
                if cyc:
                    scf.append(cyc)
                    cyc = []
                continue
            if m := re.match(r"\s*ETOT\s*(\d+)\s+(-?\d+\.\d+)", ln):
                cyc.append((int(m[1]), float(m[2])))
            elif "xcart" in ln and "Cartesian coordinates" in ln and frames or ln.strip() == "cartesian coordinates (angstrom) at end:" and frames:
                s = BOHR if "bohr" in ln else 1.0
                k = len(frames[-1].numbers)
                x = [_floats(q)[-3:] for q in L[i + 1:i + 1 + k]]
                if len(x) == k and all(len(q) == 3 for q in x):
                    frames[-1].coords = np.array(x) * s         # o bloco YAML só tem quatro casas
            elif m := re.search(r"- ixc=(-?\d+)", ln):
                c.method = XC_ABINIT.get(int(m[1]), f"ixc = {m[1]}")
            elif m := re.search(r"ecut\(hartree\)=\s*([\d.]+)", ln):
                c.add("Corte de energia", float(m[1]), "Eh", i + 1)
            elif "nstep" in ln and "was not enough SCF cycles to converge" in ln:
                c.warnings.append(f"SCF não convergido (linha {i + 1}).")
            i += 1
        if cyc:
            scf.append(cyc)
        if not frames:
            continue
        c.scf_cycles, c.frames = scf, frames
        c.add("Energia eletrônica", frames[-1].energy, "Eh", frames[-1].line)
        if len(frames) > 1:
            c.path = Path_("opt", frames, None, "Ciclo", None)
        c.kind = "relaxação ou dinâmica" if len(frames) > 1 else "ponto único"
        c.title = (f"Dataset {n + 1}: " if len(starts) > 1 else "") + (c.kind if len(starts) > 1 else c.kind.capitalize())
        doc.calculations.append(c)
    if not doc.calculations:
        from .abinit import read_old
        read_old(L, doc, XC_ABINIT)
    if not doc.calculations:
        raise ReadError("a saída do ABINIT não traz a geometria nem o eco das variáveis: o cálculo parou antes de começar")
    return doc


def _results(L, i, b):
    e = fermi = None
    cell, x, sy, g, part, line = [], [], [], [], "", i
    while i < b and L[i].strip() != "...":
        ln = L[i]
        if ln[:1].isalpha():
            part = ln.split(":")[0].strip()
            v = num(ln.split(":", 1)[1].split()[0]) if ":" in ln and ln.split(":", 1)[1].split() else None
            e = v if part == "etotal" else e
            fermi = v if part == "fermie" else fermi
        elif ln.startswith("- ["):
            v = [q.strip() for q in ln[3:ln.rindex("]")].split(",")]
            q = [float(t) for t in v[:3]]
            if part == "lattice_vectors":
                cell.append(q)
            elif part == "xred":
                x.append(q)
                sy.append(v[3])
            elif part == "cartesian_forces":
                g.append(q)
        i += 1
    if len(cell) != 3 or not x:
        return None, fermi, i
    cell = np.array(cell) * BOHR
    f = Frame([atomic_number(s) for s in sy], np.array(x) @ cell, cell, FULL, energy=e, label="Geometria", line=line)
    if len(g) == len(x):
        f.gradient = -np.array(g)
    return f, fermi, i


def looks_like_abinit_input(h, p):
    k = {ln.split()[0].lower() for ln in h.splitlines() if ln.split()}
    return p.suffix.lower() in (".abi", ".in") and {"natom", "typat", "znucl"} <= k | set(re.findall(r"[a-z_]+", h.lower())) and "&control" not in h.lower()


def read_abinit_input(path, progress):
    """Entrada do ABINIT: acell, rprim ou angdeg, e xred, xcart ou xangst do primeiro conjunto de dados."""
    text = re.sub(r"[#!].*", "", "\n".join(read_lines(path)))
    tok, v, key = re.findall(r'"[^"]*"|[^\s=,]+', text), {}, None
    for t in tok:
        if re.match(r"[A-Za-z_]", t) and t.lower() not in ("angstrom", "angstr", "bohr"):
            key = t.lower()
            v.setdefault(key, [])
        elif key:
            v[key].append(t)

    def nums(k, count=None):
        out, scale = [], 1.0
        for t in v.get(k, []):
            if t.lower().startswith("angstr"):
                scale = 1 / BOHR
                continue
            m = re.fullmatch(r"(?:(\d+)?\*)?([-+\d.eEdD]+)(?:/([\d.]+))?", t)
            if m is None:
                break
            x = float(re.sub("[dD]", "e", m[2])) / float(m[3] or 1)
            out += [x] * int(m[1] or (count if t.startswith("*") and count else 1))
        return np.array(out[:count] if count else out) * scale
    n = int(nums("natom")[0])
    acell = nums("acell", 3) if "acell" in v else np.ones(3)
    if "angdeg" in v and "rprim" not in v:
        r = _cell([1, 1, 1], nums("angdeg", 3))
    else:
        r = nums("rprim", 9).reshape(3, 3) if "rprim" in v else np.eye(3)
    cell = r * acell[:, None] * BOHR
    key, s = next(((k, s) for k, s in (("xred", None), ("xcart", BOHR), ("xangst", 1.0)) if k in v), (None, None))
    x = nums(key, 3 * n) if key else np.zeros(3) if n == 1 else np.array([])
    ty = nums("typat", n).astype(int)
    if len(x) != 3 * n or len(ty) != n:
        raise ReadError("a entrada não traz todas as posições; abra a saída .abo")
    x = x.reshape(n, 3)
    f = Frame(nums("znucl")[ty - 1].astype(int), x @ cell if s is None else x * s, cell, FULL, label="Geometria")
    return Document(path, "ABINIT", format="Entrada ABINIT", calculations=[Calculation("Geometria", "geometria", [f], line=1)])


def looks_like_abinit_eig(h):
    return bool(re.search(r"Eigenvalues \((hartree|\s*eV\s*)\) for nkpt=", h))


def read_abinit_eig(path, progress):
    """Arquivo _EIG: autovalores por ponto k. A geometria vem do .abo da mesma pasta."""
    L = read_lines(path)
    k, e, occ = [], {"UP": [], "DOWN": []}, {"UP": [], "DOWN": []}
    spin, unit, fermi, cur, into = "UP", 1.0, None, [], None
    for ln in L:
        if m := re.search(r"Fermi[^=]*energy[^=]*=\s*(-?[\d.]+)", ln):
            fermi = float(m[1])
        if "Eigenvalues (" in ln:
            spin = "DOWN" if "SPIN DOWN" in ln else "UP"
            unit = 1.0 if "eV" in ln else HARTREE_EV
        elif m := re.search(r"kpt#\s*\d+.*kpt=\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", ln):
            cur, into = [], e[spin]
            into.append(cur)
            if spin == "UP":
                k.append([float(m[q]) for q in (1, 2, 3)])
        elif "occupation numbers" in ln:
            cur = []
            occ[spin].append(cur)
        elif into is not None and re.fullmatch(r"[\s\d.eE+-]+", ln or "x"):
            cur += _floats(ln)
    if not k or len({len(q) for q in e["UP"]}) != 1:
        raise ValueError("autovalores incompletos")
    base = re.sub(r"o(_DS\d+)?_EIG$", "", path.name)
    src = _near(path, [base + ".abo", base + ".out"]) or next((p for p in sorted(path.parent.glob("*.abo"))), None)
    if src is None:
        raise ReadError("falta a geometria: deixe a saída .abo do mesmo cálculo na pasta deste arquivo")
    f = read_abinit(src, progress).calculations[-1].frames[-1]
    doc, c = _document(path, f, src, "ABINIT", "Autovalores do ABINIT", "Estrutura de bandas", "bandas")
    two = len(e["DOWN"]) == len(k)
    en = np.array([e["UP"], e["DOWN"]] if two else [e["UP"]]) * unit
    o = [occ["UP"], occ["DOWN"]] if two else [occ["UP"]]
    o = np.array(o) if all(len(q) == len(k) for q in o) else None
    c.bands = _with_path(Bands(np.array(k), en, o, None if fermi is None else fermi * unit, line=1), f.cell)
    c.add("Energia de Fermi", c.bands.fermi, "eV", note="Fermi ou HOMO, como o ABINIT escreve")
    return doc


def read_etsf(path, h, progress):
    """NetCDF 4 no padrão ETSF (GSR.nc, WFK.nc, EIG.nc do ABINIT): estrutura, energia, forças e autovalores."""
    get = lambda k: np.asarray(h[k][()]) if k in h else None
    cell = get("primitive_vectors") * BOHR
    f = Frame(get("atomic_numbers")[get("atom_species").astype(int) - 1].astype(int), get("reduced_atom_positions") @ cell, cell, FULL, label="Geometria")
    c = Calculation("Estado fundamental", "ponto único", [f], line=1, status=OK)
    doc = Document(path, "ABINIT", format="NetCDF (ETSF)", calculations=[c])
    bad = lambda v: v is None or not np.isfinite(v).all() or np.abs(v).max() > 1e30         # valor de preenchimento do NetCDF
    if not bad(get("etotal")):
        f.energy = float(get("etotal"))
        c.add("Energia eletrônica", f.energy, "Eh")
    g = get("cartesian_forces")
    if not bad(g) and g.shape == f.coords.shape:
        f.gradient = -g
    fermi = next((float(v) * HARTREE_EV for v in (get("fermi_energy"), get("e_fermie")) if not bad(v)), None)
    k, e, o = get("reduced_coordinates_of_kpoints"), get("eigenvalues"), get("occupations")
    if not bad(e) and k is not None and e.ndim == 3 and len(k) == e.shape[1]:
        c.bands = _with_path(Bands(k, e * HARTREE_EV, None if bad(o) or o.shape != e.shape else o, fermi), cell)
        c.add("Energia de Fermi", fermi, "eV", note="convertida de Eh")
        if edge := c.bands.edges():
            c.add("Gap de banda", edge[1] - edge[0], "eV", origin="derivado", note="direto, nos pontos k do arquivo" if edge[2] else "indireto, nos pontos k do arquivo")
    from .abinit import complete
    complete(c, {q: np.asarray(h[q][()]) for q in h if hasattr(h[q], "shape")}, path.name)
    doc.text = False
    return doc


# DFTB+ ----------------------------------------------------------------------------------------------------------------

def looks_like_dftb(h):
    return "Atomic gross charges (e)" in h and "Total Mermin free energy" in h


def read_dftb(path, progress):
    """detailed.out do DFTB+. Geometria de geo_end.gen (ou da entrada); orbitais de band.out quando há um só ponto k."""
    from .structures import read_ase, read_xyz
    L = read_lines(path)
    src = _near(path, ["geo_end.gen", "geo_end.xyz", "dftb_in.hsd", "dftb_pin.hsd"])
    if src is None:
        raise ReadError("falta a geometria: deixe geo_end.gen, geo_end.xyz ou dftb_in.hsd na pasta deste arquivo")
    if src.suffix == ".xyz":
        f = read_xyz(src, progress).calculations[0].frames[-1]
    else:
        f = read_ase("gen" if src.suffix == ".gen" else "dftb", "", "DFTB+")(src, progress).calculations[0].frames[-1]
    doc, c = _document(path, f, src, "DFTB+", "detailed.out do DFTB+", "Ponto único", "ponto único")
    f = c.frames[0]
    n = len(f.numbers)
    for i, ln in enumerate(L):
        s = ln.strip()
        if s.startswith("Total energy:"):
            f.energy = float(s.split()[2])
            c.add("Energia eletrônica", f.energy, "Eh", i + 1)
        elif s.startswith("Fermi level:"):
            c.add("Energia de Fermi", num(s.split()[-2]), "eV", i + 1)
        elif s.startswith("Atomic gross charges"):
            q = [_floats(r) for r in L[i + 2:i + 2 + n]]
            if len(q) == n and all(len(r) == 2 for r in q):
                c.charges["Mulliken"] = Property(np.array(q)[:, 1], "e", i + 1)
        elif s.startswith("Total charge:"):
            c.charge = int(round(num(s.split()[-1]) or 0))
        elif s.startswith("Dipole moment:") and s.endswith("Debye"):
            v = np.array([float(q) for q in s.split()[2:5]])
            c.add("Vetor dipolo", v, "D", i + 1)
            c.add("Momento dipolar", float(np.linalg.norm(v)), "D", i + 1)
        elif s.startswith("Total Forces"):
            q = [_floats(r) for r in L[i + 1:i + 1 + n]]
            if len(q) == n and all(len(r) in (3, 4) for r in q):
                f.gradient = -np.array([r[-3:] for r in q])
        elif s == "Geometry converged":
            c.add("Otimização", "convergida")
            c.kind, c.title = "otimização", "Otimização"
        elif s.startswith("SCC is NOT converged"):
            c.warnings.append(f"SCC não convergido (linha {i + 1}).")
    c.method = "DFTB"
    b = path.with_name("band.out")
    if b.is_file():
        sets, cur = [], None
        for ln in read_lines(b):
            if ln.strip().startswith("KPT"):
                cur = []
                sets.append((int(ln.split()[1]), cur))
            elif cur is not None and len(r := _floats(ln)) == 3:
                cur.append(r[1:])
        if sets and max(k for k, _ in sets) == 1 and len(sets) <= 2 and all(q for _, q in sets):
            a = [np.array(q) for _, q in sets]
            c.orbitals = Orbitals(a[0][:, 0] / HARTREE_EV, a[0][:, 1], *((a[1][:, 0] / HARTREE_EV, a[1][:, 1]) if len(a) == 2 else (None, None)))
    return doc


# CP2K -----------------------------------------------------------------------------------------------------------------

def looks_like_cp2k_input(h):
    return bool(re.search(r"(?im)^\s*&FORCE_EVAL\b", h) and re.search(r"(?im)^\s*&(GLOBAL|SUBSYS)\b", h))


def read_cp2k_input(path, progress):
    """Entrada do CP2K: &COORD ou &TOPOLOGY com arquivo de coordenadas, e &CELL."""
    from .registry import load
    sec, coord, kinds, cell, abc, ang, top, scaled, unit, pbc = [], [], {}, {}, None, [90.0] * 3, None, False, 1.0, "XYZ"
    c = Calculation("Geometria", "geometria", line=1)
    for ln in read_lines(path):
        s = re.sub(r"[!#].*", "", ln).strip()
        if not s:
            continue
        f = s.split()
        up = f[0].upper()
        if up.startswith("&END"):
            if sec:
                sec.pop()
            continue
        if up.startswith("&"):
            sec.append(up[1:])
            if up == "&KIND" and len(f) > 1:
                kinds[f[1].upper()] = None
                kind = f[1].upper()
            elif up == "&XC_FUNCTIONAL" and len(f) > 1 and f[1].upper() != "NO_SHORTCUT":
                c.method = f[1]
            elif len(sec) > 1 and sec[-2] == "XC_FUNCTIONAL" and (len(f) == 1 or f[1].upper() in ("T", "TRUE", ".TRUE.")):
                c.method = up[1:] if c.method is None else f"{c.method} + {up[1:]}"
            continue
        here = sec[-1] if sec else ""
        if here == "COORD":
            if up == "SCALED":
                scaled = len(f) == 1 or f[1].upper() in ("T", "TRUE", ".TRUE.")
            elif up == "UNIT":
                unit = BOHR if "BOHR" in s.upper() else 1.0
            elif len(f) >= 4:
                coord.append((f[0], [float(v) for v in f[1:4]]))
        elif here == "KIND" and up == "ELEMENT":
            kinds[kind] = f[1]
        elif here == "CELL":
            v = [float(q) for q in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", re.sub(r"\[.*?\]", "", s[len(f[0]):]))]
            k = BOHR if "[BOHR]" in s.upper() else 1.0
            if up == "ABC":
                abc = [q * k for q in v[:3]]
            elif up in ("A", "B", "C") and len(v) >= 3:
                cell[up] = [q * k for q in v[:3]]
            elif up.startswith("ALPHA"):
                ang = v[:3]
            elif up == "PERIODIC":
                pbc = f[1].upper()
        elif here == "TOPOLOGY" and up in ("COORD_FILE_NAME", "COORD_FILE"):
            top = f[1].strip("\"'")
        elif up == "CHARGE" and here == "DFT":
            c.charge = int(f[1])
        elif up in ("MULTIPLICITY", "MULTIP") and here == "DFT":
            c.multiplicity = int(f[1])
    m = np.array([cell[k] for k in "ABC"]) if len(cell) == 3 else None
    if m is None and abc:
        m = _cell(abc, ang)
    doc = Document(path, "CP2K", format="Entrada CP2K", calculations=[c])
    flags = tuple(q in pbc for q in "XYZ") if pbc != "NONE" else (False,) * 3
    if coord:
        z = [atomic_number(kinds.get(s.upper()) or re.match(r"[A-Za-z]{1,2}", s)[0].capitalize()) or atomic_number(s[0].upper()) for s, _ in coord]
        x = np.array([v for _, v in coord])
        x = x @ m if scaled else x * unit
    elif top:
        p = path.parent / top
        if p.name != top or not p.is_file():
            raise ReadError(f"as coordenadas estão em {top}; deixe esse arquivo na pasta da entrada")
        g = load(p).calculations[0].frames[0]
        z, x, m = g.numbers, g.coords, m if m is not None else g.cell
        doc.warnings.append(f"Coordenadas lidas de {top}, indicado na entrada.")
    else:
        raise ValueError("entrada do CP2K sem coordenadas")
    c.frames = [Frame(z, x, m, flags if m is not None else (False,) * 3, label="Geometria")]
    return doc


def cp2k_trajectory(path, project, cell, pbc):
    """Geometrias de projeto-pos-1.xyz, que a saída do CP2K não repete; as energias (Eh) estão no comentário de cada quadro."""
    from .structures import read_xyz
    p = _near(path, [f"{project}-pos-1.xyz"]) if project else None
    if p is None:
        return None, None
    fr = read_xyz(p, lambda *_: None)
    fr = fr.calculations[-1]
    fr = fr.path.frames if fr.path is not None else fr.frames
    for f in fr:
        f.cell, f.pbc = cell, pbc
        if m := re.search(r"\bE\s*=\s*(-?\d+\.\d+)", f.info.get("comentário", "")):
            f.energy = float(m[1])
    return fr, p


_PDOS = re.compile(r"# Projected DOS for (atomic kind|list)\s+(\S+).*E\(Fermi\)\s*=\s*(-?[\d.]+)")


def looks_like_cp2k_pdos(h):
    return bool(_PDOS.match(h.lstrip()))


def read_cp2k_pdos(path, progress, width=0.15):
    """Arquivos .pdos do CP2K: pesos por orbital molecular, um arquivo por espécie. Aqui viram curvas com gaussianas de largura a meia altura fixa."""
    m = re.match(r"(.*?)-(ALPHA_|BETA_)?k(\d+)-(.*)\.pdos$", path.name)
    if m is None:
        raise ReadError("nome de arquivo .pdos fora do padrão projeto-kN-passo.pdos")
    files = {}
    for p in path.parent.glob("*.pdos"):
        q = re.match(r"(.*?)-(ALPHA_|BETA_)?k(\d+)-(.*)\.pdos$", p.name)
        if q and q[1] == m[1] and q[4] == m[4]:
            files.setdefault(q[2] or "", []).append(p)
    spins = [files[k] for k in ("ALPHA_", "BETA_") if k in files] or [files[""]]
    src = _near(path, [f"{m[1]}-pos-1.xyz", f"{m[1]}.inp", f"{m[1]}.out"])
    if src is None:
        raise ReadError("falta a geometria: deixe projeto-pos-1.xyz, a entrada .inp ou a saída .out na pasta deste arquivo")
    from .registry import load
    g = load(src).calculations[-1]
    f = (g.path.frames if g.path is not None else g.frames)[-1]
    data = []
    for group in spins:
        for p in sorted(group):
            L = read_lines(p)
            h = _PDOS.match(L[0].strip())
            a = np.array([_floats(ln)[1:] for ln in L[2:] if ln.strip()])
            data.append((spins.index(group), h[2], float(h[3]) * HARTREE_EV, L[1].split()[5:], a))
    lo, hi = min(d[4][:, 0].min() for d in data) * HARTREE_EV - 1, max(d[4][:, 0].max() for d in data) * HARTREE_EV + 1
    e = np.linspace(lo, hi, 2000)
    s = width / 2.354820045
    weight = 2.0 if len(spins) == 1 else 1.0
    doc, c = _document(path, f, src, "CP2K", "PDOS do CP2K", "Densidade de estados", "densidade de estados")
    dos = StateDensity(e, np.zeros((len(spins), len(e))), {}, data[0][2])
    z = c.frames[0].numbers
    for k, kind, _, cols, a in data:
        sym = re.match(r"[A-Z][a-z]?", kind)[0]
        atoms = [i for i, q in enumerate(z) if SYMBOLS[q] == sym]
        gauss = weight * np.exp(-0.5 * ((e[:, None] - a[:, 0] * HARTREE_EV) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        for j, name in enumerate(cols):
            v = gauss @ a[:, 2 + j]
            dos.total[k] += v
            for i in atoms:
                q = dos.partial.setdefault((i, name[0].lower()), np.zeros_like(dos.total))
                q[k] += v / len(atoms)
    c.dos = dos
    c.add("Energia de Fermi", dos.fermi, "eV", note="convertida de Eh")
    c.warnings.append(f"O CP2K escreve pesos por orbital e por espécie: as curvas usam gaussianas de {width:.2f} eV".replace(".", ",") + ", e cada átomo recebe a média da sua espécie.")
    return doc


# Elk ------------------------------------------------------------------------------------------------------------------

def looks_like_elk(h, p):
    return p.name in ("BAND.OUT", "TDOS.OUT") and len(_floats(h.splitlines()[0])) == 2


def read_elk_input(path, progress):
    """elk.in e GEOMETRY.OUT: avec, scale e atoms, em bohr e coordenadas da rede."""
    L = [re.sub(r"[!:].*", "", ln).strip() for ln in read_lines(path)]
    at = lambda k: next((i for i, ln in enumerate(L) if ln == k), None)
    s = np.ones(3)
    if (i := at("scale")) is not None:
        s *= float(L[i + 1].split()[0])
    for k in range(3):
        if (i := at(f"scale{k + 1}")) is not None:
            s[k] *= float(L[i + 1].split()[0])
    i, j = at("avec"), at("atoms")
    if i is None or j is None:
        raise ValueError("arquivo do Elk sem avec ou atoms")
    cell = np.array([[float(v) for v in L[i + k].split()[:3]] for k in (1, 2, 3)]) * s[:, None] * BOHR
    z, x = [], []
    j += 2
    for _ in range(int(L[j - 1].split()[0])):
        sym = re.match(r"['\"]?\s*([A-Z][a-z]?)", L[j])[1]
        for ln in L[j + 2:j + 2 + int(L[j + 1].split()[0])]:
            z.append(atomic_number(sym))
            x.append([float(v) for v in ln.split()[:3]])
        j += 2 + int(L[j + 1].split()[0])
    f = Frame(z, np.array(x) @ cell, cell, FULL, label="Geometria")
    return Document(path, "Elk", format="Entrada Elk", calculations=[Calculation("Geometria", "geometria", [f], line=1)])


def read_elk(path, progress):
    """BAND.OUT e TDOS.OUT do Elk, com energias relativas ao nível de Fermi, e as projeções PDOS_Sss_Aaaaa.OUT."""
    src = _near(path, ["GEOMETRY.OUT", "elk.in"])
    if src is None:
        raise ReadError("falta a geometria: deixe GEOMETRY.OUT na pasta deste arquivo")
    f = read_elk_input(src, progress).calculations[0].frames[0]

    def blocks(p):
        out = [[]]
        for ln in read_lines(p):
            v = _floats(ln)
            if len(v) >= 2:
                out[-1].append(v[:2])
            elif out[-1]:
                out.append([])
        return [np.array(b) for b in out if b]
    b = blocks(path)
    if path.name == "BAND.OUT":
        doc, c = _document(path, f, src, "Elk", "Bandas do Elk", "Estrutura de bandas", "bandas")
        x = b[0][:, 0]
        q = np.full((len(x), 3), np.nan)
        c.bands = Bands(q, np.array([v[:, 1] for v in b]).T[None] * HARTREE_EV, None, 0.0, x / BOHR, line=1)
        lines = _near(path, ["BANDLINES.OUT"])
        at = [v[0, 0] for v in blocks(lines)] if lines else [x[0], x[-1]]
        c.bands.ticks = [(int(np.abs(x - a).argmin()), str(k + 1)) for k, a in enumerate(at)]
        c.warnings.append("O BAND.OUT não informa as coordenadas dos pontos k: os vértices do caminho são numerados na ordem do elk.in.")
        return doc
    doc, c = _document(path, f, src, "Elk", "DOS do Elk", "Densidade de estados", "densidade de estados")
    e = b[0][:, 0] * HARTREE_EV
    dos = StateDensity(e, np.array([np.abs(v[:, 1]) for v in b[:2]]) / HARTREE_EV, {}, 0.0)
    n = 0
    for p in sorted(path.parent.glob("PDOS_S*_A*.OUT")):
        g = blocks(p)
        spins = len(dos.total)
        m = len(g) // spins
        ls = [0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]
        if n < len(f.numbers) and m >= 1:
            for s in range(spins):
                for k in range(min(m, 16)):
                    v = dos.partial.setdefault((n, "spdf"[ls[k]]), np.zeros_like(dos.total))
                    v[s] += np.abs(g[s * m + k][:, 1]) / HARTREE_EV
        n += 1
    c.dos = dos
    return doc


# NWChem ---------------------------------------------------------------------------------------------------------------

def looks_like_nwchem_input(h, p):
    if not re.search(r"(?im)^\s*geometry\b", h) or "Northwest Computational" in h:
        return False
    return p.suffix.lower() in (".nw", ".nwi") or p.suffix.lower() in (".in", ".inp", "") and bool(re.search(r"(?im)^\s*task\s+\w", h))


def read_nwchem_input(path, progress):
    c = Calculation("Geometria", "geometria", line=1)
    frames, cur, scale, m, box, cell, frac, zmt, values = [], None, 1.0, 1, None, None, False, None, None
    for i, ln in enumerate(read_lines(path)):
        s = re.sub(r"#.*", "", ln).strip()
        f = s.split()
        if not f:
            continue
        k = f[0].lower()
        if zmt is not None:
            if k == "end":
                frames += zmatrix_frames(zmt, zmatrix_variables(values or []), scale)
                zmt = None
            elif k in ("variables", "constants"):
                values = values or []
            elif values is not None:
                values.append(s)
            else:
                zmt.append(s.replace(",", " ").split())
        elif cur is None and k == "geometry":
            cur, scale = [], BOHR if re.search(r"(?i)\b(au|atomic|bohr)\b", s) else 0.1 if re.search(r"(?i)\b(nm|nanometers?)\b", s) else 1.0
        elif cur is not None and k == "system":
            box, frac = {}, "crystal" in s.lower()
        elif box is not None and k == "end":
            if "v" in box or "lat_a" in box:
                cell = np.array(box["v"]) * scale if "v" in box else _cell([box.get(f"lat_{q}", 1.0) for q in "abc"], [box.get(q, 90.0) for q in ("alpha", "beta", "gamma")])
            box = None
        elif box is not None:
            if k == "lattice_vectors":
                box["v"] = []
            elif "v" in box and len(f) == 3 and num(f[0]) is not None:
                box["v"].append([float(v) for v in f])
            elif len(f) > 1 and num(f[1]) is not None:
                box[k] = float(f[1])
        elif cur is not None and k == "end":
            if cur:
                x = np.array([q[1] for q in cur])
                frames.append(Frame([q[0] for q in cur], x @ cell if frac and cell is not None else x * scale, cell, (cell is not None,) * 3, label=f"Geometria {len(frames) + 1}"))
            cur = None
        elif cur is not None and k in ("zmatrix", "zmt"):
            zmt, values = [], None
        elif cur is not None and len(f) >= 4 and all(num(v) is not None for v in f[1:4]):
            z = int(f[0]) if f[0].isdigit() else atomic_number(re.match(r"[A-Za-z]{1,2}", f[0])[0].capitalize()) or atomic_number(f[0][0].upper())
            if z:
                cur.append((z, [float(v) for v in f[1:4]]))
        elif cur is None and k == "charge" and len(f) > 1:
            c.charge = int(float(f[1]))
        elif cur is None and k == "mult" and len(f) > 1:
            m = int(f[1])
        elif cur is None and re.search(r"(?i)\b(doublet|triplet|quartet|quintet)\b", s):
            m = next(q for q, t in ((2, "doublet"), (3, "triplet"), (4, "quartet"), (5, "quintet")) if t in s.lower())
        elif cur is None and k == "xc" and len(f) > 1:
            c.method = " ".join(f[1:])
        elif cur is None and f[:1] == ["*"] and "library" in s:
            c.basis = f[-1].strip('"')
    if not frames:
        raise ValueError("entrada do NWChem sem geometria")
    c.frames, c.multiplicity = frames, m
    c.charge = c.charge or 0
    return Document(path, "NWChem", format="Entrada NWChem", calculations=[c])
