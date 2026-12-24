"""Formatos estruturais: XYZ/extXYZ, MOL/SDF, MOL2, PDB, GRO, CIF, POSCAR/XDATCAR, XSF, $coord e entradas ORCA."""
import re
import shlex
from pathlib import Path

import numpy as np

from ..core.elements import NUMBER, SYMBOLS, atomic_number
from ..core.geometry import cell_from_parameters, to_cartesian
from ..core.model import Bond, Calculation, Document, Frame, Path_, display_name
from ..core.units import BOHR, HARTREE_EV
from ..science.displacements import from_cif, rotate
from .text import num, read_lines, xyz_block

_FULL = (True, True, True)


def _doc(path, fmt, frames, program="", kind="estrutura", **kw):
    c = Calculation(kind.capitalize(), kind, frames, line=1, **kw)
    if len(frames) > 1 and all(np.array_equal(f.numbers, frames[0].numbers) for f in frames[1:]):
        e = np.array([np.nan if f.energy is None else f.energy for f in frames])
        c.path = Path_("md", frames, np.arange(1, len(frames) + 1.0), "Quadro", e if np.isfinite(e).all() else None)
        if kind == "estrutura":
            c.kind, c.title = "trajetória", "Trajetória"
    for k, f in enumerate(frames):
        f.label = f.label or f"Quadro {k + 1}"
    return Document(path, program, format=fmt, calculations=[c])


# XYZ ------------------------------------------------------------------------------------------------

_E_PATTERNS = [re.compile(r"E_Eh\s*=\s*(-?\d+\.\d+(?:[eE][-+]?\d+)?)"), re.compile(r"\benergy:\s*(-?\d+\.\d+)"),
               re.compile(r"^\s*i\s*=\s*\d+,.*\bE\s*=\s*(-?\d+\.\d+)"),         # CP2K
               re.compile(r"\bE\s+(-?\d+\.\d+)\s*$"), re.compile(r"\bE(?:nergy)?\s*[=:]\s*(-?\d+\.\d+)\s*(?:Eh|hartree|a\.?u\.?)", re.I)]


def comment_energy(comment, extended=False):
    """Energia (Eh) do comentário e a convenção reconhecida. Nada é suposto para textos ambíguos."""
    if extended:
        m = re.search(r"\benergy=\"?(-?\d+\.?\d*(?:[eE][-+]?\d+)?)", comment)
        return (float(m.group(1)) / HARTREE_EV, "extXYZ, eV") if m else (None, None)
    for rx in _E_PATTERNS:
        m = rx.search(comment)
        if m:
            return float(m.group(1)), "comentário, Eh"
    if re.fullmatch(r"\s*-\d+\.\d{4,}\s*", comment):
        return float(comment), "comentário numérico, interpretado em Eh (convenção xTB/CREST)"
    return None, None


def _label(s):
    """Número atômico de um rótulo de XYZ. Letras que não são um elemento viram partículas sem elemento; o resto não é um rótulo."""
    try:
        return atomic_number(s)
    except ValueError:
        if re.fullmatch(r"[A-Za-z][A-Za-z\d_+*'-]{0,7}", s):
            return 0
        raise


def read_xyz(path, progress):
    frames, last_syms, last_z = [], None, None
    size = max(1, path.stat().st_size)
    truncated = False
    with open(path, encoding="utf-8", errors="replace") as stream:
        line = 0
        while True:
            head = stream.readline()
            if not head:
                break
            line += 1
            if head.strip() in ("", ">"):           # o .allxyz do ORCA separa as geometrias com ">"
                continue
            if not head.strip().isdigit():
                if frames:
                    truncated = True
                    break
                raise ValueError(f"linha {line}: esperado o número de átomos")
            n = int(head)
            if not 0 < n < 20_000_000:
                raise ValueError("número de átomos inválido")
            comment = stream.readline().rstrip("\n")
            rows = [stream.readline().split() for _ in range(n)]
            start = line
            line += n + 1
            if len(rows[-1]) < 4:
                truncated = True
                if not frames:
                    raise ValueError("quadro XYZ incompleto")
                break
            ext = "Properties=" in comment or "Lattice=" in comment
            sym_col, pos_col, vel, forces = _columns(comment) if ext else (0, 1, None, None)
            syms = [r[sym_col] for r in rows]
            if syms != last_syms:
                last_syms, last_z = syms, np.array([_label(s) for s in syms], np.int16)
            try:
                data = np.array([r[pos_col:pos_col + 3] for r in rows], float)
            except ValueError as exc:
                if not frames:
                    raise ValueError(f"coordenadas inválidas no quadro iniciado na linha {start}") from exc
                truncated = True
                break
            e, how = comment_energy(comment, ext)
            cell, pbc = _lattice(comment) if ext else (None, (False,) * 3)
            f = Frame(last_z, data, cell, pbc, e, line=start)
            if comment.strip():
                f.info["comentário"] = comment.strip()
            if how:
                f.info["origem da energia"] = how
            if vel is not None:
                f.info["momentos/velocidades"] = "presentes no arquivo"
            frames.append(f)
            if len(frames) % 50 == 1:
                progress(stream.tell() / size)
    if not frames:
        raise ValueError("nenhum quadro XYZ encontrado")
    names = path.name.lower()
    ensemble = "conformer" in names or "rotamer" in names or "ensemble" in names
    doc = _doc(path, "extXYZ" if frames[0].cell is not None else "XYZ", frames, "CREST" if "crest" in names else "")
    _coarse(doc)
    if truncated:
        doc.warnings.append(f"O arquivo termina em um quadro incompleto; {len(frames)} quadros completos foram lidos.")
    kind = None if ensemble else _path_kind(names, frames)
    if kind and doc.calculations[0].path is not None:
        c = doc.calculations[0]
        c.kind, what, step = {"neb": ("NEB", "Caminho NEB", "Imagem"), "irc": ("IRC", "Caminho IRC", "Ponto"), "scan": ("scan", "Varredura", "Ponto"), "opt": ("otimização", "Otimização", "Ciclo")}[kind]
        c.title, c.path.kind, c.path.x_label = what, kind, step
        for k, f in enumerate(frames):
            f.label = f"{step} {k + 1}"
    if ensemble and len(frames) > 1:
        from .xtb import ensemble_path
        c = doc.calculations[0]
        c.kind, c.title, c.path = "ensemble", "Ensemble conformacional", ensemble_path(frames)
    return doc


def _path_kind(name, frames):
    """Tipo de caminho pelo nome que o programa dá ao arquivo (ORCA: nome_MEP_trj.xyz, nome_IRC_Full_trj.xyz; xTB: xtbscan.log, xtbopt.log)."""
    has = lambda t: re.search(rf"(?<![a-z])(?:{t})(?![a-z])", name.replace("xtb", "xtb_"))
    if has("mep_all|md|nve|nvt|npt"):   # MEP_ALL traz todas as iterações do NEB, uma depois da outra: não é um caminho só
        return None
    for kind, words in (("neb", "neb|mep"), ("irc", "irc"), ("scan", "scan")):
        if has(words):
            return kind
    return "opt" if has("opt") or "_trj" in name and frames[0].info.get("comentário", "").startswith("Coordinates from ORCA-job") else None


def _columns(comment):
    m = re.search(r'Properties="?([^"\s]+)', comment)
    if not m:
        return 0, 1, None, None
    f, col, out = m.group(1).split(":"), 0, {}
    for name, _, count in zip(f[::3], f[1::3], f[2::3]):
        out[name.lower()] = col
        col += int(count)
    return out.get("species", 0), out.get("pos", 1), out.get("velo", out.get("momenta")), out.get("forces")


def _lattice(comment):
    m = re.search(r'Lattice="([^"]+)"', comment)
    if not m:
        return None, (False,) * 3
    p = re.search(r'pbc="?([TF01 ]+)', comment)
    flags = tuple(t in ("T", "1") for t in p.group(1).split()) if p else _FULL
    return np.array([float(v) for v in m.group(1).split()]).reshape(3, 3), flags


# MOL / SDF ------------------------------------------------------------------------------------------

_MDL = {1: (1.0, "covalent"), 2: (2.0, "covalent"), 3: (3.0, "covalent"), 4: (1.5, "aromatic"), 8: (1.0, "coordination"),
        9: (1.0, "coordination"), 10: (0.0, "hbond")}


def _mol(L, i):
    title = L[i].strip()
    counts = L[i + 3]
    if "V3000" in counts:
        return _mol3000(L, i, title)
    na, nb = int(counts[:3]), int(counts[3:6])
    z, xyz = [], []
    for ln in L[i + 4:i + 4 + na]:
        xyz.append([float(ln[0:10]), float(ln[10:20]), float(ln[20:30])])
        z.append(atomic_number(ln[31:34]))
    bonds = []
    for ln in L[i + 4 + na:i + 4 + na + nb]:
        a, b, t = int(ln[:3]) - 1, int(ln[3:6]) - 1, int(ln[6:9])
        order, kind = _MDL.get(t, (1.0, "covalent"))
        bonds.append(Bond(a, b, order, kind, "arquivo"))
    j = i + 4 + na + nb
    formal = {}
    while j < len(L) and not L[j].startswith(("M  END", "$$$$")):
        if L[j].startswith("M  CHG"):
            f = L[j].split()[3:]
            formal.update({int(a) - 1: int(q) for a, q in zip(f[::2], f[1::2])})
        j += 1
    f = Frame(z, xyz, label=title, line=i + 1, bonds=bonds)
    if formal:
        f.info["cargas formais"] = formal
    return f, j


def _mol3000(L, i, title):
    z, xyz, bonds, ids, formal, mode = [], [], [], {}, {}, None
    j = i + 4
    while j < len(L) and not L[j].startswith("M  END"):
        s = L[j].replace("M  V30", "").strip()
        while s.endswith("-") and j + 1 < len(L):
            j += 1
            s = s[:-1] + L[j].replace("M  V30", "").strip()
        if s.startswith("BEGIN "):
            mode = s.split()[1]
        elif s.startswith("END "):
            mode = None
        elif mode == "ATOM":
            f = s.split()
            ids[f[0]] = len(z)
            z.append(atomic_number(f[1]))
            xyz.append([float(v) for v in f[2:5]])
            q = re.search(r"CHG=(-?\d+)", s)
            if q:
                formal[len(z) - 1] = int(q.group(1))
        elif mode == "BOND":
            f = s.split()
            order, kind = _MDL.get(int(f[1]), (1.0, "covalent"))
            bonds.append(Bond(ids[f[2]], ids[f[3]], order, kind, "arquivo"))
        j += 1
    fr = Frame(z, xyz, label=title, line=i + 1, bonds=bonds)
    if formal:
        fr.info["cargas formais"] = formal
    return fr, j


def read_mol(path, progress):
    L, frames, i = read_lines(path), [], 0
    while i + 3 < len(L):
        if not any(ln.strip() for ln in L[i:i + 6]):
            break
        f, j = _mol(L, i)
        while j < len(L) and not L[j].startswith("$$$$"):
            m = re.match(r">\s.*<([^>]+)>", L[j])
            if m and j + 1 < len(L):
                f.info[m.group(1)] = L[j + 1].strip()
                if m.group(1).lower() in ("energia_eh", "energy_eh", "energy_hartree"):    # só campos com unidade explícita
                    f.energy = num(L[j + 1])
            j += 1
        frames.append(f)
        i = j + 1
        if len(frames) % 20 == 0:
            progress(i / len(L))
    doc = _doc(path, "MOL/SDF", frames)
    q = [sum(f.info["cargas formais"].values()) for f in frames if "cargas formais" in f.info]
    if q and len(frames) == 1:
        doc.calculations[0].charge = q[0]
    # Um SDF é uma coleção: a ordem dos registros não é tempo.
    c = doc.calculations[0]
    if c.path is not None:
        c.kind, c.title, c.path.kind, c.path.x_label = "coleção", "Coleção de estruturas", "ensemble", "Registro"
    return doc


def read_mol2(path, progress):
    L, frames = read_lines(path), []
    i = 0
    while i < len(L):
        if not L[i].startswith("@<TRIPOS>MOLECULE"):
            i += 1
            continue
        title, z, xyz, bonds, ids, q = L[i + 1].strip(), [], [], [], {}, []
        start, mode = i + 1, None
        i += 1
        while i < len(L) and not L[i].startswith("@<TRIPOS>MOLECULE"):
            s = L[i].strip()
            if s.startswith("@<TRIPOS>"):
                mode = s[9:]
            elif s and mode == "ATOM":
                f = s.split()
                ids[f[0]] = len(z)
                z.append(atomic_number(f[5].split(".")[0]))
                xyz.append([float(v) for v in f[2:5]])
                if len(f) > 8:
                    q.append(num(f[8]))
            elif s and mode == "BOND":
                f = s.split()
                t = {"ar": (1.5, "aromatic"), "am": (1.0, "covalent"), "2": (2.0, "covalent"), "3": (3.0, "covalent")}
                if f[3] != "nc":
                    order, kind = t.get(f[3], (1.0, "covalent"))
                    bonds.append(Bond(ids[f[1]], ids[f[2]], order, kind, "arquivo"))
            i += 1
        fr = Frame(z, xyz, label=title, line=start, bonds=bonds)
        if len(q) == len(z) and None not in q and any(q):
            fr.info["cargas parciais"] = q
        frames.append(fr)
    if not frames:
        raise ValueError("nenhuma molécula MOL2")
    doc = _doc(path, "MOL2", frames)
    q = frames[0].info.get("cargas parciais")
    if q and len(frames) == 1:
        from ..core.model import Property
        doc.calculations[0].charges["Arquivo MOL2"] = Property(np.array(q), "e", 1)
    return doc


# PDB / GRO ------------------------------------------------------------------------------------------

_IONS = {"SOD": "Na", "CLA": "Cl", "POT": "K", "CAL": "Ca", "CES": "Cs", "RUB": "Rb", "LIT": "Li", "ZN2": "Zn"}      # nomes do CHARMM


def _alone(name, residue):
    """Elemento de um íon ou átomo isolado, cujo resíduo tem o nome do próprio átomo (AR em AR, CL em CL), ou None."""
    a, r = (t.strip(" 0123456789+-").upper() for t in (name, residue))
    if name.strip() in _IONS and name.strip() == residue.strip():
        return NUMBER[_IONS[name.strip()]]
    return NUMBER.get(a.capitalize()) if a == r else None


def residue_elements(atoms):
    """Números atômicos de pares (nome do átomo, nome do resíduo). Um resíduo com nomes que não são de elementos é de um modelo de grão
    grosso, como o MARTINI: todas as suas partículas ficam sem elemento (0), porque o N de NC3 não é um nitrogênio."""
    known = {}
    for name, res in dict.fromkeys(atoms):
        try:
            known[name, res] = _gro_element(name, res)
        except ValueError:
            known[name, res] = 0
    coarse = {res for (name, res), z in known.items() if not z or name in ("BB", "SC1")}
    if coarse:
        coarse |= {"W", "WF", "PW"}         # a água do MARTINI, que não é tungstênio
    return [0 if q[1] in coarse else known[q] for q in atoms]


def _coarse(doc):
    n = int((doc.frames[0].numbers == 0).sum())
    if n:
        doc.warnings.append(f"{n} partículas não correspondem a um elemento e aparecem como X (modelo de grão grosso ou nome fora do padrão).")
    return doc


def _pdb_element(ln):
    sym = ln[76:78].strip()
    if sym and sym.capitalize() in NUMBER:
        return NUMBER[sym.capitalize()]
    ion = _alone(ln[12:16], ln[17:20])
    if ion:
        return ion
    name = ln[12:16]
    # Coluna 13 vazia ou dígito: elemento de uma letra (C-alfa = ' CA ', cálcio = 'CA  ').
    key = name[:2].strip().capitalize() if name[0].isalpha() and not ln.startswith("ATOM") else name.strip(" 0123456789")[:1]
    try:
        return 0 if name.strip() in ("BB", "SC1") else atomic_number(key)
    except ValueError:
        return 0


def read_pdb(path, progress):
    L = read_lines(path)
    frames, z, xyz, atoms, serial, conect, cell, start = [], [], [], [], {}, [], None, 1
    alt = False
    experimental = any(ln.startswith("EXPDTA") and re.search("DIFFRACTION|CRYSTALLOGRAPHY", ln) for ln in L[:2000])

    virtual, thermal = [], []

    def close(line):
        nonlocal z, xyz, atoms, virtual, thermal
        if z:
            frames.append(Frame(z, xyz, cell, _FULL if cell is not None else (False,) * 3, line=start))
            frames[-1].info["resíduos"] = atoms
            if any(virtual):
                frames[-1].info["virtuais"] = np.array(virtual)
            if np.isfinite(thermal).any():
                frames[-1].info["U"] = np.array(thermal)
        z, xyz, atoms, virtual, thermal = [], [], [], [], []
    for i, ln in enumerate(L):
        rec = ln[:6].strip()
        if rec in ("ATOM", "HETATM"):
            if ln[16:17] not in (" ", "", "A", "1"):
                alt = True
                continue
            virtual.append(not ln[76:78].strip() and bool(_VIRTUAL.fullmatch(ln[12:16].strip())))
            if virtual[-1]:
                continue
            if not frames:
                serial[ln[6:11].strip()] = len(z)
            z.append(_pdb_element(ln))
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            atoms.append((ln[12:16].strip(), ln[17:20].strip(), ln[21:22].strip(), ln[22:27].strip(), rec == "HETATM"))
            b = _cif_number(ln[60:66]) if ln[60:66].strip() else np.nan
            last = ln[6:11]
            # Em modelos previstos (AlphaFold) a coluna guarda a confiança, e em dinâmica costuma vir zerada: só o ANISOU é inequívoco.
            thermal.append(b / (8 * np.pi ** 2) * np.eye(3) if experimental and b > 0 else np.full((3, 3), np.nan))
        elif rec == "ANISOU" and thermal and ln[6:11] == last:
            try:
                u = [int(ln[k:k + 7]) * 1e-4 for k in range(28, 70, 7)]
            except ValueError:
                continue
            thermal[-1] = np.array([[u[0], u[3], u[4]], [u[3], u[1], u[5]], [u[4], u[5], u[2]]])
        elif rec == "MODEL":
            start = i + 1
        elif rec == "ENDMDL":
            close(i)
        elif rec == "CRYST1":
            p = [float(ln[a:b]) for a, b in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))]
            if min(p[:3]) > 1.5:            # 1×1×1 é o marcador de estruturas sem cristal (RMN, EM)
                cell = cell_from_parameters(*p)
        elif rec == "CONECT":
            f = [ln[k:k + 5].strip() for k in range(6, len(ln.rstrip()), 5)]
            conect += [(f[0], t) for t in f[1:] if t]
        elif rec == "HELIX":
            pass
    close(len(L))
    if not frames:
        raise ValueError("PDB sem átomos")
    n = len(frames[0].numbers)
    pairs = {}
    for a, b in conect:
        if a in serial and b in serial and a != b:
            k = tuple(sorted((serial[a], serial[b])))
            pairs[k] = pairs.get(k, 0) + 0.5
    if pairs and len({i for k in pairs for i in k}) >= 0.95 * n:
        # CONECT completo substitui a percepção; parcial (só heteroátomos) é apenas informativo.
        bonds = [Bond(a, b, float(min(3, max(1, round(v)))), "covalent", "arquivo") for (a, b), v in pairs.items()]
        for f in frames:
            if len(f.numbers) == n:
                f.bonds = bonds
    for f in frames:
        f.pbc = (False,) * 3                # célula informativa: não gerar ligações por imagem em proteínas
        f.info["secundária"] = _secondary(L)
    doc = _coarse(_without_virtual(_doc(path, "PDB", frames)))
    if alt:
        doc.warnings.append("Conformações alternativas (altLoc) além da primeira foram omitidas.")
    return doc


def _secondary(L):
    out = []
    for ln in L:
        if ln.startswith("HELIX "):
            out.append(("H", ln[19:20].strip(), ln[21:25].strip(), ln[33:37].strip()))
        elif ln.startswith("SHEET "):
            out.append(("E", ln[21:22].strip(), ln[22:26].strip(), ln[33:37].strip()))
    return out


# Sítios sem massa dos modelos de água de 4 e 5 pontos: guardam carga, não são átomos.
_VIRTUAL = re.compile(r"MW\d?|LP\d*|EP\d*|EPW|M")
_TWO = {"NA", "CL", "ZN", "MG", "FE", "Na", "Cl", "Zn", "Mg", "Fe", "K", "CA2", "BR", "Br", "LI", "Li", "SI", "Si", "CS", "RB"}


def _without_virtual(doc):
    if any("virtuais" in f.info for f in doc.frames):
        n = int(doc.frames[0].info["virtuais"].sum()) if "virtuais" in doc.frames[0].info else 0
        doc.warnings.append(f"{n} sítios virtuais (sem massa, como o MW da água TIP4P) não são átomos e não são mostrados.")
    return doc


def _gro_element(name, residue):
    a = name.strip("0123456789+-")
    ion = _alone(name, residue)
    if ion:
        return ion
    return NUMBER[a.capitalize()] if a in _TWO - {"CA2"} else atomic_number(a[:1])


def read_gro(path, progress):
    L, frames, i = read_lines(path), [], 0
    while i + 2 < len(L):
        n = int(L[i + 1])
        rows = L[i + 2:i + 2 + n]
        if len(L) < i + 3 + n:
            raise ValueError(f"o arquivo termina no átomo {len(rows)} de {n}")
        names = [(ln[10:15].strip(), ln[5:10].strip()) for ln in rows]
        virtual = np.array([bool(_VIRTUAL.fullmatch(q[0])) for q in names], bool)
        dot = rows[0].index(".", 20) if n else 0        # a largura dos campos segue a precisão com que o arquivo foi gravado
        w = rows[0].index(".", dot + 1) - dot if n else 8
        rows = [ln for ln, v in zip(rows, virtual) if not v]
        names = [q for q, v in zip(names, virtual) if not v]
        z = residue_elements(names)
        xyz = 10 * np.array([[ln[20 + k * w:20 + (k + 1) * w] for k in range(3)] for ln in rows], float).reshape(-1, 3)
        atoms = [(a, r, "", ln[:5].strip(), False) for (a, r), ln in zip(names, rows)]
        text = L[i + 2 + n]
        box = [10 * float(v) for v in (text.split() if len(text.split()) in (3, 9) else re.findall(r"-?\d+\.\d{5}", text))]
        cell = np.diag(box[:3])
        if len(box) == 9:
            cell[0, 1], cell[0, 2], cell[1, 0], cell[1, 2], cell[2, 0], cell[2, 1] = box[3:]
        fr = Frame(z, xyz, cell, (False,) * 3, line=i + 1)
        fr.info["resíduos"] = atoms
        fr.info["comentário"] = L[i].strip()
        if virtual.any():
            fr.info["virtuais"] = virtual
        frames.append(fr)
        i += n + 3
    return _coarse(_without_virtual(_doc(path, "GRO", frames, "GROMACS")))


# Cristais -------------------------------------------------------------------------------------------

def _cif_number(text):
    try:
        return float(re.sub(r"\(\d*\)", "", text))
    except ValueError:
        return None


def _cif_tokens(L):
    i = 0
    while i < len(L):
        ln = L[i]
        if ln.startswith(";"):
            body, i = [ln[1:]], i + 1
            while i < len(L) and not L[i].startswith(";"):
                body.append(L[i])
                i += 1
            yield ("v", "\n".join(body), i + 1)
            i += 1
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|#.*|\S+", ln):
            t = m.group()
            if t.startswith("#"):
                break
            quoted = t[0] in "'\""
            kind = "v" if quoted else "tag" if t[0] == "_" else "loop" if t.lower() == "loop_" else \
                "data" if t.lower().startswith("data_") else "v"
            yield (kind, t[1:-1] if quoted else t, i + 1)
        i += 1


def symmetry_operation(text):
    """'x-y,-z+1/2,x' → (W, w)."""
    w, t = np.zeros((3, 3)), np.zeros(3)
    parts = text.lower().replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"operação de simetria inválida: {text}")
    for r, p in enumerate(parts):
        used = 0
        for m in re.finditer(r"([+-]?)(?:(\d+)/(\d+)|(\d*\.\d+|\d+)|([xyz]))\*?([xyz])?", p):
            if not m.group():
                continue
            used += len(m.group())
            s = -1.0 if m.group(1) == "-" else 1.0
            v = float(m.group(2)) / float(m.group(3)) if m.group(2) else float(m.group(4)) if m.group(4) else 1.0
            var = m.group(5) or m.group(6)
            if var:
                w[r, "xyz".index(var)] += s * v
            else:
                t[r] += s * v
        if used != len(p):
            raise ValueError(f"operação de simetria inválida: {text}")
    return w, t


def read_cif(path, progress):
    L = read_lines(path)
    blocks, cur = [], None
    toks = list(_cif_tokens(L))
    i = 0
    while i < len(toks):
        kind, t, line = toks[i]
        if kind == "data":
            cur = {"_nome": t[5:], "_linha": line}
            blocks.append(cur)
            i += 1
        elif kind == "loop" and cur is not None:
            i += 1
            tags = []
            while i < len(toks) and toks[i][0] == "tag":
                tags.append(toks[i][1].lower())
                i += 1
            vals = []
            while i < len(toks) and toks[i][0] == "v":
                vals.append(toks[i][1])
                i += 1
            for k, tag in enumerate(tags):
                cur[tag] = vals[k::len(tags)]
        elif kind == "tag" and cur is not None and i + 1 < len(toks):
            cur[t.lower()] = toks[i + 1][1]
            i += 2
        else:
            i += 1
    calcs, warnings = [], []
    for b in blocks:
        if "_atom_site_fract_x" not in b and "_atom_site_cartn_x" not in b:
            continue
        keys = [f"_cell_length_{k}" for k in "abc"] + [f"_cell_angle_{k}" for k in ("alpha", "beta", "gamma")]
        if any(k not in b for k in keys):
            raise ValueError("CIF sem parâmetros de célula")
        par = [_cif_number(b[k]) for k in keys]
        cell = cell_from_parameters(*par)
        as_list = lambda v: v if isinstance(v, list) else [v]
        ops = next((as_list(b[k]) for k in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz") if k in b), None)
        name = next((b[k] for k in ("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m") if k in b), None)
        number = next((b[k] for k in ("_space_group_it_number", "_symmetry_int_tables_number") if k in b), None)
        if ops is None:
            ops = _ops_from_name(name, number)
            if ops is None:
                ops = ["x,y,z"]
                warnings.append("CIF sem operações de simetria: apenas a unidade assimétrica é exibida.")
            else:
                warnings.append(f"Operações de simetria obtidas do símbolo {name or number} (ajuste padrão, via ASE).")
        ops = [symmetry_operation(o) for o in ops]
        labels = as_list(b.get("_atom_site_label", []))
        types = as_list(b.get("_atom_site_type_symbol", labels))
        frac = np.array([[_cif_number(v) for v in as_list(b[f"_atom_site_fract_{k}"])] for k in "xyz"], float).T
        occ = [(_cif_number(v) if v not in (".", "?") else 1.0) for v in as_list(b.get("_atom_site_occupancy", ["1"] * len(labels)))]
        out_f, out_z, out_l, out_o, out_u = [], [], [], [], []
        thermal = _cif_displacements(b, cell, as_list, labels)
        for k, (lab, typ, f, o) in enumerate(zip(labels, types, frac, occ)):
            if not np.isfinite(f).all():
                continue
            z = atomic_number(re.sub(r"[^A-Za-z].*", "", typ) or lab)
            imgs = []
            for w, t in ops:
                p = (w @ f + t) % 1.0
                p[np.abs(p - 1) < 1e-4] = 0
                if not any(np.linalg.norm(((p - q + 0.5) % 1 - 0.5) @ cell) < 0.08 for q in imgs):
                    imgs.append(p)
                    out_u.append(rotate(thermal[k], w, cell))
            out_f += imgs
            out_z += [z] * len(imgs)
            out_l += [lab] * len(imgs)
            out_o += [o] * len(imgs)
        fr = Frame(out_z, to_cartesian(out_f, cell), cell, _FULL, label=b["_nome"], line=b["_linha"])
        fr.info.update({"rótulos": out_l, "ocupação": out_o, "grupo espacial": name or number, "assimétrica": len(labels)})
        if np.isfinite(out_u).any():
            fr.info["U"] = np.array(out_u)
        c = Calculation(b["_nome"] or "Cristal", "cristal", [fr], line=b["_linha"])
        c.add("Grupo espacial", name or number)
        if any(o is not None and o < 0.999 for o in out_o):
            warnings.append("Há sítios com ocupação parcial (desordem): todos os sítios são exibidos.")
        calcs.append(c)
    if not calcs:
        raise ValueError("CIF sem sítios atômicos")
    return Document(path, "", format="CIF", calculations=calcs, warnings=warnings)


def _cif_displacements(b, cell, as_list, labels):
    """U cartesiano de cada sítio da unidade assimétrica; NaN onde o arquivo não informa."""
    out = np.full((len(labels), 3, 3), np.nan)
    for tag, f in (("_atom_site_u_iso_or_equiv", 1.0), ("_atom_site_b_iso_or_equiv", 1 / (8 * np.pi ** 2))):
        for k, t in enumerate(as_list(b.get(tag, []))[:len(labels)]):
            v = _cif_number(t) if t not in (".", "?") else np.nan
            if np.isfinite(v) and v > 0 and np.isnan(out[k, 0, 0]):
                out[k] = f * v * np.eye(3)
    where = {}
    for k, name in enumerate(labels):
        where.setdefault(name, []).append(k)
    names = as_list(b.get("_atom_site_aniso_label", []))
    for kind in ("u", "b", "beta"):
        cols = [as_list(b.get(f"_atom_site_aniso_{kind}_{ij}", [])) for ij in ("11", "22", "33", "12", "13", "23")]
        if names and all(len(c) == len(names) for c in cols):
            for name, *t in zip(names, *cols):
                v = [_cif_number(x) if x not in (".", "?") else np.nan for x in t]
                for k in where.get(name, ()) if np.isfinite(v).all() else ():
                    out[k] = from_cif(v, cell, "beta" if kind == "beta" else kind.upper())
            break
    return out


def _ops_from_name(name, number):
    try:
        from ase.spacegroup import Spacegroup
        sg = Spacegroup(int(number) if number else " ".join(name.split()))
        ops = []
        for r, t in zip(*sg.get_op()[:2]):
            row = []
            for k in range(3):
                s = "".join(("+" if r[k][m] > 0 else "-") + "xyz"[m] for m in range(3) if r[k][m])
                row.append(s + (f"+{t[k]:.10f}" if t[k] else ""))
            ops.append(",".join(row))
        return ops
    except Exception:       # ASE ausente ou símbolo não tabelado: o chamador avisa o usuário
        return None


def read_poscar(path, progress):
    L = read_lines(path)
    scale = [float(v) for v in L[1].split()]
    cell = np.array([[float(v) for v in L[k].split()[:3]] for k in (2, 3, 4)])
    if len(scale) == 1:
        s = scale[0]
        cell = cell * (s if s > 0 else (-s / abs(np.linalg.det(cell))) ** (1 / 3))
        s = s if s > 0 else None
    else:
        cell = cell * np.array(scale)
        s = None
    if all(t.isdigit() for t in L[5].split()):
        syms = L[0].split()
        counts = [int(t) for t in L[5].split()]
        if len(syms) < len(counts):     # VASP 4 com o símbolo ao fim de cada linha de posição
            n = sum(counts)
            tail = [ln.split()[-1] for ln in L[7:7 + n] if len(ln.split()) >= 4]
            if len(tail) == n and all(t[:1].isalpha() and t.upper() not in ("T", "F") for t in tail):
                k = np.cumsum([0] + counts[:-1])
                syms = [tail[j] for j in k]
        known = [t for t in syms if t.capitalize() in SYMBOLS]
        if len(syms) < len(counts) or len(known) < len(counts):
            raise ValueError("POSCAR no formato VASP 4 sem símbolos dos elementos na primeira linha")
        i = 6
        syms = syms[:len(counts)]
    else:
        syms, counts, i = L[5].split(), [int(t) for t in L[6].split()], 7
    z = np.repeat([atomic_number(re.split(r"[_/]", t)[0]) for t in syms], counts)
    n, frames = len(z), []
    if "configuration" in L[i].lower():
        while i < len(L) and "configuration" in L[i].lower():
            rows = [[float(v) for v in ln.split()[:3]] for ln in L[i + 1:i + 1 + n]]
            if len(rows) < n:
                break
            frames.append(Frame(z, to_cartesian(rows, cell), cell, _FULL, line=i + 1))
            i += n + 1
        return _doc(path, "XDATCAR", frames, "VASP")
    selective = L[i].strip()[:1].lower() == "s"
    i += selective
    direct = L[i].strip()[:1].lower() not in ("c", "k")
    rows = [ln.split() for ln in L[i + 1:i + 1 + n]]
    x = np.array([[float(v) for v in r[:3]] for r in rows])
    if len(x) != n:
        raise ValueError("POSCAR com menos posições que átomos")
    f = Frame(z, to_cartesian(x, cell) if direct else x * (s or 1.0), cell, _FULL, line=i + 2)
    if selective:
        fixed = [k for k, r in enumerate(rows) if len(r) >= 6 and all(t.upper().startswith("F") for t in r[3:6])]
        f.info["congelados"] = fixed
    return _doc(path, "POSCAR/CONTCAR", [f], "VASP", "cristal")


def read_xsf(path, progress):
    from .volume import Volume
    L = [ln for ln in read_lines(path) if not ln.lstrip().startswith("#")]
    cell, frames, volume, pbc = None, [], None, (False,) * 3
    dims = {"CRYSTAL": _FULL, "SLAB": (True, True, False), "POLYMER": (True, False, False), "MOLECULE": (False,) * 3}
    i = 0
    while i < len(L):
        s = L[i].strip()
        key = s.split()[0] if s else ""
        if key in dims:
            pbc = dims[key]
        elif key == "PRIMVEC":
            cell = np.array([[float(v) for v in L[i + k].split()[:3]] for k in (1, 2, 3)])
            i += 3
        elif key in ("PRIMCOORD", "ATOMS"):
            if key == "PRIMCOORD":
                n = int(L[i + 1].split()[0])
                rows, i = [ln.split() for ln in L[i + 2:i + 2 + n]], i + 1 + n
            else:
                rows = []
                while i + 1 < len(L) and len(L[i + 1].split()) >= 4 and num(L[i + 1].split()[1]) is not None:
                    i += 1
                    rows.append(L[i].split())
            z = [atomic_number(r[0]) for r in rows]
            frames.append(Frame(z, [[float(v) for v in r[1:4]] for r in rows], cell, pbc if cell is not None else (False,) * 3, line=i + 1))
        elif key.startswith("BEGIN_DATAGRID_3D") or key.startswith("DATAGRID_3D"):
            shape = [int(v) for v in L[i + 1].split()]
            org = np.array([float(v) for v in L[i + 2].split()])
            vec = np.array([[float(v) for v in L[i + k].split()] for k in (3, 4, 5)])
            vals, i = [], i + 6
            while i < len(L) and "END_" not in L[i]:
                vals += L[i].split()
                i += 1
            data = np.array(vals, float).reshape(shape[::-1]).transpose(2, 1, 0)
            # Grades XSF são periódicas e repetem a borda.
            volume = Volume(org, vec / (np.array(shape)[:, None] - 1), data, "valor da grade", "conforme o arquivo",
                            closed=min(shape) > 1 and all(np.allclose(data.take(0, k), data.take(-1, k), rtol=1e-4, atol=1e-6 * np.abs(data).max()) for k in range(3)))
        i += 1
    if not frames:
        raise ValueError("XSF sem átomos")
    doc = _doc(path, "XSF", frames, "XCrySDen")
    doc.calculations[0].volume = volume
    return doc


# Turbomole e ORCA ----------------------------------------------------------------------------------

def read_coord(path, progress):
    L = read_lines(path)
    i = next(k for k, ln in enumerate(L) if ln.startswith("$coord"))
    scale = 1.0 if "angs" in L[i] else BOHR
    z, xyz = [], []
    for ln in L[i + 1:]:
        f = ln.split()
        if ln.startswith("$") or len(f) < 4:
            break
        z.append(atomic_number(f[3]))
        xyz.append([float(v) * scale for v in f[:3]])
    return _doc(path, "Turbomole/xTB coord", [Frame(z, xyz, line=i + 1)], "Turbomole/xTB")


def _orca_internal(L, start, gzmt, scale):
    """Coordenadas internas da entrada do ORCA. Os parâmetros de %paras entram pelo primeiro valor da varredura."""
    from .inputs import atoms
    par = {m[1].lower(): float(m[2]) for ln in L[:start] if (m := re.match(r"\s*(\w+)\s*=\s*(-?\d+\.?\d*)", ln))}
    rows = []
    for ln in L[start:]:
        if ln.strip().startswith("*"):
            break
        f = re.sub(r"[{}]", "", ln.split("#")[0]).split()
        if not f:
            continue
        if not gzmt:            # símbolo, três referências, distância, ângulo, diedro
            f = [f[0], *[v for k in range(min(3, len(rows))) for v in (f[1 + k], f[4 + k])]]
        rows.append(f)
    return atoms(rows, par, scale)


def read_orca_input(path, progress):
    L = read_lines(path)
    kw = " ".join(ln.strip()[1:] for ln in L if ln.strip().startswith("!"))
    for i, ln in enumerate(L):
        m = re.match(r"\s*\*\s*xyz\s+(-?\d+)\s+(\d+)", ln, re.I)
        if m:
            z, xyz, _ = xyz_block(L, i + 1)
            if "bohrs" in kw.lower():
                xyz = xyz * BOHR
            doc = _doc(path, "Entrada ORCA", [Frame(z, xyz, line=i + 1)], "ORCA", "entrada", charge=int(m.group(1)), multiplicity=int(m.group(2)))
            from .orca import _level
            _level(doc.calculations[0], kw)
            return doc
        m = re.match(r"\s*\*\s*(int|internal|gzmt)\s+(-?\d+)\s+(\d+)", ln, re.I)
        if m:
            f = _orca_internal(L, i + 1, m.group(1).lower() == "gzmt", BOHR if "bohrs" in kw.lower() else 1.0)
            doc = _doc(path, "Entrada ORCA", f, "ORCA", "entrada", charge=int(m.group(2)), multiplicity=int(m.group(3)))
            from .orca import _level
            _level(doc.calculations[0], kw)
            return doc
        m = re.match(r"\s*\*\s*xyzfile\s+(-?\d+)\s+(\d+)\s+(.+)", ln, re.I)
        if m:
            other = path.parent / shlex.split(m.group(3))[0]
            if not other.is_file():
                raise ValueError(f"a entrada ORCA aponta para {other.name}, que não está no mesmo diretório")
            doc = read_xyz(other, progress)
            c = doc.calculations[0]
            doc.path, doc.name, doc.format, doc.program = path, display_name(path), "Entrada ORCA", "ORCA"
            c.charge, c.multiplicity = int(m.group(1)), int(m.group(2))
            return doc
    raise ValueError("entrada ORCA sem geometria (blocos * xyz, * xyzfile, * int ou * gzmt)")


def _vasprun_images(path, ase_read):
    """Quadros do vasprun.xml. O de um cálculo em andamento ou interrompido é fechado no último passo completo, numa cópia temporária."""
    from tempfile import TemporaryDirectory
    try:
        return ase_read(str(path), index=":", format="vasp-xml"), []
    except Exception:
        text = path.read_text(encoding="latin-1")
    parts = re.split(r"(?=<calculation>)", text)
    whole = [p[:p.index("</calculation>") + 14] for p in parts[1:] if "</calculation>" in p and "<structure" in p and "<energy>" in p]
    head = parts[0]
    if "</atominfo>" not in head:
        raise ValueError("o arquivo termina antes da lista de átomos")
    if not whole:
        import xml.etree.ElementTree as ET

        from ase import Atoms
        block = re.search(r"<structure[^>]*>.*?</structure>", head, re.S)
        if block is None:
            raise ValueError("o arquivo termina antes da primeira estrutura")
        el = ET.fromstring(block.group())
        table = lambda name: [[float(v) for v in r.text.split()] for r in el.find(f".//varray[@name='{name}']")]
        info = ET.fromstring(re.search(r"<atominfo>.*?</atominfo>", head, re.S).group())
        names = [r.find("c").text.strip() for r in info.find("array[@name='atoms']/set")]
        return [Atoms(["X" if q == "r" else q for q in names], scaled_positions=table("positions"), cell=table("basis"), pbc=True)], ["O cálculo não completou nenhum passo iônico: a geometria é a inicial."]
    with TemporaryDirectory(prefix="lqcviw-") as d:
        fixed = Path(d) / "vasprun.xml"
        fixed.write_text(head + "".join(whole) + "</modeling>\n", encoding="latin-1")
        images = ase_read(str(fixed), index=":", format="vasp-xml")
    out = len(parts) - 1 - len(whole)
    return images, [f"{out} passo(s) sem estrutura ou energia completas foram ignorados."] if out else []


def _outcar_start(path):
    """Geometria inicial de um OUTCAR que parou antes do primeiro passo iônico completo."""
    from ase import Atoms
    L = read_lines(path)
    kinds = [m[1] for ln in L if (m := re.search(r"VRHFIN\s*=\s*([A-Za-z]+)\s*:", ln))]
    counts = next((ln.split("=")[1].split() for ln in L if "ions per type =" in ln), [])
    box = next((i for i, ln in enumerate(L) if "direct lattice vectors" in ln), None)
    at = next((i for i, ln in enumerate(L) if "position of ions in cartesian coordinates" in ln), None)
    if not kinds or len(kinds) < len(counts) or not counts or box is None or at is None:
        raise ValueError("o cálculo parou antes de escrever a geometria")
    names = [k for k, n in zip(kinds, counts) for _ in range(int(n))]
    x = [[float(v) for v in ln.split()[:3]] for ln in L[at + 1:at + 1 + len(names)]]
    cell = [[float(v) for v in re.findall(r"-?\d+\.\d+", ln)[:3]] for ln in L[box + 1:box + 4]]
    return [Atoms(names, positions=x, cell=cell, pbc=True)], ["O cálculo não completou nenhum passo iônico: a geometria é a inicial."]


def read_ase(fmt, title, program):
    """Leitores do ASE para formatos periódicos. Energias (eV) convertidas para Eh."""
    def reader(path, progress):
        try:
            from ase.io import read as ase_read
        except ImportError as exc:
            raise ValueError("este formato requer o pacote ASE") from exc
        lost = []
        if fmt == "vasp-xml":
            images, lost = _vasprun_images(path, ase_read)
        elif fmt == "vasp-out":
            try:
                images = ase_read(str(path), index=":", format=fmt)
            except Exception:           # nenhum passo iônico completo
                images = []
            if not images:
                images, lost = _outcar_start(path)
        else:
            images = ase_read(str(path), index=":", format=fmt)
        images = images if isinstance(images, list) else [images]
        frames = []
        for a in images:
            e = None
            if a.calc is not None:
                e = a.calc.results.get("energy")
            frames.append(Frame(a.numbers, a.positions, np.array(a.cell) if a.cell.rank == 3 else None, tuple(bool(v) for v in a.pbc),
                                None if e is None else e / HARTREE_EV))
            g = None if a.calc is None else a.calc.results.get("forces")
            if g is not None and np.shape(g) == a.positions.shape:
                frames[-1].gradient = -np.asarray(g) / HARTREE_EV * BOHR
        if not frames:
            raise ValueError("nenhuma estrutura encontrada")
        doc = _doc(path, title, frames, program)
        c = doc.calculations[0]
        c.warnings += lost
        if frames[-1].energy is not None:
            c.add("Energia eletrônica", frames[-1].energy, "Eh", note="convertida de eV")
        from .periodic import enrich
        return enrich(doc, path)
    return reader
