"""Pasta de cálculo do Turbomole: control, coord, basis, mos/alpha/beta, energy, gradient, exspectrum, hessian e vibspectrum.

O Turbomole divide o cálculo em arquivos pequenos. Abrir qualquer um deles lê a pasta inteira.
"""
import re
from pathlib import Path

import numpy as np

from ..core.elements import atomic_number
from ..core.model import OK, UNKNOWN, Calculation, Document, Frame, Modes, Orbitals, Path_, ReadError, Transitions
from ..core.units import BOHR, HARTREE_CM
from ..science.wavefunction import Shell
from .text import num, read_lines
from .wfn import select_convention

_START = r"\$(title|symmetry|coord|basis|scfmo|uhfmo_alpha|uhfmo_beta|energy|grad|atoms|operating system|last step|cosmo)\b"
_FLOAT = re.compile(r"[+-]?\d*\.\d+(?:[EeDd][+-]?\d+)?")
# Ordem do programa: d0, d1a (xz), d1b (yz), d2a (xy), d2b (x²−y²); f0, f1a, f1b, f2a (xyz), f2b, f3a, f3b. Valores de m.
_ORDER = {0: [0], 1: [1, -1, 0], 2: [0, 1, -1, -2, 2], 3: [0, 1, -1, -2, 2, 3, -3]}


def looks_like(h, p):
    s = h.lstrip()
    if not re.match(_START, s) or re.search(r"(?im)^\s*\$(contrl|data|rem|molecule)\b", h):
        return False
    if re.match(r"\$(coord|energy|grad)\b", s) and "file=" not in s[:200]:       # o xTB grava arquivos iguais: só valem com o cálculo do Turbomole em volta
        return p.with_name("control").is_file() and (p.name != "coord" or any(p.with_name(n).is_file() for n in ("mos", "alpha")))
    return True


def _groups(path):
    """Grupos de dados $nome → linhas (a primeira é a do nome)."""
    out, cur = {}, None
    for ln in read_lines(path):
        if ln.startswith("$"):
            name = re.match(r"\$(\S+)", ln)
            cur = out.setdefault(name[1].lower() if name else "", [])
            cur.append(ln)
        elif cur is not None and not ln.lstrip().startswith("#"):
            cur.append(ln)
    return out


def _find(folder, control, name, default):
    """Linhas do grupo ``name``: no control ou no arquivo que ele indica."""
    g = control.get(name)
    if g is not None:
        m = re.search(r"file=(\S+)", g[0])
        if not m:
            return g
        default = m[1]
    p = folder / Path(default).name         # só arquivos da própria pasta
    return _groups(p).get(name) if p.is_file() else None


def _atoms(L):
    z, xyz = [], []
    scale = 1.0 if "angs" in L[0] else BOHR
    for ln in L[1:]:
        f = ln.split()
        if len(f) < 4 or num(f[0]) is None:
            continue
        z.append(atomic_number(f[3]))
        xyz.append([num(v) * scale for v in f[:3]])
    return np.array(z), np.array(xyz)


def _ranges(t):
    out = []
    for p in t.replace(" ", "").split(","):
        if p:
            a, _, b = p.partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def _basis_names(control, n):
    """Nome da base de cada átomo, do grupo $atoms."""
    names, cur = [None] * n, []
    for ln in control.get("atoms", [])[1:]:
        ln = ln.rstrip().rstrip("\\").rstrip()
        m = re.match(r"([a-z]{1,2})\s+([\d,\-]+)", ln)
        if m:
            cur = _ranges(m[2])
        m = re.search(r"\bbasis\s*=\s*(\S+(?:\s+\S+)*)", ln)
        if m:
            for i in cur:
                if i <= n:
                    names[i - 1] = " ".join(m[1].split()).lower()
    return names


def _basis_sets(L):
    """{nome: [(l, expoentes, coeficientes)]}."""
    out, cur, k = {}, None, 1
    while k < len(L):
        f = L[k].split()
        k += 1
        if len(f) == 2 and f[0].isdigit() and f[1].lower() in "spdfghi" and cur is not None:
            rows = [[num(v) for v in _FLOAT.findall(L[k + i])] for i in range(int(f[0]))]
            k += int(f[0])
            cur.append(("spdfghi".index(f[1].lower()), np.array([r[0] for r in rows]), np.array([r[1] for r in rows])))
        elif len(f) >= 2 and re.fullmatch(r"[A-Za-z]{1,2}", f[0]):
            cur = out.setdefault(" ".join(f).lower(), [])
    return out


def _orbitals(L):
    """[(energia, simetria, número de funções, coeficientes)]."""
    out = []
    m = re.search(r"format\(\d+[a-z](\d+)\.\d+\)", L[0])
    w = int(m[1]) if m else 20              # campos de largura fixa, que podem vir colados
    for ln in L[1:]:
        m = re.match(r"\s*\d+\s+(\S+)\s+eigenvalue\s*=\s*(\S+)\s+nsaos\s*=\s*(\d+)", ln)
        if m:
            out.append((num(m[2]), m[1], int(m[3]), []))
        elif out:
            out[-1][3].extend(num(ln[k:k + w]) for k in range(0, len(ln.rstrip()), w))
    return out


def _occupation(control, name, mos):
    """Ocupação de cada orbital, pelas camadas do control."""
    count, occ = {}, np.zeros(len(mos))
    want = {}
    for ln in (control.get(name) or [])[1:]:
        m = re.match(r"\s*(\S+)\s+([\d,\-]+)\s*\(\s*([\d./]+)\s*\)", ln)
        if m:
            a, _, b = m[3].partition("/")
            for i in _ranges(m[2]):
                want[m[1], i] = float(a) / float(b or 1)       # há versões que repetem a linha
    for k, (_, sym, _, _) in enumerate(mos):
        count[sym] = count.get(sym, 0) + 1
        occ[k] = want.get((sym, count[sym]), 0.0)
    return occ if occ.any() else None


def _wavefunction(z, xyz, control, basis, mos, occ, source):
    names, sets = _basis_names(control, len(z)), _basis_sets(basis)
    shells = []
    for a, n in enumerate(names):
        if n not in sets:
            raise ReadError(f"a base do átomo {a + 1} não está no arquivo basis")
        shells += [Shell(a, l, e.copy(), c.copy(), True) for l, e, c in sorted(sets[n], key=lambda q: q[0])]        # nos orbitais, as camadas vêm por momento angular
    if any(s.l > 3 for s in shells):
        raise ReadError("a base tem funções g ou superiores, cuja ordem no arquivo de orbitais ainda não foi conferida; use o tm2molden")
    nbf = sum(s.size for s in shells)
    if any(q[2] != nbf for m in mos for q in m):
        raise ReadError("os orbitais estão em funções adaptadas à simetria; converta com o tm2molden ou repita em $symmetry c1")
    if any(len(q[3]) != nbf for m in mos for q in m):
        raise ReadError("arquivo de orbitais incompleto")
    cols, sign, off = [], [], 0
    for s in shells:
        cols += [off + (i if s.l == 1 else m + s.l) for i, m in enumerate(_ORDER[s.l])]
        sign += [-1.0 if s.l == 3 and m == -3 else 1.0 for m in _ORDER[s.l]]
        off += s.size
    cs = []
    for m in mos:
        c = np.zeros((len(m), nbf))
        c[:, cols] = np.array([q[3] for q in m]) * sign
        cs.append(c)
    ecp = None
    if "ecp" in " ".join(control.get("atoms", [])):
        raise ReadError("a base usa pseudopotenciais; converta com o tm2molden")
    return select_convention(z, xyz, shells, cs, [np.array([q[0] for q in m]) for m in mos], occ, source, ecp)


def _cycles(L, z):
    """Geometrias, energias e gradientes do arquivo gradient."""
    frames, n, k = [], len(z), 1
    while k < len(L):
        m = re.search(r"cycle\s*=\s*(\d+).*?energy\s*=\s*(\S+)", L[k])
        if m and k + 2 * n < len(L):
            x = [[num(v) for v in L[k + 1 + i].split()[:3]] for i in range(n)]
            g = [[num(v) for v in _FLOAT.findall(L[k + 1 + n + i])[:3]] for i in range(n)]
            frames.append(Frame(z, np.array(x) * BOHR, energy=num(m[2]), label=f"Ciclo {m[1]}", line=k + 1, gradient=np.array(g) if all(len(q) == 3 for q in g) else None))
            k += 2 * n
        k += 1
    return frames


def read(path, progress):
    folder = path.parent
    ctl = path if path.name == "control" else folder / "control"
    control = _groups(ctl) if ctl.is_file() else {}
    own = _groups(path)
    for k, v in own.items():
        control.setdefault(k, v)
    coord = _find(folder, control, "coord", "coord")
    if not coord:
        raise ReadError("falta o arquivo coord na mesma pasta: ele traz a geometria deste cálculo do Turbomole")
    z, xyz = _atoms(coord)
    if not len(z):
        raise ReadError("o arquivo coord não traz átomos")
    c = Calculation("Pasta do Turbomole", "ponto único", line=1, frames=[Frame(z, xyz, label="Geometria")], status=OK if (folder / "GEO_OPT_CONVERGED").is_file() else UNKNOWN)
    doc = Document(path, "Turbomole", format="Pasta do Turbomole", calculations=[c])
    dft = " ".join(control.get("dft", []))
    f = re.search(r"functional\s+(\S+)", dft)
    c.method = f[1] if f else "HF"
    names = {n.partition(" ")[2] for n in _basis_names(control, len(z)) if n}
    c.basis = names.pop() if len(names) == 1 else None
    progress(0.2)

    energy = _find(folder, control, "energy", "energy")
    if energy:
        rows = [[num(v) for v in ln.split()] for ln in energy[1:] if ln.split() and ln.split()[0].isdigit()]
        cols = energy[0].split()[1:]
        if rows and rows[-1][1] is not None:
            e, last = rows[-1][1], rows[-1]
            extra = [k for k in range(4, len(last)) if last[k] is not None]
            if extra and len(cols) > 3:         # colunas de correlação depois de SCF, SCFKIN e SCFPOT
                c.add("Energia SCF", e, "Eh")
                c.method = cols[3]
                e += last[extra[0]]
            c.add("Energia eletrônica", e, "Eh")
            c.frames[-1].energy = e
    grad = _find(folder, control, "grad", "gradient")
    if grad:
        cyc = _cycles(grad, z)
        if len(cyc) > 1:
            if np.abs(cyc[-1].coords - xyz).max() > 1e-4:
                cyc.append(c.frames[0])
            else:
                c.frames[0].energy = c.frames[0].energy if c.frames[0].energy is not None else cyc[-1].energy
                cyc[-1] = Frame(z, xyz, energy=c.frames[0].energy, label=cyc[-1].label, gradient=cyc[-1].gradient)
            c.frames, c.kind = cyc, "otimização"
            c.path = Path_("opt", cyc, None, "Ciclo", None)
            if (folder / "GEO_OPT_CONVERGED").is_file():
                c.add("Otimização", "convergida")
            elif (folder / "GEO_OPT_FAILED").is_file():
                c.add("Otimização", "não convergida")
    progress(0.4)

    mos, occ = [], []
    for name, file, shells in (("scfmo", "mos", "closed"), ("uhfmo_alpha", "alpha", "alpha"), ("uhfmo_beta", "beta", "beta")):
        if name == "scfmo" and "uhfmo_alpha" in control:
            continue
        g = _find(folder, control, name, file)
        if g and (m := _orbitals(g)):
            mos.append(m)
            occ.append(_occupation(control, shells, m))
    if mos and all(o is not None for o in occ) and "open" not in control:
        order = [np.argsort([q[0] for q in m], kind="stable") for m in mos]
        mos, occ = [[m[i] for i in o] for m, o in zip(mos, order)], [q[o] for q, o in zip(occ, order)]
        en = [np.array([q[0] for q in m]) for m in mos]
        c.orbitals = Orbitals(en[0], occ[0], en[1] if len(mos) > 1 else None, occ[1] if len(mos) > 1 else None,
                              sym_alpha=[q[1] for q in mos[0]], sym_beta=[q[1] for q in mos[1]] if len(mos) > 1 else None)
        n = float(sum(o.sum() for o in occ))
        if "ecp" not in " ".join(control.get("atoms", [])):
            c.charge = int(round(z.sum() - n))
        c.multiplicity = int(round(abs(occ[0].sum() - occ[1].sum()))) + 1 if len(occ) > 1 else 1
        basis = _find(folder, control, "basis", "basis")
        try:
            if not basis:
                raise ReadError("falta o arquivo basis")
            c.wavefunction = _wavefunction(z, xyz, control, basis, mos, occ, str(path))
            c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
        except ReadError as exc:
            c.warnings.append(f"Os orbitais 3D não estão disponíveis: {exc}.")
    elif mos:
        c.warnings.append("As ocupações dos orbitais não foram identificadas no control; os orbitais não foram usados.")
    progress(0.8)

    p = folder / "exspectrum"
    if p.is_file():
        rows = [ln.split() for ln in read_lines(p) if re.match(r"\s*\d+\s+\S+\s+-?\d+\.\d+", ln)]
        if rows:
            c.transitions = Transitions(np.array([num(r[2]) for r in rows]) * HARTREE_CM, np.array([num(r[7]) if len(r) > 7 else num(r[-1]) for r in rows]), None, [f"{r[0]}{r[1]}" for r in rows])
            c.kind = "estados excitados" if c.kind == "ponto único" else c.kind
    _vibrations(folder, c, z, xyz)
    return doc


def _vibrations(folder, c, z, xyz):
    """vibspectrum com vib_normal_modes, quando existem; senão, a Hessiana."""
    from ..science.vibrations import ir_intensities, modes_from_hessian
    n = 3 * len(z)
    spec, normal = folder / "vibspectrum", folder / "vib_normal_modes"
    if spec.is_file():
        rows = [ln for ln in read_lines(spec) if re.match(r"\s*\d+\s", ln)]
        freq, ir = [], []
        for ln in rows:
            v = [num(t) for t in _FLOAT.findall(ln[4:])]
            if v:
                freq.append(v[0])
                ir.append(v[1] if len(v) > 1 else 0.0)
        vec = None
        if normal.is_file():
            v = [float(t) for ln in read_lines(normal) if not ln.startswith("$") for t in _FLOAT.findall(ln)]
            if len(v) == n * n and len(freq) == n:
                vec = np.array(v).reshape(n, n).T.reshape(n, -1, 3)
        keep = np.abs(np.array(freq)) > 1e-3
        if keep.any():
            if vec is not None:
                vec = vec[keep]
                vec = vec / np.linalg.norm(vec.reshape(len(vec), -1), axis=1)[:, None, None]
            c.modes = Modes(np.array(freq)[keep], vec, np.array(ir)[keep], None, None, None, c.frames[-1], origin="vibspectrum")
    elif (folder / "hessian").is_file():
        L = read_lines(folder / "hessian")
        v = [float(t) for ln in L if not ln.startswith(("$", "level")) for t in _FLOAT.findall(ln)]
        a = len(z)
        if len(v) == n * n:
            h = np.array(v).reshape(n, n)
        elif len(v) == 9 * a * (a + 1) // 2:            # blocos 3×3 do triângulo inferior
            h, k = np.zeros((n, n)), 0
            for i in range(a):
                for j in range(i + 1):
                    b = np.array(v[k:k + 9]).reshape(3, 3)
                    h[3 * i:3 * i + 3, 3 * j:3 * j + 3] = b
                    h[3 * j:3 * j + 3, 3 * i:3 * i + 3] = b.T if i != j else b
                    k += 9
        else:
            return
        if np.abs(h - h.T).max() > 1e-3:
            return
        c.modes = modes_from_hessian(h, Frame(z, xyz))
        c.modes.frame = c.frames[-1]
        d = folder / "ddip"
        if d.is_file():
            v = [float(t) for ln in read_lines(d) if not ln.startswith(("$", "level")) for t in _FLOAT.findall(ln)]
            if len(v) >= 3 * n:
                c.modes.ir = ir_intensities(c.modes, np.array(v[:3 * n]).reshape(-1, 3, 3).transpose(0, 2, 1).reshape(n, 3))
    if c.modes is not None:
        c.kind = "otimização + frequências" if c.path else "frequências"
