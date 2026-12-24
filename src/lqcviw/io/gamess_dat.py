"""Arquivo .dat (PUNCH) do GAMESS e do Firefly: geometrias, energias, gradiente, Hessiana, modos normais e bloco WFN."""
import re

import numpy as np

from ..core.model import OK, Calculation, Document, Frame, Path_, ReadError
from ..science.vibrations import ir_intensities, modes_from_hessian
from . import aim
from .inputs import expand, group_operations
from .text import num, read_lines

_ATOM = re.compile(r"\s?(\S.{0,9}?)\s+(\d+\.\d*)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
DEBYE_PER_A = 4.80320471        # e·Å em debye; $DIPDR está em debye/Å
_REAL = re.compile(r"[+-]?\d*\.\d+(?:[EeDd][+-]?\d+)?")


def looks_like(h, p):
    return bool(re.match(r"\s*\$DATA\s*\n", h) and re.search(r"^\s\$END", h, re.M) and not re.search(r"^\s*\$CONTRL\b", h, re.M | re.I)
                or re.search(r"^--- (CLOSED|OPEN) SHELL ORBITALS --- GENERATED AT", h, re.M))


def _atoms(L):
    z, x = [], []
    for ln in L:
        m = _ATOM.match(ln)
        if m:
            z.append(int(round(float(m[2]))))
            x.append([float(m[k]) for k in (3, 4, 5)])
    return z, np.array(x).reshape(-1, 3)


def _block(L, k):
    """Linhas depois de ``k`` até o $END."""
    e = next((i for i in range(k + 1, len(L)) if L[i].strip().upper() == "$END"), len(L))
    return L[k + 1:e], e


def _packed(L, n, width=15):
    """Matriz gravada em linhas '2 colunas de linha, 3 de continuação, 5 valores de 15'."""
    out, cur = [], []
    for ln in L:
        if not ln[:5].strip().replace(" ", "").isdigit():
            continue
        cur += [num(ln[k:k + width]) for k in range(5, len(ln.rstrip()), width)]
        if len(cur) >= n:
            out.append(cur[:n])
            cur = []
    return np.array(out, float) if out and not cur else None


def read(path, progress):
    L = read_lines(path)
    k = next((i for i, ln in enumerate(L) if ln.strip().upper() == "$DATA"), None)
    if k is None:
        raise ReadError("este .dat do GAMESS não traz o grupo $DATA com a geometria; abra a saída (.log)")
    data, end = _block(L, k)
    group = data[1].split() if len(data) > 1 else ["C1"]
    z, x = _atoms(data[2:])
    ops = group_operations(group[0], group[1] if len(group) > 1 else 1)
    whole = lambda c: expand(z, c, ops) if len(ops) > 1 else (np.array(z), np.array(c))
    if not z:
        raise ReadError("o grupo $DATA deste .dat não traz átomos")
    c = Calculation(data[0].strip() or "GAMESS", "ponto único", line=k + 1, status=OK)
    frames = [Frame(*whole(x), label="Geometria", line=k + 1)]
    steps, bader, hess, dipole, i, core, post = [], None, None, None, end, None, None
    while i < len(L):
        ln = L[i]
        if "DATA FROM NSERCH=" in ln:
            a, b = _atoms(L[i + 1:i + 5 + len(z)])
            if a == z:
                steps.append(Frame(*whole(b), label=f"Ciclo {ln.split('=')[1].split()[0]}", line=i + 1))
        elif m := re.match(r"\s*E\(([^)]+)\)=\s*(-?\d+\.\d+)", ln):
            f = steps[-1] if steps else frames[0]
            if m[1] in ("MP2", "CCD", "CCSD", "CCSD(T)"):
                post = m[1], float(m[2])
            elif f.energy is None or m[1] == c.method:         # há versões que gravam 0,0
                f.energy, c.method = float(m[2]) or None, m[1]
        elif m := re.search(r"\bE\((MP2|CCSD\(T\)|CCSD|CCD)\)=\s*(-?\d+\.\d+)", ln):
            post = m[1], float(m[2])
        elif ln.strip().upper() == "$ECP":
            q, i = _block(L, i)
            core = [int(m[1] or 0) for t in q if (m := re.match(r"\s*\S+\s+(?:GEN\s+(\d+)\s+\d+|NONE)\s*$", t))]
        elif ln.strip().upper() == "$GRAD":
            g, i = _block(L, i)
            v = [[num(t) for t in _REAL.findall(q)[-3:]] for q in g[1:]]
            f = steps[-1] if steps else frames[0]
            if len(v) == len(f.numbers) and all(len(q) == 3 for q in v):
                f.gradient = np.array(v)
        elif ln.strip().upper() == "$HESS":
            h, i = _block(L, i)
            hess = _packed(h[1:], 3 * len(frames[0].numbers))
        elif ln.strip().upper() == "$DIPDR":
            d, i = _block(L, i)
            v = [num(t) for q in d for t in _REAL.findall(q)]
            dipole = np.array(v).reshape(-1, 3) if len(v) == 9 * len(frames[0].numbers) else None
        elif "TOP OF INPUT FILE FOR BADER" in ln:
            e = next((q for q in range(i, len(L)) if "END OF INPUT FILE FOR BADER" in L[q]), len(L))
            bader, i = L[i + 1:e], e
        i += 1
    progress(0.6)
    if len(steps) > 1 or steps and np.abs(steps[0].coords - frames[0].coords).max() > 1e-5:
        frames = steps
        c.kind, c.path = "otimização", Path_("opt", steps, None, "Ciclo", None)
    elif steps:
        frames = steps
    c.frames = frames
    last = frames[-1]
    if bader and any("MOL ORBITALS" in q for q in bader) and not any(" 0 PRIMITIVES" in q for q in bader):
        try:
            w = aim.parse_wfn(bader, path, lambda v: None, np.array(core) if core else None).calculations[0]
            c.orbitals, c.wavefunction, c.warnings = w.orbitals, w.wavefunction, w.warnings
            c.charge, c.multiplicity = w.charge, w.multiplicity
            f = w.frames[0]
            order = _order(f, last)
            if order is None:
                c.orbitals = c.wavefunction = c.charge = None
                c.warnings = ["O bloco WFN deste arquivo é de outra geometria e não foi usado."]
            else:                   # átomos equivalentes por simetria podem vir trocados; todas as geometrias passam à ordem dos orbitais
                for q in frames:
                    q.numbers, q.coords = q.numbers[order], q.coords[order]
                    q.gradient = None if q.gradient is None else q.gradient[order]
                if c.charge is not None and abs(c.charge) > 8:
                    c.charge = None
                    c.warnings.append("Os orbitais têm bem menos elétrons que a soma dos números atômicos: o cálculo usou pseudopotenciais, que este .dat não descreve. "
                                      "O potencial eletrostático e as cargas saem errados; use a saída (.log) para eles.")
        except (ValueError, IndexError, StopIteration, AttributeError) as exc:
            c.warnings.append(f"O bloco WFN deste arquivo não foi usado: {exc}.")
    if c.wavefunction is None:
        c.warnings.append("O .dat traz os orbitais sem energias nem rótulos. Para vê-los em 3D, abra a saída (.log) do mesmo cálculo ou rode com AIMPAC=.TRUE.")
    if hess is not None and len(hess) == 3 * len(last.numbers) and np.abs(hess - hess.T).max() < 1e-3 and _matches(hess, last):
        c.modes = modes_from_hessian(hess, Frame(last.numbers, last.coords))
        c.modes.frame = last
        if dipole is not None:
            c.modes.ir = ir_intensities(c.modes, dipole / DEBYE_PER_A)
        c.kind = "otimização + frequências" if c.path else "frequências"
    elif hess is not None:
        c.warnings.append("A Hessiana deste arquivo não corresponde à geometria final e não foi usada; as frequências estão na saída (.log).")
    if post:
        c.add("Energia SCF", last.energy, "Eh")
        c.method, last.energy = post
    if last.energy is not None:
        c.add("Energia eletrônica", last.energy, "Eh")
    return Document(path, "GAMESS", format=".dat do GAMESS", calculations=[c])


def _matches(hess, frame):
    """A Hessiana só é invariante a translações e rotações quando os átomos estão completos e na mesma ordem."""
    n = len(frame.numbers)
    x = frame.coords - frame.coords.mean(axis=0)
    move = [np.tile(e, (n, 1)) for e in np.eye(3)] + [np.cross(e, x) / max(1.0, np.abs(x).max()) for e in np.eye(3)]
    return max(np.abs(hess @ m.ravel()).max() for m in move) < 1e-2


def _order(a, b):
    """Índices dos átomos de ``b`` na ordem de ``a``, ou None se as geometrias diferem."""
    if len(a.numbers) != len(b.numbers):
        return None
    d = np.linalg.norm(a.coords[:, None] - b.coords[None], axis=-1) + 10.0 * (a.numbers[:, None] != b.numbers[None])
    order = d.argmin(axis=1)
    return order if d.min(axis=1).max() < 1e-3 and len(set(order.tolist())) == len(order) else None
