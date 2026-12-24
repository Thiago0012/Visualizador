"""Leitores de função de onda: Molden e Gaussian/Q-Chem FCHK.

As convenções de fase e normalização diferem entre programas. O leitor testa as convenções conhecidas e só aceita
aquela em que C S Cᵀ = 1 dentro da tolerância; caso contrário, os orbitais são recusados.
"""
import re

import numpy as np

from ..core.elements import atomic_number
from ..core.model import OK, Calculation, Document, Frame, Modes, Orbitals, Property, ReadError
from ..core.units import BOHR, sci
from ..science.wavefunction import Shell, Wavefunction, cartesian_powers, radial_norm
from .text import num, read_lines

_L = "spdfghi"

# Ordem dos arquivos → ordem canônica
_CART = {2: "xx yy zz xy xz yz", 3: "xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz",
         4: "xxxx yyyy zzzz xxxy xxxz yyyx yyyz zzzx zzzy xxyy xxzz yyzz xxyz yyxz zzxy"}


def _pow(t):
    return t.count("x"), t.count("y"), t.count("z")


def pure_order(l):
    """0, +1, −1, +2, −2… (Molden e FCHK) → índices canônicos m+l."""
    if l < 2:
        return list(range(2 * l + 1))
    return [l] + [k for m in range(1, l + 1) for k in (l + m, l - m)]


def cart_order(l, program):
    canon = {p: k for k, p in enumerate(cartesian_powers(l))}
    if l < 2:
        return list(range(len(canon)))
    if l < 4 or (l == 4 and program == "molden"):
        return [canon[_pow(t)] for t in _CART[l].split()]
    return list(range(len(canon)))[::-1]        # FCHK, l ≥ 4: ordem lexical inversa


def _reorder(c, shells, program):
    """Colunas na ordem do arquivo → ordem canônica."""
    out, off = np.zeros_like(c), 0
    for s in shells:
        idx = pure_order(s.l) if s.pure else cart_order(s.l, program)
        out[:, off + np.array(idx)] = c[:, off:off + s.size]
        off += s.size
    return out


def _orca_signs(shells):
    """O orca_2mkl inverte a fase de f(±3), g(±3, ±4) e superiores."""
    v = []
    for s in shells:
        v += [-1.0 if s.pure and s.l > 2 and abs(m) in ((3, 4, 7, 8)) else 1.0 for m in range(-s.l, s.l + 1)] if s.pure else [1.0] * s.size
    return np.array(v)


def select_convention(z, xyz, shells, coefs, energies, occ, source, ecp=None, prefer=()):
    """Escolhe a convenção que torna os orbitais ortonormais."""
    def variant(raw_primitives, signs, cart_scale):
        sh = [Shell(s.atom, s.l, s.exps, s.coefs / radial_norm(s.exps, s.l) if raw_primitives else s.coefs.copy(), s.pure) for s in shells]
        cs = [c * _orca_signs(shells) if signs else c.copy() for c in coefs]
        if cart_scale is not None:
            cs = [c * cart_scale for c in cs]
        return Wavefunction(z, xyz, sh, cs, energies, occ, source, ecp)
    # Cartesianas normalizadas só para x^l (ex.: d_xy com norma de d_xx).
    scale = None
    if any(not s.pure and s.l > 1 for s in shells):
        from ..science.wavefunction import _df
        scale = np.concatenate([[np.sqrt(_df(2 * i - 1) * _df(2 * j - 1) * _df(2 * k - 1) / _df(2 * s.l - 1)) for i, j, k in cartesian_powers(s.l)]
                                if not s.pure else np.ones(s.size) for s in shells])
    tried = []
    options = [("padrão", False, False, None), ("ORCA (fases f/g)", False, True, None), ("primitivas não normalizadas", True, False, None),
               ("ORCA (primitivas e fases)", True, True, None)]
    if scale is not None:
        options += [("cartesianas x^l", False, False, 1 / scale), ("cartesianas x^l inversa", False, False, scale)]
    best = None
    for name, raw, signs, sc in options:
        w = variant(raw, signs, sc)
        err = w.orthonormality()
        tried.append((err, name))
        if best is None or err < best[0]:
            best = (err, name, w)
        if err < 1e-4:
            break
    err, name, w = best
    if err > 5e-3:
        raise ReadError(f"orbitais não ortonormais em nenhuma convenção conhecida (melhor desvio {err:.1e}); "
                        "os coeficientes não foram usados")
    w.convention = f"{name}; desvio máximo de ortonormalidade {sci(err)}"
    return w


def read_molden(path, progress):
    L = read_lines(path)
    sec = {}
    for i, ln in enumerate(L):
        m = re.match(r"\s*\[([^\]]+)\](.*)", ln)
        if m:
            sec.setdefault(m.group(1).strip().upper(), (i, m.group(2).strip()))
    if "ATOMS" not in sec and "FR-COORD" not in sec and "GEOMETRIES" not in sec:
        raise ValueError("Molden sem geometria")
    c = Calculation("Molden", "função de onda", line=1, status=OK)
    doc = Document(path, "", format="Molden", calculations=[c])
    head = "\n".join(L[:12]).lower()
    doc.program = "ORCA" if "orca" in head else "PySCF" if "pyscf" in head else "Psi4" if "psi4" in head else "xTB" if "xtb" in head else ""
    z = xyz = ecp = None
    if "ATOMS" in sec:
        i, unit = sec["ATOMS"]
        rows = []
        for ln in L[i + 1:]:
            f = ln.split()
            if len(f) < 6 or ln.strip().startswith("["):
                break
            rows.append(f)
        scale = BOHR if "AU" in unit.upper() else 1.0
        xyz = np.array([[float(v) for v in r[3:6]] for r in rows]) * scale
        z = np.array([atomic_number(re.sub(r"[\d_].*", "", r[0]) or r[2]) for r in rows])
        listed = np.array([int(r[2]) for r in rows])
        if not np.array_equal(listed, z):
            ecp = listed                    # convenção usual com pseudopotencial: carga efetiva na 3ª coluna
    elif "FR-COORD" in sec:
        rows = []
        for ln in L[sec["FR-COORD"][0] + 1:]:
            f = ln.split()
            if len(f) != 4:
                break
            rows.append(f)
        z, xyz = np.array([atomic_number(r[0]) for r in rows]), np.array([[float(v) for v in r[1:]] for r in rows]) * BOHR
    if z is not None:
        c.frames = [Frame(z, xyz, label="Geometria", line=1)]
    if "CORE" in sec and z is not None:
        ecp = z.copy()
        for ln in L[sec["CORE"][0] + 1:]:
            m = re.match(r"\s*(\d+)\s*:\s*(\d+)", ln)
            if not m:
                break
            ecp[int(m.group(1)) - 1] -= int(m.group(2))
    progress(0.3)
    if "GTO" in sec and "MO" in sec:
        flags = set(sec)
        pure = {0: True, 1: True, 2: "5D" in flags or "5D7F" in flags or "5D10F" in flags, 3: "5D" in flags or "5D7F" in flags or "7F" in flags,
                4: "9G" in flags, 5: "11H" in flags, 6: "13I" in flags}
        shells = _molden_basis(L, sec["GTO"][0] + 1, pure)
        orb = _molden_mo(L, sec["MO"][0] + 1, sum(s.size for s in shells))
        coefs, en, occ, sym = [], [], [], []
        for sp in ("alpha", "beta"):
            items = [o for o in orb if o[0] == sp]
            if items:
                order = np.argsort([o[1] for o in items], kind="stable")
                items = [items[k] for k in order]
                coefs.append(_reorder(np.array([o[3] for o in items]), shells, "molden"))
                en.append(np.array([o[1] for o in items]))
                occ.append(np.array([o[2] for o in items]))
                sym.append([o[4] for o in items])
        progress(0.6)
        c.orbitals = Orbitals(en[0], occ[0], en[1] if len(en) > 1 else None, occ[1] if len(occ) > 1 else None,
                              sec["MO"][0] + 1, sym[0], sym[1] if len(sym) > 1 else None)
        try:
            c.wavefunction = select_convention(z, xyz, shells, coefs, en, occ, str(path), ecp)
            c.wavefunction.symmetries = sym
            c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
        except ReadError as exc:
            c.warnings.append(str(exc))
        n = sum(o.sum() for o in occ)
        c.add("Número de elétrons (ocupações)", float(n))
        q = float((ecp if ecp is not None else z).sum() - n)
        if abs(q - round(q)) < 1e-3:
            c.charge = int(round(q))
        c.add("Funções de base", sum(s.size for s in shells))
    if "FREQ" in sec and "FR-NORM-COORD" in sec and z is not None:
        f = []
        for ln in L[sec["FREQ"][0] + 1:]:
            if not ln.strip() or num(ln.split()[0]) is None:
                break
            f.append(float(ln.split()[0]))
        vec, i = [], sec["FR-NORM-COORD"][0] + 1
        while i < len(L) and L[i].strip().lower().startswith("vibration"):
            vec.append([[float(v) for v in ln.split()] for ln in L[i + 1:i + 1 + len(z)]])
            i += 1 + len(z)
        vec = np.array(vec)
        ir = None
        if "INT" in sec:
            ir = [num(ln.split()[0]) for ln in L[sec["INT"][0] + 1:sec["INT"][0] + 1 + len(f)] if ln.split()]
            ir = np.array(ir, float) if len(ir) == len(f) and None not in ir else None
        if len(vec) == len(f):
            keep = np.flatnonzero(np.abs(f) > 0.05)
            v = vec[keep]
            c.modes = Modes(np.array(f)[keep], v / np.linalg.norm(v.reshape(len(v), -1), axis=1)[:, None, None],
                            None if ir is None else ir[keep], frame=c.frames[0], line=sec["FREQ"][0] + 1)
    c.title = "Função de onda" if c.wavefunction is not None else "Molden"
    return doc


def _molden_basis(L, i, pure):
    shells, atom = [], None
    while i < len(L) and not L[i].strip().startswith("["):
        f = L[i].split()
        if not f:
            atom = None
            i += 1
            continue
        if atom is None and f[0].isdigit():
            atom = int(f[0]) - 1
            i += 1
            continue
        label = f[0].lower()
        if label not in ("sp",) and label not in _L or atom is None:
            break
        n = int(f[1])
        rows = np.array([[num(t) for t in ln.split()] for ln in L[i + 1:i + 1 + n]], float)
        if label == "sp":
            shells += [Shell(atom, 0, rows[:, 0], rows[:, 1]), Shell(atom, 1, rows[:, 0], rows[:, 2])]
        else:
            l = _L.index(label)
            shells.append(Shell(atom, l, rows[:, 0], rows[:, 1], pure.get(l, False)))
        i += 1 + n
    return shells


def _molden_mo(L, i, nbf):
    out, sym, ene, spin, occ, vec, open_ = [], "", None, "alpha", 0.0, None, False

    def flush():
        if vec is not None:
            out.append((spin, ene, occ, vec, sym))
    while i < len(L) and not L[i].strip().startswith("["):
        s = L[i].strip()
        if "=" in s:
            if open_:
                flush()
                vec, open_ = None, False
                sym = ""
            k, v = [t.strip() for t in s.split("=", 1)]
            k = k.lower()
            if k == "sym":
                sym = v
            elif k == "ene":
                ene = num(v)
            elif k == "spin":
                spin = v.lower()
            elif k == "occup":
                occ = num(v)
        elif s:
            if vec is None:
                vec = np.zeros(nbf)
            f = s.split()
            vec[int(f[0]) - 1] = num(f[1])
            open_ = True
        i += 1
    flush()
    return out


# FCHK -----------------------------------------------------------------------------------------------

def _fchk_fields(L, progress):
    out, i = {}, 2
    while i < len(L):
        ln = L[i]
        name, kind = ln[:40].strip(), ln[43:44]
        if ln[47:49] == "N=":
            n = int(ln[49:61])
            per = {"R": 5, "I": 6, "C": 5, "L": 72, "H": 9}[kind]
            rows = (n + per - 1) // per
            if kind in "RI":
                data = " ".join(L[i + 1:i + 1 + rows]).split()
                if len(data) < n:
                    raise ValueError(f"FCHK truncado no campo '{name}'")
                out[name] = (np.array(data, float) if kind == "R" else np.array(data, int), i + 1)
            else:
                out[name] = ("".join(L[i + 1:i + 1 + rows]), i + 1)
            i += 1 + rows
            progress(0.7 * i / len(L))
        else:
            v = ln[49:].strip()
            if kind and v:
                out[name] = (int(v) if kind == "I" else num(v) if kind == "R" else v, i + 1)
            i += 1
    return out


def read_fchk(path, progress):
    L = read_lines(path)
    F = _fchk_fields(L, progress)
    get = lambda k: F[k][0] if k in F else None
    z = get("Atomic numbers").astype(int)
    xyz = get("Current cartesian coordinates").reshape(-1, 3) * BOHR
    level = L[1].split()
    c = Calculation("FCHK", "função de onda", charge=get("Charge"), multiplicity=get("Multiplicity"), line=1, status=OK)
    c.method = level[1] if len(level) > 1 else None
    c.basis = level[2] if len(level) > 2 else None
    c.add("Título", L[0].strip() or None)
    e = get("Total Energy")
    f = Frame(z, xyz, energy=e, label="Geometria", line=F["Current cartesian coordinates"][1])
    c.frames = [f]
    if e is not None:
        c.add("Energia eletrônica", e, "Eh", F["Total Energy"][1])
    g = get("Cartesian Gradient")
    if g is not None and len(g) == 3 * len(z):
        f.gradient = g.reshape(-1, 3)
    d = get("Dipole Moment")
    if d is not None:
        from ..core.units import AU_DEBYE
        c.add("Vetor dipolo", d, "ua", F["Dipole Moment"][1])
        c.add("Momento dipolar", float(np.linalg.norm(d) * AU_DEBYE), "D", F["Dipole Moment"][1], "derivado")
    for key, name in (("Mulliken Charges", "Mulliken"), ("ESP Charges", "ESP"), ("NPA Charges", "NPA"), ("CM5 Charges", "CM5"), ("Hirshfeld Charges", "Hirshfeld")):
        if get(key) is not None and len(get(key)) == len(z):
            c.charges[name] = Property(get(key), "e", F[key][1])
    h = get("Cartesian Force Constants")
    n3 = 3 * len(z)
    if h is not None and len(h) == n3 * (n3 + 1) // 2:
        from ..science.vibrations import ir_intensities, modes_from_hessian, raman_activities
        m = np.zeros((n3, n3))
        m[np.tril_indices(n3)] = h
        m = m + m.T - np.diag(m.diagonal())
        c.add("Hessiana", m, "Eh/bohr²", F["Cartesian Force Constants"][1])
        masses = get("Real atomic weights")
        c.modes = modes_from_hessian(m, f, masses)
        c.modes.line = F["Cartesian Force Constants"][1]
        c.modes.origin = "derivado da Hessiana do FCHK"
        dd, pd = get("Dipole Derivatives"), get("Polarizability Derivatives")
        if c.modes.vectors is not None and dd is not None and len(dd) == 3 * n3 and np.abs(dd).max() > 0:
            c.modes.ir = ir_intensities(c.modes, dd.reshape(n3, 3))
        if c.modes.vectors is not None and pd is not None and len(pd) == 6 * n3 and np.abs(pd).max() > 0:
            t = pd.reshape(n3, 6)[:, [0, 1, 3, 1, 2, 4, 3, 4, 5]].reshape(n3, 3, 3)
            c.modes.raman, c.modes.depolarization = raman_activities(c.modes, t)
    al, be = get("Polarizability"), get("HyperPolarizability")
    if al is not None and len(al) == 6 and np.abs(al).max() > 0:
        from ..science import nlo
        t = al[[0, 1, 3, 1, 2, 4, 3, 4, 5]].reshape(3, 3)
        b = -nlo.unpack(be) if be is not None and len(be) == 10 and np.abs(be).max() > 0 else None
        nlo.describe(c, t, b, get("Dipole Moment"), F["Polarizability"][1], nlo.GAUSSIAN)
    if get("Shell types") is not None and get("Alpha MO coefficients") is not None:
        _fchk_wfn(c, F, get, z, xyz, path)
    doc = Document(path, "Gaussian/Q-Chem", format="FCHK", calculations=[c])
    c.title = "Função de onda" if c.wavefunction is not None else "FCHK"
    progress(1.0)
    return doc


def _fchk_wfn(c, F, get, z, xyz, path):
    types, prim, at = get("Shell types"), get("Number of primitives per shell"), get("Shell to atom map")
    ex, co, sp = get("Primitive exponents"), get("Contraction coefficients"), get("P(S=P) Contraction coefficients")
    shells, k = [], 0
    for t, n, a in zip(types, prim, at):
        e, q = ex[k:k + n], co[k:k + n]
        if t == -1:
            shells += [Shell(a - 1, 0, e, q), Shell(a - 1, 1, e, sp[k:k + n])]
        else:
            shells.append(Shell(a - 1, abs(t), e, q, t < 0 or t < 2))
        k += n
    nbf = sum(s.size for s in shells)
    na, nb = get("Number of alpha electrons"), get("Number of beta electrons")
    coefs, en, occ = [], [], []
    beta = get("Beta MO coefficients") is not None
    for sp_, nel in (("Alpha", na), ("Beta", nb)) if beta else (("Alpha", na),):
        e = get(f"{sp_} Orbital Energies")
        m = get(f"{sp_} MO coefficients").reshape(-1, nbf)
        coefs.append(_reorder(m, shells, "fchk"))
        en.append(e)
        o = np.zeros(len(e))
        o[:nel] = 1.0
        if not beta:
            o[:nb] += 1.0
        occ.append(o)
    c.orbitals = Orbitals(en[0], occ[0], en[1] if beta else None, occ[1] if beta else None, F["Alpha Orbital Energies"][1])
    ecp = get("Nuclear charges")
    try:
        w = select_convention(z, xyz, shells, coefs, en, occ, str(path), ecp)
    except ReadError as exc:
        c.warnings.append(str(exc))
        return
    # Densidade do próprio arquivo (inclui correlação quando disponível).
    dens = next((k for k in ("Total CC Density", "Total MP2 Density", "Total CI Density", "Total SCF Density") if k in F), None)
    if dens:
        def full(v):
            m = np.zeros((nbf, nbf))
            m[np.tril_indices(nbf)] = v
            m = m + m.T - np.diag(m.diagonal())
            m = _reorder(m, shells, "fchk")
            return _reorder(m.T, shells, "fchk")
        w.density_override = {"total": full(get(dens))}
        spin = dens.replace("Total", "Spin")
        if spin in F:
            w.density_override["spin"] = full(get(spin))
        c.add("Densidade", dens, line=F[dens][1])
    c.wavefunction = w
    c.add("Convenção dos orbitais", w.convention, origin="derivado")
    c.add("Funções de base", nbf)


