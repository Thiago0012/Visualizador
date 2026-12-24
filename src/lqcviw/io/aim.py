"""Funções de onda em primitivas: WFN e WFX (AIMAll, Multiwfn, Critic2) e MWFN (Multiwfn), com escrita de WFX e Molden.

No WFN e no WFX cada orbital é uma soma de primitivas cartesianas x^i y^j z^k e^{−αr²} sem normalização. Primitivas iguais do mesmo
centro são somadas e viram camadas cartesianas não contraídas. A ortonormalidade dos orbitais confere a leitura.
Formatos: aim.tkgristmill.com/wfxformat.html; Lu e Chen, ChemRxiv 10.26434/chemrxiv-2021-lt04f (MWFN).
"""
import re

import numpy as np

from ..core.elements import SYMBOLS, atomic_number
from ..core.model import OK, Calculation, Document, Frame, Orbitals, ReadError
from ..core.units import BOHR, sci
from ..science.wavefunction import Shell, Wavefunction, cartesian_powers, radial_norm
from .text import num, read_lines

_S = [(0, 0, 0)]
_P = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
_words = lambda t: [(w.count("x"), w.count("y"), w.count("z")) for w in t.split()]
_D = _words("xx yy zz xy xz yz")
_F = _words("xxx yyy zzz xxy xxz yyz xyy xzz yzz xyz")
_G = _words("xxxx yyyy zzzz xxxy xxxz xyyy yyyz xzzz yzzz xxyy xxzz yyzz xxyz xyyz xyzz")
_H = [(i, j, 5 - i - j) for i in range(6) for j in range(6 - i)]
TYPES = _S + _P + _D + _F + _G + _H                 # tipo 1 é o primeiro da lista
_G_OLD = [(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]            # Gaussian: ordem dos g do WFN
TYPES_OLD = _S + _P + _D + _F + _G_OLD + _H


def _build(z, xyz, centers, types, exps, mos, energies, occ, source, ecp):
    """Wavefunction a partir das primitivas. ``mos``: por spin, (nmo, primitivas)."""
    best = None
    for name, table in (("WFX", TYPES), ("WFN do Gaussian", TYPES_OLD)):
        shells, index, cols = [], {}, np.empty(len(types), int)
        off = 0
        for k, (c, t, a) in enumerate(zip(centers, types, exps)):
            if not 1 <= t <= len(table):
                raise ReadError(f"o arquivo tem primitivas de tipo {t}, com momento angular acima de h")
            p = table[t - 1]
            l = sum(p)
            key = (int(c), l, float(a))
            if key not in index:
                index[key] = off
                shells.append(Shell(int(c), l, np.array([float(a)]), np.array([1.0]), False))
                off += shells[-1].size
            cols[k] = index[key] + cartesian_powers(l).index(p)
        w = Wavefunction(z, xyz, shells, [], energies, occ, source, ecp)
        norm = np.concatenate([np.diag(w._angular(s)) * radial_norm(s.exps, s.l)[0] for s in shells])
        w.coefs = []
        for m in mos:
            c = np.zeros((len(m), off))
            np.add.at(c.T, cols, m.T)
            w.coefs.append(c / norm)
        w.symmetries = [None] * len(mos)
        err = w.orthonormality()
        if best is None or err < best[0]:
            best = (err, name, w)
        if err < 1e-4 or max(types) < 21:
            break
    err, name, w = best
    if err > 5e-3:
        raise ReadError(f"orbitais não ortonormais (desvio {err:.1e}); os coeficientes não foram usados")
    w.convention = f"primitivas cartesianas, ordem {name}; desvio máximo de ortonormalidade {sci(err)}"
    return w


def _spins(mos, en, occ, spin=None):
    """Separa α e β. Sem indicação no arquivo, o β começa onde a energia volta para baixo com ocupações de até um elétron."""
    mos, en, occ = np.asarray(mos), np.asarray(en, float), np.asarray(occ, float)
    if spin is not None:
        b = np.array(["beta" in s.lower() and "alpha" not in s.lower() for s in spin])
        return [(mos, en, occ)] if not b.any() else [(mos[~b], en[~b], occ[~b]), (mos[b], en[b], occ[b])]
    if len(en) > 1 and occ.max() < 1.0001:
        drop = np.flatnonzero(np.diff(en) < -1.0)
        if len(drop):
            k = int(drop[-1]) + 1
            return [(mos[:k], en[:k], occ[:k]), (mos[k:], en[k:], occ[k:])]
    return [(mos, en, occ)]


def _document(path, fmt, title, z, xyz, centers, types, exps, parts, ecp, energy, charge=None, mult=None, line=1):
    c = Calculation("Função de onda", "função de onda", line=1, status=OK, charge=charge, multiplicity=mult)
    c.frames = [Frame(z, xyz, energy=energy, label="Geometria", line=line)]
    c.add("Título", title or None)
    c.add("Energia eletrônica", energy, "Eh")
    parts = [(m[o], e[o], n[o]) for m, e, n in parts for o in [np.argsort(e, kind="stable")]]
    en, occ = [p[1] for p in parts], [p[2] for p in parts]
    c.orbitals = Orbitals(en[0], occ[0], en[1] if len(en) > 1 else None, occ[1] if len(occ) > 1 else None)
    n = float(sum(o.sum() for o in occ))
    c.add("Número de elétrons (ocupações)", n)
    if charge is None:
        q = float(np.sum(ecp if ecp is not None else z)) - n
        c.charge = int(round(q)) if abs(q - round(q)) < 1e-2 else None
    if mult is None and len(occ) > 1:
        c.multiplicity = int(round(abs(occ[0].sum() - occ[1].sum()))) + 1
    try:
        c.wavefunction = _build(z, xyz, centers, types, exps, [p[0] for p in parts], en, occ, str(path), ecp)
        c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
        c.warnings.append("O arquivo descreve os orbitais em primitivas, sem a base original e, em geral, sem os virtuais. Densidade, potencial, ELF, NCI, QTAIM e Mulliken não mudam; "
                          "populações de Löwdin e índices de Wiberg dependem da base e saem diferentes dos do programa de origem.")
    except ReadError as exc:
        c.warnings.append(str(exc))
    return Document(path, "", format=fmt, calculations=[c])


# WFN ------------------------------------------------------------------------------------------------

def looks_like_wfn(head):
    return bool(re.search(r"^\s*\w+\s+\d+ MOL ORBITALS\s+\d+ PRIMITIVES\s+\d+ NUCLEI", head, re.M))


_REAL = re.compile(r"[+-]?\d*\.\d+(?:[EeDd][+-]?\d+)?")


def read_wfn(path, progress):
    return parse_wfn(read_lines(path), path, progress)


def parse_wfn(L, path, progress, core=None):
    """``core``: elétrons de caroço por átomo, quando o bloco traz a carga nuclear inteira apesar do pseudopotencial."""
    k = next(i for i, ln in enumerate(L) if "MOL ORBITALS" in ln)
    nmo, nprim, nat = (int(v) for v in re.search(r"(\d+) MOL ORBITALS\s+(\d+) PRIMITIVES\s+(\d+) NUCLEI", L[k]).groups())
    z, eff, xyz = [], [], []
    for ln in L[k + 1:k + 1 + nat]:
        body, _, q = ln.partition("CHARGE =")
        xyz.append([num(v) for v in _REAL.findall(body.partition(")")[2] or body)[:3]])
        eff.append(num(q.split()[0]))
        s = re.match(r"\s*([A-Za-z]{1,2})", ln)
        z.append(atomic_number(s.group(1)) if s and atomic_number(s.group(1)) else int(round(eff[-1])))
    i = k + 1 + nat
    ints, reals = {"CENTRE": [], "TYPE": []}, []
    while i < len(L) and not L[i].startswith("MO "):
        ln = L[i]
        for key in ints:
            if ln.startswith(key):
                body = ln[20:].rstrip()
                ints[key] += [int(body[j:j + 3]) for j in range(0, len(body), 3)]        # campos I3 colados
        if ln.startswith("EXPONENTS"):
            reals += [num(v) for v in _REAL.findall(ln[9:])]
        i += 1
    if len(ints["CENTRE"]) != nprim or len(ints["TYPE"]) != nprim or len(reals) != nprim:
        raise ValueError("lista de primitivas incompleta")
    mos, en, occ, energy = [], [], [], None
    while i < len(L):
        ln = L[i]
        if ln.startswith("MO "):
            o, e = re.search(r"OCC NO\s*=\s*(\S+)", ln), re.search(r"ORB\. ENERGY\s*=\s*(\S+)", ln)
            occ.append(num(o.group(1)))
            en.append(num(e.group(1)) if e else float(len(en)))
            v, i = [], i + 1
            while i < len(L) and len(v) < nprim:
                v += [num(t) for t in _REAL.findall(L[i])]
                i += 1
            if len(v) != nprim:
                raise ValueError(f"orbital {len(mos) + 1} incompleto")
            mos.append(v)
            progress(0.8 * len(mos) / nmo)
            continue
        if "ENERGY" in ln:
            m = re.search(r"ENERGY\s*=\s*(-?\d+\.\d+)", ln)
            energy = float(m.group(1)) or None if m else energy         # há programas que gravam 0,0 quando não sabem
        i += 1
    z, eff = np.array(z), np.array(eff, float)
    if core is not None and len(core) == len(z) and np.allclose(z, eff):
        eff = eff - core
    return _document(path, "WFN", L[0].strip(), z, np.array(xyz) * BOHR, np.array(ints["CENTRE"]) - 1, ints["TYPE"], reals, _spins(mos, en, occ), None if np.allclose(z, eff) else eff, energy, line=k + 2)


# WFX ------------------------------------------------------------------------------------------------

def read_wfx(path, progress):
    text = "\n".join(read_lines(path))
    sec = {m[1].strip().lower(): m[2] for m in re.finditer(r"<([^/<>][^<>]*)>\n(.*?)</\1>", text, re.S)}
    floats = lambda k: np.array([num(v) for v in sec[k].split()], float)
    first = lambda k: sec[k].split()[0] if sec.get(k, "").split() else None
    z = np.array([int(v) for v in sec["atomic numbers"].split()])
    eff = floats("nuclear charges") if "nuclear charges" in sec else z.astype(float)
    xyz = floats("nuclear cartesian coordinates").reshape(-1, 3) * BOHR
    exps = floats("primitive exponents")
    body = sec["molecular orbital primitive coefficients"]
    chunks = re.split(r"<MO Number>\s*\d+\s*</MO Number>", body)[1:]
    mos = [[num(v) for v in c.split()] for c in chunks]
    progress(0.7)
    if any(len(m) != len(exps) for m in mos):
        raise ValueError("coeficientes de orbital incompletos")
    spin = [s.strip() for s in sec.get("molecular orbital spin types", "").splitlines() if s.strip()]
    parts = _spins(mos, floats("molecular orbital energies"), floats("molecular orbital occupation numbers"), spin if len(spin) == len(mos) else None)
    e = next((num(sec[k].split()[0]) for k in sec if k.startswith("energy =") and sec[k].split()), None)
    doc = _document(path, "WFX", sec.get("title", "").strip(), z, xyz, np.array([int(v) for v in sec["primitive centers"].split()]) - 1, [int(v) for v in sec["primitive types"].split()], exps, parts,
                    None if np.allclose(z, eff) else eff, e, None if first("net charge") is None else int(round(num(first("net charge")))),
                    None if first("electronic spin multiplicity") is None else int(first("electronic spin multiplicity")))
    c = doc.calculations[0]
    c.method = sec.get("model", "").strip() or None
    g = sec.get("nuclear cartesian energy gradients", "").split()
    if len(g) == 4 * len(z):
        c.frames[0].gradient = np.array([[num(v) for v in g[4 * k + 1:4 * k + 4]] for k in range(len(z))])
    if first("virial ratio (-v/t)"):
        c.add("Razão virial", num(first("virial ratio (-v/t)")))
    return doc


# MWFN -----------------------------------------------------------------------------------------------

def looks_like_mwfn(head):
    return bool(re.search(r"^Wfntype=", head, re.M)) and "Ncenter=" in head


def read_mwfn(path, progress):
    from .wfn import _reorder, select_convention
    L = read_lines(path)
    val = {m[1].lower(): m[2].strip() for ln in L[:200] for m in [re.match(r"\s*(\w+)=\s*(.*)", ln)] if m}
    at = {re.split(r"\s*\(", ln.strip().lower())[0]: i for i, ln in enumerate(L) if ln.startswith("$") and not ln.startswith("$Coeff")}
    n = int(val["ncenter"])
    rows = [ln.split() for ln in L[at["$centers"] + 1:at["$centers"] + 1 + n]]
    z, eff = np.array([int(r[2]) for r in rows]), np.array([num(r[3]) for r in rows], float)
    xyz = np.array([[num(v) for v in r[4:7]] for r in rows], float)                      # Å

    def block(name, count):
        out, i = [], at[name] + 1
        while len(out) < count and i < len(L) and not L[i].startswith("$"):
            out += L[i].split()
            i += 1
        return out[:count]
    ns, npr = int(val["nshell"]), int(val["nprimshell"])
    types = [int(v) for v in block("$shell types", ns)]
    where = [int(v) for v in block("$shell centers", ns)]
    deg = [int(v) for v in block("$shell contraction degrees", ns)]
    ex, co = [np.array([num(v) for v in block(k, npr)], float) for k in ("$primitive exponents", "$contraction coefficients")]
    cut = np.cumsum([0, *deg])
    shells = [Shell(a - 1, abs(t), ex[p:q], co[p:q], t < 0 or t < 2) for t, a, p, q in zip(types, where, cut, cut[1:])]
    nbf = sum(s.size for s in shells)
    sets, i = {False: [], True: []}, 0
    while i < len(L):
        if re.match(r"\s*Index=", L[i]):
            d = {}
            while i < len(L) and not L[i].startswith("$Coeff"):
                m = re.match(r"\s*(\w+)=\s*(.*)", L[i])
                if m:
                    d[m[1].lower()] = m[2].strip()
                i += 1
            v, i = [], i + 1
            while i < len(L) and len(v) < nbf:
                v += L[i].split()
                i += 1
            if len(v) != nbf:
                raise ValueError(f"orbital {d.get('index', '?')} incompleto")
            sets[d.get("type") == "2"].append((num(d["energy"]), num(d["occ"]), [num(t) for t in v], d.get("sym", "")))
        else:
            i += 1
    coefs, en, occ, sym = [], [], [], []
    for beta in (False, True):
        if sets[beta]:
            q = sorted(sets[beta], key=lambda r: r[0])
            en.append(np.array([r[0] for r in q], float))
            occ.append(np.array([r[1] for r in q], float))
            coefs.append(_reorder(np.array([r[2] for r in q], float), shells, "fchk"))
            sym.append([r[3] for r in q])
    progress(0.8)
    c = Calculation("Função de onda", "função de onda", line=1, status=OK, charge=int(round(num(val["charge"]))) if "charge" in val else None)
    e = num(val["e_tot"]) if "e_tot" in val else None
    c.frames = [Frame(z, xyz, energy=e, label="Geometria", line=at["$centers"] + 2)]
    c.add("Energia eletrônica", e, "Eh")
    c.orbitals = Orbitals(en[0], occ[0], en[1] if len(en) > 1 else None, occ[1] if len(occ) > 1 else None, None, sym[0], sym[1] if len(sym) > 1 else None)
    if len(occ) > 1:
        c.multiplicity = int(round(abs(occ[0].sum() - occ[1].sum()))) + 1
    try:
        c.wavefunction = select_convention(z, xyz, shells, coefs, en, occ, str(path), None if np.allclose(z, eff) else eff)
        c.wavefunction.symmetries = sym
        c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
    except ReadError as exc:
        c.warnings.append(str(exc))
    return Document(path, "", format="MWFN", calculations=[c])


# Escrita --------------------------------------------------------------------------------------------

def _block(values, fmt, per):
    v = [fmt.format(x) for x in values]
    return "\n".join("".join(v[k:k + per]) for k in range(0, len(v), per))


def wfx(wfn, title="LQCViw", energy=None, charge=None):
    """Texto WFX com os orbitais ocupados, para AIMAll, Multiwfn e Critic2."""
    from ..science.wavefunction import solid_harmonics
    if max(s.l for s in wfn.shells) > 5:
        raise ValueError("o formato WFX vai até funções h")
    number = {p: k + 1 for k, p in enumerate(TYPES)}
    centers, types, exps, blocks = [], [], [], []
    for s, off in zip(wfn.shells, wfn.offsets):
        powers = cartesian_powers(s.l)
        t = solid_harmonics(s.l) if s.pure else wfn._angular(s)
        for a, c in zip(s.exps, s.coefs * radial_norm(s.exps, s.l)):
            centers += [s.atom + 1] * len(powers)
            types += [number[p] for p in powers]
            exps += [a] * len(powers)
            blocks.append((off, s.size, t * c))
    rows, spin = [], []
    for k, (c, e, o) in enumerate(zip(wfn.coefs, wfn.energies, wfn.occ)):
        for m in np.flatnonzero(np.abs(o) > 1e-8):
            rows.append((float(o[m]), float(e[m]), np.concatenate([c[m, a:a + n] @ t for a, n, t in blocks])))
            spin.append(("Alpha", "Beta")[k] if wfn.unrestricted else "Alpha and Beta" if o[m] > 1 + 1e-6 or np.max(o) > 1 + 1e-6 and abs(o[m] - 1) > 1e-6 else "Alpha")
    z, n = wfn.numbers, wfn.electrons
    a = wfn.occ[0].sum() if wfn.unrestricted else sum(min(1.0, r[0]) for r in rows) if all(abs(r[0] - round(r[0])) < 1e-6 for r in rows) else n / 2
    b = n - a
    q = int(round(wfn.nuclear.sum() - n)) if charge is None else charge
    names = [f"{SYMBOLS[int(v)]}{k + 1}" for k, v in enumerate(z)]
    sec = [("Title", title), ("Keywords", "GTO"), ("Number of Nuclei", len(z)), ("Number of Occupied Molecular Orbitals", len(rows)), ("Number of Perturbations", 0), ("Net Charge", q),
           ("Number of Electrons", int(round(n))), ("Number of Alpha Electrons", int(round(a))), ("Number of Beta Electrons", int(round(b))), ("Electronic Spin Multiplicity", int(round(a - b)) + 1),
           ("Number of Core Electrons", int(round(z.sum() - wfn.nuclear.sum()))), ("Nuclear Names", "\n".join(names)), ("Atomic Numbers", "\n".join(str(int(v)) for v in z)), ("Nuclear Charges", _block(wfn.nuclear, "{:21.12E}", 1)),
           ("Nuclear Cartesian Coordinates", _block(wfn.coords.ravel(), "{:21.12E}", 3)), ("Number of Primitives", len(exps)), ("Primitive Centers", _block(centers, "{:8d}", 10)), ("Primitive Types", _block(types, "{:8d}", 10)),
           ("Primitive Exponents", _block(exps, "{:21.12E}", 5)), ("Molecular Orbital Occupation Numbers", _block([r[0] for r in rows], "{:21.12E}", 1)), ("Molecular Orbital Energies", _block([r[1] for r in rows], "{:21.12E}", 1)),
           ("Molecular Orbital Spin Types", "\n".join(" " + s for s in spin)),
           ("Molecular Orbital Primitive Coefficients", "\n".join(f"<MO Number>\n{k}\n</MO Number>\n" + _block(r[2], "{:21.12E}", 5) for k, r in enumerate(rows, 1)))]
    if energy is not None:
        sec.append(("Energy = T + Vne + Vee + Vnn", f"{energy:21.12E}"))
    return "".join(f"<{k}>\n {v}\n</{k}>\n" if not isinstance(v, str) or "\n" not in v and not v.startswith(" ") else f"<{k}>\n{v}\n</{k}>\n" for k, v in sec)


def molden(wfn, title="LQCViw"):
    """Texto Molden com toda a base e todos os orbitais, na convenção original do formato."""
    from .wfn import _L, cart_order, pure_order
    if max(s.l for s in wfn.shells) > 6:
        raise ValueError("o formato Molden vai até funções i")
    kinds = {l: {s.pure for s in wfn.shells if s.l == l} for l in range(2, 7)}
    if any(len(k) > 1 for k in kinds.values()):
        raise ValueError("o Molden não aceita funções puras e cartesianas do mesmo tipo na mesma base")
    out = ["[Molden Format]", "[Title]", f" {title}", "[Atoms] AU"]
    out += [f"{SYMBOLS[int(z)]:<3s}{k:5d}{int(round(q)):5d}" + "".join(f"{v:20.12f}" for v in x) for k, (z, q, x) in enumerate(zip(wfn.numbers, wfn.nuclear, wfn.coords), 1)]
    out.append("[GTO]")
    order = sorted(range(len(wfn.shells)), key=lambda k: wfn.shells[k].atom)
    for at in range(len(wfn.numbers)):
        out.append(f"{at + 1:5d} 0")
        for s in (wfn.shells[k] for k in order if wfn.shells[k].atom == at):
            out.append(f" {_L[s.l]} {len(s.exps):4d} 1.00")
            out += [f"{a:22.12E}{c:22.12E}" for a, c in zip(s.exps, s.coefs)]
        out.append("")
    d, f = True in kinds[2], True in kinds[3]
    out += ["[5D]"] * (d and (f or not kinds[3])) + ["[5D10F]"] * (d and not f and bool(kinds[3])) + ["[7F]"] * (f and not d) + ["[9G]"] * (True in kinds[4]) + ["[11H]"] * (True in kinds[5]) + ["[13I]"] * (True in kinds[6])
    out.append("[MO]")
    pick = np.concatenate([wfn.offsets[k] + np.array(pure_order(s.l) if s.pure else cart_order(s.l, "molden")) for k in order for s in [wfn.shells[k]]])
    for sp, (c, e, o) in enumerate(zip(wfn.coefs, wfn.energies, wfn.occ)):
        for m in range(len(c)):
            out += [f" Sym= {(wfn.symmetries[sp] or ['A'] * len(c))[m] or 'A'}", f" Ene= {e[m]:.10f}", f" Spin= {('Alpha', 'Beta')[sp]}", f" Occup= {o[m]:.8f}"]
            out += [f"{k:5d} {v:20.12E}" for k, v in enumerate(c[m, pick], 1)]
    return "\n".join(out) + "\n"
