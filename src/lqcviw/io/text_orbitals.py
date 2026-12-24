"""Função de onda a partir da base e dos coeficientes impressos em saídas de texto, lidos pelo cclib.

Cada programa ordena e nomeia as funções de base de um jeito. Os rótulos dizem a que átomo, camada e componente cada coluna pertence; o
resultado só é aceito quando os orbitais saem ortonormais.
"""
import re
from collections import defaultdict

import numpy as np

from ..core.model import ReadError
from ..science.wavefunction import Shell, cartesian_powers
from .wfn import cart_order, pure_order, select_convention

_L = "spdfghi"


def _component(label, signed):
    """(l, pura, componente canônico) do rótulo sem o átomo: 2PX, XXY, d200, *f3-, 4F 3."""
    t = label.strip().lower().lstrip("*0123456789").replace(" ", "")
    if t == "s":
        return 0, None, 0
    m = re.fullmatch(r"[pdfghi]?([xyz]+)", t)
    if m:
        w = m[1]
        l = len(w)
        return l, None if l == 1 else False, cartesian_powers(l).index((w.count("x"), w.count("y"), w.count("z")))
    m = re.fullmatch(r"([dfghi])(\d)(\d)(\d)", t)
    if m and sum(int(v) for v in m.groups()[1:]) == _L.index(m[1]):
        l = _L.index(m[1])
        return l, False, cartesian_powers(l).index(tuple(int(v) for v in m.groups()[1:]))
    m = re.fullmatch(r"([dfghi])(\d)([+-]?)", t) or re.fullmatch(r"([dfghi])(?P<s>[+-])(?P<v>\d)", t)
    if m:
        l = _L.index(m[1])
        g = m.groupdict()
        s, v = (g["s"], int(g["v"])) if g else (m[3], int(m[2]))
        k = l + (-v if s == "-" else v) if s or signed else v if v == 0 else v - 1        # sem sinal: posição de 1 a 2l+1
        if v == 0:
            k = l
        if 0 <= k <= 2 * l:
            return l, True, k
    raise ValueError(f"rótulo de função de base não reconhecido: {label}")


def _by_labels(names, basis):
    """(camadas, coluna canônica de cada função) pelos rótulos."""
    cut = [n.partition("_") for n in names]
    atoms = list(dict.fromkeys(a for a, _, _ in cut))
    if len(atoms) != len(basis):
        raise ValueError("os rótulos não identificam todos os átomos")
    signed = any(re.search(r"[dfghiDFGHI]\s*(-\d|\d-|0$)", b) for _, _, b in cut)
    seen, items = defaultdict(int), []
    for a, _, b in cut:
        l, pure, k = _component(b, signed)
        key = (atoms.index(a), l, pure, k)
        items.append((*key, seen[key]))
        seen[key] += 1
    shells, start = [], {}
    off = 0
    for a, group in enumerate(basis):
        n = defaultdict(int)
        for s, prim in group:
            l = _L.index(s.lower())
            pure = next((p for q, w, p, _, _ in items if q == a and w == l), True)
            shells.append(_shell(a, l, prim, True if pure is None else pure))
            start[a, l, n[l]] = off
            n[l] += 1
            off += shells[-1].size
    if off != len(names):
        raise ValueError("a base impressa não corresponde ao número de funções")
    return shells, [start[a, l, i] + k for a, l, _, k, i in items]


def _shell(atom, l, prim, pure):
    p = np.array([[float(v) for v in q] for q in prim])
    return Shell(atom, l, p[:, 0], p[:, 1], pure if l > 1 else True)


def _in_sequence(basis, n):
    """Opções de ordem quando o programa não rotula as funções: camadas na ordem da base, puras ou cartesianas."""
    for pure in (True, False):
        shells = [_shell(a, _L.index(s.lower()), prim, pure) for a, g in enumerate(basis) for s, prim in g]
        if sum(s.size for s in shells) != n:
            continue
        orders = {1: ([0, 1, 2], [2, 0, 1], [1, 2, 0])}
        for l in range(2, 7):
            orders[l] = ([*pure_order(l)], [*pure_order(l)], list(range(2 * l + 1))) if pure else (cart_order(l, "molden"), list(range(len(cartesian_powers(l)))), cart_order(l, "fchk"))
        for k in range(3):
            for q in range(3):
                cols, off = [], 0
                for s in shells:
                    cols += [off + i for i in ([0] if s.l == 0 else orders[1][k] if s.l == 1 else orders[s.l][q])]
                    off += s.size
                yield shells, cols


def build(data, z, xyz, energies, occ, source):
    """Wavefunction, ou None se o arquivo não trouxer base e coeficientes completos. ReadError quando nada fica ortonormal."""
    mos, basis, names = (getattr(data, k, None) for k in ("mocoeffs", "gbasis", "aonames"))
    if mos is None or basis is None or not len(mos) or len(basis) != len(z) or any(not g for g in basis):
        return None
    mos = [np.asarray(m, float) for m in mos]
    n = mos[0].shape[1]
    if any(m.ndim != 2 or m.shape[1] != n for m in mos):
        return None
    mos = [m[:int(np.cumprod(np.isfinite(m).all(axis=1)).sum())] for m in mos]         # só os impressos: o cclib completa os outros com NaN
    k = [min(len(m), len(e)) for m, e in zip(mos, energies)]
    if len(k) != len(mos) or not all(k) or any(k[s] <= np.flatnonzero(o)[-1] for s, o in enumerate(occ) if o.any()):       # faltam ocupados
        return None
    mos = [m[:q] for m, q in zip(mos, k)]
    en, oc = [e[:q] for e, q in zip(energies, k)], [o[:q] for o, q in zip(occ, k)]
    core = getattr(data, "coreelectrons", None)
    ecp = None if core is None or not np.any(core) else np.asarray(z) - np.asarray(core)
    options, first = [], None
    if names is not None and len(names) == n:
        try:
            options = [_by_labels(names, basis)]
        except (ValueError, KeyError) as exc:
            first = exc
    for shells, cols in options or _in_sequence(basis, n):
        cs = []
        for m in mos:
            c = np.zeros_like(m)
            c[:, cols] = m
            cs.append(c)
        try:
            w = select_convention(z, xyz, shells, cs, en, oc, source, ecp)
        except ReadError as exc:
            first = first or exc
            continue
        w.convention = f"rótulos do arquivo; {w.convention}" if options else w.convention
        return w
    raise ReadError(str(first or "a base impressa não corresponde ao número de funções"))
