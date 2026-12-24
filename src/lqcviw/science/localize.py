"""Orbitais localizados: Pipek–Mezey, com populações de Löwdin, e orbitais de ligação intrínsecos (IBO), com orbitais atômicos intrínsecos (IAO).

J. Pipek e P. G. Mezey, J. Chem. Phys. 90, 4916 (1989); G. Knizia, J. Chem. Theory Comput. 9, 4834 (2013). Rotações só entre orbitais ocupados do mesmo spin e da mesma ocupação:
a densidade e a energia não mudam. Caroço e valência são localizados em separado. Conservam a distinção entre σ e π.
"""
import copy

import numpy as np

from ..core import elements as el
from ..core.model import Cancelled, Orbitals
from ..core.units import BOHR

_NOBLE = (0, 2, 10, 18, 36, 54, 86)


def _core(wfn):
    """Quantos orbitais espaciais são de caroço, descontados os elétrons do pseudopotencial."""
    n = 0
    for z, q in zip(wfn.numbers, wfn.nuclear):
        closed = max(k for k in _NOBLE if k < z)
        n += max(0, closed - int(round(z - q))) // 2
    return n


def _rotate(c, half, atom, cancel, sweeps=200, power=2):
    """Varreduras de Jacobi que maximizam Σ (Q_i^A)^power, com power 2 ou 4. ``c`` (orbitais, base). Retorna a transformação U com c' = U c."""
    n = len(c)
    u = np.eye(n)
    q = c @ half
    atoms = np.unique(atom)
    order = [np.flatnonzero(atom == a) for a in atoms]
    for _ in range(sweeps):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        gain = 0.0
        for i in range(n):
            for j in range(i):
                pi, pj, pij = q[i] * q[i], q[j] * q[j], q[i] * q[j]
                a = np.array([(pi[k].sum(), pj[k].sum(), pij[k].sum()) for k in order])
                p, s, m = a.T
                d = p - s
                if power == 2:
                    x = float((m ** 2 - d ** 2 / 4).sum())
                    y = float((m * d).sum())
                else:
                    x = float((6 * (p ** 2 + s ** 2) * m ** 2 - p ** 4 - s ** 4 + p ** 3 * s + p * s ** 3).sum())
                    y = float((4 * m * (p ** 3 - s ** 3)).sum())
                r = np.hypot(x, y)
                if r + x < 1e-10:
                    continue
                t = 0.25 * np.arctan2(y, -x)
                cs, sn = np.cos(t), np.sin(t)
                for m in (q, u):
                    m[i], m[j] = cs * m[i] + sn * m[j], cs * m[j] - sn * m[i]
                gain += r + x
        if gain < 1e-9:
            break
    return u


def describe(shares, numbers, core=False):
    """Nome químico pela população nos átomos."""
    s = np.argsort(-shares)
    name = lambda a: f"{el.SYMBOLS[numbers[a]]}{a + 1}"
    if core:
        return f"caroço {name(s[0])}"
    if shares[s[0]] > 0.85 or len(s) == 1:
        return f"par isolado {name(s[0])}"
    if shares[s[0]] + shares[s[1]] > 0.80:
        a, b = sorted(s[:2])
        return f"ligação {name(a)}–{name(b)}"
    return "deslocalizado " + "–".join(name(a) for a in sorted(k for k in s[:6] if shares[k] > 0.08))


def _power(m, p):
    w, v = np.linalg.eigh(m)
    if p < 0 and w[0] < 1e-9:
        raise ValueError("as funções de base são quase dependentes: a análise não é confiável")
    return v * np.maximum(w, 0) ** p @ v.T


def _reference(wfn):
    """Base mínima de átomos livres (MINAO), sem o caroço substituído por pseudopotencial."""
    try:
        from pyscf import gto
    except ImportError as exc:
        raise ValueError("a base mínima dos orbitais intrínsecos vem com o PySCF, que não está instalado") from exc
    import warnings

    from .wavefunction import Shell
    out = []
    for a, (z, q) in enumerate(zip(wfn.numbers, wfn.nuclear)):
        z, core = int(z), int(round(z - q))
        name = el.SYMBOLS[z]
        if q <= 0:
            continue                    # átomo fantasma: só funções de base
        own = 0 if z <= 36 else 28 if z <= 54 else 60           # elétrons que a própria MINAO já deixa de fora
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                basis = gto.basis.load("minao", name)
        except Exception as exc:        # exceção própria do PySCF
            raise ValueError(f"não há base mínima de referência para {name}") from exc
        if core != own and z > 36:
            raise ValueError(f"os orbitais intrínsecos de {name} exigem um pseudopotencial de {own} elétrons, e esta função de onda tem {core or 'todos os elétrons'}")
        skip = list(gto.ecp.core_configuration(core)) if core and z <= 36 else [0, 0, 0, 0]
        for l, *rows in basis:
            t = np.array(rows, float)
            for k in range(1, t.shape[1]):
                if skip[l]:
                    skip[l] -= 1
                    continue
                on = np.abs(t[:, k]) > 0
                out.append(Shell(a, l, t[on, 0], t[on, k]))
    return out


def intrinsic(wfn):
    """IAO por spin: matrizes ``half`` com ⟨IAO|φ⟩ = c · half, e o átomo de cada IAO."""
    from .wavefunction import Wavefunction
    ref = _reference(wfn)
    both = Wavefunction(wfn.numbers, wfn.coords * BOHR, [copy.copy(s) for s in wfn.shells] + ref, [], [], [], ecp=wfn.nuclear)
    n, S = wfn.nbf, both.overlap()
    S1, S2, S12 = S[:n, :n], S[n:, n:], S[:n, n:]
    w, v = np.linalg.eigh(S1)
    keep = w > 1e-8 * w[-1]
    inv = v[:, keep] / w[keep] @ v[:, keep].T
    P12 = inv @ S12
    half = []
    for c, o in zip(wfn.coefs, wfn.occ):
        C = np.asarray(c, float)[np.asarray(o) > 1e-6].T
        if C.shape[1] > len(S2):
            raise ValueError("há mais orbitais ocupados do que a base mínima comporta")
        D = P12 @ np.linalg.solve(S2, S12.T @ C)
        D = D @ _power(D.T @ S1 @ D, -0.5) if C.shape[1] else D
        O, Q = C @ (C.T @ S1), D @ (D.T @ S1)
        A = P12 + 2 * O @ Q @ P12 - O @ P12 - Q @ P12
        A = A @ _power(A.T @ S1 @ A, -0.5)
        half.append(S1 @ A)
    return half, both.atom_of_ao[n:]


def iao_charges(wfn):
    """(cargas, populações de spin ou None) nos orbitais atômicos intrínsecos."""
    half, atom = intrinsic(wfn)
    pop = [np.bincount(atom, np.asarray(o) @ (np.asarray(c) @ h) ** 2, len(wfn.numbers)) for c, o, h in zip(wfn.coefs, wfn.occ, half)]
    return wfn.nuclear - sum(pop), pop[0] - pop[1] if len(pop) == 2 else None


def ibo(wfn, cancel=None):
    """Orbitais de ligação intrínsecos, com expoente 4. Mesmo resultado de ``pipek_mezey``."""
    half, atom = intrinsic(wfn)
    return _localize(wfn, half, atom, 4, cancel)


def pipek_mezey(wfn, cancel=None):
    """(função de onda com os ocupados localizados, orbitais, rótulos por spin, populações por spin)."""
    return _localize(wfn, [_power(wfn.overlap(), 0.5)] * len(wfn.coefs), wfn.atom_of_ao, 2, cancel)


def _localize(wfn, halves, atom, power, cancel):
    out = copy.copy(wfn)
    out.__dict__.pop("_mole", None)
    out.__dict__.pop("_dm", None)
    coefs, energies, labels, pops = [], [], [], []
    ncore = _core(wfn)
    for c, e, o, half in zip(wfn.coefs, wfn.energies, wfn.occ, halves):
        c, e = np.array(c, float), np.array(e, float)
        full = float(np.max(o))
        occ = np.flatnonzero(np.abs(o - full) < 1e-6)
        if np.any((o > 1e-6) & (np.abs(o - full) > 1e-6)):
            raise ValueError("a localização requer orbitais com a mesma ocupação; esta função de onda tem ocupações fracionárias")
        occ = occ[np.argsort(e[occ])]
        names = [""] * len(c)
        share = np.zeros((len(c), len(wfn.numbers)))
        for ids, core in ((occ[:ncore], True), (occ[ncore:], False)):
            if not len(ids):
                continue
            u = _rotate(c[ids], half, atom, cancel, power=power)
            new, en = u @ c[ids], (u ** 2) @ e[ids]
            k = np.argsort(en)
            c[ids], e[ids] = new[k], en[k]
            q = (new[k] @ half) ** 2
            for i, r in zip(ids, q):
                share[i] = np.bincount(atom, r, len(wfn.numbers))
                names[i] = describe(share[i], wfn.numbers, core)
        coefs.append(c)
        energies.append(e)
        labels.append(names)
        pops.append(share)
    out.coefs, out.energies = coefs, energies
    two = len(coefs) > 1
    orb = Orbitals(energies[0], np.array(wfn.occ[0]), energies[1] if two else None, np.array(wfn.occ[1]) if two else None)
    return out, orb, labels, pops
