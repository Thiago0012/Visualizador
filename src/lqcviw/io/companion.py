"""Função de onda gravada ao lado da saída: nome.out com nome.molden, nome.fchk, nome.wfx… do mesmo cálculo.

O arquivo vizinho só é aproveitado quando tem os mesmos átomos, na mesma geometria e orientação, e os mesmos orbitais.
"""
import logging

import numpy as np

log = logging.getLogger("lqcviw")
SUFFIXES = (".molden.input", ".molden", ".molden.inp", ".fchk", ".fch", ".mwfn", ".wfx", ".wfn")
LIMIT = 80_000_000
FORMATS = {"orca", "gaussian", "xtb", "nwchem", "psi4", "cp2k", None}       # None: lidos por meio do cclib


def attach(doc, path, key, reader):
    """Liga a função de onda vizinha ao último cálculo compatível de ``doc``. ``reader``: função que abre um arquivo."""
    if key not in FORMATS or any(c.wavefunction is not None for c in doc.calculations):
        return
    stem = path.name[:-len(path.suffix)] if path.suffix else path.name
    for name in [stem + s for s in SUFFIXES] + (["molden.input"] if key == "xtb" else []):
        p = path.with_name(name)
        if p == path or not p.is_file() or not 0 < p.stat().st_size < LIMIT:
            continue
        try:
            q = reader(p).calculations[-1]
        except Exception:           # vizinho ilegível não impede a abertura da saída
            log.info("Função de onda vizinha não lida: %s", p)
            continue
        if q.wavefunction is None:
            continue
        c = next((c for c in reversed(doc.calculations) if _same(c, q)), None)
        if c is None:
            continue
        c.wavefunction = q.wavefunction
        c.orbitals = q.orbitals
        c.add("Função de onda", p.name, note="arquivo vizinho com os mesmos átomos, geometria e orbitais")
        return


def _same(c, q):
    if not c.frames or not q.frames:
        return False
    a, b = c.frames[-1], q.frames[-1]
    if len(a.numbers) != len(b.numbers) or (np.asarray(a.numbers) != np.asarray(b.numbers)).any() or np.abs(a.coords - b.coords).max() > 2e-3:
        return False
    if c.orbitals is None or q.orbitals is None:
        return True
    for s in (False, True):         # energias dos ocupados
        (e, o), (f, p) = c.orbitals.spin(s), q.orbitals.spin(s)
        if (e is None) != (f is None):
            return False
        if e is None:
            continue
        x, y = np.sort(np.asarray(e)[np.asarray(o) > 0.5]), np.sort(np.asarray(f)[np.asarray(p) > 0.5])
        n = min(len(x), len(y))
        if not n or np.abs(x[-n:] - y[-n:]).max() > 2e-3:
            return False
    return True
