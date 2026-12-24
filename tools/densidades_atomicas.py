"""Gera data/atomos.npz: densidades atômicas esféricas para a partição de Hirshfeld.

PBE com polarização de spin (regra de Hund), ocupações iguais em cada subcamada e base ANO-RCC sem as funções de momento angular maior
que o da última subcamada ocupada, que não contribuem para um átomo esférico. O hidrogênio usa a densidade exata, exp(−2r)/π.

Uso: python tools/densidades_atomicas.py saida.npz [Z final] [processos]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

RADII = np.geomspace(1e-3, 25.0, 120)       # bohr


def density(z):
    if z == 1:
        return np.exp(-2 * RADII) / np.pi
    from pyscf import dft, gto
    from pyscf.data.elements import CONFIGURATION, ELEMENTS
    s = ELEMENTS[z]
    shells = [n for n in CONFIGURATION[z] if n]             # elétrons em s, p, d, f
    m = gto.M(atom=s, basis={s: [b for b in gto.basis.load("ano-rcc", s) if b[0] < len(shells)]}, spin=None, verbose=0)
    ang = np.concatenate([np.full((2 * m.bas_angular(b) + 1) * m.bas_nctr(b), m.bas_angular(b)) for b in range(m.nbas)])
    S = m.intor("int1e_ovlp")
    mf = dft.UKS(m)
    mf.xc, mf.max_cycle, mf.conv_tol, mf.level_shift, mf.damp = "pbe", 300, 1e-8, 0.1, 0.3
    mf.grids.level = 3

    def occupy(energies=None, coefs=None):
        occ = np.zeros_like(np.asarray(energies))
        for spin in range(2):
            pop = coefs[spin] * (S @ coefs[spin])
            kind = np.array([[pop[ang == l, k].sum() for l in range(len(shells))] for k in range(pop.shape[1])]).argmax(1)
            for l, n in enumerate(shells):
                deg = 2 * l + 1
                full, rest = divmod(n, 2 * deg)
                left = full * deg + (min(rest, deg) if spin == 0 else max(0, rest - deg))
                ids = np.flatnonzero(kind == l)
                ids = ids[np.argsort(energies[spin][ids], kind="stable")]
                for a in range(0, len(ids), deg):
                    occ[spin][ids[a:a + deg]] = min(left, deg) / deg
                    left -= min(left, deg)
        return occ
    mf.get_occ = occupy
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Z = {z}: o SCF não convergiu")
    a = m.eval_gto("GTOval", np.c_[np.zeros((len(RADII), 2)), RADII])
    rho = np.einsum("ij,jk,ik->i", a, sum(mf.make_rdm1()), a)
    n = np.trapezoid(rho * 4 * np.pi * RADII ** 3, np.log(RADII))
    if abs(n - z) > 0.01:
        raise RuntimeError(f"Z = {z}: a densidade integra {n:.4f}")
    return rho


if __name__ == "__main__":
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 86
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as p:
        rho = np.array(list(p.map(density, range(1, last + 1))))
    np.savez_compressed(sys.argv[1], r=RADII, log_rho=np.log(np.maximum(rho, 1e-300)).astype("f4"))
    print(rho.shape)
