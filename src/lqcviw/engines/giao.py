"""Blindagens magnéticas GIAO (HF e DFT, camada fechada) com PySCF.

Usa o módulo ``pyscf.prop.nmr`` (pyscf-properties 0.1). Duas partes dele não acompanham o PySCF atual e são substituídas aqui:
o tamanho de bloco da integração numérica e a resposta acoplada quando o método de Krylov descarta direções já convergidas.
"""
import warnings

import numpy as np

# Tetrametilsilano: ponto de partida da otimização no nível escolhido.
TMS = ([6, 14, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [[1.788, -0.455, 0.282], [-0.0, -0.0, -0.0], [-0.761, -1.194, -1.216], [-0.927, -0.084,
       1.618], [-0.1, 1.734, -0.685], [2.24, 0.255, 1.005], [2.338, -0.405, -0.679], [1.847, -1.485, 0.69], [-0.702, -2.224, -0.808], [-1.824, -0.924,
       -1.383], [-0.21, -1.144, -2.177], [-1.989, 0.186, 1.45], [-0.867, -1.115, 2.025], [-0.474, 0.626, 2.34], [0.451, 1.783, -1.647], [0.352, 2.443,
       0.038], [-1.163, 2.004, -0.853]])


def _with_points(mf, points):
    """Cópia do SCF convergido cuja molécula tem, depois dos átomos, pontos (Å) de carga zero e sem funções de base."""
    from pyscf.data.nist import BOHR
    from pyscf.gto import mole
    mol, p = mf.mol.copy(deep=True), np.asarray(points, float) / BOHR
    atm = np.zeros((len(p), mole.ATM_SLOTS), mol._atm.dtype)
    atm[:, mole.PTR_COORD] = len(mol._env) + 3 * np.arange(len(p))
    mol._atm, mol._env = np.vstack([mol._atm, atm]), np.concatenate([mol._env, p.ravel()])
    mol._atom = [*mol._atom, *(("X", tuple(q)) for q in p)]
    mf = mf.copy()
    mf.mol = mol
    return mf


def shieldings(mf, points=()):
    """Tensores de blindagem (ppm) nos átomos e, em seguida, em ``points`` (Å): (átomos + pontos, 3, 3)."""
    if len(points):
        mf = _with_points(mf, points)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pyscf import lib
        from pyscf.dft import numint
        from pyscf.prop.nmr import rhf, rks
    from pyscf.scf import _response_functions  # noqa: F401  (registra gen_response)
    dft = hasattr(mf, "xc")
    base = rks.NMR if dft else rhf.NMR

    def response(mf):
        vresp = mf.gen_response(singlet=True, hermi=2)
        c, occ = mf.mo_coeff, mf.mo_coeff[:, mf.mo_occ > 0]
        nmo, nocc = c.shape[1], occ.shape[1]

        def vind(mo1):
            dm1 = np.asarray([c @ (m * 2) @ occ.T for m in np.asarray(mo1).reshape(-1, nmo, nocc)])
            return lib.einsum("xpq,pi,qj->xij", vresp(dm1 - dm1.transpose(0, 2, 1)), c, occ).ravel()
        return vind

    class NMR(base):
        def solve_mo1(self, mo_energy=None, mo_coeff=None, mo_occ=None, h1=None, s1=None, with_cphf=None):
            # Funcionais sem troca exata não acoplam: a resposta magnética é direta.
            coupled = not dft or mf._numint.libxc.is_hybrid_xc(mf.xc)
            return rhf.solve_mo1(self, h1=h1, s1=s1, with_cphf=response(mf) if coupled else False)
    nmr = NMR(mf)
    nmr.verbose = 0
    if not dft:
        return np.asarray(nmr.kernel())
    ni = mf._numint
    loop = ni.block_loop

    def blocks(mol, grids, nao=None, deriv=0, max_memory=2000, non0tab=None, blksize=None, buf=None, **kw):
        if blksize is not None:
            blksize = max(1, blksize // numint.BLKSIZE) * numint.BLKSIZE
        return loop(mol, grids, nao, deriv, max_memory, non0tab, blksize, None, **kw)
    ni.block_loop = blocks
    try:
        return np.asarray(nmr.kernel())
    finally:
        del ni.block_loop
