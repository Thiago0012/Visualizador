"""Polarizabilidade elétrica estática (HF e DFT, camada fechada ou aberta) e as derivadas de que saem as atividades Raman.

Equações de resposta acopladas (A + B) U = −h, resolvidas por gradiente conjugado com a diferença de energias orbitais como
precondicionador; α_xy = −∂²E/∂F_x∂F_y, em ua (bohr³).
"""
import numpy as np

from .response import coarse, conjugate


def hyperpolarizability(build, dm=None, field=0.002):
    """β_ijk = ∂α_ij/∂F_k em ua, por diferenças centrais da polarizabilidade analítica com campos ±``field``. ``build()`` devolve um SCF novo.

    O resultado é simetrizado (Kleinman); o desvio entre permutações mede o erro numérico e é devolvido junto.
    """
    from itertools import permutations
    b = np.empty((3, 3, 3))
    for k in range(3):
        a = []
        for s in (1, -1):
            mf = build()
            z = mf.mol.atom_charges()
            with mf.mol.with_common_orig(z @ mf.mol.atom_coords() / max(1, z.sum())):
                h = mf.get_hcore() + s * field * mf.mol.intor_symmetric("int1e_r", comp=3)[k]
            mf.get_hcore = lambda *_, h=h: h
            mf.conv_tol = 1e-11
            mf.kernel(dm0=dm)
            if not mf.converged:
                raise RuntimeError("o SCF não convergiu com o campo elétrico da hiperpolarizabilidade")
            a.append(polarizability(mf, 1e-9))
        b[:, :, k] = (a[0] - a[1]) / (2 * field)
        print(f"Hiperpolarizabilidade: campo {k + 1} de 3", flush=True)
    sym = sum(b.transpose(p) for p in permutations(range(3))) / 6
    return sym, float(np.abs(b - sym).max())


def polarizability(mf, tol=1e-8):
    """Tensor (3, 3) em bohr³ no SCF convergido ``mf``."""
    from pyscf.scf import _response_functions  # noqa: F401  (registra gen_response)
    mol = mf.mol
    z = mol.atom_charges()
    with mol.with_common_orig(z @ mol.atom_coords() / max(1, z.sum())):
        r = mol.intor_symmetric("int1e_r", comp=3)
    single = np.ndim(mf.mo_energy) == 1
    spins = [(mf.mo_coeff, mf.mo_occ, mf.mo_energy)] if single else list(zip(mf.mo_coeff, mf.mo_occ, mf.mo_energy))
    occ, vir, gap = [], [], []
    for c, n, e in spins:
        occ.append(c[:, n > 0])
        vir.append(c[:, n == 0])
        gap.append(e[n == 0][:, None] - e[n > 0])
    sizes = [g.size for g in gap]
    cut = np.cumsum([0, *sizes])
    pack = lambda ms: np.concatenate([m.reshape(len(m), -1) for m in ms], axis=1)
    split = lambda u: [u[:, a:b].reshape(-1, *g.shape) for a, b, g in zip(cut, cut[1:], gap)]
    to_mo = lambda v: [np.einsum("pa,xpq,qi->xai", cv, w, co, optimize=True) for cv, w, co in zip(vir, v, occ)]
    respond = coarse(mf).gen_response(hermi=1)
    double = 2 if single else 1

    def density(u):
        d = [np.einsum("pa,xai,qi->xpq", cv, m, co, optimize=True) * double for cv, m, co in zip(vir, split(u), occ)]
        return [m + m.transpose(0, 2, 1) for m in d]

    diag = np.concatenate([g.ravel() for g in gap])

    def matvec(u):
        d = density(u)
        v = [np.asarray(respond(d[0]))] if single else np.asarray(respond(np.array(d)))
        return u * diag + pack(to_mo(v))

    h = pack(to_mo([r] * len(spins)))
    u = conjugate(matvec, diag, -h, tol)
    alpha = -2 * double * h @ u.T
    return (alpha + alpha.T) / 2
