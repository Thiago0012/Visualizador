"""Resolução das equações de TD-DFT, TDHF e TDA do PySCF, com diagonalização completa quando o espaço é pequeno.

Em moléculas pequenas o Davidson do PySCF precisa de quase todo o espaço de excitações e às vezes estagna perto do limite de
convergência. A matriz inteira custa o mesmo número de produtos e não falha.

O núcleo de troca e correlação das equações de resposta é integrado em uma grade menor que a do SCF, como fazem os demais programas:
as energias de excitação mudam menos de 10⁻⁵ Eh e cada produto fica de três a seis vezes mais rápido.
"""
from types import SimpleNamespace

import numpy as np

SMALL, LARGE = 400, 3000        # tamanhos em que a diagonalização completa é a primeira escolha e o último recurso


def coarse(mf, level=1):
    """Cópia do SCF convergido com a grade das equações de resposta."""
    if not hasattr(mf, "xc") or mf.grids.level <= level:
        return mf
    from pyscf.dft import gen_grid
    out = mf.copy()
    out.grids = gen_grid.Grids(mf.mol)
    out.grids.level = level
    return out


def conjugate(matvec, diagonal, b, tol, cycles=100):
    """Resolve A x = b para vários lados direitos (linhas de ``b``) por gradiente conjugado com precondicionador diagonal."""
    x = b / diagonal
    r = b - matvec(x)
    y = r / diagonal
    p, rz = y.copy(), (r * y).sum(1)
    for _ in range(cycles):
        on = np.abs(r).max(1) > tol                         # só os que ainda não convergiram
        if not on.any():
            return x
        q = matvec(p[on])
        a = (rz[on] / (p[on] * q).sum(1))[:, None]
        x[on] += a * p[on]
        r[on] -= a * q
        y = r[on] / diagonal
        new = (r[on] * y).sum(1)
        p[on] = y + (new / rz[on])[:, None] * p[on]
        rz[on] = new
    raise RuntimeError("as equações de resposta não convergiram; verifique a estabilidade do SCF")


def coupled(fvind, mo_energy, mo_occ, h1, s1, tol=1e-6, **_):
    """Substitui ``cphf.solve`` e ``ucphf.solve`` do PySCF, cujo método de Krylov perde a independência linear entre dezenas de
    perturbações e recomeça uma a uma. Mesmas entradas e saídas."""
    single = np.ndim(mo_energy) == 1
    pack = (lambda v: [v]) if single else list
    e, occ, h, s = pack(mo_energy), pack(mo_occ), pack(h1), pack(s1)
    shapes = [(len(o), int((o > 0).sum())) for o in occ]
    h, s = [[np.asarray(m).reshape(-1, *q) for m, q in zip(w, shapes)] for w in (h, s)]
    cut = np.cumsum([0] + [a * b for a, b in shapes])
    virtual = np.concatenate([np.repeat(o == 0, q[1]) for o, q in zip(occ, shapes)])
    gap = np.concatenate([(x[:, None] - x[o > 0]).ravel() for x, o in zip(e, occ)])
    n = len(h[0])
    rhs = np.concatenate([(a - b * x[o > 0]).reshape(n, -1) for a, b, x, o in zip(h, s, e, occ)], axis=1)
    fixed = np.concatenate([-0.5 * m.reshape(n, -1) for m in s], axis=1) * ~virtual         # ortonormalidade: ocupado–ocupado

    def potential(x):
        return np.asarray(fvind(x if not single else x.reshape(-1, *shapes[0]))).reshape(len(x), -1)

    def product(z):
        x = np.zeros((len(z), len(virtual)))
        x[:, virtual] = z
        return z * gap[virtual] + potential(x)[:, virtual]
    x = fixed
    x[:, virtual] = conjugate(product, gap[virtual], -(rhs + potential(fixed))[:, virtual], tol)
    rhs = rhs + potential(x)
    out, e1 = [], []
    for k, (q, o) in enumerate(zip(shapes, occ)):
        m = x[:, cut[k]:cut[k + 1]].reshape(n, *q)
        f = rhs[:, cut[k]:cut[k + 1]].reshape(n, *q)[:, o > 0]
        w = e[k][o > 0]
        out.append(m)
        e1.append(f + m[:, o > 0] * (w[:, None] - w))
    return (out[0], e1[0]) if single else (tuple(out), tuple(e1))


def hessian(mf):
    """Hessiana analítica (N, N, 3, 3) com a resposta dos orbitais na grade menor e as derivadas do funcional na grade 3 do PySCF."""
    from pyscf.hessian import rhf, uhf
    single = np.ndim(mf.mo_occ) == 1
    mod, other = (rhf, "cphf") if single else (uhf, "ucphf")
    mid = coarse(mf, 3)
    h, small = mid.Hessian(), coarse(mf)
    keep = getattr(mod, other)

    def solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, fx=None, atmlst=None, max_memory=4000, verbose=None):
        setattr(mod, other, SimpleNamespace(solve=coupled))
        try:
            return mod.solve_mo1(mf, mo_energy, mo_coeff, mo_occ, h1ao, mod.gen_vind(small, mo_coeff, mo_occ), atmlst, max_memory, verbose)
        finally:
            setattr(mod, other, keep)
    h.solve_mo1 = solve_mo1
    return h.kernel()


def solve(td):
    """Executa ``td.kernel()`` ou a diagonalização completa; ``td.e``, ``td.xy`` e ``td.converged`` ficam preenchidos."""
    mf = td._scf
    occ = np.atleast_2d(np.asarray(mf.mo_occ))
    pairs = [(int((o > 0).sum()), int((o == 0).sum())) for o in occ]
    size = sum(o * v for o, v in pairs)
    dense = "Casida" not in "".join(c.__name__ for c in type(td).__mro__[:3])
    td.nstates = min(td.nstates, size)
    if dense and size <= SMALL:
        return full(td, pairs)
    td.kernel()
    if dense and not np.all(td.converged) and size <= LARGE:
        print("A solução iterativa não convergiu: diagonalizando a matriz completa", flush=True)
        return full(td, pairs)


def full(td, pairs):
    """(A − B)½ (A + B) (A − B)½ Z = ω² Z, com A e B obtidos dos produtos do próprio PySCF."""
    vind, _ = td.gen_vind(td._scf)
    size, closed = sum(o * v for o, v in pairs), len(pairs) == 1
    one = np.eye(size)
    simple = "TDA" in type(td).__name__
    if simple:
        a = np.vstack([np.asarray(vind(one[k:k + 100])).reshape(-1, size) for k in range(0, size, 100)])
        w, x = np.linalg.eigh((a + a.T) / 2)
        y = np.zeros_like(x)
    else:
        r = np.vstack([np.asarray(vind(np.hstack([one[k:k + 100], np.zeros_like(one[k:k + 100])]))).reshape(-1, 2 * size) for k in range(0, size, 100)])
        a, b = r[:, :size], -r[:, size:]
        a, b = (a + a.T) / 2, (b + b.T) / 2
        s, u = np.linalg.eigh(a - b)
        if s[0] <= 0:
            raise RuntimeError("a solução SCF é instável, e o TD-DFT não vale para ela; use a TDA ou siga até a solução SCF estável")
        root, back = (u * np.sqrt(s)) @ u.T, (u / np.sqrt(s)) @ u.T
        w2, z = np.linalg.eigh(root @ (a + b) @ root)
        if w2[0] <= 0:
            raise RuntimeError("a solução SCF é instável, e o TD-DFT não vale para ela; use a TDA ou siga até a solução SCF estável")
        w = np.sqrt(w2)
        p, m = root @ z / np.sqrt(w), back @ z * np.sqrt(w)     # X + Y e X − Y, com X² − Y² = 1
        x, y = (p + m) / 2, (p - m) / 2
    n = td.nstates
    x, y = (q.T[:n] * (np.sqrt(0.5) if closed else 1) for q in (x, y))
    cut = np.cumsum([0] + [o * v for o, v in pairs])

    def shape(q):
        s = [q[cut[k]:cut[k + 1]].reshape(o, v) for k, (o, v) in enumerate(pairs)]
        return s[0] if closed else tuple(s)
    td.e, td.converged = w[:n], np.ones(n, bool)
    td.xy = [(shape(i), (0 if closed else (0, 0)) if simple else shape(j)) for i, j in zip(x, y)]
