"""Interações entre fragmentos pelo modelo do gradiente independente, δg_inter.

IGM: C. Lefebvre et al., Phys. Chem. Chem. Phys. 19, 17928 (2017), com a densidade dos átomos livres somados (promolecular).
IGMH: T. Lu e Q. Chen, J. Comput. Chem. 43, 539 (2022), com a densidade da função de onda repartida por Hirshfeld.
    δg_inter = | Σ_A abs(∇ρ_A) | − | Σ_A ∇ρ_A |,   com o valor absoluto por componente e A percorrendo os fragmentos.
A cor da superfície é sinal(λ₂)ρ, da mesma densidade: negativa em atrações, próxima de zero em dispersão, positiva em repulsão.
"""
import numpy as np

from ..core.elements import SYMBOLS, VDW
from ..core.model import Cancelled
from ..core.units import BOHR
from ..io.volume import Volume
from .hirshfeld import _atoms

CUTOFF = 9.5            # bohr: além disso, a densidade de um átomo livre está abaixo de 10⁻⁵ ua


def atom_density(z, d, second=True):
    """(ρ, ∇ρ, ∇∇ρ) do átomo livre de número ``z`` em vetores ``d`` (n, 3) a partir do núcleo, em bohr."""
    from scipy.interpolate import CubicSpline
    x, table = _atoms()
    if z > len(table):
        raise ValueError(f"as densidades atômicas cobrem os elementos até Z = {len(table)}")
    r = np.maximum(np.linalg.norm(d, axis=1), np.exp(x[0]))
    s = CubicSpline(x, table[z - 1])
    q = np.minimum(np.log(r), x[-1])
    rho, y1 = np.exp(s(q)), s(q, 1)
    u = d / r[:, None]
    f1 = rho * y1 / r
    g = f1[:, None] * u
    if not second:
        return rho, g, None
    f2 = rho * (y1 ** 2 + s(q, 2) - y1) / r ** 2
    h = (f2 - f1 / r)[:, None, None] * u[:, :, None] * u[:, None, :]
    h[:, range(3), range(3)] += (f1 / r)[:, None]
    return rho, g, h


def contact_grid(coords, numbers, fragments, step=None, margin=2.0, reach=1.5, limit=3_000_000):
    """Caixa ortogonal (origem, eixos, forma), em Å, em torno dos átomos em contato com outro fragmento."""
    from scipy.spatial import cKDTree
    r = np.array([VDW[z] for z in numbers])
    near = set()
    for a, fa in enumerate(fragments):
        for fb in fragments[a + 1:]:
            t = cKDTree(coords[fb])
            for i in fa:
                for j in t.query_ball_point(coords[i], r[i] + r[list(fb)].max() + reach):
                    if np.linalg.norm(coords[i] - coords[fb[j]]) <= r[i] + r[fb[j]] + reach:
                        near |= {i, fb[j]}
    if not near:
        raise ValueError("os fragmentos estão longe demais: nenhum par de átomos em contato")
    q = coords[sorted(near)]
    o, size = q.min(0) - margin, np.ptp(q, axis=0) + 2 * margin
    s = step or 0.12
    s = max(s, float((np.prod(size) / limit) ** (1 / 3)))
    n = np.ceil(size / s).astype(int) + 1
    return o, np.eye(3) * s, tuple(int(v) for v in n)


def interaction(frame, fragments, wfn=None, step=None, progress=None, cancel=None):
    """(δg_inter, sinal(λ₂)ρ) em uma grade comum. ``fragments``: listas que cobrem todos os átomos."""
    z, xyz = frame.numbers, np.asarray(frame.coords, float)
    if len(fragments) < 2 or any(not len(f) for f in fragments):
        raise ValueError("são necessários pelo menos dois fragmentos")
    if any(int(v) < 1 for v in z):
        raise ValueError("há átomos sem elemento definido")
    top = len(_atoms()[1])
    if max(z) > top:
        raise ValueError(f"não há densidade atômica para {SYMBOLS[max(z)]}: a tabela vai até Z = {top}")
    fragments = [list(map(int, f)) for f in fragments]
    if sorted(i for f in fragments for i in f) != list(range(len(z))):
        raise ValueError("cada átomo precisa pertencer a um fragmento, e só a um")
    o, axes, shape = contact_grid(xyz, z, fragments, step)
    s = axes[0, 0]
    ax = [(o[k] + np.arange(shape[k]) * s) / BOHR for k in range(3)]
    total, rho = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    hess = np.zeros((*shape, 6), np.float32)
    absolute = np.zeros((*shape, 3), np.float32)
    parts = np.zeros((len(fragments), *shape), np.float32) if wfn is not None else None     # ρ⁰ de cada fragmento
    grads = np.zeros((len(fragments), *shape, 3), np.float32) if wfn is not None else None
    order = [(k, i) for k, f in enumerate(fragments) for i in f]
    work, last = np.zeros((*shape, 3), np.float32), order[0][0]

    def close():
        absolute[...] += np.abs(work)
        work[...] = 0
    for n, (k, i) in enumerate(order):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        if k != last:
            close()
            last = k
        c = xyz[i] / BOHR
        sl = tuple(slice(*np.searchsorted(ax[q], (c[q] - CUTOFF, c[q] + CUTOFF))) for q in range(3))
        d = np.stack(np.meshgrid(*(ax[q][sl[q]] - c[q] for q in range(3)), indexing="ij"), -1)
        if d.size:
            sh = d.shape[:3]
            p, g, h = atom_density(int(z[i]), d.reshape(-1, 3), wfn is None)
            g = g.reshape(*sh, 3)
            rho[sl] += p.reshape(sh)
            total[sl] += g
            if wfn is None:
                hess[sl] += h[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]].reshape(*sh, 6)
                work[sl] += g
            else:
                parts[k][sl] += p.reshape(sh)
                grads[k][sl] += g
        if progress:
            progress((n + 1) / len(order) * (0.95 if wfn is None else 0.3))
    close()
    pts = int(np.prod(shape))
    dg, lam = np.empty(pts), np.empty(pts)
    if wfn is None:
        dg = (np.linalg.norm(absolute, axis=-1) - np.linalg.norm(total, axis=-1)).ravel()
        for a in range(0, pts, 200_000):
            q = hess.reshape(-1, 6)[a:a + 200_000]
            m = q[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
            lam[a:a + len(q)] = np.sign(np.linalg.eigvalsh(m.astype(float))[:, 1]) * rho.ravel()[a:a + len(q)]
    else:
        from .fields import density_derivatives
        block = max(500, int(1.5e7 / wfn.nbf))
        fp, fg = parts.reshape(len(fragments), -1), grads.reshape(len(fragments), -1, 3)
        r0, g0 = rho.ravel(), total.reshape(-1, 3)
        for a in range(0, pts, block):
            if cancel is not None and cancel():
                raise Cancelled("cálculo cancelado")
            e = min(pts, a + block)
            ijk = np.stack(np.unravel_index(np.arange(a, e), shape), 1)
            r, g, h = density_derivatives(wfn, (o + ijk * s) / BOHR)
            base = np.maximum(r0[a:e], 1e-12)[:, None]
            up, tot = 0, 0
            for k in range(len(fragments)):
                w = fp[k, a:e, None] / base
                v = w * g + r[:, None] * (fg[k, a:e] - w * g0[a:e]) / base
                up, tot = up + np.abs(v), tot + v
            dg[a:e] = np.linalg.norm(up, axis=1) - np.linalg.norm(tot, axis=1)
            lam[a:e] = np.sign(np.linalg.eigvalsh(h)[:, 1]) * r
            if progress:
                progress(0.3 + 0.7 * e / pts)
    dg = np.maximum(dg, 0)
    return (Volume(o, axes, dg.reshape(shape), "δg", "ua", ("δg entre fragmentos",)), Volume(o, axes, lam.reshape(shape), "sinal(λ₂)ρ", "e/bohr³", ("sinal(λ₂)ρ",)))
