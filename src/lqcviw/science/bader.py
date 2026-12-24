"""Cargas de Bader (QTAIM): integração de ρ nas bacias atômicas delimitadas por superfícies de fluxo nulo, ∇ρ·n = 0.

Função de onda: quadratura centrada nos átomos (partição de Becke, JCP 88, 2547, 1988; radial de Gauss–Chebyshev; angular de
Lebedev). Cada ponto segue ∇ρ até um núcleo e recebe a bacia dele. Pontos dentro da esfera β de um átomo, onde o gradiente
aponta para o núcleo em todas as direções, pertencem a ele sem trajetória.

Grade regular (CUBE, CHGCAR): método dos pesos de Yu e Trinkle (JCP 134, 064111, 2011). Cada ponto distribui sua densidade
aos vizinhos mais densos em proporção ao fluxo pelas faces da célula de Voronoi. É um sistema triangular esparso, resolvido uma vez.
"""
from dataclasses import dataclass

import numpy as np

from ..core import elements as el
from ..core.model import Cancelled
from ..core.units import BOHR
from .fields import density_derivatives

LEBEDEV = 35                    # grau: 434 pontos por camada
CAPTURE = 0.12                  # bohr; o máximo de um H polarizado fica a poucos centésimos do núcleo


@dataclass
class Basins:
    electrons: np.ndarray           # por átomo
    charges: np.ndarray | None      # Z − N; None quando a carga nuclear correspondente à densidade não é conhecida
    volumes: np.ndarray             # bohr³ com ρ > 0,001 e/bohr³
    spins: np.ndarray | None
    total: float                    # elétrons integrados
    unassigned: float               # elétrons em máximos que não coincidem com um átomo
    note: str = ""


def _becke(points, coords, radii):
    """Pesos de Becke normalizados, (pontos, átomos), com ajuste pelo tamanho dos átomos."""
    n = len(coords)
    if n == 1:
        return np.ones((len(points), 1))
    d = np.linalg.norm(points[:, None] - coords, axis=2)
    p = np.ones((len(points), n))
    for i in range(n):
        for j in range(i):
            mu = (d[:, i] - d[:, j]) / np.linalg.norm(coords[i] - coords[j])
            u = (radii[i] - radii[j]) / (radii[i] + radii[j])
            a = np.clip(u / (u * u - 1), -0.5, 0.5) if abs(u) > 1e-12 else 0.0
            f = mu + a * (1 - mu * mu)
            for _ in range(3):
                f = 1.5 * f - 0.5 * f ** 3
            p[:, i] *= 0.5 * (1 - f)
            p[:, j] *= 0.5 * (1 + f)
    return p / p.sum(1, keepdims=True)


def quadrature(coords, numbers, radial, degree):
    """Função i → (pontos, pesos) da quadratura de Becke centrada no átomo i, em bohr, com a direção do átomo já ponderada."""
    from scipy.integrate import lebedev_rule
    dirs, wang = lebedev_rule(degree)
    size = el.COVALENT[numbers] / BOHR
    k = np.arange(1, radial + 1)
    t = np.cos(k * np.pi / (radial + 1))

    def shells(i):
        rm = max(size[i], 0.6)
        r = rm * (1 + t) / (1 - t)
        w = np.pi / (radial + 1) * np.sin(k * np.pi / (radial + 1)) * 2 * rm / (1 - t) ** 2 * r ** 2
        keep = r < 25
        return coords[i] + (r[keep][:, None, None] * dirs.T).reshape(-1, 3), np.outer(w[keep], wang).ravel()
    return dirs.T, size, shells


def _beta(wfn, i, dirs, limit):
    """Raio até o qual ∇ρ aponta para o núcleo i (ângulo < 45°) em todas as direções."""
    r = np.linspace(0.05, limit, 60)
    p = wfn.coords[i] + (r[:, None, None] * dirs).reshape(-1, 3)
    g = density_derivatives(wfn, p, False)[1].reshape(len(r), len(dirs), 3)
    ok = ((g * -dirs).sum(2) > 0.7071 * np.linalg.norm(g, axis=2)).all(1)
    # Com pseudopotencial a densidade tem um mínimo no núcleo: a região interna ao máximo de valência também é do átomo.
    start = 0
    while start < len(r) and not ok[start] and r[start] < 1.3:
        start += 1
    if start == len(r) or not ok[start]:
        return CAPTURE
    k = start
    while k < len(r) and ok[k]:
        k += 1
    return max(CAPTURE, float(r[k - 1]))


def _ascend(wfn, x, beta, cancel, limit=400):
    """Bacia de cada ponto: índice do átomo, ou −1 se a trajetória termina em outro máximo."""
    from scipy.spatial import cKDTree
    if not len(x):
        return np.empty(0, int)
    R, out = wfn.coords, np.full(len(x), -1)
    tree, k = cKDTree(R), min(3, len(R))
    idx, p = np.arange(len(x)), x.copy()

    def unit(q):
        g = density_derivatives(wfn, q, False)[1]
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return g / np.maximum(n, 1e-300), n[:, 0]
    for _ in range(limit):
        d, j = tree.query(p, k=k)
        d, j = d.reshape(len(p), -1), j.reshape(len(p), -1)
        inside = d < beta[j]
        hit = inside.any(1)
        out[idx[hit]] = j[hit, inside[hit].argmax(1)]
        d, idx, p = d[~hit, 0], idx[~hit], p[~hit]
        if not len(idx):
            break
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        h = np.clip(0.12 * d, 0.04, 0.5)[:, None]
        a, n = unit(p)
        b, _ = unit(p + 0.5 * h * a)
        # Gradiente nulo longe dos núcleos (máximo não nuclear): a trajetória oscila e para no limite.
        live = n > 1e-14
        p, idx = (p + h * b)[live], idx[live]
    return out


def from_wavefunction(wfn, radial=70, progress=None, cancel=None):
    """``Basins`` a partir da função de onda (bases gaussianas, com ou sem pseudopotencial)."""
    R, z = wfn.coords, wfn.numbers
    n = len(R)
    dirs, size, shells = quadrature(R, z, radial, LEBEDEV)
    near = np.linalg.norm(R[:, None] - R, axis=2) + np.eye(n) * 1e9
    beta = np.array([_beta(wfn, i, dirs[::3], min(3.0, 0.9 * near[i].min())) for i in range(n)])
    N, V = np.zeros(n), np.zeros(n)
    S = np.zeros(n) if wfn.unrestricted else None
    lost = 0.0
    for i in range(n):
        p, w = shells(i)
        for a in range(0, len(p), 6000):
            if cancel is not None and cancel():
                raise Cancelled("cálculo cancelado")
            q = p[a:a + 6000]
            v = w[a:a + 6000] * _becke(q, R, size)[:, i]
            phi = wfn.ao(q)
            rho = np.einsum("ij,ij->i", phi @ wfn.dm("total"), phi)
            m = (rho > 1e-9) & (v * rho > 1e-12)
            own = np.full(len(q), -1)
            own[m] = _ascend(wfn, q[m], beta, cancel)
            g = own >= 0
            N += np.bincount(own[g], (v * rho)[g], n)
            V += np.bincount(own[g], (v * (rho > 1e-3))[g], n)
            if S is not None:
                S += np.bincount(own[g], (v * np.einsum("ij,ij->i", phi @ wfn.dm("spin"), phi))[g], n)
            lost += float((v * rho)[~g].sum())
            if progress:
                progress((i + min(1, (a + 6000) / len(p))) / n)
    return Basins(N, wfn.nuclear - N, V, S, float(N.sum() + lost), lost)


def _facets(axes):
    """Vizinhos do reticulado de pontos e fator a/ℓ (área da face de Voronoi sobre a distância)."""
    from scipy.spatial import ConvexHull, Voronoi
    g = np.array(np.meshgrid(*[range(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T
    c = int(np.flatnonzero((g == 0).all(1))[0])
    scale = np.cbrt(abs(np.linalg.det(axes)))
    v = Voronoi(g @ axes / scale)
    out = []
    for (a, b), ridge in zip(v.ridge_points, v.ridge_vertices):
        if c not in (a, b) or -1 in ridge:
            continue
        o = b if a == c else a
        d = v.points[o] - v.points[c]
        length = np.linalg.norm(d)
        q = v.vertices[ridge]
        u = np.linalg.svd(d[None] / length)[2][1:]
        try:
            area = ConvexHull(q @ u.T).volume
        except Exception:       # face degenerada, de área nula
            continue
        if area > 1e-6:
            out.append((g[o], area / length))
    return out


def from_grid(vol, frame, progress=None, cancel=None):
    """``Basins`` a partir de uma densidade em grade regular, periódica quando ``frame`` é periódico."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve_triangular
    from scipy.spatial import cKDTree
    rho = np.asarray(vol.values, float)
    n = rho.size
    periodic = bool(frame.periodic) and np.allclose(vol.axes * np.array(rho.shape)[:, None], frame.cell, atol=1e-2)
    flat = rho.ravel()
    order = np.argsort(-flat, kind="stable")
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    grid = rank.reshape(rho.shape)
    rows, cols, val = [], [], []
    facets = _facets(vol.axes)
    for k, (shift, f) in enumerate(facets):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        nb = np.roll(grid, tuple(-shift), (0, 1, 2))
        inside = np.ones(rho.shape, bool)
        if not periodic:
            for ax, s in enumerate(shift):
                sl = [slice(None)] * 3
                sl[ax] = slice(rho.shape[ax] - s, None) if s > 0 else slice(0, -s)
                if s:
                    inside[tuple(sl)] = False
        m = (inside & (nb < grid)).ravel()
        a, b = grid.ravel()[m], nb.ravel()[m]
        rows.append(a)
        cols.append(b)
        val.append(f * np.maximum(flat[order[b]] - flat[order[a]], 1e-300))
        if progress:
            progress(0.5 * (k + 1) / len(facets))
    rows, cols, val = map(np.concatenate, (rows, cols, val))
    tot = np.bincount(rows, val, n)
    # (1 − Tᵀ) y = ρ, com T de cada ponto para os mais densos: triangular superior na ordem decrescente de densidade.
    from scipy.sparse import identity
    A = (identity(n, format="csr") - coo_matrix((val / tot[rows], (cols, rows)), (n, n)).tocsr())
    tops = np.flatnonzero(tot == 0)
    y = spsolve_triangular(A, np.column_stack([flat[order], (flat[order] > 1e-3).astype(float)]), lower=False, unit_diagonal=True)
    if progress:
        progress(0.95)
    ijk = np.stack(np.unravel_index(order[tops], rho.shape), 1)
    p = vol.origin + ijk @ vol.axes
    X, own = frame.coords, np.arange(len(frame.numbers))
    if periodic:
        from itertools import product
        s = np.array(list(product((-1, 0, 1), repeat=3))) @ frame.cell
        fr = np.linalg.solve(frame.cell.T, X.T).T
        X = ((fr - np.floor(fr)) @ frame.cell + s[:, None]).reshape(-1, 3)
        own = np.tile(own, len(s))
    d, j = cKDTree(X).query(p)
    dv = vol.voxel
    e, va = y[tops, 0] * dv, y[tops, 1] * dv
    z = frame.numbers[own[j]]
    ok = d < np.maximum(0.5, 0.9 * el.COVALENT[z])      # Å; máximos de valência ficam em torno do núcleo
    N = np.bincount(own[j[ok]], e[ok], len(frame.numbers))
    V = np.bincount(own[j[ok]], va[ok], len(frame.numbers))
    total = float(flat.sum() * dv)
    full = abs(total - frame.numbers.sum()) < max(1.5, 0.01 * total)
    note = "" if full else "A grade contém só parte dos elétrons (valência): são mostradas populações, não cargas."
    if full and abs(total - round(total)) > 0.02:
        note = f"A grade integra {total:.2f} elétrons. A diferença até o número inteiro é erro da grade nos caroços e afeta as cargas; use uma grade mais fina.".replace(".", ",", 1)
    return Basins(N, frame.numbers - N if full else None, V, None, total, float(e[~ok].sum()), note)
