"""Campos escalares na grade a partir da função de onda, isosuperfícies e cortes.

ρ = Σ P_μν φ_μ φ_ν ;  τ = ½ Σ n_i |∇ψ_i|² ;  D = τ − |∇ρ|²/(8ρ) ;  D₀ = (3/10)(3π²)^{2/3} ρ^{5/3}
ELF = 1/(1 + (D/D₀)²)  (Becke & Edgecombe, JCP 92, 5397, 1990; Savin et al., Angew. 31, 187, 1992)
LOL = 1/(1 + τ/D₀)     (Schmider & Becke, THEOCHEM 527, 51, 2000)
RDG = |∇ρ| / (2(3π²)^{1/3} ρ^{4/3}), colorido por sinal(λ₂)ρ  (Johnson et al., JACS 132, 6498, 2010)
V(r) = Σ Z_A/|r − R_A| − Σ P_μν ∫ φ_μ φ_ν /|r − r'| dr'  (integrais analíticas do libcint, via PySCF)
"""
from collections import namedtuple

import numpy as np

from ..core.model import Cancelled
from ..core.units import BOHR
from ..io.volume import Volume

CF = 0.3 * (3 * np.pi ** 2) ** (2 / 3)
CS = 1 / (2 * (3 * np.pi ** 2) ** (1 / 3))
Kind = namedtuple("Kind", "title unit iso signed")
KINDS = {
    "orbital": Kind("Orbital molecular", "bohr⁻³ᐟ²", 0.05, True),
    "densidade": Kind("Densidade eletrônica", "e/bohr³", 0.02, False),
    "spin": Kind("Densidade de spin", "e/bohr³", 0.005, True),
    "potencial": Kind("Potencial eletrostático", "Eh/e", 0.05, True),
    "laplaciano": Kind("Laplaciano da densidade", "e/bohr⁵", 0.2, True),
    "elf": Kind("ELF", "", 0.80, False),
    "lol": Kind("LOL", "", 0.60, False),
    "fukui+": Kind("Fukui f⁺ (ataque nucleofílico)", "e/bohr³", 0.005, True),
    "fukui-": Kind("Fukui f⁻ (ataque eletrofílico)", "e/bohr³", 0.005, True),
    "dual": Kind("Descritor dual f⁺ − f⁻", "e/bohr³", 0.005, True),
    "rdg": Kind("Gradiente reduzido (NCI)", "", 0.50, False),
    "lambda2": Kind("sinal(λ₂)·ρ", "e/bohr³", 0.02, True),
}
MAX_POINTS = 40_000_000


def grid(coords, step=0.20, margin=3.0):
    """Origem, passos e forma de uma grade ortogonal (Å) que envolve os átomos."""
    if step <= 0 or margin < 0:
        raise ValueError("passo e margem da grade devem ser positivos")
    lo, hi = coords.min(0) - margin, coords.max(0) + margin
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    if np.prod(shape, dtype=float) > MAX_POINTS:
        raise ValueError(f"grade com {np.prod(shape, dtype=float) / 1e6:.0f} milhões de pontos; aumente o passo")
    return (lo + hi - (shape - 1) * step) / 2, np.eye(3) * step, tuple(int(n) for n in shape)


def auto_step(wfn, kind, margin=3.0):
    """Passo (Å) que mantém o cálculo em poucos segundos: até cerca de 0,8 milhão de pontos, menos em bases grandes e no potencial."""
    size = np.prod(np.ptp(wfn.coords * BOHR, axis=0) + 2 * margin)
    if kind == "potencial":
        return float(np.clip((size / 6e4) ** (1 / 3), 0.20, 0.40))
    n = np.clip(1.2e8 / max(wfn.nbf, 1), 1.5e5, 8e5)
    return float(np.clip((size / n) ** (1 / 3), 0.08, 0.30))


def evaluate(wfn, kind, points, mo=None):
    """Campo em pontos (Å). ``mo`` = (spin, índice) para orbitais. Unidades atômicas."""
    p = np.asarray(points, float) / BOHR
    if kind == "orbital":
        s, i = mo
        if not 0 <= i < len(wfn.coefs[s]):
            raise ValueError(f"o arquivo traz a energia do orbital {i + 1}, mas os coeficientes só vão até o {len(wfn.coefs[s])}. Peça ao programa que imprima mais orbitais virtuais")
        return wfn.ao(p) @ wfn.coefs[s][i]
    if kind == "potencial":
        return potential(wfn, p)
    if kind in ("densidade", "spin"):
        a = wfn.ao(p)
        return np.einsum("ij,ij->i", a @ wfn.dm("spin" if kind == "spin" else "total"), a)
    if kind in ("fukui+", "fukui-", "dual"):
        return _fukui(wfn, p, kind)
    if kind in ("elf", "lol"):
        return _localization(wfn, p, kind)
    rho, g, h = density_derivatives(wfn, p, kind != "rdg")
    if kind == "laplaciano":
        return np.einsum("ijj->i", h)
    if kind == "rdg":
        n = np.linalg.norm(g, axis=1)
        return CS * n / np.maximum(rho, 1e-30) ** (4 / 3)
    return np.sign(np.linalg.eigvalsh(h)[:, 1]) * rho


def _fukui(wfn, p, kind):
    """Diferença entre as densidades com N ± 1 elétrons quando o cálculo as traz; caso contrário, |LUMO|² e |HOMO|²."""
    ions = getattr(wfn, "ions", None)
    if ions:
        rho = [evaluate(w, "densidade", p * BOHR) for w in (ions[0], wfn, ions[1])]
        plus, minus = rho[0] - rho[1], rho[1] - rho[2]
    else:
        from .reactivity import frontier
        a = wfn.ao(p)
        minus, plus = ((a @ wfn.coefs[s][k]) ** 2 for s, k in frontier(wfn))
    return {"fukui+": plus, "fukui-": minus, "dual": plus - minus}[kind]


def density_derivatives(wfn, p, hessian=True, kind="total"):
    """ρ, ∇ρ e ∇∇ρ em pontos (bohr)."""
    a = wfn.ao(p, 2 if hessian else 1)
    P = wfn.dm(kind)
    q = a[0] @ P
    rho = np.einsum("ij,ij->i", q, a[0])
    g = np.column_stack([2 * np.einsum("ij,ij->i", q, a[1 + k]) for k in range(3)])
    if not hessian:
        return rho, g, None
    h = np.empty((len(p), 3, 3))
    for n, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        h[:, i, j] = h[:, j, i] = 2 * (np.einsum("ij,ij->i", q, a[4 + n]) + np.einsum("ij,ij->i", a[1 + i] @ P, a[1 + j]))
    return rho, g, h


def _localization(wfn, p, kind):
    a = wfn.ao(p, 1)
    d = d0 = tau_t = 0
    for c, o in zip(wfn.coefs, wfn.occ):
        m = o > 1e-8
        psi = a[0] @ c[m].T
        n = o[m]
        rho = (psi * psi) @ n
        g2, tau = 0, 0
        for k in range(3):
            dp = a[1 + k] @ c[m].T
            tau = tau + 0.5 * (dp * dp) @ n
            g2 = g2 + (2 * (psi * dp) @ n) ** 2
        r = np.maximum(rho, 1e-30)
        d = d + tau - g2 / (8 * r)
        # Caso polarizado: D₀σ com 2^{2/3}, equivalente ao gás homogêneo do mesmo spin.
        d0 = d0 + CF * (2 ** (2 / 3) if wfn.unrestricted else 1) * r ** (5 / 3)
        tau_t = tau_t + tau
    # 2,87·10⁻⁵ evita ELF espúria nas caudas (mesmo valor adotado pelo Multiwfn).
    x = (d + 2.871e-5) / d0 if kind == "elf" else tau_t / d0
    return 1 / (1 + (x * x if kind == "elf" else x))


def potential_available():
    from importlib.util import find_spec
    return find_spec("pyscf") is not None


def _mole(wfn, kind="total"):
    """Base equivalente no libcint, em funções cartesianas, e a matriz densidade correspondente."""
    from pyscf import gto
    from ..science.wavefunction import cartesian_powers
    P, basis = wfn.dm(kind), {}
    for s in wfn.shells:
        basis.setdefault(s.atom, []).append((s.l, s.exps, s.coefs))
    mol = gto.Mole()
    mol.unit, mol.cart, mol.verbose, mol.spin = "Bohr", True, 0, None
    mol.atom = [[f"H{i}", tuple(r)] for i, r in enumerate(wfn.coords)]
    # O libcint agrupa por momento angular dentro do átomo; a ordem original é recuperada abaixo.
    order = []
    for at in range(len(wfn.coords)):
        idx = [k for k, s in enumerate(wfn.shells) if s.atom == at]
        order += sorted(idx, key=lambda k: wfn.shells[k].l)
    mol.basis = {f"H{i}": [[l, *map(list, zip(e, c))] for l, e, c in sorted(b, key=lambda t: t[0])] for i, b in basis.items()}
    for i in range(len(wfn.coords)):
        mol.basis.setdefault(f"H{i}", [])
    mol.build(parse_arg=False, dump_input=False)
    offs, n = {}, 0
    for k in order:
        offs[k] = n
        n += len(cartesian_powers(wfn.shells[k].l))
    if n != mol.nao:
        raise ValueError("base incompatível com o módulo de integrais")
    T = np.zeros((wfn.nbf, n))
    for k, s in enumerate(wfn.shells):
        f = {0: np.sqrt(1 / (4 * np.pi)), 1: np.sqrt(3 / (4 * np.pi))}.get(s.l, 1.0)
        t = wfn._angular(s) / f
        T[wfn.offsets[k]:wfn.offsets[k + 1], offs[k]:offs[k] + t.shape[1]] = t
    return mol, T.T @ P @ T


def potential(wfn, p, cancel=None):
    if not potential_available():
        raise RuntimeError("o potencial eletrostático requer o PySCF, que não está instalado")
    cache = getattr(wfn, "_mole", None)
    if cache is None:
        cache = wfn._mole = _mole(wfn)
    mol, D = cache
    d = np.linalg.norm(p[:, None] - wfn.coords, axis=2)
    v = (wfn.nuclear / np.maximum(d, 1e-8)).sum(1)
    size = max(20, int(6e7 / mol.nao ** 2))
    for a in range(0, len(p), size):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        ints = mol.intor("int1e_grids", hermi=1, grids=p[a:a + size])
        v[a:a + size] -= np.einsum("gij,ij->g", ints, D, optimize=True)
    return v


def compute(wfn, kind, mo=None, step=0.20, margin=3.0, progress=None, cancel=None, like=None):
    """Volume do campo pedido, em blocos, com progresso e cancelamento. ``step`` None escolhe o passo automaticamente."""
    o, axes, shape = (like.origin, like.axes, like.shape) if like is not None else grid(wfn.coords * BOHR, step or auto_step(wfn, kind, margin), margin)
    n = int(np.prod(shape))
    out = np.empty(n)
    heavy = kind not in ("orbital", "densidade", "spin", "potencial", "fukui+", "fukui-", "dual")
    size = max(500, int((1.5e7 if heavy else 6e7) / max(1, wfn.nbf)))
    for a in range(0, n, size):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        ijk = np.stack(np.unravel_index(np.arange(a, min(n, a + size)), shape), 1)
        out[a:a + size] = evaluate(wfn, kind, o + ijk @ axes, mo)
        if progress:
            progress(min(1.0, (a + size) / n))
    k = KINDS[kind]
    title = k.title
    if kind == "orbital":
        title = f"Orbital {mo[1] + 1}" + ("" if not wfn.unrestricted else " α" if mo[0] == 0 else " β")
    quantity = {"densidade": "densidade", "spin": "densidade de spin", "potencial": "potencial eletrostático"}.get(kind, kind)
    return Volume(np.asarray(o, float), np.asarray(axes, float), out.reshape(shape), quantity, k.unit, (title,))


def nci(wfn, step=0.12, margin=1.2, rho_cut=0.05, progress=None, cancel=None):
    """(RDG, sinal(λ₂)ρ) na mesma grade. RDG é mascarado onde ρ > ``rho_cut`` (regiões covalentes) ou ρ < 5·10⁻⁴."""
    o, axes, shape = grid(wfn.coords * BOHR, step, margin)
    n = int(np.prod(shape))
    s, l2 = np.empty(n), np.empty(n)
    size = max(500, int(1.5e7 / wfn.nbf))
    for a in range(0, n, size):
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        ijk = np.stack(np.unravel_index(np.arange(a, min(n, a + size)), shape), 1)
        rho, g, h = density_derivatives(wfn, (o + ijk @ axes) / BOHR)
        v = CS * np.linalg.norm(g, axis=1) / np.maximum(rho, 1e-30) ** (4 / 3)
        v[(rho > rho_cut) | (rho < 5e-4)] = 100.0
        s[a:a + size], l2[a:a + size] = v, np.sign(np.linalg.eigvalsh(h)[:, 1]) * rho
        if progress:
            progress(min(1.0, (a + size) / n))
    return (Volume(o, axes, s.reshape(shape), "RDG", "", ("Gradiente reduzido",)),
            Volume(o, axes, l2.reshape(shape), "sinal(λ₂)ρ", "e/bohr³", ("sinal(λ₂)ρ",)))


def scatter(x, y, xlim, ylim, bins=(420, 260)):
    """Um ponto por célula de uma malha fina: conserva o contorno e os picos do diagrama com poucos milhares de pontos."""
    x, y = np.ravel(x), np.ravel(y)
    ok = (x > xlim[0]) & (x < xlim[1]) & (y > ylim[0]) & (y < ylim[1])
    x, y = x[ok], y[ok]
    k = np.floor((x - xlim[0]) / (xlim[1] - xlim[0]) * bins[0]).astype(int) * bins[1] + np.floor((y - ylim[0]) / (ylim[1] - ylim[0]) * bins[1]).astype(int)
    _, i = np.unique(k, return_index=True)
    return x[i], y[i]


# Isosuperfícies ------------------------------------------------------------------------------------

def isosurface(volume, level):
    """(vértices Å, normais para fora do módulo maior, faces) por marching cubes; None se o nível não cruza a grade."""
    from skimage.measure import marching_cubes
    v = np.asarray(volume.values, "f4")
    if not v.min() < level < v.max():
        return None
    vert, faces, _, _ = marching_cubes(v, level, allow_degenerate=False)
    # Normal analítica do campo interpolado: −∇f transformado para eixos oblíquos.
    from scipy.ndimage import map_coordinates
    g = np.empty((len(vert), 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 0.75
        g[:, k] = map_coordinates(v, (vert + e).T, order=1, mode="nearest") - map_coordinates(v, (vert - e).T, order=1, mode="nearest")
    n = np.linalg.solve(volume.axes, g.T).T
    n *= -np.sign(level) if level else -1
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    xyz = volume.origin + vert @ volume.axes
    a, b, c = (xyz[faces[:, k]] for k in range(3))
    # Orientação das faces coerente com as normais, exigida pelo descarte de faces de trás.
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), n[faces].sum(1)) < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, ::-1]
    return xyz.astype("f4"), n.astype("f4"), faces.astype("i4")


MAPS = {
    "Azul–branco–vermelho": [(0.13, 0.30, 0.72), (0.55, 0.70, 0.93), (0.96, 0.96, 0.96), (0.95, 0.62, 0.52), (0.72, 0.09, 0.13)],
    "Arco-íris (vermelho negativo)": [(0.80, 0.07, 0.10), (0.96, 0.75, 0.12), (0.15, 0.68, 0.28), (0.10, 0.70, 0.85), (0.10, 0.20, 0.75)],
    "Azul–verde–vermelho (NCI)": [(0.05, 0.10, 0.80), (0.10, 0.62, 0.60), (0.12, 0.65, 0.18), (0.75, 0.55, 0.10), (0.85, 0.08, 0.08)],
    "Viridis": [(0.267, 0.005, 0.329), (0.229, 0.322, 0.546), (0.128, 0.567, 0.551), (0.369, 0.789, 0.383), (0.993, 0.906, 0.144)],
    "Cinza": [(0.15, 0.15, 0.15), (0.95, 0.95, 0.95)],
}


def colormap(values, lo, hi, name="Azul–branco–vermelho", reverse=False):
    stops = np.array(MAPS[name][::-1] if reverse else MAPS[name])
    t = np.clip((np.nan_to_num(np.asarray(values, float), nan=(lo + hi) / 2) - lo) / ((hi - lo) or 1), 0, 1)
    x = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(t, x, stops[:, k]) for k in range(3)], -1)


def surface_statistics(volume, mesh, level):
    """Área (Å²) e volume (Å³) encerrados pela isosuperfície."""
    v, _, f = mesh
    a, b, c = v[f[:, 0]].astype(float), v[f[:, 1]].astype(float), v[f[:, 2]].astype(float)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    if volume.quantity == "RDG":          # a região de interesse é a de valores baixos: volume da própria malha
        return float(area), float(abs(np.einsum("ij,ij", a, np.cross(b, c))) / 6)
    # Fração ocupada de cada célula na fronteira, pela inclinação local: reduz o erro de contar células inteiras.
    h = (volume.values - level) * (1 if level > 0 else -1)
    g = np.sqrt(sum(d ** 2 for d in np.gradient(h)))
    inside = np.clip(0.5 + h / np.maximum(g, 1e-30), 0, 1).sum()
    return float(area), float(inside * abs(np.linalg.det(volume.axes)))


def plane(points, margin=2.0, n=220):
    """Plano pelos 3 pontos (Å): (centro, u, v, meia-largura, grade n×n×3). Direção u: do primeiro ao segundo átomo."""
    p = np.asarray(points, float)
    u = p[1] - p[0]
    nrm = np.cross(u, p[2] - p[0])
    if np.linalg.norm(nrm) < 1e-6:
        raise ValueError("os três átomos são colineares e não definem um plano")
    u /= np.linalg.norm(u)
    nrm /= np.linalg.norm(nrm)
    v = np.cross(nrm, u)
    c = p.mean(0)
    half = np.abs((p - c) @ np.stack([u, v], 1)).max() + margin
    t = np.linspace(-half, half, n)
    return c, u, v, half, c + t[None, :, None] * u + t[:, None, None] * v


def slice_values(source, pts, kind=None, mo=None):
    """Valores no plano a partir de um Volume (interpolação) ou da função de onda (exato)."""
    flat = pts.reshape(-1, 3)
    if isinstance(source, Volume):
        return source.sample(flat).reshape(pts.shape[:2])
    out = np.concatenate([evaluate(source, kind, flat[a:a + 4000], mo) for a in range(0, len(flat), 4000)])
    return out.reshape(pts.shape[:2])
