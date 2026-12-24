"""Ressonância paramagnética eletrônica: acoplamentos hiperfinos da função de onda e simulação de espectros em campo variável.

Acoplamento de Fermi e dipolar (sem órbita–spin), com ⟨S_z⟩ = S:
    A_iso = P g_N (8π/3) ρ_s(R_N) / 2S,   T_ab = P g_N ∫ρ_s (3 r_a r_b − δ_ab r²)/r⁵ dr / 2S,   P = (μ₀/4π) g_e μ_B μ_N / (h a₀³).

Solução: H = g μ_B B S_z + Σ a I·S. Núcleos equivalentes são somados em spins totais F, e a segunda ordem em a é incluída:
    B(m) = B₀ − Σ a m / gβ − Σ a² [F(F+1) − m²] / (2 gβ hν).
Pó: H = μ_B B·g·S + S·D·S, com os níveis eletrônicos exatos, hiperfina em primeira ordem e média sobre a esfera por triângulos.
Para campo variável, cada linha tem peso 1/|∂(E_j − E_i)/∂B| (Aasa e Vänngård, J. Magn. Reson. 19, 308, 1975).
"""
import re
from dataclasses import dataclass, field
from itertools import product
from math import pi

import numpy as np

from ..core.model import Cancelled
from ..core.units import BOHR, C, H, KB

GE = 2.00231930436092
MUB = 9.2740100657e-24          # J/T
MUN = 5.0507837393e-27
BETA = MUB / H / 1e9            # MHz/mT por unidade de g
P = 1e-7 * GE * MUB * MUN / (H * (BOHR * 1e-10) ** 3) / 1e6     # MHz por e/bohr³ e por unidade de g_N

# isótopo → (spin nuclear, g_N). N. J. Stone, At. Data Nucl. Data Tables 90, 75 (2005).
NUCLEI = {
    "1H": (0.5, 5.58569468), "2H": (1, 0.8574382), "6Li": (1, 0.8220473), "7Li": (1.5, 2.170951), "9Be": (1.5, -0.78495),
    "10B": (3, 0.600215), "11B": (1.5, 1.7924326), "13C": (0.5, 1.4048236), "14N": (1, 0.403761), "15N": (0.5, -0.56637768),
    "17O": (2.5, -0.757516), "19F": (0.5, 5.257736), "23Na": (1.5, 1.478348), "25Mg": (2.5, -0.34218), "27Al": (2.5, 1.4566028),
    "29Si": (0.5, -1.11058), "31P": (0.5, 2.2632), "33S": (1.5, 0.429214), "35Cl": (1.5, 0.5479162), "37Cl": (1.5, 0.4560824),
    "39K": (1.5, 0.26098), "43Ca": (3.5, -0.37637), "45Sc": (3.5, 1.35899), "47Ti": (2.5, -0.31539), "49Ti": (3.5, -0.315477),
    "51V": (3.5, 1.47106), "53Cr": (1.5, -0.31636), "55Mn": (2.5, 1.3813), "57Fe": (0.5, 0.1809), "59Co": (3.5, 1.322),
    "61Ni": (1.5, -0.50001), "63Cu": (1.5, 1.4824), "65Cu": (1.5, 1.5878), "67Zn": (2.5, 0.350192), "69Ga": (1.5, 1.34439),
    "71Ga": (1.5, 1.70818), "73Ge": (4.5, -0.1954373), "75As": (1.5, 0.95965), "77Se": (0.5, 1.07008), "79Br": (1.5, 1.404267),
    "81Br": (1.5, 1.513708), "95Mo": (2.5, -0.3657), "97Mo": (2.5, -0.3734), "99Tc": (4.5, 1.2632), "99Ru": (2.5, -0.256),
    "101Ru": (2.5, -0.288), "103Rh": (0.5, -0.1768), "105Pd": (2.5, -0.257), "107Ag": (0.5, -0.22714), "109Ag": (0.5, -0.26174),
    "119Sn": (0.5, -2.09456), "127I": (2.5, 1.12531), "183W": (0.5, 0.2355696), "185Re": (2.5, 1.2748), "187Re": (2.5, 1.2879),
    "195Pt": (0.5, 1.219), "197Au": (1.5, 0.097164), "199Hg": (0.5, 1.0117710),
}
# Isótopo usado por elemento: o mais abundante com spin nuclear.
USUAL = {"H": "1H", "Li": "7Li", "Be": "9Be", "B": "11B", "C": "13C", "N": "14N", "O": "17O", "F": "19F", "Na": "23Na", "Mg": "25Mg", "Al": "27Al",
         "Si": "29Si", "P": "31P", "S": "33S", "Cl": "35Cl", "K": "39K", "Ca": "43Ca", "Sc": "45Sc", "Ti": "47Ti", "V": "51V", "Cr": "53Cr", "Mn": "55Mn",
         "Fe": "57Fe", "Co": "59Co", "Ni": "61Ni", "Cu": "63Cu", "Zn": "67Zn", "Ga": "69Ga", "Ge": "73Ge", "As": "75As", "Se": "77Se", "Br": "79Br",
         "Mo": "95Mo", "Tc": "99Tc", "Ru": "101Ru", "Rh": "103Rh", "Pd": "105Pd", "Ag": "107Ag", "Sn": "119Sn", "I": "127I", "W": "183W", "Re": "187Re",
         "Pt": "195Pt", "Au": "197Au", "Hg": "199Hg"}
ABUNDANT = {"H", "B", "N", "F", "Na", "Al", "P", "Cl", "Sc", "V", "Mn", "Co", "Cu", "Ga", "As", "Br", "Tc", "Rh", "Ag", "I", "Re", "Au"}      # espectro sem enriquecimento isotópico


@dataclass
class Nucleus:
    isotope: str
    tensor: np.ndarray          # 3 × 3, MHz
    count: int = 1

    @property
    def spin(self):
        return NUCLEI[self.isotope][0]

    @property
    def iso(self):
        return float(np.trace(self.tensor) / 3)


@dataclass
class System:
    spin: float = 0.5
    g: np.ndarray = field(default_factory=lambda: np.eye(3) * GE)
    d: float = 0.0              # MHz
    e: float = 0.0
    nuclei: list = field(default_factory=list)


def couplings(wfn, symbols, cancel=None, progress=None):
    """[(átomo, isótopo, ρ_s no núcleo em e/bohr³, tensor A 3 × 3 em MHz)] para os elementos com isótopo de spin não nulo."""
    if not wfn.unrestricted:
        raise ValueError("a função de onda é de camada fechada: não há densidade de spin")
    two_s = float(wfn.occ[0].sum() - wfn.occ[1].sum())
    if abs(two_s) < 0.5:
        raise ValueError("os números de elétrons α e β são iguais: a normalização por 2S não se aplica")
    from .fields import _mole
    mol, D = _mole(wfn, "spin")
    phi = wfn.ao(wfn.coords)
    rho = np.einsum("pi,ij,pj->p", phi, wfn.dm("spin"), phi)
    out = []
    for k, s in enumerate(symbols):
        if s not in USUAL:
            continue
        if cancel is not None and cancel():
            raise Cancelled("cálculo cancelado")
        if progress:
            progress(k / len(symbols))
        iso = USUAL[s]
        with mol.with_rinv_origin(wfn.coords[k]):
            # ∇_a∇_b sobre 1/r passa às funções por partes: ⟨∂a∂b μ|1/r|ν⟩ + ⟨∂a μ|1/r|∂b ν⟩ e transpostas
            a = mol.intor("int1e_ipiprinv", 9).reshape(3, 3, mol.nao, mol.nao)
            b = mol.intor("int1e_iprinvip", 9).reshape(3, 3, mol.nao, mol.nao)
        t = 2 * np.einsum("abij,ij->ab", a, D) + np.einsum("abij,ij->ab", b, D) + np.einsum("abij,ji->ab", b, D)
        t = (t + t.T) / 2
        t -= np.eye(3) * np.trace(t) / 3        # o traço é o termo de contato, −4πρ_s
        f = P * NUCLEI[iso][1] / two_s
        out.append((k, iso, float(rho[k]), f * (t + np.eye(3) * 8 * pi / 3 * rho[k])))
    return out


def parse(text, unit="MHz", g=GE):
    """Linhas ``quantidade isótopo ; valores``: um valor (isotrópico), três (principais) ou seis (xx yy zz xy xz yz)."""
    k = {"MHz": 1.0, "mT": g * BETA, "G": g * BETA / 10}[unit]
    out = []
    for n, ln in enumerate(text.splitlines(), 1):
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        m = re.match(r"(?:(\d+)\s*[x×]?\s+)?(\d+[A-Z][a-z]?)\s*;\s*(.+)$", ln)
        if not m:
            raise ValueError(f"linha {n}: escreva, por exemplo, “3 1H ; −64,5”")
        if m[2] not in NUCLEI:
            raise ValueError(f"linha {n}: o isótopo {m[2]} não está na tabela ou não tem spin nuclear")
        try:
            v = [float(q.replace("−", "-").replace(",", ".")) * k for q in m[3].split()]
        except ValueError:
            raise ValueError(f"linha {n}: há um valor que não é número") from None
        if len(v) not in (1, 3, 6):
            raise ValueError(f"linha {n}: dê um valor, três (principais) ou seis (xx yy zz xy xz yz)")
        t = np.eye(3) * v[0] if len(v) == 1 else np.diag(v[:3])
        if len(v) == 6:
            for (i, j), q in zip(((0, 1), (0, 2), (1, 2)), v[3:]):
                t[i, j] = t[j, i] = q
        c = int(m[1] or 1)
        if not 1 <= c <= 60:
            raise ValueError(f"linha {n}: a quantidade de núcleos precisa ficar entre 1 e 60")
        out.append(Nucleus(m[2], t, c))
    return out


def totals(spin, count):
    """Spins totais de ``count`` núcleos equivalentes: [(F, multiplicidade)]."""
    dist = {0.0: 1}
    for _ in range(count):
        new = {}
        for f, w in dist.items():
            j = abs(f - spin)
            while j <= f + spin + 1e-9:
                new[j] = new.get(j, 0) + w
                j += 1
        dist = new
    return sorted(dist.items())


def _merge(x, w, tol):
    o = np.argsort(x)
    x, w = x[o], w[o]
    k = np.concatenate([[0], np.cumsum(np.diff(x) > tol)])
    s = np.bincount(k, w)
    return np.bincount(k, w * x) / s, s


def solution(system, ghz):
    """Campos de ressonância (mT) e pesos (soma 1) do espectro isotrópico, com a segunda ordem da hiperfina."""
    g = float(np.trace(system.g) / 3)
    b0 = ghz * 1e3 / (g * BETA)
    x, w = np.array([b0]), np.ones(1)
    for n in system.nuclei:
        a = n.iso / (g * BETA)
        dx, dw = [], []
        for f, mult in totals(n.spin, n.count):
            m = np.arange(-f, f + 1e-9)
            dx.append(-a * m - a * a * (f * (f + 1) - m * m) / (2 * b0))
            dw.append(np.full(len(m), mult / (2 * n.spin + 1) ** n.count))
        dx, dw = np.concatenate(dx), np.concatenate(dw)
        x, w = _merge((x[:, None] + dx).ravel(), (w[:, None] * dw).ravel(), 1e-5)
    return x, w


def _extent(system):
    """Faixa de φ que basta pela simetria dos tensores: 0 (axial em z), π/2 (todos diagonais) ou 2π."""
    ts = [system.g] + [q.tensor for q in system.nuclei]
    if not all(np.allclose(t, np.diag(np.diag(t)), atol=1e-9) for t in ts):
        return 2 * pi
    return 0.0 if not system.e and all(abs(t[0, 0] - t[1, 1]) < 1e-9 for t in ts) else pi / 2


def _mesh(nt, np_, span):
    """(θ, φ, direções, triângulos, ângulos sólidos com soma 1) na metade superior da esfera."""
    th, ph = np.linspace(0, pi / 2, nt + 1), np.linspace(0, span or 0.01, np_ + 1)
    t, p = (q.ravel() for q in np.meshgrid(th, ph, indexing="ij"))
    v = np.column_stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    i, j = (q.ravel() for q in np.meshgrid(np.arange(nt), np.arange(np_), indexing="ij"))
    a = i * (np_ + 1) + j
    tri = np.concatenate([np.column_stack([a, a + 1, a + np_ + 1]), np.column_stack([a + 1, a + np_ + 2, a + np_ + 1])])
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1)
    keep = area > 1e-14
    return th, ph, v, tri[keep], area[keep] / area.sum()


def _spin_matrices(s):
    m = np.arange(s, -s - 1e-9, -1)
    up = np.diag(np.sqrt(s * (s + 1) - m[1:] * (m[1:] + 1)), 1)
    return np.array([(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)])


def powder(system, ghz, grid, temperature=298.15, orientations=None, cancel=None):
    """Densidade de absorção (não convoluída) em ``grid`` uniforme de campo (mT)."""
    s, nu = system.spin, ghz * 1e3
    span = _extent(system)
    n = orientations or (120 if s == 0.5 or not span else 36)
    size = (n, 1 if not span else n if span < 2 else 3 * n)
    th, ph, v, tri, area = _mesh(*size, span)
    gn = v @ system.g.T                          # vetor g·n
    ge = np.linalg.norm(gn, axis=1)
    lines = []                                   # [(campo por orientação, peso, vetor ΔS, |dE/dB|)]
    # direções transversais ao campo, para a probabilidade de transição
    ref = np.where(np.abs(v[:, 2:3]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
    e1 = np.cross(v, ref)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(v, e1)
    if s == 0.5:
        u = gn / ge[:, None]
        tr = [q @ system.g.T for q in (e1, e2)]
        p = sum((q * q).sum(1) - (q * u).sum(1) ** 2 for q in tr) / 4
        lines.append((nu / (ge * BETA), p, u, ge * BETA))
    else:
        S = _spin_matrices(s)
        h0 = system.d * (S[2] @ S[2] - np.eye(len(S[2])) * s * (s + 1) / 3) + system.e * (S[0] @ S[0] - S[1] @ S[1])
        bs = np.linspace(max(0.0, grid[0] - 5), grid[-1] + 5, 160)
        d = len(S[2])
        res = {}
        for a in range(0, len(v), 200):
            if cancel is not None and cancel():
                raise Cancelled("cálculo cancelado")
            z = np.einsum("oa,aij->oij", gn[a:a + 200], S) * BETA
            w, c = np.linalg.eigh(h0 + bs[None, :, None, None] * z[:, None])
            for i, j in product(range(d), range(d)):
                if j <= i:
                    continue
                f = w[:, :, j] - w[:, :, i] - nu
                o, k = np.nonzero(f[:, :-1] * f[:, 1:] < 0)
                if not len(o):
                    continue
                t = f[o, k] / (f[o, k] - f[o, k + 1])
                near = k + (t > 0.5)
                ci, cj = c[o, near, :, i], c[o, near, :, j]
                mom = np.einsum("oi,aij,oj->ao", ci.conj(), S, cj)
                p = sum(np.abs(np.einsum("oa,ao->o", (q[a:a + 200] @ system.g.T)[o], mom)) ** 2 for q in (e1, e2))
                sl = np.abs((f[o, k + 1] - f[o, k]) / (bs[1] - bs[0]))
                dm = np.einsum("oi,aij,oj->oa", cj.conj(), S, cj).real - np.einsum("oi,aij,oj->oa", ci.conj(), S, ci).real
                e = w[o, near] - w[o, near].min(1)[:, None]
                q = np.exp(-e * 1e6 * H / (KB * temperature))
                pop = (q[:, i] - q[:, j]) / q.sum(1)
                rank = np.zeros(len(o), int)      # uma mesma transição pode cruzar hν mais de uma vez
                rank[1:] = np.where(o[1:] == o[:-1], 1, 0)
                for m in range(2, 6):
                    rank[m:] += np.where((o[m:] == o[:-m]), 1, 0)
                for r in np.unique(rank):
                    y = rank == r
                    B, W, M, L = res.setdefault((i, j, int(r)), (np.full(len(v), np.nan), np.zeros(len(v)), np.zeros((len(v), 3)), np.ones(len(v))))
                    x = a + o[y]
                    B[x], W[x], M[x], L[x] = bs[k[y]] + t[y] * (bs[1] - bs[0]), p[y] * pop[y], dm[y], sl[y]
        lines = list(res.values())
    # As posições variam devagar com a orientação: onde a transição existe em toda a esfera, a malha é refinada por interpolação cúbica.
    fine = _mesh(4 * size[0], 4 * size[1], span)[2:] if s > 0.5 and span and size[1] >= 4 else None
    if fine:
        from scipy.interpolate import RectBivariateSpline
        t2, p2 = np.linspace(0, pi / 2, 4 * size[0] + 1), np.linspace(0, span, 4 * size[1] + 1)
        up = lambda q: RectBivariateSpline(th, ph, q.reshape(len(th), len(ph)))(t2, p2).ravel()
    # Configurações nucleares: um deslocamento por orientação
    out = np.zeros(len(grid))
    step = grid[1] - grid[0]
    sub = 6
    bary = np.array([((i + q) / sub, (j + q) / sub) for q in (1 / 3, 2 / 3) for i in range(sub) for j in range(sub) if i + j < (sub if q < 0.5 else sub - 1)])
    bary = np.column_stack([bary, 1 - bary.sum(1)])
    for B, W, M, L in lines:
        shifts, mesh = [np.linalg.norm(M @ q.tensor.T, axis=1) / L for q in system.nuclei], (v, tri, area)
        W = W / L
        if fine and np.isfinite(B).all():
            B, W, shifts, mesh = up(B), np.maximum(up(W), 0), [up(K) for K in shifts], fine
        nv, tr3, ar3 = len(mesh[0]), mesh[1], mesh[2]
        conf = [(np.zeros(nv), 1.0)]
        for q, K in zip(system.nuclei, shifts):
            f = q.spin * q.count
            w = np.ones(1)
            for _ in range(q.count):
                w = np.convolve(w, np.ones(int(round(2 * q.spin)) + 1))
            conf = [(x + m * K, y * p) for x, y in conf for m, p in zip(np.arange(-f, f + 1e-9), w / w.sum())]
            if len(conf) > 4000:
                raise ValueError("há linhas hiperfinas demais para o pó; deixe só os núcleos com acoplamento maior")
        good = np.isfinite(B[tr3]).all(1)
        tt, ww = tr3[good], ar3[good] * W[tr3[good]].mean(1) / len(bary)
        if not len(tt):
            continue
        base = B[tt] @ bary.T
        ww = np.repeat(ww[:, None], len(bary), 1).ravel()
        for x, p in conf:
            if cancel is not None and cancel():
                raise Cancelled("cálculo cancelado")
            pos = ((base + x[tt] @ bary.T).ravel() - grid[0]) / step
            k = np.floor(pos).astype(int)
            r = pos - k
            y = (k >= 0) & (k < len(grid) - 1)
            out += np.bincount(k[y], ww[y] * p * (1 - r[y]), len(grid)) + np.bincount(k[y] + 1, ww[y] * p * r[y], len(grid))
    return out / step


def shape(x, width, kind="gauss", derivative=True):
    """Perfil de área 1 com largura pico a pico ``width`` (mT) da derivada, como se lê no espectrômetro."""
    if kind == "gauss":
        s = width / 2
        y = np.exp(-x * x / (2 * s * s)) / (s * np.sqrt(2 * pi))
        return -x / s ** 2 * y if derivative else y
    h = width * np.sqrt(3) / 2                  # meia largura à meia altura
    y = h / pi / (x * x + h * h)
    return -2 * x / (x * x + h * h) * y if derivative else y


def spectrum(system, ghz, width, span=None, points=4000, kind="gauss", derivative=True, solid=False, temperature=298.15, cancel=None):
    """(campo em mT, sinal normalizado ao maior valor, linhas do caso isotrópico ou None)."""
    if width <= 0 or ghz <= 0:
        raise ValueError("a frequência e a largura precisam ser positivas")
    lo, hi = span or window(system, ghz, width, solid)
    points = int(np.clip((hi - lo) / width * 8, points, 40000))
    x = np.linspace(lo, hi, points)
    if solid:
        a = powder(system, ghz, x, temperature, cancel=cancel)
        step, sticks = x[1] - x[0], None
        reach = min(len(x) - 1, int((8 if kind == "gauss" else 60) * width / step))
        y = np.convolve(a, shape(np.arange(-reach, reach + 1) * step, width, kind, derivative), "full")[reach:reach + len(x)]
    else:
        sticks = solution(system, ghz)
        y = np.zeros(points)
        for b, w in zip(*sticks):
            if kind == "gauss":
                i, j = np.searchsorted(x, (b - 6 * width, b + 6 * width))
                y[i:j] += w * shape(x[i:j] - b, width, kind, derivative)
            else:
                y += w * shape(x - b, width, kind, derivative)
    top = np.abs(y).max()
    return x, y / top if top > 0 else y, sticks


def window(system, ghz, width, solid=False):
    """Intervalo de campo que contém o espectro."""
    gs = np.linalg.svd(system.g, compute_uv=False) if solid else np.array([np.trace(system.g) / 3])
    b = ghz * 1e3 / (gs * BETA)
    gm = float(gs.mean()) * BETA
    big = lambda n: float(np.abs(np.linalg.eigvalsh(n.tensor)).max()) if solid else abs(n.iso)
    pad = sum(n.spin * n.count * big(n) for n in system.nuclei) / gm
    lo, hi = b.min() - pad, b.max() + pad
    if solid and system.spin > 0.5:
        z = (2 * system.spin - 1) * (abs(system.d) + abs(system.e)) / gm
        lo, hi = max(0.0, min(lo - z, b.min() / 2.2)), hi + z
        hi = min(hi, 6 * b.max() + pad)
    m = max(6 * width, 0.08 * (hi - lo))
    return max(0.0, float(lo - m)), float(hi + m)


def rhombicity(values):
    """(D, E) em unidades de ``values``, os valores principais de um tensor sem traço, na convenção |D_zz| ≥ |D_xx|, |D_yy| e 0 ≤ E/D ≤ 1/3."""
    v = np.asarray(values, float) - np.mean(values)
    z = v[np.argmax(np.abs(v))]
    a, b = np.delete(v, np.argmax(np.abs(v)))
    d = 1.5 * z
    e = (a - b) / 2
    return float(d), float(np.copysign(abs(e), d))


CM = C / 1e4                    # MHz por cm⁻¹


def lines_count(system):
    """Número de linhas de primeira ordem em solução."""
    return int(np.prod([2 * n.spin * n.count + 1 for n in system.nuclei])) if system.nuclei else 1


def fit(system, ghz, width, x, y, kind="gauss", derivative=True):
    """Ajusta g, largura e acoplamentos isotrópicos à curva medida (mT). Retorna (sistema, largura, correlação).

    Parte dos valores dados: ajusta melhor quando o espectro inicial já se parece com o medido.
    """
    from scipy.optimize import least_squares
    y = y / np.abs(y).max()
    g0 = float(np.trace(system.g) / 3)
    a0 = np.array([n.iso for n in system.nuclei])

    def build(p):
        n = [Nucleus(q.isotope, np.eye(3) * float(a), q.count) for q, a in zip(system.nuclei, p[2:])]
        return System(system.spin, np.eye(3) * (g0 + p[0] * 1e-3), 0.0, 0.0, n)

    def model(p):
        b, w = solution(build(p), ghz)
        return (shape(x[:, None] - b, width * np.exp(p[1]), kind, derivative) @ w) if len(b) * len(x) < 4e7 else np.zeros(len(x))

    def residual(p):
        m = model(p)
        k = m @ m
        return y - (m @ y / k if k > 0 else 0) * m
    best, scale = None, np.concatenate([[1.0, 0.3], np.maximum(1.0, 0.05 * np.abs(a0))])
    for start in (0.0, -0.5, 0.5):              # a fase do espectro medido desloca g; três partidas evitam mínimos vizinhos
        p0 = np.concatenate([[start, 0.0], a0])
        r = least_squares(residual, p0, x_scale=scale, max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    m = model(best.x)
    n = np.linalg.norm(m) * np.linalg.norm(y)
    return build(best.x), float(width * np.exp(best.x[1])), float(m @ y / n) if n else float("nan")
