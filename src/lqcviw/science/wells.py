"""Níveis quânticos em uma dimensão a partir de uma varredura: vibração em um poço e rotação interna impedida."""
import numpy as np

from ..core.elements import ISOTOPE_MASSES
from ..core.units import AMU, C, H, HARTREE_CM, KB, R

B_CM = H / (8 * np.pi ** 2 * C * 100) / (AMU * 1e-20)       # ħ²/2I em cm⁻¹ para I = 1 u·Å²  (16,857629)


def well(x, v, mass, count=20, points=600):
    """(níveis em cm⁻¹ acima do mínimo, energia do mínimo em Eh, posição do mínimo, grade, V em cm⁻¹, funções de onda).

    ``x`` em Å, ``v`` em Eh, ``mass`` em u. Base de seno cardinal (Colbert e Miller, J. Chem. Phys. 96, 1982, 1992) sobre um spline cúbico.
    Só são devolvidos os níveis abaixo da menor das duas pontas da varredura.
    """
    from scipy.interpolate import CubicSpline
    x, v = np.asarray(x, float), np.asarray(v, float)
    o = np.argsort(x)
    x, v = x[o], v[o]
    if len(x) < 5 or np.any(np.diff(x) <= 0):
        raise ValueError("são necessários ao menos cinco pontos distintos")
    if mass <= 0:
        raise ValueError("a massa reduzida deve ser positiva")
    s = CubicSpline(x, v)
    g = np.linspace(x[0], x[-1], points)
    q = s(g)
    k = int(q.argmin())
    if k in (0, points - 1):
        raise ValueError("o mínimo está na ponta da varredura: amplie o intervalo")
    r = [float(p) for p in s.derivative().roots(extrapolate=False) if x[0] < p < x[-1]]
    x0 = min(r, key=lambda p: float(s(p))) if r else float(g[k])
    e0 = float(s(x0))
    V = (q - e0) * HARTREE_CM
    h = g[1] - g[0]
    i = np.arange(points)
    d = i[:, None] - i
    with np.errstate(divide="ignore"):
        T = np.where(d == 0, np.pi ** 2 / 3, 2.0 / np.where(d == 0, 1, d) ** 2) * np.where(d % 2, -1.0, 1.0)
    e, c = np.linalg.eigh(B_CM / (mass * h * h) * T + np.diag(V))
    top = min(V[0], V[-1])
    keep = np.flatnonzero(e < top)[:count]
    if not len(keep):
        raise ValueError("a varredura não chega ao primeiro nível: amplie o intervalo")
    return e[keep], e0, x0, g, V, c[:, keep] / np.sqrt(h)


def constants(levels):
    """(ωe, ωe·xe) em cm⁻¹ pelos três primeiros níveis: E(v) = ωe(v + ½) − ωexe(v + ½)². None se faltam níveis."""
    if len(levels) < 3:
        return None
    a, b = levels[1] - levels[0], levels[2] - levels[1]
    return float(2 * a - b), float((a - b) / 2)


def tops(frame, bonds, ids):
    """(átomos que giram de um lado, do outro) para o diedro ``ids``. ValueError se a ligação central pertence a um anel."""
    import networkx as nx
    g = nx.Graph((q.a, q.b) for q in bonds if q.kind not in ("hbond", "contact"))
    g.add_nodes_from(range(len(frame.numbers)))
    j, k = ids[1], ids[2]
    if g.has_edge(j, k):
        g.remove_edge(j, k)
    a, b = nx.node_connected_component(g, j), nx.node_connected_component(g, k)
    if k in a:
        raise ValueError("a ligação central do diedro pertence a um anel: não há rotação interna livre")
    return sorted(a), sorted(b)


def reduced_inertia(frame, bonds, ids):
    """I = I₁I₂/(I₁ + I₂) em u·Å², cada parte em torno do eixo da ligação (aproximação I(2,1) de Pitzer sem acoplamento)."""
    x, m = frame.coords, ISOTOPE_MASSES[frame.numbers]
    o, u = x[ids[1]], x[ids[2]] - x[ids[1]]
    u = u / np.linalg.norm(u)
    i = []
    for part in tops(frame, bonds, ids):
        d = np.cross(x[part] - o, u)
        i.append(float(m[part] @ (d ** 2).sum(1)))
    if min(i) < 1e-3:
        raise ValueError("um dos lados da ligação é linear: não há rotação interna")
    return i[0] * i[1] / (i[0] + i[1])


def rotor(angles, v, inertia, terms=6, size=150):
    """Rotor impedido em 360°. (níveis em cm⁻¹ acima do mínimo, coeficientes de Fourier, energia do mínimo em Eh, RMS do ajuste em cm⁻¹)."""
    a, v = np.radians(np.asarray(angles, float)), np.asarray(v, float)
    span = np.ptp(a)
    if span < np.radians(300):
        raise ValueError("o rotor impedido exige a varredura do diedro em 360°")
    n = min(terms, (len(np.unique(np.round(np.degrees(a) % 360, 3))) - 1) // 2)
    if n < 1:
        raise ValueError("pontos insuficientes na varredura")
    M = np.column_stack([np.ones(len(a))] + [f(k * a) for k in range(1, n + 1) for f in (np.cos, np.sin)])
    e0 = float(v.min())
    c, *_ = np.linalg.lstsq(M, (v - e0) * HARTREE_CM, rcond=None)
    rms = float(np.sqrt(((M @ c - (v - e0) * HARTREE_CM) ** 2).mean()))
    t = np.linspace(0, 2 * np.pi, 1441)
    low = float(series(c, t).min())
    m = np.arange(-size, size + 1)
    h = np.diag(B_CM / inertia * m.astype(float) ** 2 + c[0] - low).astype(complex)
    for k in range(1, n + 1):
        z = (c[2 * k - 1] - 1j * c[2 * k]) / 2
        h += np.diag(np.full(len(m) - k, z), -k) + np.diag(np.full(len(m) - k, np.conj(z)), k)
    return np.linalg.eigvalsh(h), c, e0 + low / HARTREE_CM, rms


def series(c, t):
    n = (len(c) - 1) // 2
    return c[0] + sum(c[2 * k - 1] * np.cos(k * t) + c[2 * k] * np.sin(k * t) for k in range(1, n + 1))


def statistics(levels, temperature, symmetry=1):
    """{q, U, S, F} da coordenada, com o zero no fundo do poço: U e F em Eh, S em J/(mol K)."""
    b = H * C * 100 / (KB * temperature)
    w = np.exp(-b * (levels - levels[0]))
    q0 = w.sum()
    u = float(levels @ w / q0)
    q = q0 * np.exp(-b * levels[0]) / symmetry
    f = -np.log(q) / b
    return {"q": float(q), "U": u / HARTREE_CM, "F": float(f) / HARTREE_CM, "S": float((u - f) * b * R)}


def harmonic(nu, temperature):
    """As mesmas grandezas para um oscilador de ``nu`` cm⁻¹."""
    b = H * C * 100 * nu / (KB * temperature)
    q = np.exp(-b / 2) / -np.expm1(-b)
    u = nu * (0.5 + 1 / np.expm1(b))
    f = -np.log(q) / b * nu
    return {"q": float(q), "U": u / HARTREE_CM, "F": float(f) / HARTREE_CM, "S": float((u - f) * b / nu * R)}
