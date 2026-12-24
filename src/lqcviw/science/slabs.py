"""Análises de grades de superfícies e camadas: média planar, média macroscópica, função trabalho e imagem de STM.

Média macroscópica: A. Baldereschi, S. Baroni e R. Resta, Phys. Rev. Lett. 61, 734 (1988).
STM: J. Tersoff e D. R. Hamann, Phys. Rev. B 31, 805 (1985). A corrente é proporcional à densidade de estados local na posição da ponta.
"""
from dataclasses import dataclass

import numpy as np

from ..core.units import BOHR, HARTREE_EV


def _data(volume):
    """Valores sem a face repetida, e os três vetores da célula da grade."""
    v = volume.values[:-1, :-1, :-1] if volume.closed else volume.values
    return v, volume.axes * np.array(v.shape)[:, None]


@dataclass(eq=False)
class Profile:
    z: np.ndarray               # Å, ao longo da normal às camadas
    mean: np.ndarray
    macro: np.ndarray           # média macroscópica (igual a ``mean`` quando a janela é nula)
    length: float               # período, Å
    area: float                 # Å² do plano


def planar(volume, axis=2, window=0.0):
    """Média em cada plano dos outros dois vetores. ``window``: largura da média macroscópica (Å)."""
    v, cell = _data(volume)
    a, b = (cell[(axis + k) % 3] for k in (1, 2))
    n = np.cross(a, b)
    area = np.linalg.norm(n)
    length = abs(float(cell[axis] @ n)) / area
    if length < 1e-6:
        raise ValueError("a grade não tem espessura nesta direção")
    m = v.mean(axis=tuple(k for k in range(3) if k != axis)).astype(float)
    if window > length:
        raise ValueError("a janela da média é maior que a célula")
    macro = m
    if window > 0:
        k = np.fft.fftfreq(len(m), 1 / len(m))
        macro = np.fft.ifft(np.fft.fft(m) * np.sinc(k * window / length)).real       # média móvel exata da série de Fourier
    o = float(volume.origin @ n) / area * np.sign(cell[axis] @ n)
    return Profile(o + np.arange(len(m)) * length / len(m), m, macro, length, float(area))


def electrons_along(profile):
    """Integral acumulada de uma densidade (e/bohr³) ao longo da normal: número de elétrons até cada plano."""
    dz = profile.length / len(profile.z)
    return np.cumsum(profile.mean) * profile.area * dz / BOHR ** 3


@dataclass(eq=False)
class Vacuum:
    above: float                # potencial de um elétron no vácuo acima da placa, eV
    below: float                # idem abaixo dela
    center: float               # Å
    width: float                # Å de patamar
    slope: float                # maior inclinação restante no patamar, eV/Å


def vacuum(profile, energy, frame_z, tol=0.02):
    """Patamares do potencial ``energy`` (eV, para um elétron) na maior lacuna sem átomos. ``frame_z``: alturas dos átomos (Å)."""
    L, n = profile.length, len(profile.z)
    z = np.sort(np.mod(np.asarray(frame_z, float) - profile.z[0], L))
    if not len(z):
        raise ValueError("a grade não traz os átomos: não é possível localizar o vácuo")
    gap = np.diff(np.r_[z, z[0] + L])
    k = int(np.argmax(gap))
    if gap[k] < 6:
        raise ValueError(f"não há vácuo: a maior distância entre camadas de átomos é de {gap[k]:.1f} Å".replace(".", ",", 1))
    # Metade da lacuna, longe dos átomos dos dois lados. Um dipolo na placa ou a correção dele deixa os dois lados diferentes.
    lo, hi = z[k] + gap[k] / 4, z[k] + 3 * gap[k] / 4
    q = (np.arange(np.ceil(lo / L * n), np.floor(hi / L * n) + 1)).astype(int)
    e = energy[q % n]
    x = q * L / n
    half = len(q) // 2
    if half < 2:
        raise ValueError("a grade é grossa demais para localizar o vácuo")
    g = np.abs(np.gradient(e, x))

    def flat(s):
        """Média do trecho mais plano daquele lado."""
        w = max(2, len(s) // 2)
        i = min(range(len(s) - w + 1), key=lambda i: np.ptp(e[s[i:i + w]]))
        return s[i:i + w]
    a, b = flat(np.arange(half)), flat(np.arange(half, len(q)))
    return Vacuum(float(e[a].mean()), float(e[b].mean()), float(profile.z[0] + (z[k] + gap[k] / 2) % L), float(gap[k]), float(max(np.median(g[a]), np.median(g[b]))))


def heights(frame, volume, axis=2):
    """Altura de cada átomo ao longo da normal às camadas, em Å."""
    _, cell = _data(volume)
    n = np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3])
    n = n / np.linalg.norm(n) * np.sign(cell[axis] @ n)
    return frame.coords @ n


@dataclass(eq=False)
class Image:
    x: np.ndarray               # Å
    y: np.ndarray
    z: np.ndarray               # (y, x): altura da ponta (Å) ou densidade de estados; NaN onde não há valor
    mode: str
    reference: float            # altura do átomo mais externo, Å


def stm(volume, frame_z, mode="current", value=None, top=True, size=(12.0, 12.0), points=170, axis=2):
    """Imagem de STM de Tersoff–Hamann. ``mode``: "current" (isovalor constante, ``value`` na unidade da grade) ou
    "height" (ponta parada a ``value`` Å do átomo mais externo). ``top``: lado da placa voltado para +normal."""
    from scipy.ndimage import map_coordinates
    v, cell = _data(volume)
    order = (axis + 1) % 3, (axis + 2) % 3, axis
    v = np.transpose(v, order)
    a, b, c = cell[list(order)]
    n = np.cross(a, b)
    n = n / np.linalg.norm(n) * np.sign(c @ np.cross(a, b))
    L = float(c @ n)
    if np.linalg.norm(c - L * n) > 0.02 * L:
        raise ValueError("o vetor da normal precisa ser perpendicular à superfície")
    zs = np.mod(np.sort(np.asarray(frame_z, float) - float(volume.origin @ n)), L)
    zs.sort()
    if not len(zs):
        raise ValueError("a grade não traz os átomos da superfície")
    gap = np.diff(np.r_[zs, zs[0] + L])
    k = int(np.argmax(gap))
    if gap[k] < 5:
        raise ValueError("não há vácuo para a ponta: a maior distância entre camadas é menor que 5 Å")
    # A lacuna vai do átomo mais alto (k) até a imagem do mais baixo (k+1).
    surface = zs[k] if top else zs[k] + gap[k]
    middle = zs[k] + gap[k] / 2
    nz = v.shape[2]
    dz = L / nz
    if mode == "height":
        if not 0 < value < gap[k] / 2:
            raise ValueError(f"a ponta deve ficar entre 0 e {gap[k] / 2:.1f} Å da superfície".replace(".", ",", 1))
        h = (surface + (value if top else -value)) / dz
        i = int(np.floor(h))
        w = h - i
        flat = (1 - w) * v[..., i % nz] + w * v[..., (i + 1) % nz]
    else:
        m = int(np.ceil(gap[k] / 2 / dz)) + int(np.ceil(1.5 / dz))
        start = middle / dz
        steps = np.arange(m + 1)
        idx = np.floor(start).astype(int) - steps if top else np.ceil(start).astype(int) + steps
        col = np.maximum(v[..., idx % nz], 1e-300)
        hit = col >= value
        first = hit.argmax(-1)
        ok = hit.any(-1) & (first > 0)
        f = np.maximum(first, 1)
        c1, c0 = (np.take_along_axis(col, q[..., None], -1)[..., 0] for q in (f, f - 1))
        t = np.clip((np.log(value) - np.log(c0)) / np.where(c1 > c0, np.log(c1) - np.log(c0), 1), 0, 1)       # a densidade decai exponencialmente
        pos = idx[f - 1] + t * (idx[f] - idx[f - 1])
        flat = np.where(ok, (pos * dz - surface) * (1 if top else -1), np.nan)
        if not ok.any():
            raise ValueError(f"o isovalor não é atingido no vácuo, onde o maior valor é {col[..., :max(2, int(gap[k] / 2 / dz))].max():.2g}".replace(".", ","))
    ex = a / np.linalg.norm(a)
    ey = np.cross(n, ex)
    x = np.linspace(0, size[0], points)
    y = np.linspace(0, size[1], max(2, round(points * size[1] / size[0])))
    p = x[None, :, None] * ex + y[:, None, None] * ey
    basis = np.linalg.pinv(np.stack([a, b]))
    fr = (p @ basis) * np.array(flat.shape)
    z = map_coordinates(flat, np.moveaxis(fr, -1, 0), order=1, mode="grid-wrap")
    return Image(x, y, z, mode, float(surface))


def electron_energy(profile):
    """Potencial eletrostático (Eh/e) como energia de um elétron, em eV."""
    return -profile.mean * HARTREE_EV, -profile.macro * HARTREE_EV


def outer_atoms(frame, volume, top=True, size=(12.0, 12.0), axis=2, depth=1.0):
    """(x, y, nomes) dos átomos a menos de ``depth`` Å do mais externo, repetidos na área da imagem de ``stm``."""
    from ..core.elements import SYMBOLS
    _, cell = _data(volume)
    a, b, c = cell[[(axis + 1) % 3, (axis + 2) % 3, axis]]
    n = np.cross(a, b)
    n = n / np.linalg.norm(n) * np.sign(c @ n)
    L = float(c @ n)
    h = np.mod(frame.coords @ n - float(volume.origin @ n), L)
    s = np.sort(h)
    gap = np.diff(np.r_[s, s[0] + L])
    k = int(np.argmax(gap))
    d = np.mod(s[k] - h, L) if top else np.mod(h - (s[k] + gap[k]), L)
    ids = np.flatnonzero((d < depth) | (d > L - 1e-6))
    ex = a / np.linalg.norm(a)
    ey = np.cross(n, ex)
    p = frame.coords[ids] - volume.origin
    q = np.stack([p @ ex, p @ ey], 1)
    m = np.stack([[a @ ex, a @ ey], [b @ ex, b @ ey]])
    lim = np.ceil(np.abs(np.array([(0, 0), (size[0], 0), (0, size[1]), size]) @ np.linalg.inv(m)).max(0)).astype(int) + 1
    t = np.stack(np.meshgrid(np.arange(-lim[0], lim[0] + 1), np.arange(-lim[1], lim[1] + 1), indexing="ij"), -1).reshape(-1, 2) @ m
    r = (q[:, None] + t[None]).reshape(-1, 2)
    who = np.repeat(ids, len(t))
    on = (r >= 0).all(1) & (r[:, 0] <= size[0]) & (r[:, 1] <= size[1])
    return r[on, 0], r[on, 1], [f"{SYMBOLS[frame.numbers[i]]}{i + 1}" for i in who[on]]
