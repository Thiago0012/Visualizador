"""Análise de trajetórias: alinhamento, RMSD, RMSF, funções de distribuição radial e séries geométricas."""
import numpy as np

from ..core.geometry import kabsch, minimum_image, to_fractional
from ..core.model import Cancelled


def stack(frames):
    n = len(frames[0].numbers)
    if any(len(f.numbers) != n for f in frames):
        raise ValueError("o número de átomos varia ao longo da trajetória")
    return np.array([f.coords for f in frames])


def unwrap(frames):
    """Desfaz saltos periódicos entre quadros sucessivos (válido se nenhum átomo anda mais de meia célula por quadro)."""
    x = stack(frames)
    if frames[0].cell is None:
        return x
    out = x.copy()
    for k in range(1, len(x)):
        out[k] = out[k - 1] + minimum_image(x[k] - x[k - 1], frames[k].cell, frames[k].pbc)
    return out


def align(x, reference=0, atoms=None, weights=None):
    """Sobrepõe todos os quadros ao de referência. ``x``: (T, N, 3)."""
    sel = slice(None) if atoms is None else np.asarray(atoms)
    ref = x[reference]
    out = np.empty_like(x)
    for k, q in enumerate(x):
        r, t, _ = kabsch(q[sel], ref[sel], weights)
        out[k] = q @ r.T + t
    return out


def rmsd(x, reference=0, atoms=None, weights=None):
    sel = slice(None) if atoms is None else np.asarray(atoms)
    return np.array([kabsch(q[sel], x[reference][sel], weights)[2] for q in x])


def rmsf(x, atoms=None):
    """Flutuação por átomo em torno da estrutura média, após alinhar iterativamente à média."""
    y = align(x, 0, atoms)
    for _ in range(5):
        mean = y.mean(0)
        sel = slice(None) if atoms is None else np.asarray(atoms)
        z = np.empty_like(y)
        for k, q in enumerate(y):
            r, t, _ = kabsch(q[sel], mean[sel])
            z[k] = q @ r.T + t
        if np.abs(z - y).max() < 1e-6:
            break
        y = z
    return np.sqrt(((y - y.mean(0)) ** 2).sum(2).mean(0))


def series(frames, ids):
    """Distância, ângulo ou diedro ao longo dos quadros; usa imagem mínima quando há célula. Diedros são desdobrados."""
    from ..core.geometry import measure, spot
    out = []
    for f in frames:
        p = np.array([spot(f.coords, e) for e in ids])
        if f.cell is not None:
            d = minimum_image(np.diff(p, axis=0), f.cell, f.pbc)
            p = np.vstack([p[0], p[0] + np.cumsum(np.atleast_2d(d), axis=0)])
        out.append(measure(p, range(len(ids))))
    out = np.array(out)
    return np.degrees(np.unwrap(np.radians(out))) if len(ids) == 4 else out


def rdf(frames, z1, z2, r_max=None, bins=200, cancel=None):
    """g(r) entre dois elementos em sistema periódico. Retorna (r, g, n(r)), n = número de coordenação acumulado."""
    if frames[0].cell is None or not all(frames[0].pbc):
        raise ValueError("g(r) requer uma célula periódica nas três direções")
    heights = [abs(np.linalg.det(f.cell)) / np.linalg.norm(np.cross(f.cell[(k + 1) % 3], f.cell[(k + 2) % 3])) for f in frames for k in range(3)]
    limit = min(heights) / 2
    r_max = limit if r_max is None else min(r_max, limit)
    edges = np.linspace(0, r_max, bins + 1)
    hist, norm, coord = np.zeros(bins), 0.0, 0.0
    for f in frames:
        if cancel is not None and cancel():
            raise Cancelled("análise cancelada")
        a, b = np.flatnonzero(f.numbers == z1), np.flatnonzero(f.numbers == z2)
        if not len(a) or not len(b):
            raise ValueError("elemento ausente na trajetória")
        from scipy.spatial import cKDTree
        orth = np.allclose(f.cell, np.diag(np.diag(f.cell)))
        if orth:
            box = np.diag(f.cell)
            pa = np.mod(f.coords[a], box) % box
            pb = np.mod(f.coords[b], box) % box
            d = cKDTree(pa, boxsize=box).sparse_distance_matrix(cKDTree(pb, boxsize=box), r_max, output_type="ndarray")["v"]
        else:
            fa, fb = to_fractional(f.coords[a], f.cell), to_fractional(f.coords[b], f.cell)
            d = []
            for u in fa:
                w = fb - u
                d.append(np.linalg.norm(minimum_image((w - np.round(w)) @ f.cell, f.cell), axis=1))
            d = np.concatenate(d)
        d = d[(d > 1e-6) & (d < r_max)]
        hist += np.histogram(d, edges)[0]
        n2 = len(b) - (1 if z1 == z2 else 0)
        norm += len(a) * n2 / abs(np.linalg.det(f.cell))
        coord += len(a)
    shell = 4 / 3 * np.pi * np.diff(edges ** 3)
    return (edges[1:] + edges[:-1]) / 2, hist / (shell * norm), np.cumsum(hist) / coord


def msd(x, dt=1.0, atoms=None):
    """Deslocamento quadrático médio com média sobre origens de tempo. ``x`` deve estar desdobrado (``unwrap``)."""
    y = x if atoms is None else x[:, atoms]
    n = len(y)
    lag = np.arange(1, max(2, n // 2))
    return lag * dt, np.array([((y[k:] - y[:-k]) ** 2).sum(2).mean() for k in lag])


def diffusion(t, y, dimensions=3):
    """(D em cm²/s, R²) pela reta de Einstein ajustada entre 20% e 80% dos intervalos. ``t`` em ps e ``y`` em Å²."""
    a, b = int(0.2 * len(t)), max(int(0.8 * len(t)), int(0.2 * len(t)) + 3)
    if len(t[a:b]) < 3:
        raise ValueError("são necessários ao menos 8 quadros para ajustar a difusão")
    m, c = np.polyfit(t[a:b], y[a:b], 1)
    r = y[a:b] - (m * t[a:b] + c)
    total = ((y[a:b] - y[a:b].mean()) ** 2).sum()
    return float(m) / (2 * dimensions) * 1e-4, float(1 - (r ** 2).sum() / total) if total > 0 else 1.0


def vibrational_dos(x, dt, masses, atoms=None):
    """Densidade de estados vibracionais: espectro de potência das velocidades, ponderado pelas massas.

    ``x`` desdobrado, ``dt`` em fs. Retorna (cm⁻¹, intensidade com área 1). Velocidades por diferenças, com a atenuação corrigida.
    """
    from ..core.units import C
    y, m = np.asarray(x, float), np.asarray(masses, float)
    y = y - (m @ y / m.sum())[:, None]          # sem o movimento do centro de massa
    if atoms is not None:
        y, m = y[:, atoms], m[atoms]
    v = np.diff(y, axis=0) / dt
    v = (v - v.mean(0)) * np.hanning(len(v))[:, None, None]
    pad = 4 * len(v)
    s = np.einsum("fax,a->f", np.abs(np.fft.rfft(v, pad, axis=0)) ** 2, m)
    f = np.fft.rfftfreq(pad, dt)                # fs⁻¹
    s /= np.sinc(f * dt) ** 2
    nu = f * 1e15 / (100 * C)
    return nu, s / np.trapezoid(s, nu)
