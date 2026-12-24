"""Mapa de caminhos de reação: cada geometria vira um ponto no plano em que a forma da molécula mais varia.

A forma é descrita pelas distâncias entre os átomos, que não mudam com a posição nem com a rotação. O plano é o das duas primeiras
componentes principais, calculadas com todas as geometrias juntas. É uma projeção: pontos vizinhos no mapa podem diferir nas direções que
ficaram de fora, e a fração mostrada diz quanto ficou dentro. Imagens especulares têm as mesmas distâncias e caem no mesmo lugar.
Em sistemas periódicos, onde a célula já fixa a orientação, a forma são as posições dos átomos sem os saltos de borda nem a translação do conjunto.
"""
import numpy as np

from .dynamics import unwrap

PAIRS = 4000        # distâncias usadas, no máximo: as que mais variam
POINTS, WORK = 2000, 60_000_000     # limites para caminhos de qualquer programa: geometrias e distâncias avaliadas


def distances(coords):
    """(M, pares) distâncias em Å das M geometrias (M, N, 3), só dos pares que mais variam quando são muitos."""
    x = np.asarray(coords, float)
    i, j = np.triu_indices(x.shape[1], 1)
    if len(i) <= PAIRS:
        return np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    step = max(500, 5_000_000 // len(x))
    var = np.concatenate([np.linalg.norm(x[:, i[k:k + step]] - x[:, j[k:k + step]], axis=-1).var(0) for k in range(0, len(i), step)])
    keep = np.sort(np.argsort(-var)[:PAIRS])
    return np.linalg.norm(x[:, i[keep]] - x[:, j[keep]], axis=-1)


def embed(groups):
    """``groups``: lista de (M, N, 3) em Å. Devolve ([(M, 2)] em Å, (fração do eixo 1, fração do eixo 2)).

    O sinal de cada eixo é arbitrário; fixa-se o que põe o primeiro ponto do lado negativo.
    """
    p, share = _project(distances(np.concatenate([np.asarray(g, float) for g in groups])))
    out, a = [], 0
    for g in groups:
        out.append(p[a:a + len(g)])
        a += len(g)
    return out, share


def _project(d):
    """(posições (M, 2), fração de cada eixo) nas duas primeiras componentes principais das linhas de ``d``."""
    d = d - d.mean(0)
    if len(d) > 400:                                    # muitas geometrias: os autovetores do produto interno bastam
        w, u = np.linalg.eigh(d @ d.T if len(d) <= d.shape[1] else d.T @ d)
        w, u = np.maximum(w[::-1], 0), u[:, ::-1]
        total, s = float(w.sum()), np.sqrt(w)
        u = u[:, :2] if len(d) <= d.shape[1] else d @ u[:, :2] / np.maximum(s[:2], 1e-12)
    else:
        u, s, _ = np.linalg.svd(d, full_matrices=False)
        total = float((s ** 2).sum())
    p = np.zeros((len(d), 2))
    k = min(2, len(s))
    p[:, :k] = u[:, :k] * s[:k]
    share = [float(v) / total if total > 1e-18 else 0.0 for v in s[:k] ** 2] + [0.0] * (2 - k)
    p *= np.where(p[0] > 1e-12, -1.0, 1.0)
    return p, tuple(share)


def reason(frames):
    """Por que estas geometrias não têm mapa, ou None quando têm."""
    if len(frames) < 3:
        return "São necessárias pelo menos três geometrias."
    n = len(frames[0].numbers)
    if any(len(f.numbers) != n for f in frames):
        return "O número de átomos muda de uma geometria para outra."
    if n < 3:
        return "Com dois átomos só uma distância muda: o gráfico 2D já mostra tudo."
    if len(frames) > POINTS or (frames[0].cell is None and len(frames) * n * (n - 1) // 2 > WORK):
        return "O caminho é grande demais para o mapa."
    return None


def lay(paths):
    """Posição das geometrias de caminhos de qualquer programa, todos com os mesmos átomos na mesma ordem: ([(M, 2)], frações)."""
    if any(f.cell is not None for p in paths for f in p):
        x = unwrap([f for p in paths for f in p])
        x = (x - x.mean(1, keepdims=True)).reshape(len(x), -1)
        if x.shape[1] > PAIRS:
            x = x[:, np.sort(np.argsort(-x.var(0))[:PAIRS])]
        pos, share = _project(x)
        cut = np.cumsum([len(p) for p in paths])[:-1]
        return np.split(pos, cut), share
    return embed([[f.coords for f in p] for p in paths])


def place(tracks):
    """Posição de cada ponto de ``tracks`` no mapa: ([(M, 2)], fração mostrada ou None). Pontos sem geometria ficam NaN.

    Quando o arquivo já traz as posições, elas são usadas como estão.
    """
    if tracks and all(t.uv is not None for t in tracks):
        return [np.asarray(t.uv, float) for t in tracks], None
    have = [[k for k, f in enumerate(t.frames) if f is not None] for t in tracks]
    if not any(have):
        return [np.full((len(t.frames), 2), np.nan) for t in tracks], None
    used = [(t, k) for t, k in zip(tracks, have) if k]
    pos, share = embed([[t.frames[i].coords for i in k] for t, k in used])
    out, it = [], iter(pos)
    for t, k in zip(tracks, have):
        q = np.full((len(t.frames), 2), np.nan)
        if k:
            q[k] = next(it)
        out.append(q)
    return out, share
