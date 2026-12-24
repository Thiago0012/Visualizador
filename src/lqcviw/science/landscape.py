"""Superfícies de energia em duas coordenadas: reconhece malhas regulares e traça curvas de nível.

Nenhum valor é interpolado entre pontos: células sem cálculo ficam vazias.
"""
import numpy as np


def _axis(v, tol):
    """Valores distintos de uma coordenada, unindo os que diferem menos que ``tol``; e o índice de cada ponto."""
    o = np.argsort(v)
    s = v[o]
    g = np.concatenate([[0], np.cumsum(np.diff(s) > tol)])
    idx = np.empty(len(v), int)
    idx[o] = g
    return np.array([s[g == k].mean() for k in range(g[-1] + 1)]), idx


def regular(x, y, z, tol=None):
    """(X, Y, Z[ny, nx], índice[ny, nx]) quando os pontos formam uma malha; None caso contrário. Vazio = NaN e −1."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    tx, ty = ((tol, tol) if tol is not None else (max(1e-4, np.ptp(v) * 5e-3) for v in (x, y)))
    X, i = _axis(x, tx)
    Y, j = _axis(y, ty)
    if len(X) < 3 or len(Y) < 3 or len(X) * len(Y) > 1.5 * len(z):
        return None
    Z, K = np.full((len(Y), len(X)), np.nan), np.full((len(Y), len(X)), -1)
    for n in np.argsort(-np.where(np.isfinite(z), z, np.inf)):      # em pontos repetidos fica a menor energia
        Z[j[n], i[n]], K[j[n], i[n]] = z[n], n
    return X, Y, Z, K


def contours(X, Y, Z, levels):
    """[(nível, [curvas (n, 2)])] em unidades dos eixos."""
    from skimage.measure import find_contours
    ax = lambda t, v: np.interp(t, np.arange(len(v)), v)
    return [(lv, [np.c_[ax(c[:, 1], X), ax(c[:, 0], Y)] for c in find_contours(Z, lv)]) for lv in levels]


def extrema(X, Y, Z):
    """Mínimos locais e pontos de sela da malha (vizinhança de 8), só no interior e sem valores ausentes."""
    mins, saddles = [], []
    for j in range(1, len(Y) - 1):
        for i in range(1, len(X) - 1):
            w = Z[j - 1:j + 2, i - 1:i + 2]
            if np.isnan(w).any():
                continue
            ring = np.array([w[0, 0], w[0, 1], w[0, 2], w[1, 2], w[2, 2], w[2, 1], w[2, 0], w[1, 0]]) - w[1, 1]
            if (ring > 0).all():
                mins.append((j, i))
            elif np.count_nonzero(np.sign(ring) != np.sign(np.roll(ring, 1))) == 4:
                saddles.append((j, i))
    return mins, saddles


def _wrapped(q):
    """Diedros em [−180, 180) com a borda fora dos valores ocupados, para que uma malha não seja partida em ±180°."""
    q = np.asarray(q, float) % 360
    s = np.sort(q)
    gap = np.diff(np.r_[s, s[0] + 360])
    k = int(gap.argmax())
    start = s[(k + 1) % len(s)]                 # primeiro valor depois do maior intervalo vazio
    q = (q - start + 1e-6) % 360 + start
    return q - 360 if q.mean() > 180 else q


def detect(frames, bonds, limit=400):
    """Coordenadas varridas em malha: [(átomos x), (átomos y)], ou None.

    Testa diedros em torno de cada ligação interna e distâncias de ligação. Uma coordenada varrida assume poucos valores
    distintos e quase sem dispersão; o par escolhido preenche a malha e tem a menor dispersão relativa ao passo.
    """
    from itertools import combinations

    from .dynamics import series
    n = len(frames)
    z = frames[0].numbers
    if n < 9 or len(z) > 200 or any(len(f.numbers) != len(z) for f in frames):
        return None
    adj = [[] for _ in z]
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            adj[b.a].append(b.b)
            adj[b.b].append(b.a)
    cand = [(b.a, b.b) for b in bonds if b.kind not in ("hbond", "contact")]
    for b in bonds:
        cand += [(i, b.a, b.b, j) for i in adj[b.a] for j in adj[b.b] if i != b.b and j != b.a and i != j]
    good = []
    for ids in cand[:limit]:
        v = series(frames, ids)
        if len(ids) == 4:
            v = _wrapped(v)
        span = np.ptp(v)
        if span < (20 if len(ids) == 4 else 0.15):
            continue
        X, k = _axis(v, 0.02 * span)
        if not 3 <= len(X) <= n / 3:
            continue
        spread = max(np.ptp(v[k == g]) for g in range(len(X))) / np.diff(X).min()
        if spread < 0.2:
            good.append((spread, ids, v, len(X)))
    best = None
    for (s1, a, u, m1), (s2, b, v, m2) in combinations(good, 2):
        if set(a[1:-1]) == set(b[1:-1]) and len(a) == len(b) == 4 or not 0.7 <= n / (m1 * m2) <= 1.3:
            continue
        r = regular(u, v, np.zeros(n))
        if r is not None and (best is None or s1 + s2 < best[0] - 1e-9):
            best = (s1 + s2, a, b)
    return None if best is None else best[1:]
