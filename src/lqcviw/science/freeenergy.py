"""Superfícies de energia livre: metadinâmica (PLUMED), histogramas com correção de viés e amostragem guarda-chuva por WHAM.

Soma das gaussianas: A. Laio e M. Parrinello, PNAS 99, 12562 (2002); alturas de metadinâmica bem temperada já reescaladas por
γ/(γ − 1), como o PLUMED as grava (Barducci, Bussi e Parrinello, PRL 100, 020603, 2008).
WHAM: S. Kumar et al., J. Comput. Chem. 13, 1011 (1992).
"""
import re
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import numpy as np

KB = {"kJ/mol": 0.00831446261815324, "kcal/mol": 0.00198720425864083, "eV": 8.617333262e-5}
_CUT = 6.25                     # o PLUMED corta as gaussianas em ½Σ(d/σ)² = 6,25


def opened(path):
    """Arquivo binário aberto para leitura, descompactado conforme a extensão."""
    how = {".gz": "gzip", ".bz2": "bz2", ".xz": "lzma"}.get(Path(path).suffix)
    return import_module(how).open(path, "rb") if how else open(path, "rb")


def _lines(path):
    with opened(path) as f:
        return f.read().decode("utf-8", "replace").splitlines()


@dataclass(eq=False)
class Table:
    """Arquivo de colunas do PLUMED: nomes, valores e as constantes das linhas SET."""
    names: list
    data: np.ndarray
    sets: dict = field(default_factory=dict)

    def __getitem__(self, name):
        return self.data[:, self.names.index(name)]

    def period(self, name):
        """(mínimo, máximo) de uma variável periódica, ou None."""
        a, b = self.sets.get(f"min_{name}"), self.sets.get(f"max_{name}")
        return None if a is None or b is None else (number(a), number(b))

    @property
    def is_hills(self):
        return "height" in self.names and any(n.startswith("sigma_") for n in self.names)

    @property
    def variables(self):
        if self.is_hills:
            return [n[6:] for n in self.names if n.startswith("sigma_") and n[6:] in self.names]
        return [n for n in self.names if n != "time"]


def number(t):
    """Número com as constantes que o PLUMED escreve: pi, -pi, 2pi, 2*pi."""
    m = re.fullmatch(r"([-+]?)(\d*\.?\d*)\*?pi", t.strip())
    if m:
        return (-1 if m[1] == "-" else 1) * float(m[2] or 1) * np.pi
    return float(t)


def is_hills(path):
    """Reconhece um HILLS pelo cabeçalho, sem ler o arquivo todo."""
    try:
        with opened(path) as f:
            head = f.readline(4000).decode("utf-8", "replace")
    except (OSError, EOFError, ValueError):
        return False
    return head.startswith("#! FIELDS") and " sigma_" in head and " height" in head


def read(path):
    """Lê HILLS, COLVAR ou outra saída com ``#! FIELDS``. Cabeçalhos repetidos, de simulações reiniciadas, são aceitos."""
    names, sets, rows, width = None, {}, [], 0
    for ln in _lines(Path(path)):
        if ln.startswith("#!"):
            f = ln.split()
            if len(f) > 2 and f[1] == "FIELDS":
                if names is not None and f[2:] != names:
                    raise ValueError("o arquivo junta tabelas com colunas diferentes")
                names, width = f[2:], len(f) - 2
            elif len(f) >= 4 and f[1] == "SET":
                sets[f[2]] = f[3]
        elif names is not None and ln.strip() and not ln.startswith("#"):
            f = ln.split()
            if len(f) == width:             # a última linha de uma simulação em andamento pode estar pela metade
                try:
                    rows.append([float(t) for t in f])
                except ValueError:
                    continue
    if names is None:
        raise ValueError("o arquivo não tem a linha #! FIELDS do PLUMED")
    if not rows:
        raise ValueError("o arquivo ainda não tem dados")
    return Table(names, np.array(rows), sets)


@dataclass(eq=False)
class Surface:
    """Energia livre em uma ou duas variáveis, com o mínimo em zero. ``f`` é (nx,) ou (ny, nx); NaN onde não houve amostragem."""
    names: list
    axes: list
    f: np.ndarray
    unit: str
    periodic: tuple
    note: str = ""


def _grid(lo, hi, n, periodic):
    return lo + (hi - lo) * np.arange(n) / n if periodic else np.linspace(lo, hi, n)


def _kernel(axis, centers, sigma, period):
    d = axis[None] - centers[:, None]
    if period is not None:
        w = period[1] - period[0]
        d -= w * np.round(d / w)
    return 0.5 * (d / sigma[:, None]) ** 2


def sum_hills(t, bins=None, last=None, variables=None):
    """Soma as ``last`` primeiras gaussianas (todas por padrão). ``bins``: pontos por variável."""
    names = variables or t.variables
    if not t.is_hills:
        raise ValueError("este arquivo não é um HILLS: faltam as alturas e as larguras")
    if t.sets.get("multivariate", "false") != "false":
        raise ValueError("gaussianas multivariadas (ADAPTIVE) ainda não são somadas: use o plumed sum_hills")
    if len(t.variables) > 2:
        raise ValueError("a soma é feita para uma ou duas variáveis coletivas")
    m = len(t.data) if last is None else max(1, min(int(last), len(t.data)))
    h = t["height"][:m]
    axes, exps, per = [], [], []
    for n in names:
        s, sg, p = t[n], t[f"sigma_{n}"], t.period(n)
        k = bins or (201 if len(names) == 1 else 101)
        pad = 3 * sg.max()
        axes.append(_grid(*(p or (s.min() - pad, s.max() + pad)), k, p is not None))
        exps.append(_kernel(axes[-1], s[:m], sg[:m], p))
        per.append(p is not None)
    a, b = 1.0, 0.0
    if t.sets.get("kerneltype", "gaussian") == "stretched-gaussian":
        a = 1 / (1 - np.exp(-_CUT))
        b = -np.exp(-_CUT) * a
    if len(names) == 1:
        v = -(h[:, None] * np.where(exps[0] < _CUT, a * np.exp(-exps[0]) + b, 0)).sum(0)
    else:
        v, (ex, ey) = np.zeros((len(axes[1]), len(axes[0]))), exps
        for k in range(m):              # cada gaussiana só alcança uma parte da malha
            i, j = np.flatnonzero(ex[k] < _CUT), np.flatnonzero(ey[k] < _CUT)
            q = ey[k][j][:, None] + ex[k][i][None]
            v[np.ix_(j, i)] -= h[k] * np.where(q < _CUT, a * np.exp(-q) + b, 0)
    return Surface(list(names), axes, v - v.min(), "", tuple(per), f"{m} gaussianas")


def histogram(t, names, temperature, unit="kJ/mol", bias=(), bins=50, skip=0.0):
    """F = −k_BT ln P, com cada ponto pesado por exp(Σ viés/k_BT). ``skip``: fração inicial descartada."""
    if not 1 <= len(names) <= 2:
        raise ValueError("escolha uma ou duas variáveis")
    if temperature <= 0:
        raise ValueError("a temperatura deve ser positiva")
    kt = KB[unit] * temperature
    d = t.data[int(skip * len(t.data)):]
    if len(d) < 10:
        raise ValueError("há poucos pontos para um histograma")
    col = lambda n: d[:, t.names.index(n)]
    w = sum((col(b) for b in bias), np.zeros(len(d))) / kt
    w = np.exp(w - w.max())
    rng, per = [], []
    for n in names:
        p = t.period(n)
        x = col(n)
        if np.ptp(x) < 1e-12:
            raise ValueError(f"a variável {n} não varia")
        rng.append(p or (x.min(), x.max()))
        per.append(p is not None)
    c, edges = np.histogramdd(np.column_stack([col(n) for n in names]), bins=bins, range=rng, weights=w)
    with np.errstate(divide="ignore"):
        f = -kt * np.log(c)
    f[~np.isfinite(f)] = np.nan
    f = f - np.nanmin(f)
    eff = w.sum() ** 2 / (w ** 2).sum()
    return Surface(list(names), [(e[1:] + e[:-1]) / 2 for e in edges], f if len(names) == 1 else f.T, unit, tuple(per),
                   f"{len(d)} pontos" + (f", equivalentes a {eff:.0f} independentes de viés" if bias else ""))


@dataclass(eq=False)
class Window:
    x: np.ndarray
    center: float
    k: float            # energia/unidade²: viés ½k(x − centro)²
    name: str = ""


def read_windows(path):
    """Lista de janelas no formato do WHAM de Grossfield: ``arquivo centro k`` por linha; a coordenada é a segunda coluna de cada arquivo."""
    path, out = Path(path), []
    for n, ln in enumerate(_lines(path), 1):
        f = ln.split("#")[0].split()
        if not f:
            continue
        try:
            c, k = float(f[1]), float(f[2])
        except (IndexError, ValueError):
            raise ValueError(f"linha {n}: esperado arquivo, centro e constante de força")
        p = Path(f[0])
        p = p if p.is_absolute() else path.parent / p
        if not p.is_file():
            raise ValueError(f"linha {n}: o arquivo {f[0]} não existe")
        x = []
        for row in _lines(p):
            q = row.split()
            if len(q) >= 2 and q[0][0] not in "#@&":
                try:
                    x.append(float(q[1]))
                except ValueError:
                    continue
        if len(x) < 10:
            raise ValueError(f"{f[0]}: menos de 10 pontos")
        out.append(Window(np.array(x), c, k, p.name))
    if len(out) < 2:
        raise ValueError("são necessárias ao menos duas janelas")
    return out


def wham(windows, temperature, unit="kJ/mol", bins=100, skip=0.0, period=None, tol=1e-7, steps=100_000, cancelled=lambda: False):
    """(Surface, erro por ponto, sobreposição de cada par de janelas vizinhas)."""
    if temperature <= 0:
        raise ValueError("a temperatura deve ser positiva")
    kt = KB[unit] * temperature
    xs = [w.x[int(skip * len(w.x)):] for w in windows]
    if min(map(len, xs)) < 5:
        raise ValueError("uma das janelas ficou sem pontos depois do descarte")
    lo, hi = period or (min(x.min() for x in xs), max(x.max() for x in xs))
    edges = np.linspace(lo, hi, bins + 1)
    mid = (edges[1:] + edges[:-1]) / 2
    if period:
        xs = [lo + np.mod(x - lo, hi - lo) for x in xs]
    H = np.array([np.histogram(x, edges)[0] for x in xs], float)
    n = H.sum(1)
    d = mid[None] - np.array([w.center for w in windows])[:, None]
    if period:
        d -= (hi - lo) * np.round(d / (hi - lo))
    u = 0.5 * np.array([w.k for w in windows])[:, None] * d ** 2 / kt
    top, use = H.sum(0), H.sum(0) > 0
    lt, u = np.log(top[use]), u[:, use]
    from scipy.special import logsumexp
    f, ln = np.zeros(len(windows)), np.log(n)[:, None]
    for it in range(steps):
        lp = lt - logsumexp(ln + f[:, None] - u, axis=0)
        g = -logsumexp(lp - u, axis=1)
        g -= g[0]
        move, f = np.abs(g - f).max(), g
        if move < tol:
            break
        if it % 200 == 0 and cancelled():
            raise InterruptedError
    else:
        raise ValueError("o WHAM não convergiu: as janelas provavelmente não se sobrepõem")
    F = np.full(bins, np.nan)
    F[use] = -kt * lp
    base = np.nanmin(F)
    err = np.full(bins, np.nan)
    err[use] = kt / np.sqrt(top[use])               # contagem de Poisson, sem correlação temporal
    P = H / n[:, None]
    order = np.argsort([w.center for w in windows])
    over = [(int(a), int(b), float(np.minimum(P[a], P[b]).sum())) for a, b in zip(order, order[1:])]
    return Surface(["coordenada"], [mid], F - base, unit, (period is not None,), f"{len(windows)} janelas, {it + 1} iterações"), err, over


def minima(s, depth=0.0):
    """[(energia, posição)] dos mínimos locais, em ordem de energia. ``depth``: profundidade mínima em relação à passagem mais baixa."""
    f = np.where(np.isfinite(s.f), s.f, np.inf)
    f2 = f[None] if f.ndim == 1 else f
    ny, nx = f2.shape
    per = (s.periodic[1] if f.ndim == 2 else False, s.periodic[0])

    def near(j, i):
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                q, p = j + dj, i + di
                if (dj or di) and (per[0] or 0 <= q < ny) and (per[1] or 0 <= p < nx):
                    yield q % ny, p % nx
    # Inundação: cada ponto, da menor à maior energia, entra na bacia do vizinho; onde duas se encontram está a passagem entre elas.
    label, root, low, out = np.full(f2.shape, -1), [], [], {}

    def find(k):
        while root[k] != k:
            k = root[k]
        return k
    for q in np.argsort(f2, axis=None):
        j, i = divmod(int(q), nx)
        if not np.isfinite(f2[j, i]):
            break
        ks = sorted({find(label[p]) for p in near(j, i) if label[p] >= 0}, key=lambda k: f2[low[k]])
        if not ks:
            root.append(len(root))
            low.append((j, i))
            label[j, i] = len(root) - 1
            continue
        label[j, i] = ks[0]
        for k in ks[1:]:
            out[k] = f2[j, i] - f2[low[k]]
            root[k] = ks[0]
    keep = [k for k in range(len(root)) if out.get(k, np.inf) > depth]
    at = lambda j, i: (float(s.axes[0][i]),) if f.ndim == 1 else (float(s.axes[0][i]), float(s.axes[1][j]))
    return sorted((float(f2[low[k]]), at(*low[k]), out.get(k)) for k in keep)


def basin_difference(t, first, second, unit, temperature, parts=25, variables=None):
    """[(tempo, ΔF)] da bacia ``second`` menos a ``first`` (posições na primeira variável), somando mais e mais gaussianas.

    Cada ponto pertence à bacia mais próxima, com a periodicidade da variável.
    """
    kt, out = KB[unit] * temperature, []
    for p in np.unique(np.linspace(len(t.data) / parts, len(t.data), parts).astype(int)):
        s = sum_hills(t, 201 if len(t.variables) == 1 else 61, p, variables)
        w = np.exp(-s.f / kt)
        w = w if w.ndim == 1 else w.sum(0)
        box = t.period(s.names[0])

        def far(x):
            d = s.axes[0] - x
            return np.abs(d if box is None else d - (box[1] - box[0]) * np.round(d / (box[1] - box[0])))
        a = far(first) < far(second)
        if a.any() and not a.all():
            out.append((float(t["time"][p - 1]) if "time" in t.names else float(p), float(-kt * np.log(w[~a].sum() / w[a].sum()))))
    return np.array(out).reshape(-1, 2)
