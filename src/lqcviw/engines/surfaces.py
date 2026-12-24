"""Superfícies além do estado fundamental: estado excitado, cruzamento entre estados de spin e decomposição de um caminho por fragmentos."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..core.elements import COVALENT
from ..core.units import BOHR, HARTREE_EV, HARTREE_KCAL
from .response import solve


class Excited:
    """Superfície de um estado excitado por TD-DFT ou TDA, no PySCF, com gradiente analítico."""
    parallel = 1

    def __init__(self, ground, options):
        self.ground, self.o = ground, options
        self.td, self.gap, self.name, self.version = None, None, ground.name, ground.version
        self.near = np.inf          # menor distância em energia até o estado vizinho, eV

    def grad(self, x):
        e0, _ = self.ground.energy(x)
        mf, o = self.ground.mf, self.o
        k = int(o.get("root", 1))
        td = mf.TDA() if o.get("tda") else mf.TDHF() if self.ground.d["method"].upper() == "HF" else mf.TDDFT()
        td.nstates, td.max_cycle, td.verbose = k + 2, 80, 0
        if self.ground.d["multiplicity"] == 1:
            td.singlet = not o.get("triplet")
        solve(td)
        if len(td.e) < k or not np.all(np.asarray(td.converged)[:k]):
            raise RuntimeError(f"o estado {k} não convergiu nesta geometria")
        self.td, self.gap = td, float(td.e[k - 1])
        if self.gap < 0.01:
            raise RuntimeError("o estado excitado encontrou o estado fundamental: há um cruzamento, que o TD-DFT não descreve")
        self.near = min([self.near, *(abs(float(e) - self.gap) * HARTREE_EV for i, e in enumerate(td.e) if i != k - 1)])
        g = td.nuc_grad_method()
        g.verbose = 0
        return e0 + self.gap, np.asarray(g.kernel(state=k))


def relax_excited(ground, z, x, options, optimise, record):
    """Minimiza o estado pedido. Retorna (superfície, geometria, registro com energias verticais e adiabática)."""
    s = Excited(ground, options)
    e, _ = s.grad(x)
    start = {"ground": e - s.gap, "gap": s.gap}
    print(f"Excitação vertical na geometria inicial: {s.gap * HARTREE_EV:.3f} eV", flush=True)
    y = optimise(s, z, x, record=record)
    e, _ = s.grad(y)
    return s, y, {"root": int(options.get("root", 1)), "triplet": bool(options.get("triplet")), "start": start, "end": {"ground": e - s.gap, "gap": s.gap}, "near": None if s.near == np.inf else s.near}


# Cruzamento de energia mínima ------------------------------------------------------------------------------

def model_hessian(z, x):
    """Hessiana inicial (Eh/bohr²): estiramentos entre pares próximos, com força que cai com a distância (Lindh et al., CPL 241, 423, 1995)."""
    n, y = len(z), np.asarray(x) / BOHR
    h = 0.03 * np.eye(3 * n)
    for i in range(n):
        for j in range(i):
            d = y[i] - y[j]
            r = np.linalg.norm(d)
            r0 = (COVALENT[z[i]] + COVALENT[z[j]]) / BOHR
            k = 0.45 * np.exp(-0.3 * (r * r - r0 * r0))
            if k > 1e-4:
                b = min(k, 0.6) * np.outer(d, d) / r ** 2
                for p, q, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    h[3 * p:3 * p + 3, 3 * q:3 * q + 3] += s * b
    return h


def crossing(one, two, z, x, record=None, steps=200, gap=2e-5, rms=3e-4, top=4.5e-4):
    """Ponto de energia mínima em que E₁ = E₂ e as geometrias coincidem.

    Programação quadrática sequencial: minimiza (E₁ + E₂)/2 com a condição linearizada E₁ − E₂ = 0; Hessiana do lagrangiano por BFGS amortecido.
    Retorna (geometria, E₁, E₂, gradiente da diferença).
    """
    y = np.asarray(x, float).ravel() / BOHR
    H, last = model_hessian(z, x), None
    for k in range(steps):
        (e1, g1), (e2, g2) = one.grad(y.reshape(-1, 3) * BOHR), two.grad(y.reshape(-1, 3) * BOHR)
        g, a, c = (g1 + g2).ravel() / 2, (g1 - g2).ravel(), e1 - e2
        n = float(a @ a)
        if n < 1e-10:
            raise RuntimeError("os gradientes dos dois estados são iguais nesta geometria; parta de uma estrutura menos simétrica")
        lam = -(a @ g) / n
        r = g + lam * a
        size = float(np.sqrt((r ** 2).mean()))
        print(f"@passo {(e1 + e2) / 2:.10f} {size:.3e}", flush=True)
        print(f"  E1 - E2 = {c * HARTREE_KCAL:.3f} kcal/mol", flush=True)
        if record is not None:
            record.append({"coords": (y.reshape(-1, 3) * BOHR).tolist(), "energy": (e1 + e2) / 2, "rms_gradient": size, "max_gradient": float(np.abs(r).max()), "gap": c})
        if abs(c) < gap and size < rms and np.abs(r).max() < top:
            return y.reshape(-1, 3) * BOHR, e1, e2, (g1 - g2)
        if last is not None:                    # BFGS amortecido de Powell: H continua positiva
            s, q = y - last[0], (g + last[3] * a) - (last[1] + last[3] * last[2])
            Hs = H @ s
            sHs, sq = s @ Hs, s @ q
            t = 1.0 if sq >= 0.2 * sHs else 0.8 * sHs / (sHs - sq)
            q = t * q + (1 - t) * Hs
            H = H + np.outer(q, q) / (s @ q) - np.outer(Hs, Hs) / sHs
        Hg, Ha = np.linalg.solve(H, g), np.linalg.solve(H, a)
        lam = (c - a @ Hg) / (a @ Ha)
        d = -(Hg + lam * Ha)
        big = np.linalg.norm(d.reshape(-1, 3), axis=1).max()
        last = (y, g, a, lam)
        y = y + d * min(1.0, 0.3 / big)
    raise RuntimeError(f"o cruzamento não convergiu em {steps} passos")


# Distorção e interação -------------------------------------------------------------------------------------

def strain(make, d, z, frames, fragments, relax, optimise):
    """Energias do sistema e de cada fragmento ao longo de um caminho (Bickelhaupt e Houk, Angew. Chem. Int. Ed. 56, 10070, 2017).

    ``make(d)`` cria a superfície de um sistema. Com ``relax``, a referência de cada fragmento é o mínimo que se alcança a partir
    da geometria em que ele está menos distorcido.
    """
    o = d["options"]
    whole = make(d)
    sides = []
    for ids, q, m in zip(fragments, o["fragment_charges"], o["fragment_multiplicities"]):
        sides.append((list(ids), make({**d, "numbers": [int(z[i]) for i in ids], "charge": q, "multiplicity": m})))
    fr = [np.asarray(f, float) for f in frames]
    todo = [(whole, None, f) for f in fr] + [(s, ids, f) for ids, s in sides for f in fr]

    def one(t):
        s, ids, f = t
        e = s.energy(f if ids is None else f[ids])[0]
        print((f"@passo {e:.10f} -" if ids is None else "  fragmento calculado") + "\n", end="", flush=True)         # uma só escrita: há contas em paralelo
        return e
    if whole.parallel > 1:
        with ThreadPoolExecutor(whole.parallel) as pool:
            e = list(pool.map(one, todo))
    else:
        e = [one(t) for t in todo]
    n = len(fr)
    parts = [e[n * (k + 1):n * (k + 2)] for k in range(2)]
    ref = []
    for k, (ids, s) in enumerate(sides):
        low = int(np.argmin(parts[k]))
        if relax and len(ids) > 1:
            print(f"Otimizando o fragmento {k + 1}", flush=True)
            y = optimise(s, np.asarray(s.d["numbers"]), fr[low][ids])
            ref.append(min(s.energy(y)[0], parts[k][low]))
        else:
            ref.append(parts[k][low])
    return {"fragments": [list(map(int, f)) for f in fragments], "complex": e[:n], "parts": parts, "references": ref, "relaxed": bool(relax)}
