"""Escreve uma busca do ADTS com PySCF nos arquivos que ele grava, a partir de um IRC público (HCN → HNC, exemplos/hcn_hnc).

A segunda rota é a mesma reação ida e volta, para haver um intermediário. Uma sela sem conexão e uma sela fora das rotas completam a rede.
Nenhum resultado do laboratório entra aqui: só os nomes e a disposição dos campos seguem os arquivos do ADTS.
"""
import json
import zipfile
from dataclasses import dataclass

import numpy as np

from lqcviw.core import elements as el
from lqcviw.core.units import BOHR, HARTREE_KCAL


@dataclass
class Reaction:
    z: np.ndarray
    x: np.ndarray           # (M, N, 3) Å, do reagente ao produto
    e: np.ndarray           # (M,) Eh
    top: int                # índice da sela

    @property
    def s(self):
        """Distância ponderada pelas massas entre pontos vizinhos, já alinhados, somada."""
        from lqcviw.core.geometry import kabsch
        m, out, last = el.MASSES[self.z], [0.0], self.x[0]
        for q in self.x[1:]:
            r, t, _ = kabsch(q, last, m)
            y = q @ r.T + t
            out.append(out[-1] + float(np.sqrt((m[:, None] * ((y - last) / BOHR) ** 2).sum())))
            last = y
        return np.array(out)

    @property
    def barrier(self):
        return float((self.e[self.top] - self.e[0]) * HARTREE_KCAL)

    @property
    def reverse(self):
        return float((self.e[self.top] - self.e[-1]) * HARTREE_KCAL)


def reaction(document):
    c = next(c for c in document.calculations if c.path is not None and len(c.path.frames) > 4)
    e = np.array([f.energy for f in c.path.frames])
    return Reaction(c.path.frames[0].numbers, np.array([f.coords for f in c.path.frames]), e, int(e.argmax()))


def turn(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def xyz(z, frames):
    return "".join(f"{len(z)}\n{note}\n" + "".join(f"{el.SYMBOLS[i]:<3s}{a:18.10f}{b:18.10f}{c:18.10f}\n" for i, (a, b, c) in zip(z, x)) for note, x in frames)


def network(r):
    """(rede, estados do IRC, energias, resultado) como estão no .adts. M0 = R, M1 = I1, M2 = P, que tem a forma de R."""
    rel = lambda e: float((e - r.e[0]) * HARTREE_KCAL)
    minima = [("R", 0), ("I1", -1), ("P", 0)]
    net = {"minima": [{"id": k, "label": n, "E": float(r.e[i]), "dE_kcal": rel(r.e[i]), "certificate": "certified", "frequencies_cm1": [500.0]} for k, (n, i) in enumerate(minima)],
           "edges": [{"id": k, "ends": ends, "E": float(r.e[r.top]), "dE_kcal": r.barrier, "imag_cm1": -1100.0 - k, "cert": "CONNECTED_NUMERIC", "image_of": None, "relevant": True} for k, ends in enumerate(([1, 0], [2, 1]))],
           "local_saddles": [{"id": 0, "ends": [0, None], "E": float(r.e[r.top] + 0.05), "dE_kcal": rel(r.e[r.top] + 0.05), "status": "INDEX_ONE", "reason": "IRC sem mínimo conhecido", "frequencies_cm1": [-900.0, 700.0]}],
           "independent_routes": [{"rota": 1, "barreira_kcal": r.barrier, "numeracao": "igual",
                                   "passos": [{"de": "R", "ts": 0, "para": "I1"}, {"de": "I1", "ts": 1, "para": "P"}]}],
           "relevant_certified_edges": [0, 1], "routes_truncated": False}
    root = np.sqrt(el.MASSES[r.z])[:, None]
    states = []
    for k, (plus, minus) in enumerate(((1, 0), (2, 1))):
        x, e = (r.x, r.e) if k == 0 else (r.x[::-1], r.e[::-1])
        top = r.top if k == 0 else len(e) - 1 - r.top
        rot = turn(k)
        w = [(q @ rot.T / BOHR * root).ravel().tolist() for q in x]
        for sign, end, way in ((1, plus, range(top, len(e))), (-1, minus, range(top, -1, -1))):
            for resolution, step in ((1, 2), (2, 1)):
                pts = list(way)[:-1][::step]
                last = list(way)[-1]
                states.append({"ts_x": w[top], "sign": sign, "resolution": resolution,
                               "state": {"sign": sign, "resolution": resolution, "status": "END", "x": [w[i] for i in pts], "E": [float(e[i]) for i in pts],
                                         "end": {"id": f"M{end}", "x": w[last], "E": float(e[last]), "kind": "known"}}})
    names = {"M0": r.e[0], "M1": r.e[-1], "M2": r.e[0], "TS0": r.e[r.top], "TS1": r.e[r.top], "L0": r.e[r.top] + 0.05}
    thermo = {"T": 298.15, "notes": ["quasi-RRHO"], "thermo": {n: {"E": float(e), "EZPE": float(e) + 0.02, "H": float(e) + 0.024, "G": float(e) + (0.001 if n[0] == "M" else 0.003), "T": 298.15} for n, e in names.items()}}
    result = {"symbols": [el.SYMBOLS[i] for i in r.z], "network": {"minima": [{"id": k, "R_bohr": (r.x[i] / BOHR).tolist()} for k, (_, i) in enumerate(minima)]}}
    return net, states, thermo, result


def tangent(r):
    """Direção do caminho na sela, sem rotação nem translação: faz o papel do modo imaginário."""
    from lqcviw.core.geometry import kabsch
    a, b = (q @ m.T + t for q in (r.x[r.top - 1], r.x[r.top + 1]) for m, t, _ in [kabsch(q, r.x[r.top], el.MASSES[r.z])])
    return (b - a) / np.linalg.norm(b - a)


def hess(r, k, freq):
    """.hess no formato do ORCA com um único modo não nulo, a tangente do caminho, na orientação da sela ``k``."""
    n, rot = 3 * len(r.z), turn(k)
    modes = np.zeros((n, n))
    modes[:, n - 1] = (tangent(r) @ rot.T).ravel()
    cols = "".join(f"{c:12d}" for c in range(n))
    return "\n".join(["$orca_hessian_file", "", "$atoms", str(len(r.z)), *(f" {el.SYMBOLS[z]} {el.MASSES[z]:12.6f} {a:18.12f} {b:18.12f} {c:18.12f}" for z, (a, b, c) in zip(r.z, r.x[r.top] @ rot.T / BOHR)), "",
                      "$vibrational_frequencies", str(n), *(f" {i:4d} {freq if i == n - 1 else 0.0:14.6f}" for i in range(n)), "",
                      "$normal_modes", f"{n} {n}", cols, *(f"{i:4d}" + "".join(f"{v:16.10f}" for v in row) for i, row in enumerate(modes)), "", "$end", ""])


def adts(path, r, without=(), change=None, modes=False):
    """Grava o .adts. ``without``: nomes de arquivos internos a omitir; ``change``: função que altera a rede antes de gravar; ``modes``: com os modos das selas."""
    net, states, thermo, result = network(r)
    if change:
        change(net)
    run = {"status": "SUCCESS_ROUTE_FOUND", "driver_status": "completed", "search_complete": False, "note": "busca limitada pelo orçamento",
           "protocol": {"method": "B3LYP", "basis": "6-31g(d)", "charge": 0, "spin": 0, "solvent": "", "dispersion": "", "versions": [["pyscf", "2.15.1"], ["adts", "0.1.0"]]}}
    parts = {"network.json": json.dumps(net), "run.json": json.dumps(run), "result.json": json.dumps(result), "energetics.json": json.dumps(thermo), "irc_states.json": json.dumps(states),
             "ts/TS00.json": json.dumps({"R_bohr": (r.x[r.top] @ turn(0).T / BOHR).ravel().tolist(), "gnorm": 1e-6, "irc_resolutions": 2}),
             "ts/TS01.json": json.dumps({"R_bohr": (r.x[r.top] @ turn(1).T / BOHR).ravel().tolist(), "gnorm": 1e-6, "irc_resolutions": 2}),
             **({f"visualizar/TS{k:02d}.hess": hess(r, k, -1100.0 - k) for k in (0, 1)} if modes else {}),
             "local/L00.xyz": xyz(r.z, [("sela local", r.x[r.top] * 1.1)])}
    with zipfile.ZipFile(path, "w") as z:
        for n, t in parts.items():
            if n not in without:
                z.writestr(n, t)
    return path


def chain(r):
    """(coordenadas, energias, marcas) da rota R → TS0 → I1 → TS1 → P, sem repetir o intermediário."""
    x, e = np.concatenate([r.x, r.x[::-1][1:]]), np.concatenate([r.e, r.e[::-1][1:]])
    m = len(r.e)
    return x, e, [[0, "R", False], [r.top, "TS0", True], [m - 1, "I1", False], [2 * (m - 1) - r.top, "TS1", True], [len(e) - 1, "P", False]]


def page(path, r):
    x, e, marks = chain(r)
    rel = (e - e[0]) * HARTREE_KCAL
    s = np.r_[r.s, r.s[-1] + (r.s[-1] - r.s[::-1])[1:]]
    step = lambda a, t, b, ida, volta: {"de": a, "ts": t, "para": b, "ida": ida, "volta": volta, "topo": r.barrier}
    data = {"titulo": "teste", "metodo": "RKS:B3LYP/6-31g(d)", "atomos": [el.SYMBOLS[i] for i in r.z], "var": 88,
            "rotas": [{"n": 1, "barreira": r.barrier, "marcas": marks, "s": s.tolist(), "e": rel.tolist(), "x": [q.ravel().tolist() for q in x], "uv": np.stack([s, rel / 50], 1).tolist(),
                       "passos": [step("R", "TS0", "I1", r.barrier, r.reverse), step("I1", "TS1", "P", r.reverse, r.barrier)]}]}
    path.write_text('<!DOCTYPE html><html><head><title>Caminhos ADTS</title></head><body><script id="dados" type="application/json">' + json.dumps(data) + "</script></body></html>", encoding="utf-8")
    return path


def trajectory(path, r, one=True):
    x, e = (r.x, r.e) if one else chain(r)[:2]
    path.write_text(xyz(r.z, [(f"Coordinates from ADTS-job teste E {v:.12f} dE {(v - e[0]) * HARTREE_KCAL:.2f} kcal/mol rota 1 quadro {k}", q) for k, (q, v) in enumerate(zip(x, e))]))
    return path


def out(path, r, stop=None):
    """Relatório .out com uma rota de um passo. ``stop``: corta antes da seção com este título."""
    rule = "=" * 80
    head = lambda t: [rule, t.center(80).rstrip(), rule, ""]
    minus = lambda t: ["-" * len(t), t, "-" * len(t), ""]
    rel = lambda e: (e - r.e[0]) * HARTREE_KCAL

    def point(name, title, x, e, imag=None):
        freq = ([imag] if imag else []) + [700.0, 2100.0, 3500.0]
        return [*head(f"{name}  -  {title}"), f"  Energia eletronica             {e:.10f} Eh", f"  Energia relativa a R           {rel(e):.4f} kcal/mol", "  Norma do gradiente             1.000e-07 Eh/bohr", "",
                *minus("COORDENADAS CARTESIANAS (ANGSTROM)"), *(f"  {el.SYMBOLS[i]}  {a:14.8f}  {b:14.8f}  {c:14.8f}" for i, (a, b, c) in zip(r.z, x)), "",
                *minus("FREQUENCIAS VIBRACIONAIS"), "  modo   freq. (cm-1)   massa red. (u)   k (mDyn/A)", *(f"  {k:4d}  {f:12.2f}  {1.5:14.4f}  {0.5:13.4f}" for k, f in enumerate(freq, 1)), "",
                "  Entalpia (H)                   " + f"{e + 0.024:.10f} Eh", "  Energia livre de Gibbs (G)     " + f"{e + 0.001:.10f} Eh", ""]
    row = lambda n, t, e, f="", ends="": f"  {n:<5s} {t:<12s} {e:15.8f} {rel(e):9.2f} {rel(e):9.2f} {rel(e):9.2f}  {f:>10s}  {ends}"
    s = r.s
    table = lambda ids: [f"  {k:7d}  {abs(s[i] - s[r.top]):15.5f}  {r.e[i]:18.10f}  {rel(r.e[i]):14.4f} {rel(r.e[i]) - r.barrier:10.4f}" for k, i in enumerate(ids)]
    b = f"ROTA 1  -  BARREIRA {r.barrier:.2f} KCAL/MOL"
    L = ["", *head("A D T S"), "                        Adaptive Transition State Search", "", "                         Versao 0.1.0 (teste)", "",
         *head("SISTEMA E METODO"), "  Carga total                    0", "  Multiplicidade                 1", "  Metodo                         RKS:B3LYP", "  Base                           6-31g(d)", "  Solvente                       nenhum (vacuo)", "",
         *head("REAGENTE (R) DADO"), *minus("COORDENADAS CARTESIANAS (ANGSTROM)"), *(f"  {el.SYMBOLS[i]}  {a:14.8f}  {b:14.8f}  {c:14.8f}" for i, (a, b, c) in zip(r.z, r.x[0])), "",
         *head("BUSCA"), "",
         *head("PONTOS ESTACIONARIOS"), "Energias em kcal/mol, relativas ao reagente. dG a 298.15 K.", "", row("M0", "minimo", r.e[0]), row("M1", "minimo", r.e[-1]), row("TS0", "sela", r.e[r.top], "1100.0i", "M1 - M0"),
         row("L0", "sela local", r.e[r.top] + 0.05, "900.0i"), "",
         *head("ROTAS COMPLETAS DO REAGENTE AO PRODUTO"), "-" * len(b), b, "-" * len(b), "", f"  M0 -> TS0 -> M1  {r.barrier:20.2f} {r.reverse:18.2f} {rel(r.e[-1]):18.2f}", "", "  Chegada: igual a do P dado", "",
         *point("M0", "REAGENTE", r.x[0], r.e[0]), *point("M1", "PRODUTO", r.x[-1], r.e[-1]), *point("TS0", "ESTADO DE TRANSICAO  (LIGA M1 E M0)", r.x[r.top], r.e[r.top], -1100.0),
         *point("L0", "SELA SEM CONEXAO CERTIFICADA", r.x[r.top] * 1.1, r.e[r.top] + 0.05, -900.0),
         *head("CAMINHOS DE REACAO INTRINSECOS (IRC)"), *minus("IRC DA TS0  (M1 - M0)"), "  Conexao certificada: os dois sentidos, em 2 resolucoes, chegam aos mesmos minimos", "",
         "  SENTIDO +   (END:known)", *table(range(r.top, len(r.e))), "", "  SENTIDO -   (END:known)", *table(range(r.top, -1, -1)), "",
         *head("COMO LER ESTE RESULTADO"), "  Situacao: SUCCESS_ROUTE_FOUND: rota completa de R a P encontrada e certificada", "", "                       ****ADTS TERMINOU NORMALMENTE****"]
    if stop is not None:
        L = L[:next(i for i, t in enumerate(L) if t.strip().startswith(stop)) - 1]
    path.write_text("\n".join(L) + "\n")
    return path
