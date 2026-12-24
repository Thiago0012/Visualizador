"""Proteínas: ângulos φ, ψ, ω e estrutura secundária pelas ligações de hidrogênio da cadeia principal.

Estrutura secundária: W. Kabsch e C. Sander, Biopolymers 22, 2577 (1983). Ângulos na convenção IUPAC-IUB de 1970.
"""
from dataclasses import dataclass

import numpy as np

NAMES = {"H": "hélice α", "G": "hélice 3₁₀", "I": "hélice π", "E": "folha β", "B": "ponte β isolada", "T": "volta", "S": "curva", "C": "sem padrão"}
RIBBON = {"H": "H", "G": "H", "I": "H", "E": "E"}           # o que a fita desenha como hélice ou folha


@dataclass(eq=False)
class Backbone:
    """Resíduos de aminoácido com N, Cα, C e O, na ordem do arquivo."""
    atoms: np.ndarray       # (n, 4) índices de N, CA, C, O
    names: list             # (nome, cadeia, número)
    start: np.ndarray       # (n,) verdadeiro onde começa um trecho contínuo


def backbone(frame):
    """Cadeia principal, ou None quando a estrutura não tem ao menos três resíduos completos."""
    res = frame.info.get("resíduos")
    if not res or len(res) != len(frame.numbers):
        return None
    groups, last = [], None
    for i, (name, resname, chain, number, *_) in enumerate(res):
        key = (chain, number, resname)
        if key != last:
            groups.append((key, {}))
            last = key
        groups[-1][1].setdefault({"OT1": "O", "O1": "O", "OC1": "O"}.get(name, name), i)
    rows, names = [], []
    for (chain, number, resname), a in groups:
        if all(k in a for k in ("N", "CA", "C", "O")) and frame.numbers[a["CA"]] == 6:
            rows.append([a[k] for k in ("N", "CA", "C", "O")])
            names.append((resname, chain, number))
    if len(rows) < 3:
        return None
    rows = np.array(rows)
    gap = np.linalg.norm(frame.coords[rows[1:, 0]] - frame.coords[rows[:-1, 2]], axis=1)       # ligação peptídica: 1,33 Å
    same = np.array([a[1] == b[1] for a, b in zip(names, names[1:])])
    return Backbone(rows, names, np.concatenate([[True], (gap > 2.5) | ~same]))


def _dihedral(a, b, c, d):
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return np.degrees(np.arctan2((np.cross(n1, n2) * b2).sum(1) / np.linalg.norm(b2, axis=1), (n1 * n2).sum(1)))


def angles(frame, bb):
    """(φ, ψ, ω) em graus; NaN nas pontas de cada trecho. ω é o da ligação que precede o resíduo."""
    x = frame.coords
    n, ca, c, _ = (x[bb.atoms[:, k]] for k in range(4))
    phi, psi, omega = (np.full(len(n), np.nan) for _ in range(3))
    k = np.flatnonzero(~bb.start)
    phi[k] = _dihedral(c[k - 1], n[k], ca[k], c[k])
    psi[k - 1] = _dihedral(n[k - 1], ca[k - 1], c[k - 1], n[k])
    omega[k] = _dihedral(ca[k - 1], c[k - 1], n[k], ca[k])
    return phi, psi, omega


def hydrogen_bonds(frame, bb):
    """Pares (aceitador i, doador j) com energia eletrostática C=O(i)···H–N(j) abaixo de −0,5 kcal/mol."""
    from scipy.spatial import cKDTree
    x = frame.coords
    n, _, c, o = (x[bb.atoms[:, k]] for k in range(4))
    donor = ~bb.start & np.array([r[0] != "PRO" for r in bb.names])
    k = np.flatnonzero(donor)
    if not len(k):
        return set()
    v = c[k - 1] - o[k - 1]             # H na direção oposta à do C=O anterior, a 1,0 Å do N
    h = np.full_like(n, np.nan)
    h[k] = n[k] + v / np.linalg.norm(v, axis=1)[:, None]
    near = cKDTree(n[k]).query_ball_point(o, 5.2)
    out = {}
    for i, js in enumerate(near):
        for j in k[js]:
            if j == i or j == i + 1 and not bb.start[j]:
                continue
            ron, rch, roh, rcn = (np.linalg.norm(p - q) for p, q in ((o[i], n[j]), (c[i], h[j]), (o[i], h[j]), (c[i], n[j])))
            e = 27.888 * (1 / ron + 1 / rch - 1 / roh - 1 / rcn)
            if e < -0.5:
                out.setdefault(int(j), []).append((e, i))
    # Cada N–H fica com as duas ligações mais fortes, como no programa original.
    return {(i, j) for j, q in out.items() for _, i in sorted(q)[:2]}


def secondary(frame, bb, bonds=None):
    """Lista com uma letra por resíduo: H, G, I, E, B, T, S ou C."""
    m = len(bb.atoms)
    hb = hydrogen_bonds(frame, bb) if bonds is None else bonds
    part = np.cumsum(bb.start)
    whole = lambda a, b: 0 <= a and b < m and part[a] == part[b]
    out = np.full(m, "C")
    ca = frame.coords[bb.atoms[:, 1]]
    for i in range(2, m - 2):
        if whole(i - 2, i + 2):
            a, b = ca[i] - ca[i - 2], ca[i + 2] - ca[i]
            if a @ b < np.cos(np.radians(70)) * np.linalg.norm(a) * np.linalg.norm(b):
                out[i] = "S"
    turn = {n: [whole(i, i + n) and (i, i + n) in hb for i in range(m)] for n in (3, 4, 5)}
    for n in (3, 4, 5):
        for i in np.flatnonzero(turn[n]):
            out[i + 1:i + n] = "T"
    # Pontes: pares de resíduos de trechos de três.
    bridges = []
    for i, j in {(min(p), max(p)) for a, b in hb for p in ((a, b), (a + 1, b), (a, b - 1), (a + 1, b - 1), (a - 1, b), (a, b + 1), (a - 1, b + 1))}:
        if j - i < 3 or not (whole(i - 1, i + 1) and whole(j - 1, j + 1)):
            continue
        if (i - 1, j) in hb and (j, i + 1) in hb or (j - 1, i) in hb and (i, j + 1) in hb:
            bridges.append((i, j, 1))
        elif (i, j) in hb and (j, i) in hb or (i - 1, j + 1) in hb and (j - 1, i + 1) in hb:
            bridges.append((i, j, -1))
    # Escadas: pontes seguidas do mesmo tipo, com uma protuberância de até 1 resíduo numa fita e 4 na outra.
    ladders = []
    for i, j, s in sorted(bridges):
        for q in ladders:
            a, b, t = q[-1]
            di, dj = i - a, (j - b) * s
            if t == s and di > 0 and dj > 0 and min(di, dj) <= 2 and max(di, dj) <= 5 and part[i] == part[a] and part[j] == part[b]:
                q.append((i, j, s))
                break
        else:
            ladders.append([(i, j, s)])
    for i in range(1, m - 4):
        if turn[4][i] and turn[4][i - 1]:
            out[i:i + 4] = "H"
    for q in sorted(ladders, key=len):
        for side in (0, 1):
            r = [p[side] for p in q]
            if len(q) > 1:
                k = np.arange(min(r), max(r) + 1)
                out[k[out[k] != "H"]] = "E"
            elif out[r[0]] not in "HE":
                out[r[0]] = "B"
    for n, letter, over in ((3, "G", "TSCG"), (5, "I", "TSCGIH")):        # π tem preferência sobre α, como no DSSP desde a versão 2.1
        for i in range(1, m - n):
            if turn[n][i] and turn[n][i - 1] and all(q in over for q in out[i:i + n]):
                out[i:i + n] = letter
    return list(out)
