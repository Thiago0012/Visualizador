"""Representações irredutíveis: tabela de caracteres do grupo da molécula e rótulos de modos normais e orbitais.

A tabela é obtida das próprias operações pelo método de Burnside e Dixon, a álgebra das classes de conjugação, e vale para qualquer
grupo pontual finito. Os símbolos seguem Mulliken (J. Chem. Phys. 23, 1997, 1955): em moléculas planas C2v e D2h, x é perpendicular
ao plano. Moléculas lineares usam um eixo de ordem 16 no lugar do infinito, o que separa Σ, Π, Δ e Φ.
"""
from dataclasses import dataclass, field

import numpy as np

from .molecule import centrosymmetric, operations, point_group

LINEAR = 16


@dataclass(eq=False)
class Irrep:
    label: str
    dimension: int              # dimensão real: um par complexo conjugado conta 2
    characters: np.ndarray      # por operação
    weight: float               # fator do projetor, d/|G|
    infrared: bool = False
    raman: bool = False


@dataclass(eq=False)
class Table:
    group: str
    rotations: np.ndarray       # (|G|, 3, 3)
    permutations: np.ndarray    # (|G|, N)
    classes: list               # índices das operações de cada classe
    names: list                 # símbolo de cada classe, ex.: 2C3
    irreps: list = field(default_factory=list)


def _product_table(rots):
    n = len(rots)
    p = np.einsum("aij,bjk->abik", rots, rots).reshape(n * n, 9)
    d = ((p[:, None] - rots.reshape(1, n, 9)) ** 2).sum(2)
    k = d.argmin(1).reshape(n, n)
    if d.min(1).max() > 0.1 or any(len(set(r)) != n for r in k.tolist()):
        raise ValueError("as operações encontradas não formam um grupo; imponha a simetria à estrutura antes")
    return k


def _describe(rot):
    """(det, ordem n, giro k, eixo): rotação própria ou imprópria de 2πk/n."""
    det = 1 if np.linalg.det(rot) > 0 else -1
    a = np.degrees(np.arccos(np.clip((np.trace(rot) - det) / 2, -1, 1)))
    n, k = 1, 0
    if a > 3:
        n, k = min(((n, k) for n in range(2, 17) for k in range(1, n // 2 + 1)), key=lambda q: (round(abs(a - 360 * q[1] / q[0]) / 2), q[0]))
    w, v = np.linalg.eig(rot)
    u = np.real(v[:, np.argmin(np.abs(w - det))]) if a > 3 or det < 0 else np.array([0, 0, 1.0])
    return det, n, k, u / np.linalg.norm(u)


def _linear(frame):
    x = frame.coords - frame.coords.mean(0)
    z = np.linalg.svd(x)[2][0]
    e = np.cross(z, np.eye(3)[np.abs(z).argmin()])
    e /= np.linalg.norm(e)
    B = np.array([e, np.cross(z, e), z])
    out, n = [], len(x)
    inv = np.linalg.norm(x[:, None] + x, axis=2)
    inv[frame.numbers[:, None] != frame.numbers] = np.inf
    flip = [1, -1] if centrosymmetric(frame) else [1]
    for s in flip:
        for m in (1, -1):
            for k in range(LINEAR):
                c, t = np.cos(2 * np.pi * k / LINEAR), np.sin(2 * np.pi * k / LINEAR)
                r = np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]]) @ np.diag([1, m, 1])
                out.append((s * (B.T @ r @ B), np.arange(n) if s == 1 else inv.argmin(1)))
    return out


def table(frame, tolerance=0.05):
    """Tabela de caracteres do grupo da estrutura."""
    if len(frame.numbers) < 2:
        raise ValueError("a simetria exige pelo menos dois átomos")
    ops = operations(frame, tolerance)
    line = ops is None
    group = ("D∞h" if centrosymmetric(frame, tolerance) else "C∞v") if line else point_group(ops)
    ops = _linear(frame) if line else ops
    rots, perms = np.array([r for r, _ in ops]), np.array([p for _, p in ops])
    mul = _product_table(rots)
    n = len(rots)
    e = int(np.argmin(np.abs(rots - np.eye(3)).sum((1, 2))))
    inverse = np.argmax(mul == e, axis=1)
    classes, left = [], set(range(n))
    while left:
        a = e if e in left else min(left)
        c = sorted({int(mul[mul[g, a], inverse[g]]) for g in range(n)})
        classes.append(c)
        left -= set(c)
    of = np.empty(n, int)
    for k, c in enumerate(classes):
        of[c] = k
    size = np.array([len(c) for c in classes])
    m = len(classes)
    # a[i, j, k]: pares (x ∈ C_i, y ∈ C_j) com xy igual a um elemento fixo de C_k.
    a = np.zeros((m, m, m))
    for k, c in enumerate(classes):
        for x in range(n):
            a[of[x], of[mul[inverse[x], c[0]]], k] += 1
    mix = np.tensordot(np.random.default_rng(1).normal(size=m), a, 1)
    chars = _characters(mix, size, n)
    kinds = [_describe(r) for r in rots]
    t = Table(group, rots, perms, classes, [])
    vec = np.trace(rots, axis1=1, axis2=2)
    square = np.trace(rots @ rots, axis1=1, axis2=2)
    quad = (vec ** 2 + square) / 2
    used = set()
    for i, ch in enumerate(chars):
        if i in used:
            continue
        d, mate = int(round(ch[of[e]].real)), None
        if np.abs(ch.imag).max() > 1e-6:
            mate = next(j for j in range(len(chars)) if j not in used and j != i and np.allclose(chars[j], ch.conj(), atol=1e-6))
        used |= {i, mate} if mate is not None else {i}
        full = (ch.real * (2 if mate is not None else 1))[of]
        t.irreps.append(Irrep("", d * (2 if mate is not None else 1), full, d / n, bool(abs((full * vec).sum() / n) > 0.5), bool(abs((full * quad).sum() / n) > 0.5)))
    _label(t, frame, kinds, e, line)
    order = {"A": 0, "Σ": 0, "B": 1, "E": 2, "Π": 2, "T": 3, "Δ": 3, "G": 4, "Φ": 4, "H": 5}
    t.irreps.sort(key=lambda r: ("u" in r.label or "″" in r.label, order.get(r.label[0], 6), r.label))
    return t


def _characters(mix, size, n):
    """Caracteres por classe. Cada autovetor da álgebra das classes tem componentes |C| χ(C)/d, e a primeira classe é a identidade."""
    out = []
    for q in np.linalg.eig(mix)[1].T:
        q = q / q[0]
        d = np.sqrt(n / float(np.sum(np.abs(q) ** 2 / size)))
        out.append(q * d / size)
    if any(abs(c[0].real - round(c[0].real)) > 1e-4 for c in out) or round(sum(c[0].real ** 2 for c in out)) != n:
        raise ValueError("não foi possível obter a tabela de caracteres deste grupo")
    return out


def _label(t, frame, kinds, e, line):
    n = len(t.rotations)
    x = frame.coords - frame.coords.mean(0)
    count_axis = lambda u: int((np.linalg.norm(np.cross(x, u), axis=1) < 0.1).sum())
    count_plane = lambda u: int((np.abs(x @ u) < 0.1).sum())
    proper = [i for i, k in enumerate(kinds) if k[0] > 0 and i != e]
    mirrors = [i for i, k in enumerate(kinds) if k[0] < 0 and k[1] == 1]
    inv = next((i for i in range(n) if np.trace(t.rotations[i]) < -2.9), None)
    top = max((kinds[i][1] for i in proper), default=1)
    turns = [i for i in proper if kinds[i][1] == top]
    lines = []
    for i in turns:
        if not any(abs(kinds[i][3] @ u) > 0.95 for u in lines):
            lines.append(kinds[i][3])
    cubic = top > 2 and len(lines) > 1
    main = None
    if not cubic and turns:
        # Eixo principal: o de maior ordem; entre três C2, o do S4 ou, em D2 e D2h, o que passa por mais átomos.
        improper = [kinds[i][3] for i, k in enumerate(kinds) if k[0] < 0 and k[1] > 2]
        main = max(lines, key=lambda u: (max((abs(u @ w) > 0.95 for w in improper), default=False), count_axis(u)))
    planar = np.linalg.svd(x, compute_uv=False)[-1] < 0.1
    normal = np.linalg.svd(x)[2][-1] if planar else None
    s2n = [i for i, k in enumerate(kinds) if k[0] < 0 and k[1] > 2 and main is not None and abs(k[3] @ main) > 0.95 and _improper_order(t.rotations[i]) == 2 * top]
    turn = None
    if main is not None:
        pool = s2n if s2n and inv is None else [i for i in turns if abs(kinds[i][3] @ main) > 0.95]
        N = 2 * top if s2n and inv is None else top
        turn = next(i for i in pool if abs(_angle(t.rotations[i]) - 360 / N) < 3)
    flat = next((i for i in mirrors if main is not None and abs(kinds[i][3] @ main) > 0.95), None) if main is not None else mirrors[0] if mirrors else None
    across = [i for i in proper if kinds[i][1] == 2 and main is not None and abs(kinds[i][3] @ main) < 0.1]
    upright = [i for i in mirrors if main is not None and abs(kinds[i][3] @ main) < 0.1]
    d2 = main is not None and top == 2 and len(across) == 2 and not s2n
    # Eixo x: perpendicular ao plano da molécula ou, sem plano, ao plano com mais átomos.
    if d2:
        ax = max((kinds[i][3] for i in across), key=lambda u: (abs(u @ normal) if planar else count_plane(u)))
        ay = np.cross(main, ax)
        c2x, c2y = (next(i for i in across if abs(kinds[i][3] @ u) > 0.95) for u in (ax, ay))
    second = max(across, key=lambda i: count_axis(kinds[i][3])) if across else None
    if second is None and upright:
        if top == 2 and len(upright) == 2:              # C2v: o plano xz é o que contém menos átomos
            second = min(upright, key=lambda i: (count_plane(kinds[i][3]), -abs(kinds[i][3] @ normal) if planar else 0))
        else:
            second = max(upright, key=lambda i: count_plane(kinds[i][3]))
    if line:
        second = upright[0]
    for r in t.irreps:
        c, d = r.characters, r.dimension
        parity = "" if inv is None else "g" if c[inv] > 0 else "u"
        prime = "" if cubic or inv is not None or flat is None or not (n == 2 or top % 2) else "′" if c[flat] > 0 else "″"
        if cubic:
            four = next((i for i, k in enumerate(kinds) if k[1] == 4), None)
            five = next((i for i, k in enumerate(kinds) if k[0] > 0 and k[1] == 5 and k[2] == 1), None)
            name = {1: "A", 2: "E", 3: "T", 4: "G", 5: "H"}[d]
            if d == 1 and four is not None:
                name += "1" if c[four] > 0 else "2"
            elif d == 3 and four is not None:
                # χ(C4) = +1 em T1; no Td, sem C4, χ(S4) = +1 em T1.
                q = next((i for i, k in enumerate(kinds) if k[1] == 4 and k[0] > 0), four)
                name += "1" if c[q] > 0 else "2"
            elif d == 3 and five is not None:
                name += "1" if c[five] > 1 else "2"
        elif line:
            k = 0 if d == 1 else int(round(np.degrees(np.arccos(np.clip(c[turn] / 2, -1, 1))) / (360 / LINEAR)))
            name = "ΣΠΔΦΓ"[k] if k < 5 and d == (1 if k == 0 else 2) else f"E{k}"
            if d == 1:
                name = name + ("⁺" if c[second] > 0 else "⁻") if c[turn] > 0 else "B" + ("1" if c[second] > 0 else "2")
        elif d2 and d == 1:
            k = 0 if c[turn] > 0 and c[c2x] > 0 else 1 if c[turn] > 0 else 2 if c[c2y] > 0 else 3
            name = "A" if not k else f"B{k}"
        elif d == 1:
            name = "A" if turn is None or c[turn] > 0 else "B"
            if second is not None:
                name += "1" if c[second] > 0 else "2"
        else:
            name = "E"
            N = 360 / _angle(t.rotations[turn])
            many = [round(q.characters[turn], 3) for q in t.irreps if q.dimension == 2]
            if len(set(many)) > 1:
                name += str(int(round(np.degrees(np.arccos(np.clip(c[turn] / 2, -1, 1))) / (360 / N))))
        if line and d == 1 and name[0] == "Σ":
            name = "Σ" + parity + name[1:]
        else:
            name += parity + prime
        r.label = name
    axes = {}
    if d2:
        axes = {"z": main, "x": ax, "y": ay}
    elif top == 2 and main is not None and len(upright) == 2 and not across:
        axes = {"z": main, "y": kinds[second][3], "x": np.cross(main, kinds[second][3])}
    seen, names = {}, []
    for c in t.classes:
        s = _class_name(kinds[c[0]], c, e, inv, main, second, axes, cubic, kinds)
        seen[s] = seen.get(s, 0) + 1
        names.append((str(len(c)) if len(c) > 1 else "") + s + "′" * (seen[s] - 1))
    rank = lambda k: (t.classes[k][0] != e, inv is not None and kinds[t.classes[k][0]][0] < 0 and t.classes[k][0] != inv, kinds[t.classes[k][0]][0] < 0, kinds[t.classes[k][0]][1] == 1, "σ" in names[k] and "h" not in names[k],
                      main is not None and kinds[t.classes[k][0]][1] == 2 and abs(kinds[t.classes[k][0]][3] @ main) < 0.1, -kinds[t.classes[k][0]][1], kinds[t.classes[k][0]][2], names[k])
    o = sorted(range(len(names)), key=rank)
    t.classes, t.names = [t.classes[k] for k in o], [names[k] for k in o]


def _class_name(kind, c, e, inv, main, second, axes, cubic, kinds):
    det, n, k, u = kind
    i = c[0]
    if i == e:
        return "E"
    if i == inv:
        return "i"
    letter = next((q for q, w in axes.items() if abs(u @ w) > 0.95), None)
    if n == 2 and det > 0:
        return f"C2({letter})" if letter and len(axes) and second is not None and kinds[second][0] > 0 else "C2" if main is None or abs(u @ main) > 0.95 else "C2′" if second in c else "C2″"
    if n == 1:
        if letter:
            return "σ(" + "xyz".replace(letter, "") + ")"
        if cubic:
            return "σd" if len(c) == 6 or len(c) == 12 else "σh" if len(c) == 3 else "σ"
        if main is None or abs(u @ main) > 0.95:
            return "σh"
        if second is not None and kinds[second][0] > 0:         # σv contém C2′ só quando há σh; nos grupos Dnd os planos ficam entre os eixos
            return "σv" if any(abs(kinds[second][3] @ kinds[j][3]) < 0.1 for j in c) else "σd"
        return "σv" if second is None or second in c else "σd"
    return ("C" if det > 0 else "S") + str(n) + (f"^{k}" if k > 1 else "")


def _angle(rot):
    """Giro, em graus, da rotação própria ou da parte rotacional de uma imprópria S_n = σh·C_n."""
    det = np.sign(np.linalg.det(rot))
    return float(np.degrees(np.arccos(np.clip((np.trace(rot) - det) / 2, -1, 1))))


def _improper_order(rot):
    a = _angle(rot)
    return min(range(2, 33), key=lambda n: (min(round(abs(a - 360 * k / n) / 2) for k in range(1, n)), n)) if a > 3 else 1


def _best(t, weights, least=0.9):
    """Rótulo com o maior peso em cada coluna, ou "" quando a simetria não o define."""
    k = weights.argmax(0)
    total = weights.sum(0)
    return [t.irreps[i].label if weights[i, j] > least * total[j] and total[j] > 0.5 else "" for j, i in enumerate(k)]


def modes(t, vectors):
    """Rótulo de cada modo. ``vectors``: (M, N, 3)."""
    v = np.asarray(vectors, float)
    v = v / np.linalg.norm(v.reshape(len(v), -1), axis=1)[:, None, None]
    w = np.zeros((len(t.irreps), len(v)))
    for g, (r, p) in enumerate(zip(t.rotations, t.permutations)):
        moved = np.empty_like(v)
        moved[:, p] = v @ r.T
        o = np.einsum("mnx,mnx->m", v, moved)
        for i, q in enumerate(t.irreps):
            w[i] += q.weight * q.characters[g] * o
    return _best(t, w)


def vibrations(t):
    """Quantos modos vibracionais há em cada representação, descontadas translações e rotações."""
    n = len(t.rotations)
    fixed = (t.permutations == np.arange(t.permutations.shape[1])).sum(1)
    tr, det = np.trace(t.rotations, axis1=1, axis2=2), np.sign(np.linalg.det(t.rotations))
    chi = (fixed - 1) * tr - det * tr
    line = t.group in ("C∞v", "D∞h")
    out = []
    for q in t.irreps:
        norm = (q.characters ** 2).sum() / n
        k = (q.characters * chi).sum() / n / norm
        if line and q.label == ("Σg⁻" if t.group == "D∞h" else "Σ⁻"):
            k += 1                                      # molécula linear não gira em torno do próprio eixo
        out.append(int(round(k)))
    return out


def orbitals(t, wave, spin=0):
    """Rótulo de cada orbital molecular."""
    from .wavefunction import cartesian_powers
    c = np.asarray(wave.coefs[spin])                    # (orbitais, funções)
    S = wave.overlap()
    start = np.cumsum([0] + [s.size for s in wave.shells])
    by = {}
    for k, s in enumerate(wave.shells):
        by.setdefault(s.atom, []).append(k)
    pts = np.random.default_rng(0).normal(size=(60, 3))
    kinds = {(s.l, s.pure): s for s in wave.shells}

    def values(s, q):
        return np.array([np.prod(q ** np.array(k), axis=1) for k in cartesian_powers(s.l)]).T @ wave._angular(s).T
    base = {k: values(s, pts) for k, s in kinds.items()}
    Sc = S @ c.T
    w = np.zeros((len(t.irreps), len(c)))
    for g, (r, p) in enumerate(zip(t.rotations, t.permutations)):
        turn = {q: np.linalg.lstsq(b, values(kinds[q], pts @ r), rcond=None)[0] for q, b in base.items()}      # f_j(R⁻¹r) = Σ_i f_i(r) D_ij
        moved = np.zeros_like(c)
        for a, ks in by.items():
            for k, m in zip(ks, by[int(p[a])]):
                s = wave.shells[k]
                moved[:, start[m]:start[m + 1]] += c[:, start[k]:start[k + 1]] @ turn[(s.l, s.pure)].T
        o = np.einsum("mi,im->m", moved, Sc)
        for i, q in enumerate(t.irreps):
            w[i] += q.weight * q.characters[g] * o
    return _best(t, w)


def _pad(names, energies):
    """Vários programas imprimem os coeficientes só dos primeiros orbitais: os demais ficam sem rótulo."""
    return [*names, *[""] * (len(energies) - len(names))]


def assign(calc, tolerance=0.05, limit=120, force=False):
    """Preenche os rótulos que o arquivo não traz: modos e orbitais. Não faz nada quando a molécula não tem simetria.

    Guarda o resultado no cálculo para não repetir a conta. Retorna a tabela usada, ou None.
    """
    from ..core.model import Frame
    from ..core.units import BOHR
    if getattr(calc, "_symmetry", None) is not None and not force:
        return calc._symmetry[0]
    calc._symmetry = (None,)
    if not calc.frames or not 2 <= len(calc.frames[-1].numbers) <= limit or calc.frames[-1].cell is not None or (calc.frames[-1].numbers < 1).any():
        return None
    out = None              # um rótulo só para tudo, como o "A" dos Molden do PySCF, equivale a não haver rótulo
    m, w = calc.modes, calc.wavefunction
    try:
        if m is not None and m.vectors is not None and (force or len(set(m.symmetry or ("",))) == 1):
            out = table(m.frame or calc.frames[-1], tolerance)
            if len(out.rotations) > 1:
                m.symmetry = modes(out, m.vectors)
        o = calc.orbitals
        if w is not None and o is not None and w.nbf <= 800 and (force or len(set(o.sym_alpha or ("",))) == 1) and len(w.coefs[0]) <= len(o.alpha):
            out = table(Frame(w.numbers, w.coords * BOHR), tolerance)
            if len(out.rotations) > 1:
                o.sym_alpha = _pad(orbitals(out, w, 0), o.alpha)
                if w.unrestricted and o.beta is not None:
                    o.sym_beta = _pad(orbitals(out, w, 1), o.beta)
    except (ValueError, StopIteration, np.linalg.LinAlgError):      # simetria aproximada demais para formar um grupo
        return None
    calc._symmetry = (out,)
    return out
