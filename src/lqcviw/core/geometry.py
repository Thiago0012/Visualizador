"""Geometria analítica: medidas, coordenadas internas, sobreposição e condições periódicas.

Diedro: sinal IUPAC (positivo no sentido horário olhando de j para k), via atan2.
Sobreposição: Kabsch (Acta Cryst. A32, 922, 1976) com det(R) = +1.
"""
import numpy as np


def distance(p, q):
    return float(np.linalg.norm(np.asarray(p) - np.asarray(q)))


def angle(p, q, r):
    u, v = np.asarray(p) - q, np.asarray(r) - q
    # atan2 mantém a precisão perto de 0° e 180°.
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)))


def dihedral(p, q, r, s):
    b1, b2, b3 = np.asarray(q) - p, np.asarray(r) - q, np.asarray(s) - r
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return float(np.degrees(np.arctan2(np.linalg.norm(b2) * (b1 @ n2), n1 @ n2)))


def spot(coords, e):
    """Posição de um ponto de medida: um átomo (índice) ou o centro geométrico de vários (tupla de índices)."""
    return coords[list(e)].mean(0) if isinstance(e, tuple) else coords[e]


def measured_atoms(ids):
    """Todos os átomos de uma medida, com os dos centros."""
    return [i for e in ids for i in (e if isinstance(e, tuple) else (e,))]


def measure(coords, ids):
    """Distância, ângulo ou diedro para 2, 3 ou 4 pontos (ver ``spot``)."""
    pts = [spot(coords, i) for i in ids]
    return {2: distance, 3: angle, 4: dihedral}[len(pts)](*pts)


def rotation(axis, degrees):
    """Matriz de rotação de Rodrigues."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    t = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def perpendicular(v):
    v = np.asarray(v, float)
    e = np.eye(3)[np.argmin(np.abs(v))]
    w = np.cross(v, e)
    return w / np.linalg.norm(w)


def kabsch(moving, reference, weights=None):
    """Retorna (R, t, rmsd) tal que ``moving @ R.T + t`` se sobrepõe a ``reference``."""
    p, q = np.asarray(moving, float), np.asarray(reference, float)
    if p.shape != q.shape or not len(p):
        raise ValueError("a sobreposição requer o mesmo número de átomos")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    cp, cq = w @ p, w @ q
    u, _, vt = np.linalg.svd(((p - cp) * w[:, None]).T @ (q - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    diff = (p - cp) @ r.T - (q - cq)
    return r, cq - r @ cp, float(np.sqrt(w @ (diff ** 2).sum(1)))


def fragment_side(bonds, n, pivot, moved):
    """Átomos do lado de ``moved`` ao cortar pivot–moved; None se a ligação pertence a um anel."""
    adj = [set() for _ in range(n)]
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            adj[b.a].add(b.b)
            adj[b.b].add(b.a)
    seen, stack = {moved}, [moved]
    while stack:
        i = stack.pop()
        for j in adj[i]:
            if i == moved and j == pivot:
                continue
            if j == pivot:
                return None
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def set_distance(coords, a, b, value, moving):
    x = np.array(coords, float)
    v = x[b] - x[a]
    n = np.linalg.norm(v)
    if n < 1e-9 or value <= 0:
        raise ValueError("distância inválida")
    x[moving] += v / n * (value - n)
    return x


def set_angle(coords, a, b, c, value, moving):
    x = np.array(coords, float)
    u, v = x[a] - x[b], x[c] - x[b]
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-8:
        axis = perpendicular(u)
    r = rotation(axis, value - angle(x[a], x[b], x[c]))
    x[moving] = (x[moving] - x[b]) @ r.T + x[b]
    return x


def set_dihedral(coords, a, b, c, d, value, moving):
    x = np.array(coords, float)
    r = rotation(x[c] - x[b], value - dihedral(x[a], x[b], x[c], x[d]))
    x[moving] = (x[moving] - x[c]) @ r.T + x[c]
    return x


def principal_axes(coords, masses):
    """Centro de massa, momentos (u Å²) e eixos principais (linhas)."""
    m = np.asarray(masses, float)
    total = m.sum()
    com = m @ coords / total if total > 0 else np.zeros(3)      # estrutura vazia ou só com átomos fictícios
    y = coords - com
    inertia = np.einsum("i,ij,ij->", m, y, y) * np.eye(3) - np.einsum("i,ij,ik->jk", m, y, y)
    val, vec = np.linalg.eigh(inertia)
    axes = vec.T
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    return com, val, axes


# Condições periódicas ------------------------------------------------------------------------------

def cell_from_parameters(a, b, c, alpha, beta, gamma):
    """Vetores de rede (linhas): a ∥ x, b no plano xy (convenção cristalográfica usual)."""
    al, be, ga = np.radians([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz2 = c * c - cx * cx - cy * cy
    if cz2 <= 0:
        raise ValueError("parâmetros de rede impossíveis")
    cell = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, np.sqrt(cz2)]])
    cell[np.abs(cell) < 1e-12] = 0
    return cell


def cell_parameters(cell):
    a, b, c = cell
    return (*np.linalg.norm(cell, axis=1), angle(b, np.zeros(3), c), angle(a, np.zeros(3), c), angle(a, np.zeros(3), b))


def to_fractional(coords, cell):
    return np.linalg.solve(np.asarray(cell).T, np.asarray(coords).T).T


def to_cartesian(frac, cell):
    return np.asarray(frac) @ np.asarray(cell)


def minimum_image(vectors, cell, pbc=(True, True, True)):
    """Imagem mínima correta também em células triclínicas (busca nas 27 vizinhas após redução)."""
    v = np.atleast_2d(np.asarray(vectors, float))
    f = to_fractional(v, cell)
    f -= np.round(f) * np.asarray(pbc)
    base = to_cartesian(f, cell)
    span = [(-1, 0, 1) if p else (0,) for p in pbc]
    shifts = np.array([(i, j, k) for i in span[0] for j in span[1] for k in span[2]]) @ np.asarray(cell)
    best, best_d = base.copy(), np.einsum("ij,ij->i", base, base)
    for s in shifts:
        w = base + s
        d = np.einsum("ij,ij->i", w, w)
        m = d < best_d - 1e-12
        best[m], best_d[m] = w[m], d[m]
    return best.reshape(np.shape(vectors))
