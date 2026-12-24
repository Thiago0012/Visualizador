"""Análise vibracional harmônica a partir da Hessiana cartesiana.

F = M^-½ H M^-½, projetada das translações e rotações (Eckart; Miller, Handy & Adams, JCP 72, 99, 1980).
ν̃ = sinal(λ) √|λ| / (2πc). Autovalor negativo é frequência imaginária; o sinal é só notação.
"""
from dataclasses import dataclass

import numpy as np

from ..core.elements import ISOTOPE_MASSES
from ..core.model import Modes
from ..core.units import AMU, BOHR, C, H, HARTREE_CM, fmt

_EH = HARTREE_CM * 100 * H * C                       # J
# √(Eh/(u·bohr²)) em cm⁻¹
CM_FACTOR = np.sqrt(_EH / AMU) / (BOHR * 1e-10) / (2 * np.pi * C * 100)


def external_basis(coords_bohr, masses):
    """Base ortonormal de translações e rotações em coordenadas ponderadas por massa."""
    sm = np.sqrt(masses)
    x = coords_bohr - masses @ coords_bohr / masses.sum()
    vec = [np.outer(sm, np.eye(3)[k]).ravel() for k in range(3)]
    vec += [(np.cross(np.eye(3)[k], x) * sm[:, None]).ravel() for k in range(3)]
    u, s, _ = np.linalg.svd(np.array(vec).T, full_matrices=False)
    return u[:, s > 1e-5 * s.max()]


def modes_from_hessian(hessian, frame, masses=None, project=True):
    """Modos cartesianos normalizados, massas reduzidas e frequências (cm⁻¹)."""
    m = np.asarray(masses if masses is not None else ISOTOPE_MASSES[frame.numbers], float)
    if len(m) != len(frame.numbers) or np.any(m <= 0):
        raise ValueError("massas inválidas para a análise vibracional")
    h = np.asarray(hessian, float)
    h = (h + h.T) / 2
    w = np.repeat(1 / np.sqrt(m), 3)
    f = h * np.outer(w, w)
    next_ = 0
    if project:
        d = external_basis(frame.coords / BOHR, m)
        p = np.eye(len(f)) - d @ d.T
        f = p @ f @ p
        next_ = d.shape[1]
    val, vec = np.linalg.eigh(f)
    if next_:
        # Remove exatamente os vetores no espaço externo, não os de menor autovalor.
        overlap = np.linalg.norm(d.T @ vec, axis=0)
        keep = np.sort(np.argsort(overlap)[:len(f) - next_])
        val, vec = val[keep], vec[:, keep]
    freqs = np.sign(val) * np.sqrt(np.abs(val)) * CM_FACTOR
    cart = (vec * w[:, None]).T
    mu = 1 / (cart ** 2).sum(1)
    cart = cart * np.sqrt(mu)[:, None]
    return Modes(freqs, cart.reshape(len(val), -1, 3), reduced_mass=mu, frame=frame, origin="derivado da Hessiana")


def ir_intensities(modes, derivatives):
    """A = (N_A π/3c²)|∂μ/∂Q|² em km/mol, com ∂μ/∂R em ua, (3N, 3), e modos cartesianos de massa reduzida μ (u).

    974,8801 km/mol por (e²/u): J. Neugebauer et al., J. Comput. Chem. 23, 895 (2002).
    """
    v = np.asarray(modes.vectors).reshape(len(modes.freqs), -1)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    dq = v @ derivatives / np.sqrt(modes.reduced_mass)[:, None]
    return 974.8801 * (dq ** 2).sum(1)


def raman_activities(modes, derivatives):
    """(atividade em Å⁴/u, razão de despolarização) com ∂α/∂R em ua, (3N, 3, 3), para luz plano-polarizada a 90°.

    S = 45 a′² + 7 γ′²; ρ = 3γ′²/(45 a′² + 4γ′²). Wilson, Decius e Cross, *Molecular Vibrations* (1955).
    """
    v = np.asarray(modes.vectors).reshape(len(modes.freqs), -1)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    d = np.einsum("kx,xij->kij", v, derivatives) / np.sqrt(modes.reduced_mass)[:, None, None] * BOHR ** 2
    a = np.trace(d, axis1=1, axis2=2) / 3
    g = 1.5 * ((d - a[:, None, None] * np.eye(3)) ** 2).sum((1, 2))
    s = 45 * a ** 2 + 4 * g
    return 45 * a ** 2 + 7 * g, np.where(s > 1e-9, 3 * g / np.where(s > 1e-9, s, 1), np.nan)


def animate(frame, vector, amplitude, phase):
    """Coordenadas em R₀ + A·v·sen(fase). A amplitude é visual (Å no átomo que mais se desloca)."""
    v = np.asarray(vector)
    peak = np.linalg.norm(v, axis=1).max() or 1.0
    return frame.coords + amplitude * np.sin(phase) * v / peak


def _i(f):
    return f"{fmt(abs(f), 1)}i"


@dataclass
class Stationary:
    """Natureza do ponto estacionário. ``level``: ok | info | warn."""
    kind: str               # mínimo | sela | sela de ordem n | indefinido
    title: str
    text: str
    level: str = "ok"


def stationary_point(calc):
    """Classifica pela contagem de frequências imaginárias, separando as significativas das que podem ser ruído numérico.

    Confere também com o que o cálculo procurava. Não atribui conectividade reacional. None quando não há frequências nem busca de sela.
    """
    m = calc.modes
    if m is None or not len(m.freqs):
        if calc.sought == "sela":
            return Stationary("indefinido", "Busca de estado de transição, sem frequências",
                              "O arquivo não traz a análise de frequências desta geometria: não é possível dizer se ela é uma sela. Calcule as frequências no mesmo nível.", "warn")
        return None
    big, small = m.significant, m.residual
    if m.phonon:
        if big:
            return Stationary("instável", "Estrutura instável neste ponto q", f"{len(big)} fônon(s) imaginário(s), até {-m.freqs[big[0]]:.0f}i cm⁻¹: a energia cai ao longo desse deslocamento, ou a supercélula e a precisão do cálculo são insuficientes.", "warn")
        return Stationary("mínimo", "Sem fônons imaginários neste ponto q", "A estabilidade dinâmica exige o mesmo em todos os pontos q: veja a dispersão, quando o arquivo a traz.", "ok")
    lim = f"{fmt(m.limit, 0)} cm⁻¹"
    many = ", ".join(_i(m.freqs[k]) for k in small[:4]) + ("…" if len(small) > 4 else "")
    noise = "" if not small else (f" Há também {len(small)} imaginária{'s' if len(small) > 1 else ''} abaixo de {lim} ({many}), em geral resíduo de grade, de convergência ou de uma rotação quase livre: "
                                  "confirme com critérios mais apertados.")
    if calc.is_ts:
        k = m.imaginary[0]
        flat = not big
        text = f"Uma frequência imaginária significativa: ponto de sela de primeira ordem. {calc.connects or 'Os mínimos que ele conecta só podem ser afirmados com um IRC'}." if not flat else \
            f"A única frequência imaginária está abaixo de {lim}: sela muito plana, comum em rotações internas. Confirme com um IRC."
        return Stationary("sela", f"Estado de transição: {_i(m.freqs[k])} cm⁻¹", text + (noise if not flat else ""), "info" if flat or small else "ok")
    if len(big) > 1:
        return Stationary(f"sela de ordem {len(big)}", f"Sela de ordem {len(big)}, não é estado de transição",
                          f"Há {len(big)} frequências imaginárias significativas: " + ", ".join(_i(m.freqs[k]) for k in big[:5]) + " cm⁻¹. "
                          "Desloque a estrutura ao longo do modo que não é o da reação e otimize de novo." + noise, "warn")
    failed = "O cálculo procurava um estado de transição, mas " if calc.sought == "sela" else ""
    if small:
        t = f"{failed or 'O ponto pode ser um mínimo com ruído numérico ou uma sela muito plana: '}" + \
            f"só há {len(small)} imaginária{'s' if len(small) > 1 else ''} abaixo de {lim} ({many} cm⁻¹). Refaça com grade e convergência mais apertadas para decidir."
        return Stationary("indefinido", "Mínimo provável, com imaginária residual" if not failed else "Sela não confirmada", t, "warn" if failed else "info")
    if failed:
        return Stationary("mínimo", "Mínimo, e não estado de transição", failed + "não há frequência imaginária: a otimização caiu em um mínimo.", "warn")
    return Stationary("mínimo", "Mínimo", "Nenhuma frequência imaginária: mínimo no nível de cálculo usado.")


def reaction_coordinate(frame, vector, bonds, amplitude=0.05):
    """Descreve o modo de reação: ligações que se formam e se rompem, ou o ângulo ou diedro dominante.

    Devolve (texto, [(átomos, variação em Å)]). O sinal do modo é arbitrário: 'aumenta' e 'diminui' trocam de lugar no sentido oposto.
    """
    from ..core import elements as el
    v = np.asarray(vector)
    v = v / np.linalg.norm(v, axis=1).max() * amplitude
    x, r = frame.coords, el.COVALENT[frame.numbers]
    name = lambda i: f"{el.SYMBOLS[frame.numbers[i]]}{i + 1}"  # noqa: E731
    pairs = []
    if len(x) <= 2000:
        from scipy.spatial import cKDTree
        for i, j in cKDTree(x).query_pairs(2.0 * 2 * r.max()):
            d = np.linalg.norm(x[i] - x[j])
            if d < 1.8 * (r[i] + r[j]):
                dd = (np.linalg.norm(x[i] + v[i] - x[j] - v[j]) - np.linalg.norm(x[i] - v[i] - x[j] + v[j])) / 2
                pairs.append((min(i, j), max(i, j), d, dd))
    # Só contam pares próximos o bastante para trocar de ligação: ligados, ou alongados sem outro átomo no caminho.
    pairs = [p for p in pairs if not any(np.linalg.norm(x[k] - x[p[0]]) < 0.8 * p[2] and np.linalg.norm(x[k] - x[p[1]]) < 0.8 * p[2] for k in range(len(x)) if k not in p[:2])] if len(x) <= 400 else pairs
    pairs.sort(key=lambda p: -abs(p[3]))
    top = [p for p in pairs if abs(p[3]) > 0.35 * abs(pairs[0][3])][:4] if pairs and abs(pairs[0][3]) > 0.25 * amplitude else []
    if top:
        up = [f"{name(i)}–{name(j)} ({fmt(d, 2)} Å)" for i, j, d, q in top if q > 0]
        down = [f"{name(i)}–{name(j)} ({fmt(d, 2)} Å)" for i, j, d, q in top if q < 0]
        verb = lambda names, one, more: " e ".join(names) + " " + (one if len(names) == 1 else more)  # noqa: E731
        if up and down:
            t = verb(up, "aumenta", "aumentam") + ", " + verb(down, "diminui", "diminuem")
        else:
            t = verb(up or down, "varia", "variam") + " no mesmo sentido"
        return "Modo de reação: " + t + ".", [((int(i), int(j)), float(q)) for i, j, _, q in top]
    q = [t for t in internal_changes(frame, vector, bonds, amplitude) if t[0] != "distância"]
    if not q:
        return "", []
    k = max(q, key=lambda t: abs(t[3]))
    return f"Modo de reação: o {k[0]} {'–'.join(map(name, k[1]))} ({fmt(k[2], 1)}°) é o que mais varia, sem formar nem romper ligações.", []


def displaced(frame, vector, amplitude):
    """As duas geometrias deslocadas de ±``amplitude`` (Å no átomo que mais se move) ao longo do modo."""
    v = np.asarray(vector) / np.linalg.norm(vector, axis=1).max() * amplitude
    keep = {k: x for k, x in frame.info.items() if k == "resíduos"}
    return [frame.copy(coords=frame.coords + s * v, energy=None, bonds=None, info=keep, label=t) for s, t in ((-1, "Sentido negativo"), (1, "Sentido positivo"))]


def participation(modes, k, masses=None):
    """Fração da energia cinética do modo em cada átomo: m|v|² / Σ m|v|²."""
    m = np.asarray(masses if masses is not None else ISOTOPE_MASSES[modes.frame.numbers], float)
    t = m * (modes.vectors[k] ** 2).sum(1)
    return t / t.sum()


def internal_changes(frame, vector, bonds, amplitude=0.05):
    """Variação de distâncias, ângulos e diedros ao deslocar a estrutura ao longo do modo.

    O maior deslocamento atômico vale ``amplitude`` (Å) e cada derivada é central: [q(+) − q(−)] / 2.
    Devolve [(tipo, átomos, valor na geometria, variação)] em Å e graus, da maior para a menor dentro de cada tipo.
    Não é uma distribuição de energia potencial: descreve somente o movimento.
    """
    from ..core.geometry import measure
    v = np.asarray(vector) / np.linalg.norm(vector, axis=1).max() * amplitude
    a, b = frame.coords + v, frame.coords - v
    near = {i: set() for i in range(len(frame.numbers))}
    for q in bonds:
        if q.kind not in ("hbond", "contact") and tuple(q.shift) == (0, 0, 0):
            near[q.a].add(q.b)
            near[q.b].add(q.a)
    pairs = [(i, j) for i in near for j in near[i] if i < j]
    angles = [(i, j, k) for j in near for i in near[j] for k in near[j] if i < k]
    dihed = [(i, j, k, m) for j, k in pairs for i in near[j] - {k} for m in near[k] - {j} if i != m]
    out = []
    for kind, sets in (("distância", pairs), ("ângulo", angles), ("diedro", dihed)):
        part = []
        for ids in sets:
            q0, hi, lo = (measure(x, ids) for x in (frame.coords, a, b))
            if kind == "diedro" and any(measure(frame.coords, t) > 175 for t in (ids[:3], ids[1:])):
                continue
            d = (hi - lo + 180) % 360 - 180 if kind == "diedro" else hi - lo
            part.append((kind, ids, float(q0), float(d) / 2))
        out += sorted(part, key=lambda t: -abs(t[3]))
    return out
