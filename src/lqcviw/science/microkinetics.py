"""Microcinética: concentrações ao longo do tempo a partir de energias livres de ativação.

Cada etapa elementar segue a lei de ação das massas, com constantes de Eyring e estado padrão de 1 mol/L. A constante inversa vem do
equilíbrio (balanço detalhado), então o sistema fechado termina na composição de equilíbrio.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


from .thermo import eyring

DIFFUSION = 1e10        # L mol⁻¹ s⁻¹, teto usual de reações bimoleculares em solução


@dataclass
class Elementary:
    left: Counter
    right: Counter
    barrier: float              # Eh
    energy: float               # Eh; ΔG da etapa
    label: str = ""


@dataclass
class Result:
    times: np.ndarray
    names: list
    conc: np.ndarray            # (tempos, espécies), mol/L
    k: list                     # [(direta, inversa)]
    notes: list = field(default_factory=list)


def side(text):
    out = Counter()
    for t in text.split(" + ") if " + " in text else re.split(r"\+(?=\s*\d*\s*[A-Za-zÀ-ÿ])", text):
        m = re.fullmatch(r"\s*(\d*)\s*\*?\s*([^\d\s].*?)\s*", t)
        if m is None:
            raise ValueError(f"espécie não reconhecida: '{t.strip()}'")
        out[m[2]] += int(m[1] or 1)
    return out


def parse(text, unit):
    """Etapas de linhas como ``A + B = C ; 18,5 ; −3,2``: equação, ΔG‡ e ΔG da etapa, na unidade cujo fator por Eh é ``unit``."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        p = [q.strip() for q in line.split(";")]
        eq = re.split(r"<=>|⇌|->|→|=", p[0])
        if len(p) != 3 or len(eq) != 2:
            raise ValueError(f"linha {n}: escreva 'A + B = C ; ΔG‡ ; ΔG'")
        try:
            b, e = (float(q.replace("−", "-").replace(",", ".")) for q in p[1:])
        except ValueError:
            raise ValueError(f"linha {n}: ΔG‡ e ΔG precisam ser números") from None
        if b < 0 or b < e:
            raise ValueError(f"linha {n}: a barreira não pode ser negativa nem menor que o ΔG da etapa")
        s = Elementary(side(eq[0]), side(eq[1]), b / unit, e / unit, p[0])
        if s.left == s.right:
            raise ValueError(f"linha {n}: a etapa não muda nada")
        if max(sum(s.left.values()), sum(s.right.values())) > 3:
            raise ValueError(f"linha {n}: uma etapa elementar envolve no máximo três espécies de cada lado")
        out.append(s)
    if not out:
        raise ValueError("escreva ao menos uma etapa")
    return out


def concentrations(text, names):
    """{espécie: mol/L} de ``A = 0,1; B = 0,2``. As demais começam em zero."""
    out = dict.fromkeys(names, 0.0)
    for t in re.split(r"[;\n]", text):
        if not t.strip():
            continue
        n, eq, v = t.rpartition("=")
        n = n.strip()
        if not eq or n not in out:
            raise ValueError(f"concentração inicial de uma espécie que não está nas etapas: '{t.strip()}'")
        try:
            out[n] = float(v.replace(",", "."))
        except ValueError:
            raise ValueError(f"concentração inválida: '{t.strip()}'") from None
        if out[n] < 0:
            raise ValueError("concentrações não podem ser negativas")
    if not any(out.values()):
        raise ValueError("informe a concentração inicial de ao menos uma espécie")
    return out


def species(steps):
    return list(dict.fromkeys(n for s in steps for q in (s.left, s.right) for n in q))


def simulate(steps, start, temperature, end, fixed=(), cap=True, points=400):
    """Integra as equações de velocidade até ``end`` (s). ``fixed``: espécies com concentração constante."""
    from scipy.integrate import solve_ivp
    names = species(steps)
    ix = {n: i for i, n in enumerate(names)}
    if end <= 0:
        raise ValueError("o tempo final deve ser positivo")
    k, notes = [], []
    for s in steps:
        a = float(eyring(s.barrier, temperature))
        b = float(eyring(s.barrier - s.energy, temperature))
        # As duas constantes caem juntas: o equilíbrio não muda.
        for q, n in ((a, sum(s.left.values())), (b, sum(s.right.values()))):
            if cap and n >= 2 and q > DIFFUSION:
                a, b = a * DIFFUSION / q, b * DIFFUSION / q
                notes.append(f"{s.label}: limitada pela difusão, 10¹⁰ L mol⁻¹ s⁻¹")
        k.append((a, b))
    N = np.zeros((len(names), len(steps)))
    left, right = [], []
    for j, s in enumerate(steps):
        for n, v in s.left.items():
            N[ix[n], j] -= v
        for n, v in s.right.items():
            N[ix[n], j] += v
        left.append([(ix[n], v) for n, v in s.left.items()])
        right.append([(ix[n], v) for n, v in s.right.items()])
    N[[ix[n] for n in fixed]] = 0

    def flux(c, terms, q):
        for i, v in terms:
            q = q * c[i] ** v
        return q

    def f(_, c):
        return N @ np.array([flux(c, a, q[0]) - flux(c, b, q[1]) for a, b, q in zip(left, right, k)])

    def jac(_, c):
        d = np.zeros((len(steps), len(names)))
        for j, (a, b, q) in enumerate(zip(left, right, k)):
            for terms, s in ((a, q[0]), (b, -q[1])):
                for i, v in terms:
                    d[j, i] += s * v * c[i] ** (v - 1) * np.prod([c[m] ** w for m, w in terms if m != i])
        return N @ d
    c0 = np.array([start[n] for n in names], float)
    t = np.r_[0, np.geomspace(end * 1e-8, end, points)]
    r = solve_ivp(f, (0, end), c0, "BDF", t, jac=jac, rtol=1e-8, atol=1e-13 * max(1.0, c0.max()))
    if not r.success:
        raise ValueError("a integração não convergiu: " + r.message)
    return Result(t, names, np.maximum(r.y.T, 0), k, notes)


def half_life(result, name):
    """Tempo em que a concentração cai à metade da inicial, ou None."""
    c = result.conc[:, result.names.index(name)]
    k = np.flatnonzero(c <= c[0] / 2)
    if not c[0] or not len(k) or not k[0]:
        return None
    i = k[0]
    return float(np.interp(c[0] / 2, [c[i], c[i - 1]], [result.times[i], result.times[i - 1]]))


def from_mechanism(steps):
    """Etapas ``Elementary`` de um perfil mínimo–sela–mínimo com energias livres. Dois mínimos seguidos viram uma etapa sem barreira própria."""
    out, last, names = [], None, []
    for s in steps:
        t = _plain(s.label)
        names.append(t if t not in names else f"{t} ({len(names) + 1})")
    for k, s in enumerate(steps):
        if s.energy is None:
            raise ValueError(f"'{s.label}' não tem energia livre")
        if s.kind == "sela":
            continue
        if last is not None:
            between = [q.energy for q in steps[last + 1:k]]
            a, b = steps[last], s
            top = max([*between, a.energy, b.energy])
            out.append(Elementary(Counter([names[last]]), Counter([names[k]]), top - a.energy, b.energy - a.energy))
        last = k
    if not out:
        raise ValueError("o perfil precisa de ao menos dois mínimos")
    return out


def has_free_energies(net):
    """Se todos os mínimos e todas as selas ligadas a dois mínimos têm energia livre no arquivo."""
    every = [*net.nodes, *(e for e in net.edges if None not in (e.a, e.b))]
    return bool(every) and all(q.thermo.get("G") is not None for q in every)


def from_network(net):
    """Etapas de uma rede de rotas: cada aresta com energia liga dois nós. Usa as energias livres quando a rede as traz em todos os pontos.
    Retorna (etapas, nome dos reagentes)."""
    names, out = [], []
    energy = (lambda q: q.thermo["G"]) if has_free_energies(net) else (lambda q: q.energy)
    for n in net.nodes:
        t = _plain(n.label or n.id)
        names.append(t if t not in names else f"{t} ({n.id})")
    for e in net.edges:
        if None in (e.a, e.b) or e.status == "rejeitado" or e.a == e.b:
            continue
        i, j = sorted((e.a, e.b), key=lambda k: {"reagente": 0, "produto": 2}.get(net.nodes[k].role, 1))      # escrita do reagente para o produto
        a, b, t = energy(net.nodes[i]), energy(net.nodes[j]), energy(e)
        if None in (a, b, t):
            continue
        out.append(Elementary(Counter([names[i]]), Counter([names[j]]), max(t, a, b) - a, b - a, e.id))
    if not out:
        raise ValueError("a rede não tem etapas com energia")
    return out, [names[k] for k, n in enumerate(net.nodes) if n.role == "reagente"] or [names[0]]


def _plain(name):
    """Nome utilizável em uma equação."""
    t = re.sub(r"[;=#\n]|->|→|⇌|\s\+\s", " ", name).strip()
    return re.sub(r"^\d+", lambda m: "n" + m[0], t) or "espécie"


def write(steps, unit):
    """Texto das etapas, no formato que ``parse`` lê."""
    q = lambda c: " + ".join((f"{v} " if v > 1 else "") + n for n, v in c.items())
    return "\n".join(f"{q(s.left)} = {q(s.right)} ; {s.barrier * unit:.2f} ; {s.energy * unit:.2f}".replace(".", ",") for s in steps)


def settle(steps, start, temperature, fixed=(), cap=True):
    """Simulação com tempo final automático: aumenta até que nem mil vezes mais tempo mudasse a composição, ou até 10¹⁵ s. Um pré-equilíbrio não basta para parar."""
    end = 10 / max(float(eyring(s.barrier, temperature)) for s in steps)
    end = float(np.clip(end, 1e-12, 1e14))
    while True:
        r = simulate(steps, start, temperature, end, fixed, cap)
        k = np.searchsorted(r.times, end / 4)
        if end >= 1e15 or 1000 * np.abs(r.conc[-1] - r.conc[k]).max() < 2e-3 * r.conc.max() and np.abs(r.conc[-1] - r.conc[0]).max() > 1e-6 * r.conc.max():
            return r
        end *= 10
