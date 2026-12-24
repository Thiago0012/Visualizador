"""Sessão de edição: estados imutáveis, desfazer/refazer e operações estruturais. Nunca altera o arquivo original."""
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import elements as el
from ..core.bonding import perceive
from ..core.geometry import (fragment_side, kabsch, principal_axes, rotation, set_angle, set_dihedral, set_distance)
from ..core.model import Bond, Frame
from . import build


@dataclass(frozen=True)
class State:
    numbers: np.ndarray
    coords: np.ndarray
    bonds: tuple
    frozen: frozenset = frozenset()
    constraints: tuple = ()             # ((átomos…), valor) para distância, ângulo ou diedro
    cell: np.ndarray | None = None
    pbc: tuple = (False, False, False)
    charge: int = 0
    multiplicity: int = 1
    label: str = "Estrutura editada"
    info: dict = field(default_factory=dict)


class EditSession:
    LIMIT = 200

    def __init__(self, frame=None, bonds=None, charge=None, multiplicity=None):
        if frame is None:
            frame, bonds = Frame([], np.zeros((0, 3))), []
        if bonds is None:
            bonds = perceive(frame, charge=charge)
        z = frame.numbers.copy()
        self.state = State(z, frame.coords.copy(), tuple(bonds), cell=frame.cell, pbc=frame.pbc, charge=charge or 0,
                           multiplicity=multiplicity or 1 + (int(z.sum()) - (charge or 0)) % 2, label=frame.label or "Estrutura editada",
                           info={k: v for k, v in frame.info.items() if k not in ("resíduos", "secundária", "U", "U_calc")})
        self.undo_stack, self.redo_stack = [], []
        self.listeners, self._mergeable = [], False

    # Histórico ------------------------------------------------------------------------------------

    def commit(self, text, merge=False, **changes):
        """Aplica um novo estado. ``merge`` une passos contínuos (arrasto) em uma única entrada."""
        new = replace(self.state, **changes)
        if not np.isfinite(new.coords).all():
            raise ValueError("a operação produziria coordenadas inválidas")
        if not (merge and self._mergeable and self.undo_stack and self.undo_stack[-1][0] == text and not self.redo_stack):
            self.undo_stack.append((text, self.state))
            del self.undo_stack[:-self.LIMIT]
        self._mergeable = merge
        self.redo_stack.clear()
        self.state = new
        self._notify()

    def break_merge(self):
        """O próximo passo contínuo inicia uma nova entrada no histórico."""
        self._mergeable = False

    def _notify(self):
        for f in self.listeners:
            f()

    def undo(self):
        if self.undo_stack:
            text, old = self.undo_stack.pop()
            self.redo_stack.append((text, self.state))
            self.state = old
            self._notify()
            return text
        return None

    def redo(self):
        if self.redo_stack:
            text, new = self.redo_stack.pop()
            self.undo_stack.append((text, self.state))
            self.state = new
            self._notify()
            return text
        return None

    @property
    def frame(self):
        s = self.state
        return Frame(s.numbers, s.coords, s.cell, s.pbc, label=s.label, info=s.info)

    @property
    def bonds(self):
        return list(self.state.bonds)

    @property
    def spin_consistent(self):
        """A paridade de elétrons permite a multiplicidade indicada?"""
        n = int(self.state.numbers.sum()) - self.state.charge
        return n >= 0 and (n - (self.state.multiplicity - 1)) % 2 == 0 and self.state.multiplicity - 1 <= max(n, 0)

    # Átomos e ligações ----------------------------------------------------------------------------

    def add_atom(self, z, position, bond_to=None, order=1.0):
        s = self.state
        n = len(s.numbers)
        bonds = s.bonds
        if bond_to is not None:
            bonds += (Bond(bond_to, n, order, source="usuário"),)
        self.commit(f"Adicionar {el.SYMBOLS[z]}", numbers=np.append(s.numbers, z), coords=np.vstack([s.coords, position]), bonds=bonds)
        return n

    def grow(self, site, z, order=1.0):
        """Adiciona um átomo ligado a ``site`` na melhor posição livre; substitui o próprio átomo se for H terminal."""
        s = self.state
        near = [b.b if b.a == site else b.a for b in s.bonds if site in (b.a, b.b) and b.kind not in ("hbond", "contact")]
        if s.numbers[site] == 1 and len(near) == 1:
            return self.set_element([site], z)
        nb, _, geo = build._state(site, s.numbers, s.bonds)
        if len(nb) >= len(build.GEOMETRIES[geo][1]):
            geo = "octaédrica"
        d = build.free_directions(s.coords[site], [s.coords[j] for j in nb], s.coords, 1, geo)[0]
        return self.add_atom(z, s.coords[site] + d * build.bond_length(s.numbers[site], z, order), site, order)

    def delete(self, ids):
        ids = set(ids)
        if not ids:
            return
        s = self.state
        z, x, b = build.remove_atoms(s.numbers, s.coords, s.bonds, ids)
        keep = [i for i in range(len(s.numbers)) if i not in ids]
        new = {o: k for k, o in enumerate(keep)}
        self.commit(f"Remover {len(ids)} átomo(s)", numbers=z, coords=x, bonds=tuple(b), frozen=frozenset(new[i] for i in s.frozen if i in new),
                    constraints=tuple((tuple(new[i] for i in c), v) for c, v in s.constraints if all(i in new for i in c)))

    def set_element(self, ids, z):
        """Troca o elemento; átomos terminais têm a ligação reajustada ao novo par."""
        s = self.state
        num, x = s.numbers.copy(), s.coords.copy()
        for i in ids:
            num[i] = z
            nb = [(b.b if b.a == i else b.a, b.order) for b in s.bonds if i in (b.a, b.b) and b.kind not in ("hbond", "contact")]
            if len(nb) == 1:
                j, o = nb[0]
                d = x[i] - x[j]
                x[i] = x[j] + d / (np.linalg.norm(d) or 1) * build.bond_length(num[j], z, o)
        self.commit(f"Trocar por {el.SYMBOLS[z]}", numbers=num, coords=x)
        return ids[0]

    def set_bond(self, a, b, order=1.0, kind=None):
        """Cria ou altera uma ligação sem mover átomos."""
        if a == b:
            raise ValueError("uma ligação exige dois átomos diferentes")
        kind = kind or ("aromatic" if order == 1.5 else "covalent")
        rest = tuple(q for q in self.state.bonds if {q.a, q.b} != {a, b})
        self.commit("Definir ligação", bonds=rest + (Bond(min(a, b), max(a, b), order, kind, "usuário"),))

    def delete_bond(self, a, b):
        self.commit("Remover ligação", bonds=tuple(q for q in self.state.bonds if {q.a, q.b} != {a, b}))

    def reperceive(self):
        """Refaz as ligações pela geometria, preservando as definidas pelo usuário."""
        s = self.state
        user = {frozenset((b.a, b.b)): b for b in s.bonds if b.source == "usuário"}
        new = [b for b in perceive(self.frame, charge=s.charge) if frozenset((b.a, b.b)) not in user]
        self.commit("Recalcular ligações", bonds=tuple(new) + tuple(user.values()))

    def add_hydrogens(self, ids=None):
        s = self.state
        z, x, b, n = build.add_hydrogens(s.numbers, s.coords, s.bonds, ids)
        if n:
            self.commit(f"Adicionar {n} H", numbers=z, coords=x, bonds=tuple(b))
        return n

    def remove_hydrogens(self, ids=None):
        s = self.state
        h = [i for i in (range(len(s.numbers)) if ids is None else ids) if s.numbers[i] == 1]
        self.delete(h)
        return len(h)

    def attach_fragment(self, name, site):
        s = self.state
        n0 = len(s.numbers)
        z, x, b = build.attach(s.numbers, s.coords, s.bonds, name, site)
        replaced = len(z) - n0 != len(build.substituent(name)[0])
        if replaced:            # os índices posteriores ao H removido se deslocam em um
            def m(i):
                return i - (i > site)
            self.commit(f"Ligar {name}", numbers=z, coords=x, bonds=tuple(b), frozen=frozenset(m(i) for i in s.frozen if i != site),
                        constraints=tuple((tuple(m(i) for i in c), v) for c, v in s.constraints if site not in c))
        else:
            self.commit(f"Ligar {name}", numbers=z, coords=x, bonds=tuple(b))

    def insert(self, numbers, coords, bonds=(), text="Inserir fragmento", offset=None):
        """Insere átomos ao lado da estrutura atual (ou em ``offset``). Retorna os novos índices."""
        s = self.state
        x = np.array(coords, float).reshape(-1, 3)
        if offset is None and len(s.numbers):
            shift = s.coords[:, 0].max() - x[:, 0].min() + 3.0
            offset = np.array([shift, *(s.coords.mean(0) - x.mean(0))[1:]])
        if offset is not None:
            x = x + offset
        n = len(s.numbers)
        new = tuple(Bond(b.a + n, b.b + n, b.order, b.kind, "usuário", b.note) for b in bonds)
        self.commit(text, numbers=np.concatenate([s.numbers, numbers]).astype(np.int16), coords=np.vstack([s.coords, x]), bonds=s.bonds + new)
        return list(range(n, n + len(x)))

    def duplicate(self, ids):
        s, ids = self.state, sorted(ids)
        new = {o: k for k, o in enumerate(ids)}
        b = [Bond(new[q.a], new[q.b], q.order, q.kind, q.source) for q in s.bonds if q.a in new and q.b in new]
        return self.insert(s.numbers[ids], s.coords[ids], b, "Duplicar")

    # Geometria ------------------------------------------------------------------------------------

    def set_internal(self, ids, value, move_fragment=True, merge=False):
        """Define distância (Å), ângulo ou diedro (graus) movendo o lado do último átomo."""
        s = self.state
        *_, pivot, last = ids
        moving = fragment_side(s.bonds, len(s.numbers), pivot, last) if move_fragment else [last]
        if len(ids) == 4 and move_fragment:
            side = fragment_side(s.bonds, len(s.numbers), ids[1], ids[2])
            moving = None if side is None else [i for i in side if i != ids[2]]
            if side is not None and last not in moving:
                moving = [last]
        elif len(ids) == 3 and moving is None:
            moving = None
        if moving is None:
            raise ValueError("a coordenada pertence a um anel: mover só um lado o romperia. Use 'somente o átomo' ou uma otimização com restrição.")
        if any(i in moving for i in ids[:-1]):
            raise ValueError("os átomos de referência estão no fragmento que seria movido")
        fn = {2: set_distance, 3: set_angle, 4: set_dihedral}[len(ids)]
        name = {2: "Alterar distância", 3: "Alterar ângulo", 4: "Alterar diedro"}[len(ids)]
        self.commit(name, merge, coords=fn(s.coords, *ids, value, moving))

    def move(self, ids, delta, merge=False):
        x = self.state.coords.copy()
        x[list(ids)] += delta
        self.commit("Mover", merge, coords=x)

    def rotate(self, ids, axis, degrees, center=None, merge=False):
        x, ids = self.state.coords.copy(), list(ids)
        c = x[ids].mean(0) if center is None else np.asarray(center)
        x[ids] = (x[ids] - c) @ rotation(axis, degrees).T + c
        self.commit("Girar", merge, coords=x)

    def set_position(self, i, xyz):
        x = self.state.coords.copy()
        x[i] = xyz
        self.commit("Editar coordenada", coords=x)

    def set_coords(self, coords, text="Atualizar geometria", merge=False):
        x = np.asarray(coords, float)
        if x.shape != self.state.coords.shape:
            raise ValueError("número de átomos diferente")
        self.commit(text, merge, coords=x.copy())

    def mirror(self, axis=2):
        """Reflexão no plano que passa pelo centro geométrico, perpendicular ao eixo: gera o enantiômero."""
        x = self.state.coords.copy()
        c = x[:, axis].mean()
        x[:, axis] = 2 * c - x[:, axis]
        self.commit("Espelhar", coords=x)

    def align_axes(self):
        """Centro de massa na origem e eixos principais de inércia em x, y, z."""
        s = self.state
        com, _, ax = principal_axes(s.coords, np.maximum(el.MASSES[s.numbers], 1e-6))
        self.commit("Alinhar aos eixos principais", coords=(s.coords - com) @ ax.T)

    def center(self):
        self.commit("Centralizar", coords=self.state.coords - self.state.coords.mean(0))

    def superpose(self, reference, atoms=None):
        s = self.state
        sel = list(range(len(s.numbers))) if atoms is None else list(atoms)
        r, t, d = kabsch(s.coords[sel], np.asarray(reference)[sel])
        self.commit("Sobrepor", coords=s.coords @ r.T + t)
        return d

    # Restrições -----------------------------------------------------------------------------------

    def freeze(self, ids, on=True):
        f = self.state.frozen | set(ids) if on else self.state.frozen - set(ids)
        self.commit("Congelar átomos" if on else "Liberar átomos", frozen=frozenset(f))

    def constrain(self, ids, value):
        if len(ids) not in (2, 3, 4) or len(set(ids)) != len(ids):
            raise ValueError("uma restrição usa 2, 3 ou 4 átomos distintos")
        rest = tuple(c for c in self.state.constraints if c[0] not in (tuple(ids), tuple(ids)[::-1]))
        self.commit("Adicionar restrição", constraints=rest + ((tuple(ids), float(value)),))

    def remove_constraint(self, k):
        c = list(self.state.constraints)
        del c[k]
        self.commit("Remover restrição", constraints=tuple(c))

    def set_charge(self, charge, multiplicity):
        self.commit("Carga e multiplicidade", charge=int(charge), multiplicity=int(multiplicity))


# Coordenadas internas -------------------------------------------------------------------------------

def zmatrix_references(frame, bonds):
    """Referências [(ligação, ângulo, diedro)] de cada átomo, escolhidas pela conectividade. Índices de base 0."""
    from ..core.geometry import angle
    n, x = len(frame.numbers), frame.coords
    adj = [set() for _ in range(n)]
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            adj[b.a].add(b.b)
            adj[b.b].add(b.a)
    rows = []
    for i in range(n):
        refs = []
        if i:
            c = [j for j in adj[i] if j < i] or [int(np.argmin(np.linalg.norm(x[:i] - x[i], axis=1)))]
            refs.append(c[0])
        while len(refs) < min(i, 3):
            pool = [j for j in adj[refs[-1]] if j < i and j not in refs]
            rest = [j for j in range(i) if j not in refs]
            pool += sorted((j for j in rest if j not in pool), key=lambda j: np.linalg.norm(x[j] - x[refs[-1]]))
            # Referências colineares tornam o diedro indefinido.
            good = [j for j in pool if len(refs) != 2 or 3 < angle(x[refs[0]], x[refs[1]], x[j]) < 177]
            refs.append((good or pool)[0])
        rows.append(tuple(refs))
    return rows


def zmatrix(frame, bonds, references=None):
    """Matriz Z [(símbolo, (ref, valor)…)]. Índices de base 1. ``references``: como em ``zmatrix_references``."""
    from ..core.geometry import angle, dihedral, distance
    x, rows = frame.coords, []
    for i, refs in enumerate(references or zmatrix_references(frame, bonds)):
        vals = []
        if refs:
            vals.append((refs[0] + 1, distance(x[i], x[refs[0]])))
        if len(refs) > 1:
            vals.append((refs[1] + 1, angle(x[i], x[refs[0]], x[refs[1]])))
        if len(refs) > 2:
            vals.append((refs[2] + 1, dihedral(x[i], x[refs[0]], x[refs[1]], x[refs[2]])))
        rows.append((el.SYMBOLS[frame.numbers[i]], vals))
    return rows


def zmatrix_text(rows, digits=6):
    return "\n".join(f"{s:<3s}" + "".join(f" {r:4d} {v:{digits + 6}.{digits}f}" for r, v in vals) for s, vals in rows)


def rebuild(rows, coords, keep=None):
    """Coordenadas da matriz Z ``rows``, sobrepostas às atuais pelos átomos ``keep`` (padrão: todos)."""
    from ..core.geometry import kabsch
    z, x = from_zmatrix(zmatrix_text(rows, 12))
    ids = list(range(len(x))) if keep is None or len(keep) < 3 else list(keep)
    r, t, _ = kabsch(x[ids], coords[ids])
    return z, x @ r.T + t


def from_zmatrix(text):
    """Converte uma matriz Z com valores numéricos em (números, coordenadas)."""
    z, x = [], []
    for k, ln in enumerate((t for t in text.splitlines() if t.strip()), 1):
        f = ln.replace(",", " ").split()
        z.append(el.atomic_number(f[0]))
        n = len(z) - 1
        want = min(n, 3)
        try:
            pairs = [(int(f[1 + 2 * q]) - 1, float(f[2 + 2 * q])) for q in range(want)]
        except (IndexError, ValueError) as exc:
            raise ValueError(f"linha {k} da matriz Z incompleta") from exc
        if any(not 0 <= r < n for r, _ in pairs) or len({r for r, _ in pairs}) != want:
            raise ValueError(f"linha {k}: referência inválida")
        if n == 0:
            x.append(np.zeros(3))
        elif n == 1:
            x.append(np.array([0, 0, pairs[0][1]]))
        else:
            a, b = x[pairs[0][0]], x[pairs[1][0]]
            r, t = pairs[0][1], np.radians(pairs[1][1])
            u = (b - a) / np.linalg.norm(b - a)
            if n == 2:
                w, phi = np.array([1.0, 0, 0]), 0.0
                v = w - (w @ u) * u
            else:
                v = x[pairs[2][0]] - b
                phi = np.radians(pairs[2][1])
                v = v - (v @ u) * u
            m = np.linalg.norm(v)
            if m < 1e-8:
                raise ValueError(f"linha {k}: referências colineares, o diedro é indefinido")
            v /= m
            w = np.cross(v, u)
            x.append(a + r * (np.cos(t) * u + np.sin(t) * (np.cos(phi) * v + np.sin(phi) * w)))
    return np.array(z), np.array(x).reshape(-1, 3)


def parse_coordinates(text):
    """Texto colado: linhas 'símbolo x y z' (cabeçalho XYZ opcional)."""
    L = [t for t in text.splitlines() if t.strip()]
    if L and L[0].strip().isdigit():
        L = text.strip("\n").splitlines()[2:]
    z, x = [], []
    for k, ln in enumerate(L, 1):
        f = ln.replace(",", ".").split()
        if len(f) < 4:
            raise ValueError(f"linha {k}: esperado 'símbolo x y z'")
        z.append(el.atomic_number(f[0]))
        x.append([float(v) for v in f[1:4]])
    if not z:
        raise ValueError("nenhuma coordenada")
    return np.array(z), np.array(x)
