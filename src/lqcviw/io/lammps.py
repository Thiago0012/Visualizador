"""Dump de texto do LAMMPS e a correspondência entre tipos e elementos.

Um dump comum traz só o tipo de cada átomo (``id type x y z``). O elemento vem, nesta ordem, da coluna ``element``, da coluna
``mass``, da escolha do usuário, ou do arquivo de dados e do script de entrada que estão na mesma pasta. Sem nada disso a leitura
para e pergunta (``NeedsElements``): nenhum elemento é suposto.
"""
import re
from itertools import islice
from pathlib import Path

import numpy as np

from ..core.elements import MASSES, SYMBOLS, atomic_number
from ..core.model import Frame, ReadError

MAX_BYTES = 1_500_000_000       # memória das coordenadas; acima disso os quadros são lidos com salto
NEAR = (".data", ".lmp", ".lammps", ".in", ".inp", ".dat", ".txt", ".input")
SECTIONS = {"Atoms", "Velocities", "Bonds", "Angles", "Dihedrals", "Impropers", "Pair", "PairIJ", "Bond"}
_COORDS = ((("xu", "yu", "zu"), False), (("x", "y", "z"), False), (("xsu", "ysu", "zsu"), True), (("xs", "ys", "zs"), True))


class NeedsElements(ReadError):
    """O dump só tem tipos numéricos. ``found`` guarda o que se descobriu na pasta: {tipo: símbolo}."""

    def __init__(self, path, types, found=None):
        super().__init__("o dump do LAMMPS traz só o número do tipo de cada átomo. Indique o elemento de cada tipo, ou deixe na mesma pasta o arquivo de dados "
                         "(com a seção Masses) ou o script de entrada")
        self.path, self.types, self.found = Path(path), list(types), dict(found or {})


def by_mass(m):
    """Número atômico da massa ``m`` (u); 0 se nenhum elemento tem essa massa, como em partículas de grão grosso."""
    if m < 0.5 or 14.02 < m < 14.035:       # sem massa real; ou CH₂ de átomo unido, que não é nitrogênio (14,007)
        return 0
    z = int(np.abs(MASSES[1:] - m).argmin()) + 1
    return z if abs(MASSES[z] - m) <= max(0.3, 0.005 * m) or z == 1 and m < 3.1 else 0


def pack(mapping):
    """Escolha do usuário como texto, para guardar nas preferências."""
    return "tipos:" + ",".join(f"{t}={s}" for t, s in sorted(mapping.items()))


def unpack(text):
    return {int(t): s for t, s in (q.split("=") for q in str(text)[6:].split(",") if "=" in q)}


def is_choice(text):
    return str(text or "").startswith("tipos:")


def _symbol(text):
    """Símbolo no começo de um rótulo (``Si``, ``O2-``), ou None."""
    m = re.match(r"([A-Z][a-z]?)(?![a-z])", text)
    return m.group(1) if m and m.group(1) in SYMBOLS[1:] else None


def _logical(path):
    """Linhas do arquivo sem comentários, com as continuações (``&``) unidas; para na seção de átomos de um arquivo de dados."""
    held = ""
    with open(path, encoding="utf-8", errors="replace") as st:
        for ln in islice(st, 20000):
            t = ln.split("#")[0].strip()
            if t.split(" ")[0] in SECTIONS:
                return
            if t.endswith("&"):
                held += t[:-1] + " "
                continue
            yield (held + t).split()
            held = ""


def types_of(path):
    """{tipo: número atômico} escrito num arquivo de dados ou num script do LAMMPS. As massas valem mais que os nomes do potencial."""
    mass, names, section = {}, {}, False
    for w in _logical(path):
        if not w:
            continue
        if w == ["Masses"]:
            section = True
        elif section and len(w) == 2 and w[0].isdigit():
            mass[int(w[0])] = float(w[1])
        else:
            section = False
            try:
                if w[0] == "mass" and len(w) == 3 and w[1].isdigit():
                    mass[int(w[1])] = float(w[2])
                elif w[0] == "pair_coeff" and w[1:3] == ["*", "*"]:
                    tail = []
                    for t in reversed(w[3:]):
                        s = _symbol(t) if re.fullmatch(r"[A-Z][a-z]?[\d+-]*", t) else None
                        if s is None and t != "NULL":
                            break
                        tail.insert(0, s)
                    if any(tail) and not names:
                        names = {k: s for k, s in enumerate(tail, 1) if s}
                elif w[0] == "dump_modify" and "element" in w:
                    tail = []
                    for t in w[w.index("element") + 1:]:
                        if _symbol(t) != t:
                            break
                        tail.append(t)
                    if tail:
                        names = dict(enumerate(tail, 1))
            except (ValueError, IndexError):      # comando com variáveis: não informa nada
                continue
    out = {t: atomic_number(s) for t, s in names.items()}
    out.update({t: by_mass(m) for t, m in mass.items() if by_mass(m) or t not in out})
    return out


def _nearby(path, types):
    """(correspondência completa ou None, melhor resposta parcial, arquivo) dos vizinhos do dump. Arquivos em desacordo não valem."""
    path = Path(path)

    def candidate(p):
        return p != path and p.is_file() and (p.suffix.lower() in NEAR or p.name.lower().startswith(("in.", "data."))) and p.stat().st_size < 1_000_000_000
    try:
        near = sorted((p for p in islice(path.parent.iterdir(), 3000) if candidate(p)), key=lambda p: (p.stem != path.stem, p.name))[:40]
    except OSError:
        near = []
    full, partial = [], {}
    for p in near:
        try:
            m = types_of(p)
        except OSError:
            continue
        if m and all(t in m for t in types):
            full.append(({t: m[t] for t in types}, p))
            if p.stem == path.stem:
                break
        elif len(m) > len(partial):
            partial = m
    if full and (full[-1][1].stem == path.stem or all(m == full[0][0] for m, _ in full)):
        return full[-1][0], {}, full[-1][1]
    return None, full[0][0] if full else partial, None


def _cell(rows):
    if len(rows[0]) == 4:
        r = np.array(rows)
        return r[:, :3], r[:, 3]
    xy, xz, yz = (rows[0][2], rows[1][2], rows[2][2]) if len(rows[0]) == 3 else (0.0, 0.0, 0.0)
    lo = np.array([r[0] for r in rows])
    hi = np.array([r[1] for r in rows])
    lo[0] -= min(0, xy, xz, xy + xz)
    hi[0] -= max(0, xy, xz, xy + xz)
    lo[1] -= min(0, yz)
    hi[1] -= max(0, yz)
    d = hi - lo
    return np.array([[d[0], 0, 0], [xy, d[1], 0], [xz, yz, d[2]]]), lo


class _Table:
    """Linhas de um quadro. As colunas de texto ficam separadas para que os números sejam convertidos de uma vez."""

    def __init__(self, lines, cols):
        self.cols, self.n = cols, len(lines)
        text = b"".join(lines).decode("ascii", "replace")
        self.words = None
        try:
            self.data = np.array(text.split(), float).reshape(self.n, len(cols)) if not {"element", "typelabel"} & set(cols) else None
        except ValueError:
            self.data = None
        if self.data is None:
            self.words = text.split()
            if len(self.words) != self.n * len(cols):
                raise ValueError("linhas do dump com número de colunas diferente do cabeçalho")
        self.order = slice(None)
        if "id" in cols:
            self.ids = self["id"].astype(np.int64)
            self.order = np.argsort(self.ids, kind="stable")
            self.ids = self.ids[self.order]

    def has(self, *names):
        return all(k in self.cols for k in names)

    def __getitem__(self, name):
        k = self.cols.index(name)
        v = self.data[:, k] if self.data is not None else np.array(self.words[k::len(self.cols)], float)
        return v[self.order]

    def label(self, name):
        return np.array(self.words[self.cols.index(name)::len(self.cols)])[self.order]

    def matrix(self, names):
        return np.stack([self[k] for k in names], 1)


class _Elements:
    """Decide os números atômicos de um quadro e lembra a decisão para os seguintes."""

    def __init__(self, path, choice):
        self.path, self.choice, self.map, self.source = path, choice, {}, ""
        self.only_carbon, self.whole = True, None

    def __call__(self, t):
        if t.has("element") and not str(t.words[t.cols.index("element")]).isdigit():
            names, back = np.unique(t.label("element"), return_inverse=True)
            z = np.array([atomic_number(s) for s in names])[back]
            self.only_carbon &= t.has("type") and names.tolist() == ["C"] and len(np.unique(t["type"])) > 1
            return z
        self.only_carbon = False
        if t.has("mass"):
            m, back = np.unique(t["mass"], return_inverse=True)
            z = np.array([by_mass(v) for v in m])[back]
            if z.any():
                self.source = "massas do dump"
                return z
        if t.has("typelabel"):
            from .dynamics import element
            names, back = np.unique(t.label("typelabel"), return_inverse=True)
            self.source = "elementos dos rótulos de tipo"
            return np.array([element(s) for s in names])[back]
        if not t.has("type"):
            if self.whole is None or len(self.whole) != t.n:
                self._structure(t.n)
            return self.whole
        kinds, back = np.unique(t["type"].astype(int), return_inverse=True)
        if any(k not in self.map for k in kinds.tolist()):
            self._find(sorted(set(kinds.tolist()) | set(self.map)))
        return np.array([self.map[k] for k in kinds.tolist()])[back]

    def _structure(self, n):
        """Sem coluna de tipo, só uma estrutura com os mesmos átomos, na ordem do id, diz os elementos."""
        from .trajectory import NeedsTopology, find_topology, topology
        if self.choice and not is_choice(self.choice):
            where, (z, _) = Path(self.choice), topology(self.choice)
            if len(z) != n:
                raise ReadError(f"a estrutura {where.name} tem {len(z)} átomos e o dump tem {n}")
        else:
            got = find_topology(self.path, n)
            if got is None:
                raise NeedsTopology(self.path, n, "O dump do LAMMPS não tem as colunas type, element nem mass.")
            where, z, _ = got
        self.whole, self.source = np.asarray(z), f"elementos de {where.name}"

    def _find(self, types):
        found = {}
        if is_choice(self.choice):
            got = {t: atomic_number(s) for t, s in unpack(self.choice).items()}
            if all(t in got for t in types):
                self.map, self.source = got, "elementos indicados por você"
                return
            found = got
        else:
            got, found, where = _nearby(self.path, types)
            if got is not None:
                self.map, self.source = got, f"elementos de {where.name}"
                return
        raise NeedsElements(self.path, types, {t: SYMBOLS[z] for t, z in found.items() if z})


def read(path, progress, choice=None):
    """Dump custom de texto, com um ou mais quadros."""
    from .structures import _doc
    path = Path(path)
    size, frames = max(1, path.stat().st_size), []
    units, truncated, moving = None, False, False
    element = _Elements(path, choice)
    step_by, seen, ids = 1, 0, None
    with open(path, "rb") as st:        # binário: a posição no arquivo mede o andamento
        line, info = 0, {}

        def rd():
            nonlocal line
            line += 1
            return st.readline().decode("ascii", "replace")
        while True:
            ln = rd()
            if not ln:
                break
            if ln.startswith("ITEM: UNITS"):
                units = rd().strip()
                continue
            if ln.startswith("ITEM: TIME") and not ln.startswith("ITEM: TIMESTEP"):
                info = {"tempo": float(rd())}
                continue
            if not ln.startswith("ITEM: TIMESTEP"):
                continue
            try:
                step, start = int(rd()), line
                rd()
                n = int(rd())
                head = rd().split()
                rows = [[float(v) for v in rd().split()] for _ in range(3)]
            except ValueError:
                truncated = True
                break
            if any(len(r) < 2 for r in rows):
                truncated = True
                break
            cols = rd().split()[2:]
            line += n
            seen += 1
            if (seen - 1) % step_by:
                last = sum(1 for _ in islice(st, n))
                truncated = last < n
                info = {}
                progress(st.tell() / size)
                continue
            body = list(islice(st, n))
            if len(body) < n or n and (len(body[-1].split()) != len(cols) or not body[-1].endswith(b"\n") and st.read(1)):
                truncated = True
                break
            keys, scaled = next(((k, s) for k, s in _COORDS if set(k) <= set(cols)), (None, None))
            if keys is None:
                raise ReadError("o dump do LAMMPS não tem as posições dos átomos (colunas x y z, xs ys zs ou xu yu zu)")
            cell, org = _cell(rows)
            t = _Table(body, cols)
            del body
            z = element(t)
            x = t.matrix(keys)
            x = x @ cell if scaled else x - org
            unwrapped = "u" in keys[0]
            if not unwrapped and t.has("ix", "iy", "iz"):
                x, unwrapped = x + t.matrix(("ix", "iy", "iz")) @ cell, True
            if "id" in cols:
                moving |= ids is not None and not np.array_equal(ids, t.ids)
                ids = t.ids
            f = Frame(z, x, cell, tuple(k == "pp" for k in head[-3:]), label=f"Passo {step}", line=start)
            if t.has("vx", "vy", "vz") and units in ("real", "metal"):
                f.velocities = t.matrix(("vx", "vy", "vz")) * (1000 if units == "real" else 1)
            if "tempo" in info and units in ("real", "metal"):
                info["tempo_ps"] = info["tempo"] / (1000 if units == "real" else 1)
            f.info.update(info, passo=step, desembrulhada=unwrapped)
            info = {}
            frames.append(f)
            here = st.tell()
            if len(frames) == 1 and here:
                total = size / here
                step_by = max(1, int(np.ceil(total * n * (48 if f.velocities is not None else 24) / MAX_BYTES)))
            progress(here / size)
    if not frames:
        raise ReadError("dump LAMMPS sem quadros completos")
    doc = _doc(path, "Dump LAMMPS" + (f", {element.source}" if element.source else ""), frames, "LAMMPS")
    c = doc.calculations[0]
    if c.path is not None:
        t = [f.info.get("tempo_ps") for f in frames]
        c.path.x = np.array(t if None not in t else [f.info["passo"] for f in frames], float)
        c.path.x_label = "Tempo (ps)" if None not in t else "Passo"
    if truncated:
        doc.warnings.append("O último quadro do dump está incompleto e foi ignorado.")
    if step_by > 1:
        doc.warnings.append(f"Trajetória grande: foi lido 1 quadro a cada {step_by} ({len(frames)} de {seen}) para caber na memória.")
    if element.only_carbon:
        doc.warnings.append("O dump tem mais de um tipo de átomo e todos aparecem como carbono, que é o padrão do LAMMPS sem dump_modify element. Confira os elementos.")
    if moving:
        doc.warnings.append("Os átomos gravados mudam de um quadro para outro: comparações entre quadros não valem.")
    return doc
