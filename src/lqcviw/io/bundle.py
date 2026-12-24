"""Conjunto: vários arquivos e pastas de um mesmo cálculo lidos como um documento só.

Cada arquivo passa pelo leitor de sempre. Depois, os resultados são ligados pelo que têm em comum: átomos, geometria, energia, carga e
nível de teoria. O nome do arquivo só serve para reconhecer séries numeradas (as imagens de um NEB em pastas 00, 01, 02…). O que não
combina fica de fora ou em uma entrada própria, e a lista ``Bundle.parts`` diz o destino de cada arquivo. Os originais não são alterados.
"""
import copy
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.geometry import kabsch
from ..core.model import OK, UNKNOWN, Calculation, Cancelled, Document, Path_, Property, ReadError, display_name
from . import companion

log = logging.getLogger("lqcviw")
SCHEMA, SUFFIX = "lqcviw-conjunto-1", ".lqcconj"
USED, SAME, APART, UNREAD = "usado", "repetido", "à parte", "não lido"
MAX_FILES, MAX_BYTES, MAX_TOTAL, DEPTH = 400, 400_000_000, 1_500_000_000, 4
SKIP = {"node_modules", "__pycache__", "site-packages"}
E_TOL = 2e-5        # Eh: as tabelas de caminho do ORCA trazem 5 ou 6 casas
X_TOL = 2e-3        # Å: a mesma geometria, com o arredondamento dos arquivos

_AUX = {"charges": "cargas do xTB, já lidas com a saída", "wbo": "ordens de ligação do xTB, já lidas com a saída", "hessian": "Hessiana do xTB; os modos vêm do g98.out ou da saída",
        "vibspectrum": "espectro do xTB; os modos vêm do g98.out ou da saída", "INCAR": "parâmetros do VASP", "KPOINTS": "pontos k do VASP", "POTCAR": "pseudopotenciais do VASP",
        "WAVECAR": "binário interno do VASP", "CHG": "densidade de baixa resolução do VASP", "xtbrestart": "reinício do xTB", "calc.json": "pedido de cálculo do LQCViw"}
_AUX_EXT = {".gbw": "binário do ORCA", ".chk": "binário do Gaussian", ".tmp": "temporário", ".densities": "binário do ORCA", ".engrad": "gradiente do ORCA", ".opt": "reinício da otimização do ORCA", ".interp": "curva interpolada do NEB do ORCA; as energias das imagens vêm da saída",
            ".txt": "texto sem formato de química reconhecido", ".sh": "script", ".py": "script", ".png": "imagem", ".pdf": "documento", ".err": "mensagens do sistema"}
_TRY = {".out", ".log", ".output", ".gen", ".cell", ".castep", ".res", ".xsd", ".cfg"}


@dataclass(eq=False)
class Part:
    """Um arquivo do conjunto e o que foi feito dele."""
    path: Path
    doc: Document | None = None
    state: str = UNREAD
    kind: str = ""              # programa ou formato
    roles: list = field(default_factory=list)
    why: str = ""

    @property
    def name(self):
        """Nome com a pasta, quando ele sozinho não distingue o arquivo de outros."""
        return display_name(self.path)

    @property
    def text(self):
        return "; ".join(dict.fromkeys(self.roles)) if self.state in (USED, SAME) and self.roles else self.why

    def use(self, role):
        self.state = USED
        self.roles.append(role)

    def repeat(self, role):
        if self.state != USED:
            self.state = SAME
            self.roles.append(role)


@dataclass(eq=False)
class Bundle:
    name: str
    roots: list
    excluded: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    origins: dict = field(default_factory=dict)         # id(cálculo) → documento do arquivo principal dele

    def files(self):
        return [p.path for p in self.parts]


@dataclass(eq=False)
class _Unit:
    """Um cálculo em montagem e os arquivos de onde veio."""
    c: Calculation
    part: Part
    parts: list = field(default_factory=list)
    title: str = ""

    def __post_init__(self):
        self.parts = [self.part]

    @property
    def frame(self):
        return self.c.frames[-1] if self.c.frames else self.c.modes.frame if self.c.modes is not None else self.c.path.frames[-1] if self.c.path is not None and self.c.path.frames else None

    @property
    def output(self):
        d = self.part.doc
        return self.c.energy is not None and (self.c.method is not None or d.format.startswith(("Saída", "Resultado", "vasprun", "OUTCAR")))


# Arquivos ----------------------------------------------------------------------------------------------

def collect(roots, excluded=()):
    """Arquivos dos caminhos dados, com as pastas abertas, sem repetir. Devolve (arquivos, quantos ficaram além do limite)."""
    out, more, seen, drop = [], 0, set(), {str(Path(p)) for p in excluded}

    def add(p):
        nonlocal more
        key = os.path.realpath(p)
        if key in seen or str(p) in drop or p.suffix.lower() in (SUFFIX, ".lqcproj"):
            return
        seen.add(key)
        if len(out) < MAX_FILES:
            out.append(p)
        else:
            more += 1
    for r in map(Path, roots):
        if not r.is_dir():
            if r.is_file():
                add(r)
            continue
        for base, dirs, names in os.walk(r):
            dirs[:] = sorted((d for d in dirs if not d.startswith(".") and d not in SKIP and len(Path(base).relative_to(r).parts) < DEPTH), key=_natural)
            for n in sorted(names, key=_natural):
                if not n.startswith(".") and (Path(base) / n).is_file():
                    add(Path(base) / n)
    return out, more


def _natural(text):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", str(text)) if t]


def suggest(roots):
    """Nome para o conjunto: a pasta, ou o começo comum dos nomes."""
    roots = [Path(r).absolute() for r in roots]
    if not roots:
        return "Conjunto"
    if len(roots) == 1:
        return roots[0].name if roots[0].is_dir() else roots[0].stem
    common = os.path.commonprefix([r.name if r.is_dir() else r.stem for r in roots]).rstrip("_-. ")
    return common if len(common) >= 3 else roots[0].parent.name or "Conjunto"


def read_parts(files, progress=None, cancelled=None, cache=None):
    """Lê cada arquivo. ``cache``: {(caminho, tamanho, data): Part}, para não reler ao acrescentar arquivos."""
    from .trajectory import TOPOLOGIES, NeedsTopology
    out, total, wait = [], 0, []
    cache = {} if cache is None else cache
    turbomole = {p.parent for p in files if p.name == "control"}
    for k, p in enumerate(files):
        if cancelled is not None and cancelled():
            raise Cancelled("leitura cancelada")
        if progress is not None:
            progress(k / len(files))
        try:
            st = p.stat()
        except OSError as exc:
            out.append(Part(p, why=f"não foi possível ler: {exc.strerror}"))
            continue
        key = (str(p), st.st_size, st.st_mtime_ns)
        old = cache.get(key)
        if old is not None:
            out.append(Part(p, old.doc, kind=old.kind, why=old.why))
            total += st.st_size
            continue
        q = Part(p)
        out.append(q)
        total += st.st_size
        if not st.st_size:
            q.why = "arquivo vazio"
        elif st.st_size > MAX_BYTES or total > MAX_TOTAL:
            q.why = "grande demais para o conjunto; abra-o à parte"
        else:
            try:
                _read(q, turbomole, cancelled)
            except NeedsTopology as exc:
                q.why = str(exc)
                wait.append(q)
                continue            # o cálculo pode ganhar a estrutura depois
        cache[key] = q
    for q in wait:
        from .registry import load
        for t in files:
            if t != q.path and t.suffix.lower() in TOPOLOGIES:
                try:
                    q.doc = load(q.path, None, cancelled, t)
                    q.kind, q.why = q.doc.program or q.doc.format, ""
                    break
                except Cancelled:
                    raise
                except Exception:       # outra molécula, ou estrutura que não serve: tenta a seguinte
                    continue
    return out


def _read(q, turbomole, cancelled):
    from . import registry
    from .trajectory import NeedsTopology
    p, ext = q.path, q.path.suffix.lower()
    try:
        fmt = None if p.name in _AUX else registry.detect(p) if ext not in registry._PACKED else True
        if fmt is None and (p.name in _AUX or ext not in _TRY):
            q.why = _AUX.get(p.name) or _AUX_EXT.get(ext) or "formato não reconhecido"
            q.why = "auxiliar: " + q.why if p.name in _AUX or ext in _AUX_EXT else q.why
            return
        if fmt is not None and fmt is not True:
            q.kind = fmt.title
            if fmt.key == "turbomole" and p.name != "control" and p.parent in turbomole:
                q.why = "faz parte do cálculo do Turbomole, lido pelo arquivo control"
                return
        q.doc = registry.load(p, None, cancelled)
        q.kind = f"{q.doc.program} · {q.doc.format}" if q.doc.program and q.doc.program not in q.doc.format else q.doc.format
    except (Cancelled, NeedsTopology):
        raise
    except (ReadError, OSError, ValueError) as exc:
        q.why = str(exc)
    except Exception as exc:        # um arquivo ruim não impede os outros
        log.exception("Conjunto: %s", p)
        q.why = f"não foi possível ler ({type(exc).__name__})"


# Comparações --------------------------------------------------------------------------------------------

def _method(c):
    m = re.sub(r"[\s_()*-]", "", (c.method or "").lower())
    m = re.sub(r"^(r|u|ro)(?=hf|ks|b3|b97|pbe|bp|bl|m0|m1|wb|cam|tpss|mp2|cc)", "", m)
    return "" if m in ("dft", "ks", "scf", "xc") else m.replace("ωb", "wb")


def _basis(c):
    b = re.sub(r"[\s_-]", "", (c.basis or "").lower())
    return b.replace("(d,p)", "**").replace("(d)", "*")


def same_level(a, b):
    """Nível de teoria compatível. O que um dos arquivos não informa não conta contra."""
    pairs = [(_method(a), _method(b)), (_basis(a), _basis(b))]
    if any(p and q and p != q for p, q in pairs):
        return False
    known = all(_method(c) for c in (a, b))
    return not known or (a.solvation or "").lower().replace(" ", "") == (b.solvation or "").lower().replace(" ", "")


def _same_charge(a, b):
    return all(None in (p, q) or p == q for p, q in ((a.charge, b.charge), (a.multiplicity, b.multiplicity)))


def distance(f, g):
    """RMSD (Å) entre duas geometrias dos mesmos átomos na mesma ordem, sem depender da orientação; infinito quando não se comparam."""
    if f is None or g is None or len(f.numbers) != len(g.numbers) or (f.numbers != g.numbers).any() or (f.cell is None) != (g.cell is None):
        return np.inf
    if f.cell is not None:
        if np.abs(f.cell - g.cell).max() > 5e-3:
            return np.inf
        d = (f.coords - g.coords) @ np.linalg.inv(f.cell)
        return float(np.sqrt((((d - np.round(d)) @ f.cell) ** 2).sum(1).mean()))
    if len(f.numbers) == 1:
        return 0.0
    # Distâncias ao centro primeiro: descarta a maioria dos pares sem a sobreposição.
    r, s = (np.linalg.norm(q.coords - q.coords.mean(0), axis=1) for q in (f, g))
    low = float(np.sqrt(((r - s) ** 2).mean()))
    return low if low > 0.2 else kabsch(f.coords, g.coords)[2]


def _aligned(f, g):
    return f.coords.shape == g.coords.shape and bool(np.abs(f.coords - g.coords).max() < X_TOL)


def _track(c):
    """(quadros, energias com NaN) de um cálculo com várias geometrias."""
    fr = c.path.frames if c.path is not None and c.path.frames else c.frames
    if c.path is not None and c.path.energies is not None and len(c.path.energies) == max(len(fr), len(c.path.energies)):
        return fr, np.asarray(c.path.energies, float)
    return fr, np.array([np.nan if f.energy is None else f.energy for f in fr])


def _inside(small, big):
    """Se todos os pontos de ``small`` estão em ``big``, na mesma ordem ou na inversa."""
    (f, e), (g, h) = _track(small), _track(big)
    if not 2 <= len(e) <= len(h) or not f and not np.isfinite(e).all() or len(h) > 20000:
        return False

    def fits(order):
        k = 0
        for i in order:
            while k < len(h):
                known = np.isfinite(e[i]) and np.isfinite(h[k])
                near = not known or abs(e[i] - h[k]) <= E_TOL
                if near and (not f or not g or distance(f[i], g[k]) < 5e-3) and (known or f and g):
                    break
                k += 1
            else:
                return False
            k += 1
        return True
    return fits(range(len(e))) or fits(range(len(e) - 1, -1, -1))


# Montagem -----------------------------------------------------------------------------------------------

PATHS = ("irc", "neb", "scan")


def _copy(c, path):
    """Cópia rasa que pode ser completada sem alterar o documento lido, com o arquivo de origem anotado."""
    c = copy.copy(c)
    c.frames, c.warnings = list(c.frames), list(c.warnings)
    c.props = {k: _stamped(p, path) for k, p in c.props.items()}
    c.charges, c.spins, c.bond_orders = dict(c.charges), dict(c.spins), dict(c.bond_orders)
    if c.path is not None:
        c.path = copy.copy(c.path)
        c.path.frames = list(c.path.frames)
    for k in ("modes", "orbitals", "transitions"):
        if getattr(c, k) is not None:
            setattr(c, k, _stamped(getattr(c, k), path))
    if c.transitions is not None and c.transitions.soc is not None:
        c.transitions.soc = _stamped(c.transitions.soc, path)
    return c


def _stamped(p, path):
    p = copy.copy(p)
    p.file = path
    return p


def _rank(u):
    """Ordem em que os cálculos são consolidados: o mais completo recebe os demais."""
    c = u.c
    if c.network is not None:
        return 0
    if c.path is not None and c.path.kind in PATHS:
        return 1
    if c.path is not None and u.output:
        return 2
    if u.output:
        return 3
    if c.path is not None:
        return 4
    return 5 if c.modes is not None else 6 if c.wavefunction is not None or c.volume is not None or c.orbitals is not None else 7 if c.energy is not None else 8


def _input(u):
    return u.part.doc.format.startswith("Entrada") or u.c.kind == "entrada"


def assemble(name, roots, parts, excluded=(), missing=()):
    """Documento único com o que os arquivos lidos têm em comum."""
    b = Bundle(name, [Path(r) for r in roots], [Path(p) for p in excluded], parts, list(missing))
    units = [_Unit(_copy(c, p.doc.path), p) for p in parts if p.doc is not None for c in p.doc.calculations]
    for u in [u for u in units if u.frame is None and u.c.path is None]:        # rótulos sem geometria: nada a ligar
        units.remove(u)
        u.part.why = u.part.why or "sem geometria"
    if not units:
        raise ReadError("nenhum dos arquivos traz uma estrutura ou um resultado que o LQCViw leia")
    units = _one_system(units, parts)
    inputs = [u for u in units if _input(u)]
    calcs = [u for u in units if not _input(u)]
    if not calcs:
        calcs, inputs = inputs, []
    calcs.sort(key=_rank)                                   # estável: mantém a ordem dos arquivos
    calcs = _networks(calcs)
    calcs = _paths(calcs)
    calcs = _points(calcs, inputs)
    calcs = _series(calcs)
    _stationary(calcs)
    _inputs(inputs, calcs)
    calcs = _order(calcs)
    main = calcs[0]
    for u in calcs[1:]:
        if not same_level(main.c, u.c):
            u.c.warnings.append(f"Nível de teoria diferente do cálculo principal ({main.c.level}). Os valores não foram combinados.")
    doc = Document(None, main.part.doc.program, main.part.doc.version, "Conjunto de arquivos", [u.c for u in calcs], name=name, text=False)
    doc.bundle, doc.main = b, main.c
    b.origins = {id(u.c): u.part.doc for u in calcs}
    for u in calcs:
        u.c.title = u.title or _title(u)
        for w in u.part.doc.warnings:
            if w not in u.c.warnings:
                u.c.warnings.append(w)
    apart = [p.name for p in parts if p.state == APART]
    if apart:
        doc.warnings.append(f"{len(apart)} arquivo(s) ficaram à parte, sem misturar os dados: {_some(apart)}. O motivo está no painel Arquivos do conjunto.")
    if missing:
        doc.warnings.append(f"Não encontrado(s): {_some([Path(m).name for m in missing])}.")
    return doc


def _some(names, n=4):
    return ", ".join(names[:n]) + (f" e mais {len(names) - n}" if len(names) > n else "")


def _title(u):
    c, f = u.c, u.part.name
    kind = {"estrutura": "Geometria", "função de onda": "Função de onda"}.get(c.kind) or c.kind[:1].upper() + c.kind[1:]
    if u.part.doc.format.startswith(("Busca do ADTS", "Saída do ADTS", "Página", "Rota do ADTS", "Pontos do ADTS")):
        return c.title
    if c.path is not None and c.path.kind in PATHS:
        return f"{ {'irc': 'Caminho IRC', 'neb': 'Caminho NEB', 'scan': 'Varredura'}[c.path.kind]} ({f})"
    if c.is_ts:
        kind = "Estado de transição"
    elif c.modes is not None and not c.modes.imaginary and c.kind != "fônons" and not c.modes.phonon:
        kind = "Mínimo"
    return f"{kind} ({f})"


def _one_system(units, parts):
    """Separa o que é de outra molécula ou de outro estado de carga. A molécula é a do cálculo mais completo; no empate, a de mais arquivos."""
    key = lambda u: tuple(u.frame.numbers.tolist()) if u.frame is not None else None
    count = {}
    for u in units:
        count.setdefault(key(u), set()).add(u.part.path)
    best = min((u for u in units if key(u) is not None), key=lambda u: (min(_rank(u), 3) if not _input(u) else 9, -len(count[key(u)])), default=units[0])
    k0, q0 = key(best), best.c
    if q0.charge is None:
        q0 = next((u.c for u in units if key(u) == k0 and u.output and u.c.charge is not None), q0)
    keep = []
    for u in units:
        k = key(u)
        if k is not None and k0 is not None and k != k0:
            why = "mesmos átomos em outra ordem" if sorted(k) == sorted(k0) else f"outra molécula: {u.frame.formula}, e o conjunto é {best.frame.formula}"
        elif not _same_charge(u.c, q0) and (u.output or _input(u)):
            why = f"outra carga ou multiplicidade: {u.c.charge} e {u.c.multiplicity}, e o conjunto tem {q0.charge} e {q0.multiplicity}"
        else:
            keep.append(u)
            continue
        if u.part.state == UNREAD:
            u.part.state, u.part.why = APART, why
    return keep


def _networks(units):
    """Redes de rotas do ADTS: os arquivos da mesma busca repetem a mais completa."""
    nets = [u for u in units if u.c.network is not None]
    if not nets:
        return units

    def size(u):
        n = u.c.network
        return (sum(q.calc is not None for q in [*n.nodes, *n.edges]), sum(t.complete for _, t in n.tracks), len(n.edges) + len(n.nodes), u.c.energy is not None)
    nets.sort(key=size, reverse=True)
    out = [u for u in units if u.c.network is None]
    kept = []
    for u in nets:
        big = next((v for v in kept if _same_search(u.c.network, v.c.network)), None)
        if big is None:
            kept.append(u)
            u.part.use("rotas de reação")
        else:
            u.part.repeat(f"rotas já lidas de {big.part.name}")
    return kept + out


def _same_search(a, b):
    """Todos os pontos de ``a`` estão em ``b``: pela energia total ou, quando falta, pela energia relativa e pelo nome."""
    P, Q = ([*n.nodes, *n.edges] for n in (a, b))
    total = [q.energy for q in Q if q.energy is not None]
    for p in P:
        if p.energy is not None and total:
            if min(abs(p.energy - e) for e in total) > 2e-6:
                return False
        elif p.relative is None or not any(q.relative is not None and abs(q.relative - p.relative) < 0.02 for q in Q):
            return False
    return bool(P)


def _paths(units):
    """Junta a tabela de energias de um caminho com as geometrias dele, descarta cópias e une os dois lados de um IRC."""
    many = [u for u in units if u.c.network is None and u.c.path is not None]
    rest = [u for u in units if u not in many]
    from .orca import attach_path_frames
    for u in [u for u in many if not u.c.path.frames and u.c.path.energies is not None]:
        for v in many:
            fr, _ = _track(v.c)
            if v is u or not v.c.path.frames:
                continue
            try:
                attach_path_frames(u.c, [copy.copy(f) for f in fr])
            except ValueError:
                continue
            u.c.path.note = f"Energias de {u.part.name} e geometrias de {v.part.name}, associadas por número de pontos e energia"
            u.c.frames = u.c.path.frames + u.c.frames[-1:]
            v.part.use(f"geometrias do caminho de {u.part.name}")
            u.parts.append(v.part)
            many.remove(v)
            break
    many.sort(key=lambda u: (u.c.path.kind not in PATHS, not u.output, -len(_track(u.c)[1])))
    kept = []
    for u in many:
        big = next((v for v in kept if _inside(u.c, v.c)), None)
        if big is None:
            kept.append(u)
        elif u.output and u.c.path.kind in PATHS and not big.output:
            kept[kept.index(big)] = u
            big.part.repeat(f"mesmos pontos de {u.part.name}")
        else:
            whole = len(_track(u.c)[1]) == len(_track(big.c)[1])
            u.part.repeat(("mesmas geometrias de " if whole else "trecho já contido em ") + big.part.name)
            if u.c.modes is not None or u.c.wavefunction is not None:       # o caminho é repetido, os resultados do ponto não
                u.c.path, u.c.frames = None, u.c.frames[-1:]
                rest.append(u)
    kept = _halves(kept, rest)
    for u in kept:
        u.part.use({"irc": "caminho IRC", "neb": "caminho NEB", "scan": "varredura", "opt": u.c.kind, "ensemble": "confôrmeros"}.get(u.c.path.kind, "sequência de geometrias"))
    return sorted(kept + rest, key=_rank)


def _halves(units, rest):
    """Os dois sentidos de um IRC, gravados em arquivos separados, viram um caminho só, passando pela sela."""
    half = [u for u in units if u.c.path.kind == "irc" and len(u.c.path.frames) > 1]
    for i, a in enumerate(half):
        for b in half[i + 1:]:
            if a not in units or b not in units or not same_level(a.c, b.c):
                continue
            joined = _join(a.c, b.c, [u for u in rest if u.c.is_ts])
            if joined is None:
                continue
            p, saddle = joined
            p.note = f"Dois sentidos do IRC unidos na sela: {a.part.name} e {b.part.name}" + (f"; a sela é a de {saddle.part.name}" if saddle is not None else "")
            a.c.path, a.c.frames = p, list(p.frames)
            a.parts.append(b.part)
            b.part.use(f"o outro sentido do IRC de {a.part.name}")
            units.remove(b)
    return units


def _join(a, b, saddles):
    (f, e), (g, h) = _track(a), _track(b)
    if not (np.isfinite(e).all() and np.isfinite(h).all()):
        return None
    x, y = (None if c.path.x is None or len(c.path.x) != len(c.path.frames) else np.abs(np.asarray(c.path.x, float) - np.asarray(c.path.x, float)[0 if q[0] >= q[-1] else -1]) for c, q in ((a, e), (b, h)))
    if e[0] < e[-1]:
        f, e, x = f[::-1], e[::-1], None if x is None else x[::-1]
    if h[0] < h[-1]:
        g, h, y = g[::-1], h[::-1], None if y is None else y[::-1]
    if e.argmax() or h.argmax() or distance(f[-1], g[-1]) < 0.05:       # a sela tem de ser a ponta mais alta dos dois; pontas baixas iguais são o mesmo ramo
        return None
    saddle = None
    if distance(f[0], g[0]) < 5e-3 and abs(e[0] - h[0]) <= E_TOL:
        top, height, g, h, y = f[0], e[0], g[1:], h[1:], None if y is None else y[1:]
        f, e, x = f[1:], e[1:], None if x is None else x[1:]
    else:
        near = lambda s: max(distance(s.frame, f[0]) / max(distance(f[0], f[1]), 1e-3), distance(s.frame, g[0]) / max(distance(g[0], g[1]), 1e-3))
        saddle = next((s for s in saddles if s.c.energy is not None and s.c.energy >= max(e[0], h[0]) - E_TOL and same_level(s.c, a) and near(s) < 3), None)
        if saddle is None:
            return None
        top, height, x = saddle.frame, saddle.c.energy, None        # a distância até a sela não está nos arquivos
    frames = [copy.copy(q) for q in [*g[::-1], top, *f]]
    energies = np.concatenate([h[::-1], [height], e])
    k = len(g)
    for n, q in enumerate(frames):
        q.info, q.label, q.energy = dict(q.info), "Estado de transição" if n == k else f"Ponto {n - k}".replace("-", "−"), float(energies[n])
    known = x is not None and y is not None and a.path.x_label == b.path.x_label and "Ponto" not in a.path.x_label and "Passo" not in a.path.x_label
    s = np.concatenate([-y[::-1], [0.0], x]) if known else np.arange(len(frames)) - float(k)
    return Path_("irc", frames, s, a.path.x_label if known else "Ponto a partir da sela", energies, k), saddle


# Pontos -------------------------------------------------------------------------------------------------

_TAKE = ("transitions", "shieldings", "dos", "cohp", "bands", "reactivity", "correlation", "strain", "nocv", "nics", "references")
_OWN = {"Palavras-chave", "Rota", "Função de onda", "Otimização"}


def _points(units, inputs):
    """Reúne em um cálculo os arquivos da mesma geometria: energia, frequências, orbitais, estados excitados, RMN…"""
    kept, pool = [], []
    for u in units:
        if u.c.network is not None or u.c.path is not None and u.c.path.kind in PATHS:
            kept.append(u)
    for u in sorted((u for u in units if u not in kept), key=_rank):
        nto = next((v for v in units if v is not u and v.c.transitions is not None and any(f is not None and Path(f) == u.part.path for f in v.c.transitions.nto or ())), None)
        if nto is not None:
            u.part.use(f"orbitais naturais de transição de {nto.part.name}")
            continue
        host = next((v for v in pool if _fits(u, v)), None)
        if host is not None and _absorb(host, u):
            continue
        if _rank(u) == 8 or _rank(u) == 7 and not u.output:
            seen = _known(u, kept + pool + inputs)
            if seen is not None:
                u.part.repeat(f"mesma geometria de {seen.part.name}")
                continue
        pool.append(u)
        if u.c.path is None:
            u.part.use(_role(u))
    return kept + pool


def _role(u):
    c = u.c
    return "frequências" if c.modes is not None else "grade volumétrica" if c.volume is not None else "função de onda" if c.wavefunction is not None and not u.output else "geometria" if c.energy is None else c.kind


def _fits(u, v):
    """Mesma geometria, com energia, carga e nível que não se contradizem."""
    if u.part is v.part and u.part.doc.format.startswith(("Busca do ADTS", "Saída do ADTS")):       # pontos distintos da mesma rede, mesmo quando têm a mesma forma
        return False
    if u.c.path is not None or u.c.volume is not None or v.c.volume is not None:
        return False
    if u.frame.cell is not None and (u.c.modes is not None or v.c.modes is not None):       # fônons têm entrada própria: a termoquímica de gás ideal não vale para eles
        return False
    a, b = u.c.energy, v.c.energy
    return distance(u.frame, v.frame) < X_TOL and same_level(u.c, v.c) and (_same_charge(u.c, v.c) or not u.output) and (a is None or b is None or abs(a - b) <= E_TOL)


def _absorb(v, u):
    """Passa para ``v`` o que ``u`` tem a mais. Falso quando os orbitais não são os mesmos: ficam em entradas separadas."""
    a, b, got = v.c, u.c, []
    name, still = u.part.name, _aligned(u.frame, v.frame)
    if b.wavefunction is not None and a.wavefunction is None:
        if not companion._same(a, b):
            return False
        a.wavefunction, a.orbitals = b.wavefunction, b.orbitals
        a.props["Função de onda"] = Property(name, note="mesma geometria e mesmos orbitais")
        got.append("orbitais e função de onda")
    elif b.wavefunction is not None and not companion._same(a, b):
        return False
    if b.modes is not None:
        if a.modes is None:
            a.modes = b.modes
            a.modes.frame = a.modes.frame or u.frame
            got.append("frequências e modos normais")
        elif a.modes.vectors is None and b.modes.vectors is not None and len(a.modes.freqs) == len(b.modes.freqs) and np.abs(a.modes.freqs - b.modes.freqs).max() < 0.1:
            a.modes.vectors, a.modes.frame, a.modes.origin = b.modes.vectors, b.modes.frame or u.frame, name
            got.append("modos normais")
    if a.orbitals is None and b.orbitals is not None:
        a.orbitals = b.orbitals
        got.append("energias dos orbitais")
    words = {"transitions": "estados excitados", "shieldings": "blindagens de RMN", "dos": "densidade de estados", "bands": "bandas", "cohp": "COHP"}
    for k in _TAKE:
        if getattr(a, k) is None and getattr(b, k) is not None:
            setattr(a, k, getattr(b, k))
            got.append(words.get(k, "análises"))
    for k in ("charges", "spins", "bond_orders"):
        new = {q: p for q, p in getattr(b, k).items() if q not in getattr(a, k)}
        getattr(a, k).update(new)
        if new:
            got.append({"charges": "cargas", "spins": "spins", "bond_orders": "ordens de ligação"}[k])
    fresh = []
    for k, p in b.props.items():
        if k in a.props or k in _OWN or p.value is None or np.size(p.value) > 1 and not isinstance(p.value, str) and not still:
            continue            # vetores e matrizes dependem da orientação
        a.props[k] = p
        p.note = "; ".join(t for t in (p.note, name) if t)
        fresh.append(k)
    if fresh:
        got.append(_some(fresh, 3))
    for k in ("method", "basis", "solvation", "charge", "multiplicity", "sought"):
        if getattr(a, k) is None and getattr(b, k) is not None:
            setattr(a, k, getattr(b, k))
    if u.output and not v.output or a.status == UNKNOWN and b.status != UNKNOWN:
        a.status, a.kind, a.line, a.end_line = b.status, b.kind if a.path is None else a.kind, b.line, b.end_line
        a.scf_cycles, a.convergence = a.scf_cycles or b.scf_cycles, a.convergence or b.convergence
        v.part = u.part
    elif got and b.status not in (OK, UNKNOWN):
        a.warnings.append(f"{name}: cálculo {b.status}.")
    for w in b.warnings if got else ():
        if w not in a.warnings:
            a.warnings.append(w)
    v.parts.append(u.part)
    if got:
        u.part.use(", ".join(dict.fromkeys(got)))
    else:
        u.part.repeat(f"já contido em {next((p.name for p in v.parts if p is not u.part), name)}")
    return True


def _known(u, others):
    """Cálculo que já tem a geometria de ``u``."""
    for v in others:
        if v is u:
            continue
        fr = [*(v.c.path.frames if v.c.path is not None else ()), *v.c.frames]
        if v.c.network is not None:
            fr += [f for _, t in v.c.network.tracks for f in t.frames if f is not None]
        for f in (fr if len(fr) <= 2000 else [fr[0], fr[-1]]):
            if distance(u.frame, f) < X_TOL and (u.c.energy is None or f.energy is None or abs(u.c.energy - f.energy) <= E_TOL):
                return v
    return None


# Séries numeradas ----------------------------------------------------------------------------------------

_SERIES = (("neb", r"neb|image|imagem|imagens|img|mep"), ("scan", r"scan|varredura|step|passo|dist|dihedral|diedro|angulo|angle"), ("ensemble", r"conf|conformer|conformero|rot|rotamer"))


def _place(u):
    """(chave da série, número, tipo) pelo nome da pasta ou do arquivo, ou None."""
    p = u.part.path.absolute()
    d = re.fullmatch(r"(.*?)[_\-. ]*(\d{1,3})", p.parent.name)
    if d:
        where, words, digits = ("pasta", str(p.parent.parent), d[1].lower()), f"{p.parent.parent.name} {d[1]}", not d[1]
        if digits and u.part.doc.program == "VASP" or digits and p.name in ("POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml"):
            return where, int(d[2]), "neb"
        kind = next((k for k, w in _SERIES if re.search(rf"(?<![a-z])({w})(?![a-z])", words.lower())), None)
        if kind:
            return where, int(d[2]), kind
    stem = p.name.split(".")[0]
    d = re.fullmatch(r"(.*?)[_\-. ]*(\d{1,3})", stem)
    if d:
        kind = next((k for k, w in _SERIES if re.search(rf"(?<![a-z])({w})(?![a-z])", d[1].lower())), None)
        if kind:
            return ("arquivo", str(p.parent), d[1].lower(), p.suffix.lower()), int(d[2]), kind
    return None


def _series(units):
    """Pontos calculados um a um, em pastas ou arquivos numerados, viram um caminho: imagens de NEB, varreduras, confôrmeros."""
    groups = {}
    for u in units:
        if u.c.network is None and u.c.volume is None and (u.c.path is None or u.c.path.kind == "opt") and u.part.doc.program != "ADTS (PySCF)":
            q = _place(u)
            if q is not None:
                groups.setdefault((q[0], q[2]), {}).setdefault(q[1], []).append(u)
    for (_, kind), by in groups.items():
        best = {n: min(v, key=lambda u: (u.c.energy is None, _rank(u), u.part.path.name != "CONTCAR")) for n, v in by.items()}
        ns = sorted(best)
        ends = {ns[0], ns[-1]} if kind == "neb" else set()
        ns = [n for n in ns if best[n].c.energy is not None or n in ends]       # um ponto do meio sem energia não foi calculado
        pick = [best[n] for n in ns]
        full = [u for u in pick if u.c.energy is not None]
        if len(pick) < 3 or not full or any(not same_level(full[0].c, u.c) for u in full) or any(distance(p.frame, q.frame) < 1e-4 for p, q in zip(pick, pick[1:])):
            continue
        word = {"neb": "Imagem", "scan": "Ponto", "ensemble": "Confôrmero"}[kind]
        frames = [copy.copy(u.frame) for u in pick]
        for n, u, f in zip(ns, pick, frames):
            f.label, f.energy, f.info = f"{word} {n}", u.c.energy, {**f.info, "arquivo": str(u.part.path)}
        e = np.array([np.nan if f.energy is None else f.energy for f in frames])
        if kind == "ensemble":
            from .xtb import ensemble_path
            p = ensemble_path(frames)
        else:
            p = Path_(kind, frames, np.array(ns, float), word, e if np.isfinite(e).all() else None)
        p.note = f"Montado de {len(pick)} cálculos numerados; de cada um, a última geometria e a energia dela"
        first = full[0]
        c = Calculation(kind={"neb": "NEB", "scan": "scan", "ensemble": "ensemble"}[kind], frames=list(frames), charge=first.c.charge, multiplicity=first.c.multiplicity, method=first.c.method, basis=first.c.basis,
                        solvation=first.c.solvation, status=next((u.c.status for u in full if u.c.status not in (OK, UNKNOWN)), first.c.status), path=p)
        gap = sorted(set(range(ns[0], ns[-1] + 1)) - set(ns))
        if gap:
            c.warnings.append(f"Sem resultado para {word.lower()} {', '.join(map(str, gap))}. O gráfico liga os vizinhos.")
        none = [str(n) for n, f in zip(ns, frames) if f.energy is None]
        if none:
            c.warnings.append(f"Sem energia nos arquivos para {word.lower()} {', '.join(none)}.")
        s = _Unit(c, first.part, title={"neb": "Caminho NEB", "scan": "Varredura", "ensemble": "Confôrmeros"}[kind] + f" ({len(pick)} pontos)")
        s.parts = [u.part for u in pick]
        for n, u in zip(ns, pick):
            u.part.roles.clear()
            u.part.use(f"{word.lower()} {n}")
        for n, v in by.items():
            for u in v:
                if n in best and u is not best[n] and u.c.energy is None and u.c.modes is None:
                    u.part.roles.clear()
                    u.part.state = SAME
                    u.part.roles.append(f"outra geometria de {word.lower()} {n}; vale a calculada")
                    units = [q for q in units if q is not u]
        alone = [u for u in pick if u.c.modes is None and u.c.wavefunction is None and u.c.transitions is None]
        units = [s] + [u for u in units if u not in alone]
    return units


# Pontos estacionários no caminho -------------------------------------------------------------------------

def _stationary(units):
    """Reconhece no caminho a sela e as pontas calculadas em outros arquivos. A sela recebe a marca e as setas do modo imaginário."""
    ways = [u for u in units if u.c.path is not None and u.c.path.kind in ("irc", "neb") and u.c.path.frames]
    for u in units:
        if u.c.network is not None or u.c.path is not None and u.c.path.kind != "opt" or u.c.modes is None and u.c.energy is None or u.part.doc.format.startswith(("Busca do ADTS", "Saída do ADTS")):
            continue
        for w in ways:
            p = w.c.path
            d = np.array([distance(u.frame, f) for f in p.frames]) if len(p.frames) <= 500 else np.array([np.inf])
            k = int(d.argmin())
            f = p.frames[k]
            if d[k] > 0.05 or not same_level(u.c, w.c) or None not in (u.c.energy, f.energy) and abs(u.c.energy - f.energy) > 5e-4:
                continue
            if u.c.is_ts:
                u.title = f"Estado de transição do caminho ({u.part.name})"
                if p.ts is None and 0 < k < len(p.frames) - 1:
                    p.ts = k
                if d[k] < 0.02 and u.c.modes.vectors is not None and "modo imaginário" not in f.info:
                    g = copy.copy(f)
                    base = u.c.modes.frame or u.frame
                    turn = np.eye(3) if f.cell is not None else kabsch(base.coords, f.coords)[0]
                    g.info, g.label = {**f.info, "modo imaginário": u.c.modes.vectors[u.c.reaction_mode] @ turn.T}, "Estado de transição"
                    p.frames[k] = g
                    w.c.frames = [g if q is f else q for q in w.c.frames]
                u.part.use(f"sela do caminho de {w.part.name}")
            elif k in (0, len(p.frames) - 1):
                u.title = f"{'Início' if k == 0 else 'Fim'} do caminho ({u.part.name})"
                u.part.use(f"{'início' if k == 0 else 'fim'} do caminho de {w.part.name}")
            break


def _inputs(inputs, units):
    """Entradas: completam carga, multiplicidade e nível só do cálculo de mesmo nome que não os informa."""
    for i in inputs:
        i.part.use("entrada do cálculo")
        stem = i.part.path.name.split(".")[0]
        for u in units:
            if not any(p.path.parent == i.part.path.parent and re.match(rf"{re.escape(stem)}(?![A-Za-z0-9])", p.path.name) for p in u.parts):
                continue
            got = [k for k in ("charge", "multiplicity", "method", "basis", "solvation") if getattr(u.c, k) is None and getattr(i.c, k) is not None]
            if u.c.method is not None:
                got = [k for k in got if k in ("charge", "multiplicity")]
            for k in got:
                setattr(u.c, k, getattr(i.c, k))
            if got:
                u.c.add("Carga e nível de teoria", i.part.name, note="lidos da entrada; os resultados não os informam")


def _order(units):
    """O principal primeiro; depois os outros caminhos e os pontos, do início ao fim do caminho principal."""
    level = {"irc": 1, "neb": 1, "scan": 2, "opt": 4, "ensemble": 3}

    def key(u):
        c = u.c
        if c.network is not None:
            return (0, 0)
        if c.path is not None:
            return (level.get(c.path.kind, 7), -len(_track(c)[1]))
        return (5 if u.output else 6 if c.modes is not None or c.wavefunction is not None else 8, 0)
    units = sorted(units, key=key)
    main = units[0].c
    if main.path is None or not main.path.frames or main.path.kind not in ("irc", "neb") or len(main.path.frames) > 500:
        return units

    def along(u):
        if u.c.path is not None and u.c.path.kind != "opt":
            return (0, 0)
        d = [distance(u.frame, f) for f in main.path.frames]
        k = int(np.argmin(d))
        return (1, k) if d[k] < 0.05 else (2, 0)
    return units[:1] + sorted(units[1:], key=along)


# Gravar e reabrir ---------------------------------------------------------------------------------------

def read(roots, name=None, excluded=(), progress=None, cancelled=None, cache=None, missing=()):
    """Lê e reúne arquivos e pastas. Lança ``ReadError`` quando nada serve."""
    roots = [Path(r).absolute() for r in roots]
    files, more = collect(roots, excluded)
    if not files:
        raise ReadError("nenhum arquivo para ler")
    parts = read_parts(files, progress, cancelled, cache)
    doc = assemble(name or suggest(roots), roots, parts, excluded, missing)
    if more:
        doc.warnings.append(f"As pastas têm mais de {MAX_FILES} arquivos: {more} não foram lidos. Escolha pastas menores.")
    return doc


def save(path, name, roots, excluded=()):
    """Grava a lista de arquivos do conjunto, sem copiar os dados. Caminhos relativos permitem mover a pasta inteira."""
    from .writers import atomic_write
    path = Path(path)
    base = path.resolve().parent

    def entry(p):
        d = {"path": str(Path(p).absolute())}
        try:
            d["relative"] = os.path.relpath(d["path"], base)
        except ValueError:          # outra unidade, no Windows
            pass
        return d
    atomic_write(path, json.dumps({"schema": SCHEMA, "name": name, "roots": [entry(p) for p in roots], "excluded": [entry(p) for p in excluded]}, ensure_ascii=False, indent=1))


def looks_like(head):
    return head.lstrip().startswith("{") and '"lqcviw-conjunto-' in head[:200]


def stored(path):
    """(nome, caminhos encontrados, retirados, ausentes) de um conjunto gravado."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["schema"] != SCHEMA:
            raise ReadError("este conjunto foi criado por uma versão mais nova do LQCViw")

        def find(e):
            p = Path(e["path"])
            q = (path.resolve().parent / e["relative"]).resolve() if e.get("relative") else p
            return p if p.exists() or not q.exists() else q
        roots, out = [find(e) for e in d["roots"]], [find(e) for e in d.get("excluded", [])]
        return str(d["name"]), [p for p in roots if p.exists()], out, [p for p in roots if not p.exists()]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(exc, ReadError):
            raise
        raise ReadError("o arquivo do conjunto está corrompido") from exc


def read_saved(path, ctx):
    name, roots, excluded, missing = stored(path)
    if not roots:
        raise ReadError("nenhum dos arquivos do conjunto foi encontrado: " + _some([str(p) for p in missing]))
    doc = read(roots, name, excluded, ctx, ctx.cancelled, missing=missing)
    doc.path = Path(path)
    return doc
