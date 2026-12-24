"""Resultados do ADTS integrado ao PySCF: selas, mínimos, rotas e os caminhos IRC entre eles.

Arquivos lidos, do mais completo ao mais simples:
  NOME.adts             zip com a rede, os pontos do IRC e, de cada ponto estacionário, Hessiana, modos e orbitais
  NOME.out              relatório em texto; as geometrias dos caminhos vêm do .adts ou dos _trj.xyz da mesma pasta
  NOME_caminhos.html    página com as rotas: geometrias e energias relativas a R
  NOME_rotaN.log        uma rota no formato do Gaussian; NOME_TSnn_vib.log, os modos de uma sela
  NOME_rotaN_trj.xyz    a mesma rota no formato do ORCA

O ADTS imita esses formatos para outros visualizadores. Aqui o programa é dito pelo nome, e a intensidade IR zero, que ali significa
"não calculada", é descartada. A situação de cada sela é a declarada pelo ADTS: nada é promovido nem deduzido.
"""
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from ..core import elements as el
from ..core.geometry import kabsch
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Modes, Path_, Property, ReadError
from ..core.units import BOHR, HARTREE_KCAL
from .adts import Edge, Network, Node, Track
from .text import Progress, read_lines, xyz_block

PROGRAM = "ADTS (PySCF)"
AXIS = "Coordenada de reação (u½·bohr)"
MEMBER = 400_000_000        # bytes de um membro do zip
WAVEFUNCTIONS = 120_000_000     # bytes somados dos orbitais lidos ao abrir
ROLE = {"R": "reagente", "P": "produto"}


# Reconhecimento ---------------------------------------------------------------------------------------

def looks_like_out(head):
    return "Adaptive Transition State Search" in head and bool(re.search(r"^\s*A D T S\s*$", head, re.M))


def looks_like_log(head):
    return "output written by the ADTS code" in head or "Link 0=adts" in head


def looks_like_page(head):
    return "<title>Caminhos ADTS</title>" in head or 'id="dados" type="application/json"' in head and '"rotas"' in head


def looks_like_input(head):
    return bool(re.search(r"^\s*%adts\b", head, re.M | re.I))


def looks_like_xyz(head):
    L = head.splitlines()
    return len(L) > 2 and L[0].strip().isdigit() and bool(re.match(r"Coordinates from ADTS-job\b|(TS ?\d+|M\d+|L\d+|minimo|sela local)\b.*\bE=-?\d+\.\d+ Eh", L[1]))


def container(path):
    """'adts' para um .adts, o nome do .adts dentro de um zip comum, ou None."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
    except (zipfile.BadZipFile, OSError):
        return None
    if "run.json" in names and ("network.json" in names or "irc_states.json" in names or "calculos.calc" in names):
        return "adts"
    inner = [n for n in names if n.lower().endswith(".adts") and not n.startswith("__MACOSX")]
    return inner[0] if len(inner) == 1 else None


# Montagem dos caminhos ---------------------------------------------------------------------------------

def follow(z, points, start=0.0):
    """Encadeia ``points`` = [coordenadas em Å]: alinha cada geometria à anterior, com pesos de massa, e soma as distâncias.

    Devolve (coordenadas alinhadas, distância acumulada em u½·bohr).
    """
    m = el.MASSES[np.asarray(z)]
    out, s = [np.asarray(points[0], float)], [start]
    for x in points[1:]:
        r, t, _ = kabsch(x, out[-1], m)
        y = np.asarray(x, float) @ r.T + t
        s.append(s[-1] + float(np.sqrt((m[:, None] * ((y - out[-1]) / BOHR) ** 2).sum())))
        out.append(y)
    return out, np.array(s)


def _steps(relative, marks):
    """Barreiras de cada passo, das energias dos pontos marcados: mínimo → sela → mínimo."""
    return [{"de": na, "ts": nt, "para": nb, "ida": float(relative[t] - relative[a]), "volta": float(relative[t] - relative[b]), "topo": float(relative[t])}
            for (a, na, _), (t, nt, ts), (b, nb, _) in zip(marks, marks[1:], marks[2:]) if ts]


def _route_steps(net, route):
    """As mesmas barreiras, das energias dos pontos estacionários da rede: não dependem de onde o IRC parou."""
    out = []
    for a, k, b in zip(route["nodes"], route["edges"], route["nodes"][1:]):
        t, a, b = net.edges[k], net.nodes[a], net.nodes[b]
        if None in (t.relative, a.relative, b.relative):
            return []
        out.append({"de": a.label, "ts": t.id, "para": b.label, "ida": t.relative - a.relative, "volta": t.relative - b.relative, "topo": t.relative})
    return out


def _extremes(rel, names):
    """Marcas de uma rota da qual só se conhece a sequência de nomes: as selas são os máximos de energia, os intermediários os mínimos."""
    rel = np.asarray(rel, float)
    k = [0] + [i for i in range(1, len(rel) - 1) if (rel[i] - rel[i - 1]) * (rel[i + 1] - rel[i]) < 0] + [len(rel) - 1]
    if names is None:
        up = [i for i in k[1:-1] if rel[i] > rel[i - 1]]
        n = iter(range(1, len(k)))
        return [(i, "Início" if i == 0 else "Fim" if i == len(rel) - 1 else f"Máximo {up.index(i) + 1}" if i in up and len(up) > 1 else "Máximo" if i in up else f"Mínimo {next(n)}", i in up) for i in k]
    if len(k) == len(names):
        return [(i, n, n.startswith("TS")) for i, n in zip(k, names)]
    top = int(np.argmax(rel))           # ondulação no perfil: só se afirma o que é certo
    ts = [n for n in names if n.startswith("TS")]
    return [(0, names[0], False), *([(top, ts[0], True)] if len(ts) == 1 else []), (len(rel) - 1, names[-1], False)]


def _level(protocol):
    m = str(protocol.get("method") or "").replace("RKS:", "").replace("UKS:", "").replace("ROKS:", "") or None
    if m and str(protocol.get("dispersion") or ""):
        m += "-" + str(protocol["dispersion"]).upper()
    return m, protocol.get("basis") or None, str(protocol.get("solvent") or "") or None


def _status(cert, listed):
    """Situação declarada pelo ADTS, na nomenclatura do LQCViw."""
    c = (cert or "").upper()
    if listed or c.startswith("CONNECTED_NUMERIC"):
        return "certificado"
    if "INDEX_ONE" in c or c.startswith(("CONNECTED", "LOCAL")):
        return "candidato"
    return "inconclusivo"


# .adts -------------------------------------------------------------------------------------------------

class _Box:
    """Acesso ao zip com limite de tamanho. Só leitura: nada é extraído para a pasta do usuário."""

    def __init__(self, source):
        self.zip = zipfile.ZipFile(source)
        self.names = set(self.zip.namelist())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.zip.close()

    def size(self, name):
        return self.zip.getinfo(name).file_size if name in self.names else 0

    def bytes(self, name):
        if name not in self.names:
            return None
        if self.size(name) > MEMBER:
            raise ReadError(f"{name} é grande demais dentro do .adts")
        try:
            return self.zip.read(name)
        except (zipfile.BadZipFile, OSError, EOFError, RuntimeError) as exc:
            raise ReadError(f"o .adts está corrompido em {name}: {exc}") from exc

    def json(self, name, needed=False):
        b = self.bytes(name)
        if b is None:
            if needed:
                raise ReadError(f"este .adts ainda não tem {name}: a busca não chegou ao fim. O .out da mesma busca mostra o que já foi calculado")
            return None
        try:
            return json.loads(b)
        except ValueError as exc:
            raise ReadError(f"{name} está incompleto ou corrompido dentro do .adts") from exc


def read(path, progress):
    kind = container(path)
    if kind is None:
        raise ReadError("este zip não contém um resultado do ADTS (.adts)" if zipfile.is_zipfile(path) else "o arquivo está incompleto ou corrompido: a cópia pode ter sido interrompida")
    if kind == "adts":
        with _Box(path) as box:
            return _read(path, box, progress)
    with zipfile.ZipFile(path) as z:
        if z.getinfo(kind).file_size > MEMBER:
            raise ReadError("o .adts dentro deste zip é grande demais; extraia-o e abra direto")
        with _Box(io.BytesIO(z.read(kind))) as box:
            doc = _read(path, box, progress)
    doc.calculations[0].network.provenance["arquivo"] = kind
    return doc


def _symbols(box, result):
    if result and result.get("symbols"):
        return np.array([el.atomic_number(s) for s in result["symbols"]])
    for n in sorted(box.names):
        if n.endswith(".xyz"):
            return xyz_block(box.bytes(n).decode("utf-8", "replace").splitlines(), 2)[0]
    raise ReadError("o .adts não diz quais são os elementos")


def _geometry(box, name, folder, tag=""):
    """Coordenadas em Å de um ponto estacionário, do XYZ que o ADTS grava para ele."""
    for n in (f"visualizar/{name}.xyz", f"{folder}/{name}{tag}.xyz"):
        b = box.bytes(n)
        if b is not None:
            return xyz_block(b.decode("utf-8", "replace").splitlines(), 2)[1]
    return None


def _read(path, box, progress):
    net, run, result = box.json("network.json", True), box.json("run.json") or {}, box.json("result.json")
    if not {"minima", "edges"} <= set(net):
        raise ReadError("a rede deste .adts tem um formato que o LQCViw ainda não conhece")
    progress(0.1)
    z = _symbols(box, result)
    raw = (result or {}).get("network") or {}
    exact = {q.get("id"): q.get("R_bohr") for q in raw.get("minima", []) if isinstance(q, dict)}
    thermo = box.json("energetics.json") or {}
    protocol = run.get("protocol") or (result or {}).get("protocol") or {}
    zero = next((m["E"] for m in net["minima"] if m.get("label") == "R"), net["minima"][0]["E"] if net["minima"] else None)

    def relative(e):
        return None if e is None or zero is None else (e - zero) * HARTREE_KCAL

    def frame(x, e, label):
        return None if x is None or len(x) != len(z) else Frame(z, x, energy=e, label=label)

    def levels(name):
        t = (thermo.get("thermo") or {}).get(name) or {}
        return {k: t[q] for k, q in (("E", "E"), ("E0", "EZPE"), ("H", "H"), ("G", "G")) if t.get(q) is not None}
    nodes = []
    for m in net["minima"]:
        name = f"M{m['id']}"
        x = exact.get(m["id"])
        x = np.reshape(x, (-1, 3)) * BOHR if x is not None else _geometry(box, f"M{m['id']:02d}", "minima", f"_{m.get('label', '')}")
        label = str(m.get("label") or name)
        nodes.append(Node(name, m.get("E"), frame(x, m.get("E"), f"{label} (mínimo {name})"), label, ROLE.get(label, "intermediário"), relative(m.get("E")), levels(name)))
    at = {m["id"]: k for k, m in enumerate(net["minima"])}
    label_at = {n.label: k for k, n in enumerate(nodes)}
    listed = set(net.get("relevant_certified_edges") or [])
    edges, by_id = [], {}
    for e in net["edges"]:
        name = f"TS{e['id']}"
        own = box.json(f"ts/TS{e['id']:02d}.json") or {}
        x = np.reshape(own["R_bohr"], (-1, 3)) * BOHR if own.get("R_bohr") else _geometry(box, f"TS{e['id']:02d}", "ts")
        a, b = (at.get(v) for v in e["ends"])
        info = {"frequência imaginária": e.get("imag_cm1"), "imagem de": e.get("image_of"), "gradiente": own.get("gnorm"), "resoluções": own.get("irc_resolutions")}
        edges.append(Edge(name, a, b, e.get("E"), frame(x, e.get("E"), f"{name} (sela)"), _status(e.get("cert"), e["id"] in listed), e.get("cert") or "", [], info, relative(e.get("E")), levels(name)))
        by_id[e["id"]] = edges[-1]
    loose = []
    for e in net.get("local_saddles") or []:
        name = f"L{e['id']}"
        a, b = (at.get(v) for v in e.get("ends") or (None, None))
        f = e.get("frequencies_cm1") or [None]
        loose.append(Edge(name, a, b, e.get("E"), frame(_geometry(box, f"L{e['id']:02d}", "local"), e.get("E"), f"{name} (sela sem conexão certificada)"), _status(e.get("status"), False),
                          e.get("reason") or e.get("status") or "", [], {"frequência imaginária": f[0]}, relative(e.get("E")), levels(name)))
    progress(0.25)
    _irc(box, z, nodes, by_id)
    routes = []
    for k, r in enumerate(net.get("independent_routes") or [], 1):
        try:
            steps = [(label_at[p["de"]], by_id[p["ts"]], label_at[p["para"]]) for p in r["passos"]]
        except KeyError as exc:
            raise ReadError(f"a rota {k} usa um ponto que a rede não descreve: {exc}") from exc
        route = {"id": f"Rota {r.get('rota', k)}", "nodes": [steps[0][0], *(b for *_, b in steps)], "edges": [edges.index(e) for _, e, _ in steps], "barrier": r.get("barreira_kcal"), "rank": k,
                 "arrival": r.get("numeracao")}
        route["track"] = _chain(route["id"], z, nodes, steps)
        routes.append(route)
    progress(0.5)
    warnings = []
    broken = [r["id"] for r in routes if r["track"] is None]
    if broken:
        warnings.append(f"{', '.join(broken)}: o .adts não traz os pontos do IRC, então aparecem só os pontos estacionários.")
    program = dict(q for q in protocol.get("versions", []) if len(q) == 2)
    prov = {"arquivo": path.name, "versão do ADTS": program.get("adts"), "PySCF": program.get("pyscf"), "situação declarada": run.get("status")}
    for r in routes:
        if r["track"] is not None:
            r["track"].steps = _route_steps(Network(nodes, edges, []), r)
    network = Network(nodes, edges, routes, loose, _finish(run), prov, bool(net.get("routes_truncated")), [t for t in (run.get("note"), *(thermo.get("notes") or [])) if t])
    method, basis, solvent = _level(protocol)
    spin = protocol.get("spin")
    level = dict(charge=protocol.get("charge"), multiplicity=None if spin is None else int(spin) + 1, method=method, basis=basis, solvation=solvent)
    doc = Document(path, PROGRAM, str(program.get("adts") or ""), "Busca do ADTS (.adts)", warnings=warnings, text=False)
    network.temperature = thermo.get("T")
    points = _points(network, level, network.temperature)
    _results(box, points, progress, doc)
    doc.calculations = [_overview(network, level, OK if run.get("driver_status") in ("completed", None) else INCOMPLETE), *points]
    return doc


def _finish(run):
    s = run.get("status") or ""
    text = {"SUCCESS_ROUTE_FOUND": "rota completa de R a P encontrada e certificada"}.get(s, s or "não informado")
    return text + ("" if run.get("search_complete", True) else "; busca limitada pelo orçamento")


def _irc(box, z, nodes, by_id):
    """Liga a cada sela os dois sentidos do IRC, na resolução mais fina que o ADTS gravou."""
    root = np.sqrt(el.MASSES[z])[:, None]
    best = {}

    def keep(e, sign, points, end, resolution):
        if (e.id, sign) not in best or len(points) > len(best[e.id, sign][1]):
            best[e.id, sign] = (e, points, end, resolution)
    for q in box.json("irc_states.json") or []:         # coordenadas em bohr ponderadas pela raiz das massas; a sela confere a convenção
        s = q.get("state") or {}
        if not s.get("x") or len(s["x"]) != len(s.get("E") or ()) or len(s["x"][0]) != 3 * len(z):
            continue
        at = lambda x: np.reshape(x, (-1, 3)) / root * BOHR
        x0 = at(q["ts_x"])
        e = next((e for e in by_id.values() if e.frame is not None and np.abs(e.frame.coords - x0).max() < 1e-3), None)
        if e is None:
            continue
        end = s.get("end") or {}
        keep(e, 1 if s.get("sign", 0) > 0 else -1, [(at(x), v) for x, v in zip(s["x"], s["E"])],
             (end.get("id"), at(end["x"]) if end.get("x") else None, end.get("E")), s.get("resolution"))
    if not best:                                        # sem os estados, os mesmos pontos estão em irc/*.xyz
        for n in sorted(box.names):
            m = re.fullmatch(r"irc/TS(\d+)_(plus|minus)_r(\d+)\.xyz", n)
            if m and int(m[1]) in by_id:
                pts = _frames(box.bytes(n).decode("utf-8", "replace"))
                if pts:
                    keep(by_id[int(m[1])], 1 if m[2] == "plus" else -1, pts, (None, None, None), int(m[3]))
    for (_, sign), (e, points, (name, last, energy), resolution) in sorted(best.items(), key=lambda t: (t[0][0], -t[0][1])):
        k = next((k for k, n in enumerate(nodes) if n.id == name), e.a if sign > 0 else e.b)
        if last is None and k is not None and nodes[k].frame is not None and kabsch(nodes[k].frame.coords, points[-1][0])[2] < 0.1:
            last = nodes[k].frame.coords
        if last is not None:                            # o mínimo a que o IRC chegou, na numeração e na orientação deste IRC
            points = [*points, (last, nodes[k].energy if energy is None and k is not None else energy)]
        x, d = follow(z, [p for p, _ in points])
        way = "+" if sign > 0 else "−"
        fr = [Frame(z, c, energy=v, label=f"{e.id}, IRC sentido {way}, ponto {i}") for i, (c, (_, v)) in enumerate(zip(x, points))]
        p = Path_("irc", fr, d, AXIS, np.array([v for _, v in points], float), 0, f"IRC do ADTS a partir da {e.id}, sentido {way}, resolução {resolution}" + (f", chega a {nodes[k].label}" if k is not None else ""))
        p.end = k
        e.branches.append(p)
    for e in by_id.values():
        if len(e.branches) == 2 and None not in (e.a, e.b) and sorted(p.end for p in e.branches) == sorted((e.a, e.b)):
            a, b = _direction(nodes, e)
            e.track = _chain(f"IRC da {e.id}", z, nodes, [(a, e, b)])


def _frames(text):
    """[(coordenadas, energia)] de um XYZ com vários quadros e 'E=... Eh' no comentário."""
    L, out, i = text.splitlines(), [], 0
    while i + 2 < len(L) and L[i].strip().isdigit():
        n = int(L[i])
        _, x, j = xyz_block(L[:i + 2 + n], i + 2)
        m = re.search(r"\bE=(-?\d+\.\d+)", L[i + 1])
        if len(x) != n or m is None:
            break
        out.append((x, float(m[1])))
        i = j
    return out


def _direction(nodes, e):
    """Os dois mínimos de uma sela, do reagente para o produto."""
    return sorted((e.a, e.b), key=lambda k: ({"reagente": 0, "produto": 2}.get(nodes[k].role, 1), k))


def _branch(e, k, other):
    """Ramo do IRC de ``e`` que chega ao mínimo ``k``; quando os dois chegam ao mesmo, um para cada lado."""
    q = [p for p in e.branches if p.end == k]
    return q[0] if len(q) == 1 else q[other] if len(q) == 2 else None


def _chain(name, z, nodes, steps):
    """Rota contínua: mínimo, IRC até a sela, sela, IRC até o mínimo seguinte, e assim por diante."""
    pts, marks = [], []
    for a, e, b in steps:
        back, forth = _branch(e, a, 0), _branch(e, b, 1)
        if back is None or forth is None:
            return None
        way = list(zip([f.coords for f in back.frames], back.energies))[::-1]
        if marks:
            r, _, off = kabsch(way[0][0], pts[-1][0])
            if off > 0.05:                  # o intermediário é o mesmo, mas em outra numeração ou imagem: não há como emendar sem inventar
                return None
            way = way[1:]
        else:
            marks.append((0, nodes[a].label, False))
        pts += way
        marks.append((len(pts) - 1, e.id, True))
        pts += list(zip([f.coords for f in forth.frames], forth.energies))[1:]
        marks.append((len(pts) - 1, nodes[b].label, False))
    x, s = follow(z, [p for p, _ in pts])
    energy = np.array([v for _, v in pts], float)
    first = nodes[steps[0][0]]
    rel = (energy - energy[0]) * HARTREE_KCAL + (first.relative or 0.0)
    names = {i: n for i, n, _ in marks}
    fr = [Frame(z, c, energy=float(v), label=names.get(i, "")) for i, (c, v) in enumerate(zip(x, energy))]
    for (i, _, ts), e in zip([m for m in marks if m[2]], [e for _, e, _ in steps]):
        fr[i].info["sela"] = e.id
    return Track(name, s, rel, fr, marks, energy, _steps(rel, marks))


def _points(network, level, temperature):
    """Um cálculo por ponto estacionário, na ordem: mínimos, selas com conexão, selas sem conexão certificada."""
    out = []
    n = network.nodes
    for q in [*n, *network.edges, *network.candidates]:
        saddle = isinstance(q, Edge)
        where = " e ".join(n[k].label for k in _direction(n, q)) if saddle and None not in (q.a, q.b) else None
        title = (f"{q.id}, sela entre {where}" if where and q.status == "certificado" else f"{q.id}, sela sem conexão certificada") if saddle else f"{q.label}, {q.role}" + (f" ({q.id})" if q.label != q.id else "")
        c = Calculation(title, "ponto de sela" if saddle else "mínimo", [q.frame] if q.frame is not None else [], status=OK, line=None, sought="sela" if saddle else "mínimo", **level)
        c.add("Energia eletrônica", q.energy, "Eh")
        c.add("Energia relativa a R", q.relative, "kcal/mol", origin="derivado")
        c.add("E + ponto zero", q.thermo.get("E0"), "Eh")
        t = f"{temperature:g} K, quasi-RRHO, calculada pelo ADTS" if temperature else "calculada pelo ADTS"
        c.add("Entalpia H", q.thermo.get("H"), "Eh", note=t)
        c.add("Energia livre G", q.thermo.get("G"), "Eh", note=t)
        if saddle:
            c.add("Situação no ADTS", f"{q.status} ({q.declared})" if q.declared else q.status)
            c.add("Norma do gradiente", q.info.get("gradiente"), "Eh/bohr")
            if where and q.status == "certificado":
                c.connects = f"Liga {where}, segundo o IRC do ADTS nos dois sentidos" + (f" e em {q.info['resoluções']} resoluções" if q.info.get("resoluções") else "")
                c.add("Liga", where, note="IRC do ADTS")
        q.calc = c
        out.append(c)
    return [c for c in out if c.frames]


def _results(box, points, progress, doc):
    """Modos normais e orbitais de cada ponto, dos arquivos da pasta visualizar/."""
    from . import orca, wfn
    from tempfile import TemporaryDirectory
    names = [(c, re.sub(r"\d+", lambda m: f"{int(m[0]):02d}", _own(c))) for c in points]
    total, skipped = 0, []
    with TemporaryDirectory(prefix="lqcviw-") as d:
        for k, (c, name) in enumerate(names):
            progress(0.5 + 0.5 * k / max(1, len(names)))
            for ext, use in ((".hess", _modes_from_hess), (".molden", _orbitals_from_molden)):
                member = f"visualizar/{name}{ext}"
                if member not in box.names:
                    continue
                if ext == ".molden":
                    total += box.size(member)
                    if total > WAVEFUNCTIONS:
                        skipped.append(name)
                        continue
                f = Path(d) / f"{name}{ext}"
                f.write_bytes(box.bytes(member))
                try:
                    use(c, (orca.read_hess if ext == ".hess" else wfn.read_molden)(f, Progress()).calculations[-1])
                except (ReadError, ValueError, KeyError, IndexError) as exc:
                    c.warnings.append(f"{member} não pôde ser lido: {exc}")
                f.unlink()
    if skipped:
        doc.warnings.append(f"Os orbitais de {', '.join(skipped)} não foram carregados, para poupar memória. Eles estão na pasta visualizar/ do .adts, em Molden.")


def _own(c):
    return re.search(r"(TS|M|L)\d+", c.title)[0] if re.match(r"(TS|M|L)\d+", c.title) else re.search(r"\((M\d+)\)", c.title)[1]


def _modes_from_hess(c, q):
    m = q.modes
    if m is None or not c.frames or len(q.frames[0].numbers) != len(c.frames[0].numbers) or np.abs(q.frames[0].coords - c.frames[0].coords).max() > 1e-3:
        raise ValueError("a geometria não é a deste ponto")
    m.frame, m.ir, m.raman, m.origin = c.frames[0], None, None, "Hessiana do ADTS (PySCF)"
    h = q.props.get("Hessiana")
    if h is not None:
        c.props["Hessiana"] = h
    if q.props.get("Massas") is not None:
        c.props["Massas"] = q.props["Massas"]
        mu = q.props["Massas"].value
        if m.vectors is not None:
            m.reduced_mass = 1 / np.maximum((m.vectors ** 2).sum(-1) @ (1 / mu), 1e-12)
    c.modes = m
    if len(m.imaginary) and m.vectors is not None:
        c.frames[0].info["modo imaginário"] = m.vectors[m.imaginary[0]]


def _orbitals_from_molden(c, q):
    if q.wavefunction is None or not q.frames or np.abs(q.frames[0].coords - c.frames[0].coords).max() > 1e-3:
        raise ValueError("a geometria não é a deste ponto")
    c.wavefunction, c.orbitals = q.wavefunction, q.orbitals


def _orient(net):
    """Deixa os caminhos na mesma orientação, pelo ponto estacionário que têm em comum, e dá a cada sela do caminho o seu modo imaginário."""
    seen, done = {}, set()
    for t in [*(t for _, t in net.tracks), *(e.track for e in net.edges if e.track is not None)]:
        if id(t) in done:
            continue
        done.add(id(t))
        known = [(i, n) for i, n, _ in t.marks if t.frames[i] is not None]
        for i, n in known:
            m = el.MASSES[t.frames[i].numbers]
            if n in seen:
                r, d, off = kabsch(t.frames[i].coords, seen[n], m)
                if off < 0.05:
                    for f in t.frames:
                        if f is not None:
                            f.coords = f.coords @ r.T + d
                    break
        for i, n in known:
            seen.setdefault(n, t.frames[i].coords)
    for e in net.edges:
        mode = None if e.frame is None else e.frame.info.get("modo imaginário")
        if mode is None:
            continue
        for t in [*(t for _, t in net.tracks), e.track]:
            for f in [t.frames[i] for i, n, _ in t.marks if n == e.id] if t is not None else []:
                if f is not None and f is not e.frame:
                    r, _, off = kabsch(e.frame.coords, f.coords)
                    if off < 0.05:
                        f.info["modo imaginário"] = np.asarray(mode) @ r.T


def _overview(net, level, status, line=None, whole=True):
    """Cálculo que resume a busca e guarda a rede. ``whole`` é falso quando o arquivo traz só uma rota."""
    _orient(net)
    every = [*net.nodes, *net.edges, *net.candidates]
    c = Calculation("Caminhos de reação", "rede reacional", [q.frame for q in every if q.frame is not None], network=net, status=status, line=line, **level)
    zero = next((n for n in net.nodes if n.role == "reagente"), None)
    if zero is not None:
        c.add("Energia eletrônica", zero.energy, "Eh", note="do reagente")
    if whole:
        c.add("Rotas diferentes de R a P", len(net.routes), note="enumeração truncada pelo ADTS" if net.truncated else "")
    if net.routes and net.routes[0].get("barrier") is not None:
        c.add("Menor barreira" if whole else "Barreira", net.routes[0]["barrier"], "kcal/mol", note=f"{net.routes[0]['id']}, energia eletrônica")
    if whole:
        c.add("Mínimos", len(net.nodes))
        c.add("Selas com conexão certificada", sum(e.status == "certificado" for e in net.edges))
        c.add("Selas sem conexão certificada", len(net.candidates) + sum(e.status != "certificado" for e in net.edges))
    c.add("Situação da busca", net.status or None)
    c.add("Proveniência", "; ".join(f"{k}: {v}" for k, v in net.provenance.items() if v))
    for t in net.notes:
        c.add("Observação do ADTS" if "Observação do ADTS" not in c.props else f"Observação do ADTS ({len(c.props)})", t)
    return c


# Página de caminhos -------------------------------------------------------------------------------------

def _page(path):
    m = re.search(r'<script id="dados" type="application/json">(.*?)</script>', path.read_text(encoding="utf-8", errors="replace"), re.S)
    if m is None:
        raise ReadError("a página de caminhos do ADTS está incompleta: falta o bloco de dados")
    try:
        return json.loads(m.group(1))
    except ValueError as exc:
        raise ReadError("os dados da página de caminhos do ADTS estão corrompidos") from exc


def page_tracks(data):
    z = np.array([el.atomic_number(s) for s in data["atomos"]])
    out = []
    for r in data["rotas"]:
        marks = [(int(i), str(n), bool(ts)) for i, n, ts in r["marcas"]]
        names = {i: n for i, n, _ in marks}
        x = [np.reshape(q, (-1, 3)) for q in r["x"]]
        fr = [Frame(z, q, label=names.get(i, "")) for i, q in enumerate(x)]
        for i, n, ts in marks:
            if ts:
                fr[i].info["sela"] = n
        out.append(Track(f"Rota {r['n']}", np.array(r["s"], float), np.array(r["e"], float), fr, marks, None, [{k: q[k] for k in ("de", "ts", "para", "ida", "volta", "topo")} for q in r["passos"]],
                         uv=np.array(r["uv"], float) if r.get("uv") else None))
    return out


def read_page(path, progress):
    """NOME_caminhos.html: tudo o que a página mostra, sem as energias absolutas, que ela não traz."""
    data = _page(path)
    if not {"atomos", "rotas"} <= set(data):
        raise ReadError("os dados desta página de caminhos têm um formato que o LQCViw ainda não conhece")
    tracks = page_tracks(data)
    method, _, basis = str(data.get("metodo") or "").partition("/")
    method = re.sub(r"^(R|U|RO)KS:", "", method) or None
    exact = [r.get("barreira") for r in data["rotas"]]
    net = _from_tracks(tracks, {"arquivo": path.name}, "certificado", "página do ADTS: selas certificadas por Hessiana e IRC", data.get("var"))
    for r, v in zip(net.routes, exact):
        r["barrier"] = r["barrier"] if v is None else float(v)
    net.notes = ["A página traz só energias relativas ao reagente. As absolutas, os modos e os orbitais estão no .adts da mesma busca."]
    c = _overview(net, dict(method=method, basis=basis or None), OK)
    return Document(path, PROGRAM, format="Página de caminhos do ADTS", calculations=[c])


def _from_tracks(tracks, provenance, status, declared, shown=None):
    """Rede feita só das rotas: cada ponto marcado vira um nó ou uma sela, com o nome que o arquivo dá."""
    nodes, edges, routes, at, ts_at = [], [], [], {}, {}

    def node(t, i, name):
        if name not in at:
            at[name] = len(nodes)
            nodes.append(Node(name, None if t.energies is None else float(t.energies[i]), t.frames[i], name, ROLE.get(name, "intermediário"), float(t.relative[i])))
        return at[name]
    for k, t in enumerate(tracks, 1):
        ns, es = [node(t, *t.marks[0][:2])], []
        for (_, _, _), (i, name, ts), (j, after, _) in zip(t.marks, t.marks[1:], t.marks[2:]):
            if not ts:
                continue
            b = node(t, j, after)
            if name not in ts_at:
                ts_at[name] = len(edges)
                edges.append(Edge(name, ns[-1], b, None if t.energies is None else float(t.energies[i]), t.frames[i], status, declared, relative=float(t.relative[i])))
            es.append(ts_at[name])
            ns.append(b)
        if not es:
            node(t, *t.marks[-1][:2])
        routes.append({"id": t.id, "nodes": ns, "edges": es, "barrier": t.barrier, "rank": k, "track": t})
    return Network(nodes, edges, routes, [], "", provenance, False, [], shown=shown)


# Rotas em .log e .xyz --------------------------------------------------------------------------------------

def _route_name(title):
    """('Rota 1', ['R', 'TS0', 'P']) do título 'Rota 1: R -> TS0 -> P'."""
    m = re.search(r"\b(Rota \d+)\s*:\s*(\S+(?:\s*->\s*\S+)+)", title)
    return (m.group(1), [t.strip() for t in m.group(2).split("->")]) if m else (None, None)


def read_log(path, progress):
    """Rota ou vibrações que o ADTS grava no formato do Gaussian."""
    from . import gaussian
    doc = gaussian.read(path, progress)
    L = read_lines(path)
    doc.program, doc.version = PROGRAM, ""
    warnings = doc.warnings
    for c in doc.calculations:
        _honest(c)
    c = doc.calculations[0]
    if c.path is None or not c.path.frames:
        doc.format = "Vibrações do ADTS (formato do Gaussian)"
        return doc
    p = c.path
    name, names = next((q for q in map(_route_name, L[:60]) if q[0]), (None, None))
    x, s = follow(p.frames[0].numbers, [f.coords for f in p.frames])
    printed = p.x is not None and len(p.x) == len(p.frames)
    if printed:
        s = np.asarray(p.x, float) - p.x[0]
    rel = (np.asarray(p.energies, float) - p.energies[0]) * HARTREE_KCAL
    marks = _extremes(rel, names)
    t = Track(name or "Rota", s, rel, [f.copy(coords=q, label=dict((i, n) for i, n, _ in marks).get(i, "")) for i, (f, q) in enumerate(zip(p.frames, x))], marks, np.asarray(p.energies, float),
              _steps(rel, marks))
    net = _from_tracks([t], {"arquivo": path.name}, "não informado", "este arquivo não traz a certificação da sela; ela está no .out e no .adts")
    q = _overview(net, dict(charge=c.charge, multiplicity=c.multiplicity, method=c.method, basis=c.basis, solvation=c.solvation), c.status, 1, False)
    q.title = f"{name}: {' → '.join(names)}" if names else "Rota do ADTS"
    doc.calculations, doc.format, doc.warnings = [q, *doc.calculations[1:]], "Rota do ADTS (formato do Gaussian)", warnings
    return doc


def _honest(c):
    """Zeros que o ADTS escreve só para completar o formato do Gaussian não são resultados."""
    m = c.modes
    if m is not None:
        if m.ir is not None and not np.any(m.ir):
            m.ir = None
        if m.raman is not None and not np.any(m.raman):
            m.raman = None
    c.props.pop("Rota", None)


def read_xyz(path, progress):
    """Rota quadro a quadro (_trj.xyz) ou os pontos estacionários (_MIN.xyz, _TSnn.xyz)."""
    from . import structures
    doc = structures.read_xyz(path, progress)
    doc.program = PROGRAM
    c = doc.calculations[0]
    text = [f.info.get("comentário", "") for f in c.frames]
    for f, t in zip(c.frames, text):
        m = re.search(r"\bE[ =]\s*(-?\d+\.\d+)", t)
        if m:
            f.energy = float(m.group(1))
            f.info["origem da energia"] = "comentário do ADTS, Eh"
    m = re.search(r"\brota (\d+) quadro \d+", text[0])
    if m and len(c.frames) > 2 and all(f.energy is not None for f in c.frames):
        e = np.array([f.energy for f in c.frames])
        rel = (e - e[0]) * HARTREE_KCAL
        x, s = follow(c.frames[0].numbers, [f.coords for f in c.frames])
        marks = _extremes(rel, None)
        named = dict((i, n) for i, n, _ in marks)
        t = Track(f"Rota {m.group(1)}", s, rel, [f.copy(coords=q, label=named.get(i, "")) for i, (f, q) in enumerate(zip(c.frames, x))], marks, e, _steps(rel, marks),
                  "O arquivo não dá nome aos pontos: as selas são os máximos de energia. A coordenada de reação foi calculada das geometrias.")
        net = _from_tracks([t], {"arquivo": path.name}, "não informado", "máximo de energia da rota; este arquivo não traz a certificação")
        net.notes = [t.note]
        doc.calculations = [_overview(net, {}, OK, 1, False)]
        doc.calculations[0].title, doc.format = f"Rota {m.group(1)}", "Rota do ADTS (XYZ)"
        return doc
    for f, t in zip(c.frames, text):
        q = re.match(r"(TS ?\d+|M\d+|L\d+)(?: (R|P|I\d+))?\b|Coordinates from ADTS-job \S+ E \S+ (\S+)|(minimo|sela local)(?: (R|P|I\d+))?", t)
        if q:
            f.label = " ".join(v for v in q.groups() if v).replace("minimo", "mínimo")
    c.path, c.kind = None, "estrutura"
    c.title = "Pontos estacionários" if len(c.frames) > 1 else c.frames[0].label or "Ponto estacionário"
    doc.format = "Pontos do ADTS (XYZ)"
    return doc


def read_input(path, progress):
    """Entrada do ADTS: a geometria do reagente e, quando o arquivo está ao lado, a do produto."""
    from . import structures
    L = read_lines(path)
    text = "\n".join(L)
    doc = Document(path, PROGRAM, format="Entrada do ADTS")
    m = re.search(r"^\s*\*\s*xyzfile\s+(-?\d+)\s+(\d+)\s+(.+?)\s*$", text, re.M | re.I)
    c = Calculation("Entrada", "entrada", line=1)
    if m:
        c.charge, c.multiplicity = int(m.group(1)), int(m.group(2))
    given = {k: v.strip("\"'") for k, v in re.findall(r"^\s*(reactant|product)\s+(\S+)", text, re.M | re.I)}
    if m and "reactant" not in given:
        given = {"reactant": m.group(3).strip("\"'"), **given}
    for key, label in (("reactant", "R (reagente dado)"), ("product", "P (produto dado)")):
        q = given.get(key)
        if q is None:
            continue
        f = path.parent / q
        if not f.is_file():
            doc.warnings.append(f"A entrada aponta para {q}, que não está na mesma pasta.")
            continue
        fr = structures.read_xyz(f, progress).calculations[0].frames[-1]
        fr.label = label
        c.frames.append(fr)
    if not c.frames:
        return structures.read_orca_input(path, progress)
    words = re.search(r"^\s*!\s*(.+)$", text, re.M)
    if words:
        c.add("Palavras-chave", words.group(1).strip(), line=text[:words.start()].count("\n") + 1)
    doc.calculations = [c]
    return doc


# .out ------------------------------------------------------------------------------------------------------

_NUM = r"-?\d+\.\d+"


def _sections(L):
    """[(título, primeira linha depois da régua, fim)] das seções entre réguas de '='."""
    at = [i for i in range(len(L) - 2) if L[i].startswith("=====") and L[i + 2].startswith("=====") and L[i + 1].strip() and not L[i + 1].startswith("=")]
    return [(L[i + 1].strip(), i + 3, b) for i, b in zip(at, at[1:] + [len(L)])]


def _value(L, a, b, name):
    """Texto e linha de 'nome   valor' em uma seção."""
    for i in range(a, b):
        if L[i].strip().startswith(name + "  "):
            return L[i].strip()[len(name):].strip(), i + 1
    return None, None


def _find(L, a, b, title):
    return next((i for i in range(a, b) if L[i].strip() == title), None)


def _coords(L, a, b):
    i = _find(L, a, b, "COORDENADAS CARTESIANAS (ANGSTROM)")
    if i is None:
        return None, None, None
    j = next((j for j in range(i + 1, min(b, i + 5)) if len(L[j].split()) == 4), None)
    z, x, _ = xyz_block(L, j) if j is not None else (np.zeros(0), None, 0)
    return (z, x, i + 1) if len(z) else (None, None, None)


def read_out(path, progress):
    L = read_lines(path)
    sec = _sections(L)
    where = {t: (a, b) for t, a, b in sec}
    doc = Document(path, PROGRAM, format="Saída do ADTS")
    m = next((re.search(r"Versao\s+(\S+)", s) for s in L[:40] if "Versao" in s), None)
    doc.version = m.group(1) if m else ""
    a, b = where.get("SISTEMA E METODO", (0, 0))
    get = lambda n: _value(L, a, b, n)[0]
    integer = lambda t: int(t) if t and re.fullmatch(r"-?\d+", t) else None
    solvent, dispersion = get("Solvente"), get("Dispersao")
    method = re.sub(r"^(R|U|RO)KS:", "", get("Metodo") or "") or None
    if method and dispersion and dispersion != "nenhuma":
        method += "-" + dispersion
    level = dict(charge=integer(get("Carga total")), multiplicity=integer(get("Multiplicidade")), method=method, basis=get("Base"),
                 solvation=None if not solvent or solvent.startswith("nenhum") else solvent)
    done = any("ADTS TERMINOU NORMALMENTE" in s for s in L[-20:])
    progress(0.2)
    net = _out_network(L, sec, where, level)
    if net is None:                     # interrompida antes do relatório: mostra o que há
        doc.calculations = [_unfinished(L, sec, where, level)]
        doc.warnings.append("A busca não terminou: este .out ainda não traz selas nem rotas certificadas. São mostradas as estruturas de partida.")
        return doc
    net.provenance = {"arquivo": path.name, "versão do ADTS": doc.version or None}
    progress(0.6)
    points = [q.calc for q in [*net.nodes, *net.edges, *net.candidates] if q.calc.frames]
    _out_routes(L, where, net)
    _beside(path, net, doc)
    for r in net.routes:
        if r["track"] is not None:
            r["track"].steps = _route_steps(net, r)
    status, line = _value(L, *where.get("COMO LER ESTE RESULTADO", (0, 0)), "Situacao:")
    s = next((s.split(":", 1)[1].strip() for s in L[where.get("COMO LER ESTE RESULTADO", (0, 0))[0]:] if s.strip().startswith("Situacao:")), status)
    net.status = (s or "").split(": ", 1)[-1]
    net.notes = [t for t in ("A busca é limitada pelo orçamento: não achar uma rota não prova que ela não existe.",) if s]
    doc.calculations = [_overview(net, level, OK if done else INCOMPLETE, where["PONTOS ESTACIONARIOS"][0] - 2), *points]
    if not done:
        doc.warnings.append("O arquivo não traz a linha final do ADTS: a gravação foi interrompida.")
    missing = [r["id"] for r in net.routes if r["track"] is None or not r["track"].complete]
    if missing:
        doc.warnings.append(f"{', '.join(missing)}: o .out traz a energia ao longo do caminho, mas não as geometrias. Deixe {path.stem}.adts na mesma pasta, ou abra o .adts, para ver a molécula em cada ponto.")
    return doc


def _out_network(L, sec, where, level):
    if "PONTOS ESTACIONARIOS" not in where:
        return None
    a, b = where["PONTOS ESTACIONARIOS"]
    rows = {}
    for i in range(a, b):
        m = re.match(rf"\s+(M\d+|TS\d+|L\d+)\s+(minimo|sela local|sela)\s+({_NUM})\s+({_NUM})\s+({_NUM}|-)\s+({_NUM}|-)(?:\s+(\d+\.\d+)i)?(?:\s+(M\d+) - (M\d+))?", L[i])
        if m:
            rows[m[1]] = m
    if not rows:
        return None
    sections = {t.split()[0]: (t, x, y) for t, x, y in sec if re.match(r"(M|TS|L)\d+\s+-\s", t)}
    nodes, edges, loose = [], [], []
    temperature = next((float(m[1]) for s in L[a:b] for m in [re.search(r"dG a ([\d.]+) K", s)] if m), None)
    said = {}                           # sela → o que o relatório afirma sobre a conexão
    for i in range(*where.get("CAMINHOS DE REACAO INTRINSECOS (IRC)", (0, 0))):
        m = re.match(r"IRC DA (TS\d+)\b", L[i])
        if m:
            said[m[1]] = next((t.strip() for t in L[i + 1:i + 8] if t.strip().startswith("Conexao")), "")
    kept, zero = 0, float(rows["M0"][3]) if "M0" in rows else 0.0
    for name in [k for k in rows if k[0] == "M"] + [k for k in rows if k[0] != "M"]:
        t, x, y = sections.get(name, ("", 0, 0))
        q = _stationary(L, name, t, x, y, level, temperature)
        energy = q.value("Energia eletrônica")
        energy = float(rows[name][3]) if energy is None else energy
        zero = energy if name == "M0" else zero
        rel = (energy - zero) * HARTREE_KCAL        # o texto traz só quatro casas; as energias, dez
        th = {"E": energy, "E0": q.value("E + ponto zero"), "H": q.value("Entalpia H"), "G": q.value("Energia livre G")}
        th = {k: v for k, v in th.items() if v is not None}
        f = q.frames[0] if q.frames else None
        if name[0] == "M":
            role = next((r for k, r in (("REAGENTE", "reagente"), ("PRODUTO", "produto")) if k in t), "intermediário")
            kept += role == "intermediário"
            label = {"reagente": "R", "produto": "P"}.get(role, f"I{kept}")
            q.title = f"{label}, {role} ({name})"
            if f is not None:
                f.label = f"{label} (mínimo {name})"
            nodes.append(Node(name, energy, f, label, role, rel, th, q))
            continue
        at = {n.id: k for k, n in enumerate(nodes)}
        i, j = (at.get(rows[name][k]) for k in (8, 9))
        info = {"frequência imaginária": -float(rows[name][7]) if rows[name][7] else None}
        if name[0] == "L":
            state, note = "candidato", _value(L, x, y, "Observacao")[0]
        else:
            note = said.get(name)
            state = "inconclusivo" if note is None else "certificado" if note.startswith("Conexao certificada") else "candidato"
            note = note or "o arquivo não traz o IRC desta sela"
        certified = state == "certificado"
        e = Edge(name, i, j, energy, f, state, note or "", [], info, rel, th, q)
        link = " e ".join(nodes[k].label for k in _direction(nodes, e)) if None not in (i, j) else None
        if f is not None:
            f.label = f"{name} (sela)" if certified else f"{name} (sela sem conexão certificada)"
        q.title = f"{name}, sela entre {link}" if certified and link else f"{name}, sela sem conexão certificada"
        q.add("Situação no ADTS", state + (f" ({note})" if note else ""))
        if certified and link:
            q.connects = f"Liga {link}, segundo o IRC do ADTS nos dois sentidos"
            q.add("Liga", link, note="IRC do ADTS")
        (loose if name[0] == "L" else edges).append(e)
    return Network(nodes, edges, [], loose, temperature=temperature)


_THERMO = (("E + ponto zero", "E + ponto zero"), ("Entalpia (H)", "Entalpia H"), ("Energia livre de Gibbs (G)", "Energia livre G"))


def _stationary(L, name, title, a, b, level, temperature):
    """Resultados impressos de um ponto estacionário."""
    c = Calculation(title or name, "mínimo" if name[0] == "M" else "ponto de sela", status=OK, line=a - 2 if a else None, end_line=b or None, sought="mínimo" if name[0] == "M" else "sela", **level)
    number = lambda n: (lambda t, i: (float(t.split()[0]), i) if t else (None, None))(*_value(L, a, b, n))
    v, i = number("Energia eletronica")
    c.add("Energia eletrônica", v, "Eh", i)
    v, i = number("Energia relativa a R")
    c.add("Energia relativa a R", v, "kcal/mol", i)
    v, i = number("Norma do gradiente")
    c.add("Norma do gradiente", v, "Eh/bohr", i)
    t, i = _value(L, a, b, "Certificacao")
    c.add("Certificação do ponto", t, line=i)
    for src, dst in _THERMO:
        v, i = number(src)
        c.add(dst, v, "Eh", i, note=f"{temperature:g} K, quasi-RRHO, calculada pelo ADTS" if temperature and dst != "E + ponto zero" else "")
    z, x, i = _coords(L, a, b)
    if z is None:
        return c
    c.frames = [Frame(z, x, energy=c.value("Energia eletrônica"), label=name, line=i)]
    for i in range(a, b):
        s = L[i].split()
        if s[-1:] in (["HOMO"], ["LUMO"]) and len(s) >= 5:
            c.add(f"Energia do {s[-1]}", float(s[2]), "Eh", i + 1)
        elif L[i].strip() == "Cargas de Mulliken":
            q = []
            for t in L[i + 1:b]:
                f = re.findall(rf"[A-Z][a-z]?\d+\s+({_NUM})", t)
                if not f:
                    break
                q += map(float, f)
            if len(q) == len(z):
                c.charges["Mulliken"] = Property(np.array(q), "e", i + 1)
        elif "Momento de dipolo (Debye)" in L[i]:
            f = re.search(rf"x\s*({_NUM})\s+y\s*({_NUM})\s+z\s*({_NUM})", L[i])
            if f:
                c.add("Vetor dipolo", np.array([float(v) for v in f.groups()]), "D", i + 1)
    _out_modes(L, a, b, c)
    return c


def _out_modes(L, a, b, c):
    i = _find(L, a, b, "FREQUENCIAS VIBRACIONAIS")
    if i is None:
        return
    rows = []
    for j in range(i + 1, b):
        m = re.match(rf"\s+\d+\s+({_NUM})\s+({_NUM})\s+({_NUM})", L[j])
        if m:
            rows.append((float(m[1]), float(m[2]), j + 1))
        elif rows:
            break
    if not rows:
        return
    n, k = len(c.frames[0].numbers), len(rows)
    vec = np.full((k, 3 * n), np.nan)
    j = _find(L, a, b, "MODOS NORMAIS")
    while j is not None and j < b:
        head = L[j].split()
        if head[:1] == ["modo"] and all(h.isdigit() for h in head[1:]) and len(head) > 1:
            col = [int(h) - 1 for h in head[1:]]
            r = 0
            while r < 3 * n and j + 1 < b:
                j += 1
                f = L[j].split()
                if len(f) == len(col) + 2 and f[1] in "xyz":
                    vec[col, r] = [float(v) for v in f[2:]]
                    r += 1
                elif r:
                    break
        elif L[j].startswith("  Energia") or "TERMOQUIMICA" in L[j]:
            break
        j += 1
    vec = None if np.isnan(vec).any() else vec.reshape(k, n, 3)
    if vec is not None:
        norm = np.linalg.norm(vec.reshape(k, -1), axis=1)
        vec = vec / np.where(norm > 0, norm, 1)[:, None, None]
    c.modes = Modes(np.array([r[0] for r in rows]), vec, reduced_mass=np.array([r[1] for r in rows]), frame=c.frames[0], line=i + 1, lines=[r[2] for r in rows], origin="saída do ADTS")
    if vec is not None and c.modes.imaginary:
        c.frames[0].info["modo imaginário"] = vec[c.modes.imaginary[0]]


def _tables(L, where):
    """Tabelas do IRC: {(sela, sentido): [(s, E)]}."""
    out, ts, sign = {}, None, None
    a, b = where.get("CAMINHOS DE REACAO INTRINSECOS (IRC)", (0, 0))
    for i in range(a, b):
        m = re.match(r"IRC DA (TS\d+)\b", L[i])
        if m:
            ts = m[1]
            continue
        m = re.match(r"\s+SENTIDO ([+-])", L[i])
        if m:
            sign = 1 if m[1] == "+" else -1
            out[ts, sign] = []
            continue
        m = re.match(rf"\s+\d+\s+(\d+\.\d+)\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$", L[i])
        if m and (ts, sign) in out:
            out[ts, sign].append((float(m[1]), float(m[2])))
    return out


def _out_routes(L, where, net):
    """Rotas do relatório, com a energia de cada ponto do IRC. As geometrias, quando o .out as traz, vêm do trecho no formato do Gaussian."""
    a, b = where.get("ROTAS COMPLETAS DO REAGENTE AO PRODUTO", (0, 0))
    at, ts_at = {n.id: k for k, n in enumerate(net.nodes)}, {e.id: k for k, e in enumerate(net.edges)}
    routes, cur = [], None
    for i in range(a, b):
        m = re.match(rf"ROTA (\d+)\s+-\s+BARREIRA ({_NUM})", L[i])
        if m:
            cur = {"id": f"Rota {m[1]}", "nodes": [], "edges": [], "barrier": float(m[2]), "rank": len(routes) + 1, "line": i + 1, "track": None}
            routes.append(cur)
            continue
        m = re.match(r"\s+(M\d+) -> (TS\d+) -> (M\d+)\s", L[i])
        if m and cur is not None and {m[1], m[3]} <= set(at) and m[2] in ts_at:
            cur["nodes"] += [at[m[1]], at[m[3]]] if not cur["nodes"] else [at[m[3]]]
            cur["edges"].append(ts_at[m[2]])
        elif cur is not None and L[i].strip().startswith("Chegada:"):
            cur["arrival"] = L[i].split(":", 1)[1].strip()
    net.routes = [r for r in routes if r["edges"]]
    tables = _tables(L, where)
    zero = next((n.energy for n in net.nodes if n.role == "reagente"), None)
    for e in net.edges:
        plus, minus = tables.get((e.id, 1)), tables.get((e.id, -1))
        if plus and minus and None not in (e.a, e.b) and zero is not None:
            e.info["irc"] = {e.a: plus, e.b: minus} if e.a != e.b else {}
    for r in net.routes:
        r["track"] = _printed(r, net, zero)
        tops = [net.edges[k].energy for k in r["edges"]]
        if zero is not None and None not in tops:           # o texto arredonda a barreira; as energias vêm com dez casas
            r["barrier"] = (max(tops) - net.nodes[r["nodes"][0]].energy) * HARTREE_KCAL
    _gaussian_part(L, where, net)


def _printed(r, net, zero):
    s, e, fr, marks = [], [], [], []
    for a, k, b in zip(r["nodes"], r["edges"], r["nodes"][1:]):
        t = net.edges[k]
        irc = t.info.get("irc") or {}
        if a not in irc or b not in irc:
            return None
        back, forth = irc[a], irc[b]
        base = (s[-1] if s else 0.0) + back[-1][0]
        if not marks:
            marks.append((0, net.nodes[a].label, False))
        s += [base - q for q, _ in back[::-1]] + [base + q for q, _ in forth[1:]]
        e += [v for _, v in back[::-1]] + [v for _, v in forth[1:]]
        fr += [None] * (len(back) - 1) + [t.frame] + [None] * (len(forth) - 1)
        marks += [(len(e) - len(forth), t.id, True), (len(e) - 1, net.nodes[b].label, False)]
    rel = (np.array(e) - zero) * HARTREE_KCAL
    return Track(r["id"], np.array(s), rel, fr, marks, np.array(e), _steps(rel, marks), "Energias da tabela do IRC no .out; as geometrias dos pontos não estão neste arquivo.")


def _gaussian_part(L, where, net):
    """O .out repete a rota de menor barreira, com geometrias, no formato do Gaussian."""
    from . import gaussian
    a, b = where.get("DADOS PARA VISUALIZADORES", (0, 0))
    starts = [i for i in range(a + 1, b) if L[i].startswith(" #") and L[i - 1].startswith(" ---")]
    if not starts:
        return
    end = starts[1] if len(starts) > 1 else b
    name, names = next((q for q in map(_route_name, L[starts[0]:starts[0] + 12]) if q[0]), (None, None))
    route = next((r for r in net.routes if r["id"] == name), None)
    try:
        c = gaussian._parse(L, starts[0], end, Progress())
    except (ValueError, IndexError):
        return
    if route is None or c.path is None or c.path.energies is None or len(c.path.frames) < 3 or c.path.x is None:
        return
    top = max(net.edges[k].energy for k in route["edges"])
    if abs(float(np.max(c.path.energies)) - top) > 1e-6:
        return
    zero = next(n.energy for n in net.nodes if n.role == "reagente")
    rel = (np.asarray(c.path.energies) - zero) * HARTREE_KCAL
    marks = _extremes(rel, [net.nodes[route["nodes"][0]].label, *(v for k, n in zip(route["edges"], route["nodes"][1:]) for v in (net.edges[k].id, net.nodes[n].label))])
    x, _ = follow(c.path.frames[0].numbers, [f.coords for f in c.path.frames])
    named = {i: n for i, n, _ in marks}
    fr = [f.copy(coords=q, label=named.get(i, "")) for i, (f, q) in enumerate(zip(c.path.frames, x))]
    for i, n, ts in marks:
        if ts:
            fr[i].info["sela"] = n
    route["track"] = Track(route["id"], np.asarray(c.path.x) - c.path.x[0], rel, fr, marks, np.asarray(c.path.energies), _steps(rel, marks), "Geometrias do trecho que o .out repete no formato do Gaussian.")


def _beside(path, net, doc):
    """Completa o relatório com o .adts ou os _trj.xyz da mesma busca, quando estão na mesma pasta e têm as mesmas energias."""
    f = path.with_suffix(".adts")
    if f.is_file() and container(f) == "adts":
        try:
            with _Box(f) as box:
                other = _read(f, box, Progress()).calculations[0].network
        except (ReadError, ValueError, KeyError):
            other = None
        if other is not None and _same(net, other):
            for a, b in zip([*net.nodes, *net.edges, *net.candidates], [*other.nodes, *other.edges, *other.candidates]):
                if b.calc is not None and b.calc.wavefunction is not None:
                    a.calc.wavefunction, a.calc.orbitals = b.calc.wavefunction, b.calc.orbitals
                    a.calc.add("Função de onda", f.name, note="arquivo da mesma busca, na mesma pasta")
                if isinstance(a, Edge):
                    a.track, a.branches = b.track, b.branches
            for r in net.routes:
                q = next((q for q in other.routes if q["edges"] == r["edges"] and q["nodes"] == r["nodes"]), None)
                if q is not None and q["track"] is not None:
                    r["track"] = q["track"]
            net.provenance["geometrias dos caminhos e orbitais"] = f.name
            return
        doc.warnings.append(f"{f.name}, na mesma pasta, não corresponde a este .out e não foi usado.")
    for r in net.routes:
        t = r["track"]
        q = path.with_name(f"{path.stem}_{r['id'].lower().replace(' ', '')}_trj.xyz")
        if t is not None and t.complete or not q.is_file():
            continue
        try:
            k = read_xyz(q, Progress()).calculations[0].network.routes[0]["track"]
        except (ReadError, ValueError, AttributeError, IndexError):
            continue
        zero = next(n.energy for n in net.nodes if n.role == "reagente")
        names = [net.nodes[r["nodes"][0]].label, *(v for e, n in zip(r["edges"], r["nodes"][1:]) for v in (net.edges[e].id, net.nodes[n].label))]
        if abs(k.energies.max() - max(net.edges[e].energy for e in r["edges"])) > 1e-6:
            continue
        rel = (k.energies - zero) * HARTREE_KCAL
        marks = _extremes(rel, names)
        for i, n, ts in marks:
            k.frames[i].label = n
            if ts:
                k.frames[i].info["sela"] = n
        r["track"] = Track(r["id"], k.s, rel, k.frames, marks, k.energies, _steps(rel, marks), f"Geometrias de {q.name}.")
        net.provenance["geometrias dos caminhos"] = "_trj.xyz da mesma pasta"


def _same(a, b):
    p, q = ([*n.nodes, *n.edges, *n.candidates] for n in (a, b))
    return len(p) == len(q) and all(x.id == y.id and None not in (x.energy, y.energy) and abs(x.energy - y.energy) < 1e-8 for x, y in zip(p, q))


def _unfinished(L, sec, where, level):
    c = Calculation("Busca interrompida ou em andamento", "busca de selas", status=INCOMPLETE, line=1, **level)
    for title, label in (("REAGENTE (R) DADO", "R (reagente dado)"), ("PRODUTO (P) DADO", "P (produto dado)")):
        if title in where:
            z, x, i = _coords(L, *where[title])
            if z is not None:
                c.frames.append(Frame(z, x, label=label, line=i))
    a, b = where.get("BUSCA", (0, 0))
    n = [int(m[1]) for m in (re.match(rf"\s+(\d+)\s+{_NUM}\s+{_NUM}\s+\S+e", s) for s in L[a:b]) if m]
    c.add("Cálculos de energia e gradiente feitos", max(n) if n else None)
    seen = sum(bool(re.search(r">> certificacao TS: certified", s)) for s in L[a:b])
    c.add("Selas com um autovalor negativo até aqui", seen, note="linhas ‘certificacao TS’ da busca; a conexão ainda não foi confirmada")
    if not c.frames:
        raise ReadError("a saída do ADTS termina antes das geometrias")
    return c
