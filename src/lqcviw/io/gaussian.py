"""Leitor nativo de saídas Gaussian (09/16): Link1, otimizações, frequências, IRC, scans, TD e RMN."""
import re

import numpy as np

from ..core.model import (FAILED, INCOMPLETE, OK, Calculation, Document, Frame, Modes, Orbitals, Path_, Property, ReadError,
                          Transitions)
from ..core.units import EV_CM
from .text import last_float, num, read_lines

_SCF = re.compile(r"SCF Done:\s+E\((\S+)\)\s*=\s*(-?\d+\.\d+(?:D[+-]\d+)?)", re.I)
_POST = [(re.compile(r"\bEUMP2\s*=\s*(\S+)"), "MP2"), (re.compile(r"\bEUMP3=\s*(\S+)"), "MP3"),
         (re.compile(r"\bUMP4\(SDTQ\)=\s*(\S+)"), "MP4"), (re.compile(r"\bUMP4\(SDQ\)=\s*(\S+)"), "MP4SDQ"), (re.compile(r"\bMP5 =\s*(\S+)"), "MP5"),
         (re.compile(r"\bE\(CORR\)=\s*(\S+)"), "CCSD"), (re.compile(r"\bCCSD\(T\)=\s*(\S+)"), "CCSD(T)")]


def looks_like(head):
    return "Entering Gaussian System" in head or "Gaussian, Inc." in head or "This is part of the Gaussian" in head


def read(path, progress):
    L = read_lines(path)
    doc = Document(path, "Gaussian", format="Saída Gaussian")
    m = next((re.match(r"\s*Gaussian\s+(\d+):\s+(\S+)", ln) for ln in L[:400] if re.match(r"\s*Gaussian\s+\d+:", ln)), None)
    if m:
        doc.version = f"{m.group(1)} ({m.group(2)})"
    # Cada seção de rota ('#...' entre linhas tracejadas) inicia uma etapa.
    starts = [i for i in range(1, len(L)) if L[i].startswith(" #") and L[i - 1].startswith(" ---")]
    bounds = starts or [0]
    for n, (a, b) in enumerate(zip(bounds, bounds[1:] + [len(L)])):
        progress(0.1 + 0.9 * a / max(1, len(L)))
        c = _parse(L, a, b, progress)
        previous = doc.calculations[-1] if doc.calculations else None
        if previous is not None and not c.frames and previous.frames:
            # Link com geom=allcheck sem reimpressão da geometria.
            f = previous.frames[-1].copy(energy=c.energy)
            c.frames = [f]
            c.warnings.append("Geometria herdada da etapa anterior (geom=allcheck).")
        c.title = f"Etapa {n + 1}: {c.kind}" if len(bounds) > 1 else c.kind.capitalize()
        doc.calculations.append(c)
    return doc


def _route(L, a, b):
    parts, i = [], a
    while i < b and not L[i].startswith(" ---"):
        parts.append(L[i][1:].rstrip("\n"))
        i += 1
    return "".join(parts).strip()


def _level(c, route):
    c.add("Rota", route, "", c.line)
    for tok in route.split():
        t = tok.strip("#").lower()
        if "/" in tok and not t.startswith(("iop", "geom", "scrf")):
            parts = tok.lstrip("#pPtTnN").split("/") if tok.startswith("#") else tok.split("/")
            c.method, c.basis = parts[0], parts[1]
            break
    m = re.search(r"scrf\s*=?\s*\(?([^)\s]*)", route, re.I)
    if m:
        opts = m.group(1).split(",")
        model = next((o.upper() for o in opts if o.lower() in ("smd", "pcm", "cpcm", "iefpcm", "ipcm", "scipcm", "dipole")), "PCM")
        solv = next((o.split("=")[1] for o in opts if o.lower().startswith("solvent=")), "água")
        c.solvation = f"{model}, {solv}"
    if re.search(r"empiricaldispersion\s*=\s*(\w+)", route, re.I) and c.method:
        c.method += "-" + re.search(r"empiricaldispersion\s*=\s*(\w+)", route, re.I).group(1).upper().replace("GD", "D")


def _orientation(L, i, b):
    """Bloco 'Center Number Type X Y Z' após o título."""
    j, z, xyz = i + 5, [], []
    while j < b:
        f = L[j].split()
        if len(f) < 5 or not f[0].isdigit():
            break
        z.append(max(0, int(f[1])))
        xyz.append([float(v) for v in f[-3:]])
        j += 1
    keep = [k for k, v in enumerate(z) if v >= 0]
    return np.array(z)[keep], np.array(xyz).reshape(-1, 3), j


def _parse(L, a, b, progress):
    c = Calculation(line=a + 1, end_line=b)
    route = _route(L, a, b)
    _level(c, route)
    low = route.lower()
    scanned = {}
    std, inp, marks = [], [], []        # marks: eventos ordenados que dependem da geometria corrente
    energy, e_line, post = None, None, None
    freq_sets, eig = [], {}
    trans = []
    conv = []
    irc = []
    irc_dir = 0
    i = a
    done = False
    while i < b:
        ln = L[i]
        if (i & 8191) == 0:
            progress(0.1 + 0.9 * i / len(L))
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s in ("Standard orientation:", "Input orientation:", "Z-Matrix orientation:"):
            z, xyz, j = _orientation(L, i, b)
            if len(z):
                f = Frame(z, xyz, line=i + 1)
                (std if s[0] == "S" else inp).append(f)
                marks.append(("geom", s[0], f))
            i = j
            continue
        if ln.startswith(" SCF Done:"):
            m = _SCF.search(ln)
            if m:
                energy, e_line, post = num(m.group(2)), i + 1, None
                marks.append(("e", energy))
                if c.method is None:
                    c.method = m.group(1)
        elif ("EUMP" in ln or " MP5 =" in ln or "UMP4" in ln or "CORR)=" in ln or "CCSD(T)=" in ln):
            for rx, name in _POST:
                m = rx.search(ln)
                if m and num(m.group(1)) is not None:
                    # E(CORR) aparece em iterações: vale a última.
                    energy, e_line, post = num(m.group(1)), i + 1, name
                    marks.append(("e", energy))
        elif s.startswith("Charge =") and "Multiplicity" in s and c.charge is None:
            m = re.search(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", s)
            if m:
                c.charge, c.multiplicity = int(m.group(1)), int(m.group(2))
        elif s.startswith("Item ") and "Threshold" in s:
            crit, j = {}, i + 1
            while j < b and j < i + 5:
                m = re.match(r"\s*(\w+)\s+(Force|Displacement)\s+(\S+)\s+(\S+)\s+(YES|NO)", L[j])
                if m and num(m.group(3)) is not None:
                    crit[f"{m.group(1)} {m.group(2)}"] = (num(m.group(3)), num(m.group(4)), m.group(5) == "YES")
                j += 1
            if crit:
                conv.append(crit)
            i = j
            continue
        elif "Stationary point found" in s:
            done = True
            marks.append(("ponto", True))
        elif s.startswith(("Number of steps exceeded", "-- Number of steps exceeded")):
            marks.append(("ponto", False))
        elif s.startswith("Frequencies --"):
            i = _freq_block(L, i, b, freq_sets, len((std or inp)[-1].numbers) if (std or inp) else 0)
            continue
        elif s.startswith("Harmonic frequencies"):
            freq_sets.clear()
        elif s.startswith("Alpha  occ. eigenvalues") or s.startswith("Alpha virt. eigenvalues") or s.startswith(("Beta  occ. eigenvalues", "Beta virt. eigenvalues")):
            if s.startswith("Alpha  occ") and eig.get("closed"):
                eig = {}
            j = i
            while j < b and "eigenvalues --" in L[j]:
                t = L[j].strip()
                key = ("A" if t[0] == "A" else "B") + ("o" if " occ." in t else "v")
                raw = L[j].split("--", 1)[1][1:]
                # Campos F10.5 podem colar quando há energias ≤ −100 Eh.
                eig.setdefault(key, []).extend(num(raw[k:k + 10]) for k in range(0, len(raw.rstrip()), 10) if raw[k:k + 10].strip())
                j += 1
            eig.setdefault("line", i + 1)
            eig["closed"] = "Bv" in eig or not (j < b and "Beta" in L[j])
            i = j
            continue
        elif re.match(r"(Mulliken|Lowdin|APT|ESP) (atomic )?charges( and spin densities)?:?$", s):
            i = _charges(L, i, b, c, s)
            continue
        elif s.startswith("Hirshfeld charges, spin densities, dipoles, and CM5"):
            i = _hirshfeld(L, i, b, c)
            continue
        elif s.startswith("Dipole moment (field-independent basis, Debye)") and i + 1 < b:
            v = re.findall(r"[XYZ]=\s*(-?\d+\.\d+)", L[i + 1])
            t = re.search(r"Tot=\s*(-?\d+\.\d+)", L[i + 1])
            if len(v) == 3 and t:
                from ..core.units import AU_DEBYE
                c.add("Vetor dipolo", np.array([float(x) for x in v]) / AU_DEBYE, "ua", i + 2)
                c.add("Momento dipolar", float(t.group(1)), "D", i + 2)
        elif s.startswith("Excited State"):
            m = re.match(r"Excited State\s+(\d+):\s+(\S+)\s+(-?\d+\.\d+) eV\s+(-?\d+\.\d+) nm\s+f=\s*(-?\d+\.\d+)", s)
            if m:
                if int(m.group(1)) == 1:
                    trans.clear()
                trans.append((int(m.group(1)), float(m.group(3)) * EV_CM, float(m.group(5)), m.group(2), i + 1, _parts(L, i + 1, b)))
        elif "R(length)" in s and "state" in s:
            rot, j = {}, i + 1
            while j < b:
                f = L[j].split()
                if len(f) < 5 or not f[0].isdigit():
                    break
                rot[int(f[0])] = num(f[-1]) if len(f) == 5 else num(f[4])
                j += 1
            c.info_rot = rot
            i = j
            continue
        elif "Magnetic shielding tensor (ppm)" in s:
            rows, rows_last, j = [], i, i + 1
            while j < b:
                m = re.match(r"\s*(\d+)\s+[A-Z][a-z]?\s+Isotropic =\s*(-?\d+\.\d+)\s+Anisotropy =\s*(-?\d+\.\d+)", L[j])
                if m:
                    rows.append((int(m.group(1)) - 1, float(m.group(2)), float(m.group(3))))
                elif rows and j > rows_last + 6:
                    break
                if m:
                    rows_last = j
                j += 1
            if rows:
                c.shieldings = Property(rows, "ppm", i + 1)
        elif s.startswith("Temperature ") and "Pressure" in s:
            v = re.findall(r"\d+\.\d+", s)
            c.add("Temperatura", float(v[0]), "K", i + 1)
            c.add("Pressão", float(v[1]), "atm", i + 1)
        elif s.startswith("Zero-point correction="):
            c.add("Energia de ponto zero", num(s.split("=")[1].split()[0]), "Eh", i + 1)
        elif s.startswith("Sum of electronic and thermal Energies="):
            c.add("Energia interna U", last_float(s), "Eh", i + 1)
        elif s.startswith("Sum of electronic and thermal Enthalpies="):
            c.add("Entalpia H", last_float(s), "Eh", i + 1)
        elif s.startswith("Sum of electronic and thermal Free Energies="):
            c.add("Energia livre G", last_float(s), "Eh", i + 1)
        elif s.startswith("Following the Reaction Path in the"):
            irc_dir = 1 if "FORWARD" in s else -1
        elif s.startswith("Calculation of FORWARD path complete"):
            irc_dir = -1
        elif s.startswith("Calculation of REVERSE path complete"):
            irc_dir = 1
        elif s.startswith("Rxn path following direction ="):
            irc_dir = 1 if "Forward" in s else -1
        elif s.startswith("Point Number:") and "Path Number:" in s:
            m = re.search(r"Point Number:\s*(\d+)\s+Path Number:\s*(\d+)", s)
            irc.append([int(m.group(1)), int(m.group(2)), None, irc_dir, None])
            marks.append(("irc", irc[-1]))
        elif s.startswith("NET REACTION COORDINATE UP TO THIS POINT") and irc:
            irc[-1][2] = last_float(s)
        elif s.startswith("Summary of the potential surface scan"):
            head, rows, j = L[i + 1].split(), [], i + 3
            while j < b and L[j].split() and L[j].split()[0].isdigit():
                rows.append([num(t) for t in L[j].split()])
                j += 1
            if rows and all(None not in r and len(r) == len(head) for r in rows):
                c.add("Tabela do scan", np.array(rows), "", i + 1, note=" ".join(head))
            i = j
            continue
        elif s.startswith("Summary of Optimized Potential Surface Scan"):
            shift = re.search(r"add\s+(-?\d+\.\d+)", s)
            relaxed, i = _surface(L, i + 1, b)
            if relaxed:
                if shift:
                    relaxed["Eigenvalues"] = [e + float(shift[1]) for e in relaxed.get("Eigenvalues", [])]
                c.add("Tabela do scan relaxado", relaxed, "", i + 1)
            continue
        elif "!    Initial Parameters    !" in s:
            for j in range(i + 5, b):
                m = re.match(r"^ !\s+(\S+)\s+([RAD])\(([\d,]+)\)\s+(-?\d+\.\d+)\s+Scan", L[j])
                if m:
                    t, u = {"R": ("d", "Å"), "A": ("∠", "°"), "D": ("φ", "°")}[m[2]]
                    scanned[m[1]] = f"{t}({m[3].replace(',', '–')}) ({u})"
                elif L[j].strip().startswith("---") and j > i + 5:
                    break
        elif s.startswith("S**2 before annihilation"):
            v = re.findall(r"-?\d+\.\d+", s)
            c.add("⟨S²⟩", float(v[0]), "", i + 1, note=f"após aniquilação: {v[1]}" if len(v) > 1 else "")
        i += 1
    if re.search(r"\b(bomd|admp)\b", low):
        c.warnings.append("Dinâmica BOMD/ADMP: apenas as geometrias impressas em blocos de orientação são lidas; a trajetória não é importada.")
    tail = "\n".join(L[max(a, b - 60):b])
    c.status = FAILED if "Error termination" in tail else OK if "Normal termination" in tail or b < len(L) else INCOMPLETE
    if c.status in (FAILED, INCOMPLETE):
        c.warnings.append("Cálculo sem término normal: os dados abaixo são os disponíveis até a interrupção.")
    use = std if std and len(std) >= len(inp) else inp or std
    if "irc" in low and inp:
        use = inp                       # a orientação de entrada é contínua ao longo do caminho
    _bind(c, use, marks)
    if energy is not None:
        c.add("Energia eletrônica", energy, "Eh", e_line, note=post or "SCF")
    c.convergence = conv
    if freq_sets:
        _finish_modes(c, freq_sets, (std or inp)[-1] if (std or inp) else None)
    if eig.get("Ao"):
        _finish_orbitals(c, eig)
    if trans:
        rot = getattr(c, "info_rot", {})
        c.transitions = Transitions(np.array([t[1] for t in trans]), np.array([t[2] for t in trans]),
                                    np.array([rot.get(t[0], np.nan) for t in trans], float) if rot else None,
                                    [f"{t[0]} ({t[3]})" for t in trans], trans[0][4], [[(s, o, v, w * w) for s, o, v, w in t[5]] for t in trans] if any(t[5] for t in trans) else None)
        c.transitions.amps = [t[5] for t in trans] if c.transitions.parts else None
    _kind(c, low, marks, irc, done, use, scanned)
    if re.search(r"\bopt\b", low):
        c.sought = "sela" if re.search(r"\bopt\s*=?\s*\(?[^)\s]*\b(ts|qst[23]|saddle)\b", low) else "mínimo"
    return c


def _bind(c, frames, marks):
    ids = {id(f) for f in frames}
    current = None
    for m in marks:
        if m[0] == "geom" and id(m[2]) in ids:
            current = m[2]
        elif m[0] == "e" and current is not None:
            current.energy = m[1]
        elif m[0] == "ponto" and current is not None:
            current.info["convergido"] = m[1]
            current.info["fim_de_ponto"] = True
        elif m[0] == "irc" and current is not None:
            m[1][4] = current
    # Reimpressões idênticas (fim de otimização, L601) não são novas geometrias.
    out = []
    for f in frames:
        if out and len(out[-1].numbers) == len(f.numbers) and np.abs(out[-1].coords - f.coords).max() < 1e-6:
            if f.energy is not None and out[-1].energy is None:
                out[-1].energy = f.energy
            out[-1].info.update(f.info)
            f.info["duplicata_de"] = out[-1]
            continue
        out.append(f)
    for k, f in enumerate(out):
        f.label = f"Geometria {k + 1}"
    c.frames = out


def _surface(L, i, b):
    """Resumo de varredura relaxada: {parâmetro: valores}. Colunas de largura fixa, que podem vir coladas."""
    out = {}
    while i < b:
        f = L[i].split()
        if f and all(t.isdigit() for t in f):
            i += 1
            continue
        t = re.match(r"^\s+(\S+)\s+(?:--\s+)?(-?\d.*)$", L[i])
        v = re.findall(r"-?\d+\.\d{5}", t[2]) if t else None
        if not v:
            break
        out.setdefault(t[1], []).extend(float(x) for x in v)
        i += 1
    return out, i


def _kind(c, low, marks, irc, done, use, scanned):
    points = [r for r in irc if r[4] is not None]
    if points and "irc" in low:
        c.kind = "IRC"
        uniq, seen = [], set()
        for n, path, s, d, f in points:
            f = f.info.get("duplicata_de", f)
            if n == 0:
                key, x = "ts", 0.0
            elif s is None:
                continue
            else:
                sign = d if d else (1 if path == 1 else -1)
                key, x = (sign, n), sign * s
            if key in seen:
                continue
            seen.add(key)
            uniq.append((x, f))
        uniq.sort(key=lambda t: t[0])
        frames = [f for _, f in uniq]
        e = [f.energy for f in frames]
        if None not in e and len(frames) > 1:
            xs = np.array([x for x, _ in uniq])
            ts = int(np.argmin(np.abs(xs)))
            c.path = Path_("irc", frames, xs, "Coordenada de reação (u½·bohr)", np.array(e), ts)
        return
    if "scan" in low or "modredundant" in low or sum(m[0] == "ponto" for m in marks) > 1:
        ends = [f for f in c.frames if f.info.get("fim_de_ponto")]
        table = c.value("Tabela do scan")
        relaxed = c.props.pop("Tabela do scan relaxado", None)
        if len(ends) <= 1 and table is not None and len(table) == len(c.frames):
            ends = c.frames
        if len(ends) > 1:
            c.kind = "scan"
            x = table[:, 1] if table is not None and len(table) == len(ends) else np.arange(1, len(ends) + 1.0)
            c.path = Path_("scan", ends, x, "Coordenada varrida" if table is not None else "Ponto do scan",
                           np.array([np.nan if f.energy is None else f.energy for f in ends]))
            if table is not None and len(table) == len(ends):
                names = c.props["Tabela do scan"].note.split()[1:]
                units = {"R": " (Å)", "A": " (°)", "D": " (°)"}
                c.path.scan = [(n + units.get(n[0].upper(), ""), table[:, k + 1]) for k, n in enumerate(names) if n not in ("SCF", "HF", "MP2", "CCSD") and len(np.unique(table[:, k + 1])) > 1 and k + 2 < table.shape[1]]
            elif relaxed is not None:
                v = relaxed.value
                e = np.array(v.get("Eigenvalues", []))
                if len(e) == len(ends) and np.nanmax(np.abs(e - c.path.energies)) < 2e-4:
                    c.path.scan = [(scanned[k], np.array(v[k])) for k in scanned if len(v.get(k, ())) == len(ends)]
            if c.path.scan and len(c.path.scan) == 1:
                c.path.x_label, c.path.x = c.path.scan[0]
            elif c.path.scan:
                c.path.x, c.path.x_label = np.arange(1, len(ends) + 1.0), "Ponto da varredura"
            return
    freq = c.modes is not None
    if c.convergence and len(c.frames) > 1 or re.search(r"\bopt\b|\bopt[=(]", low):
        ts = re.search(r"opt\s*=?\s*\(?[^)\s]*\b(ts|qst2|qst3)\b", low)
        c.kind = "otimização" + (" de TS" if ts else "") + (" + frequências" if freq else "")
        c.path = Path_("opt", c.frames, None, "Ciclo", None)
        c.add("Otimização", "convergida" if done else "não convergida")
    elif freq:
        c.kind = "frequências"
    elif c.transitions is not None:
        c.kind = "estados excitados"
    elif c.shieldings is not None:
        c.kind = "RMN"
    else:
        c.kind = "ponto único"


def _freq_block(L, i, b, sets, n):
    f = [num(t) for t in L[i].split("--")[1].split()]
    hp = i > 1 and "Reduced masses ---" in "".join(L[i + 1:i + 3])
    block = {"f": f, "line": i + 1, "sym": L[i - 1].split()}
    j = i + 1
    while j < b and j < i + 30:
        s = L[j].strip()
        if s.startswith("Red. masses") or s.startswith("Reduced masses"):
            block["mu"] = [num(t) for t in re.split(r"-{2,}", s)[1].split()]
        elif s.startswith("IR Inten"):
            block["ir"] = [num(t) for t in re.split(r"-{2,}", s)[1].split()]
        elif s.startswith("Rot. str."):
            block["vcd"] = [num(t) for t in re.split(r"-{2,}", s)[1].split()]
        elif s.startswith("Raman Activ"):
            block["raman"] = [num(t) for t in re.split(r"-{2,}", s)[1].split()]
        elif s.startswith("Depolar (P)"):
            block["dep"] = [num(t) for t in re.split(r"-{2,}", s)[1].split()]
        elif s.startswith("Atom  AN") or s.startswith("Atom AN"):
            v = []
            for k in range(n):
                t = L[j + 1 + k].split() if j + 1 + k < b else []
                if len(t) < 2 + 3 * len(f):
                    v = None
                    break
                v.append([num(x) for x in t[2:2 + 3 * len(f)]])
            if v:
                block["v"] = np.array(v).reshape(n, len(f), 3).transpose(1, 0, 2)
                j += n
            j += 1
            break
        elif s.startswith("Coord Atom Element"):
            v = []
            for k in range(3 * n):
                t = L[j + 1 + k].split() if j + 1 + k < b else []
                if len(t) < 3 + len(f):
                    v = None
                    break
                v.append([num(x) for x in t[3:3 + len(f)]])
            if v:
                block["v"] = np.array(v).T.reshape(len(f), n, 3)
                j += 3 * n
            j += 1
            hp = True
            break
        elif s.startswith("Frequencies --"):
            break
        j += 1
    block["hp"] = hp
    sets.append(block)
    return j


def _finish_modes(c, sets, frame):
    # freq=hpmodes imprime os modos duas vezes; mantém-se a versão de maior precisão.
    hp = [s for s in sets if s["hp"]]
    use = hp if hp and "v" in hp[0] else [s for s in sets if not s["hp"]] or sets
    low = [s for s in sets if not s["hp"]]
    f = np.array([v for s in use for v in s["f"]], float)

    def join(key, source):
        if all(key in s for s in source):
            v = np.array([x for s in source for x in s[key]], float)
            return v if len(v) == len(f) else None
        return None
    vec = np.concatenate([s["v"] for s in use]) if all("v" in s for s in use) else None
    if vec is not None:
        norm = np.linalg.norm(vec.reshape(len(vec), -1), axis=1)
        vec = vec / np.where(norm > 0, norm, 1)[:, None, None]
    lines = [s["line"] for s in use for _ in s["f"]]
    sym = [x for s in use for x in s["sym"]]
    c.modes = Modes(f, vec, join("ir", use), join("raman", use) if join("raman", use) is not None else join("raman", low),
                    join("mu", use), sym if len(sym) == len(f) else None, frame, use[0]["line"], lines=lines,
                    depolarization=join("dep", use) if join("dep", use) is not None else join("dep", low),
                    vcd=join("vcd", use) if join("vcd", use) is not None else join("vcd", low))


def _finish_orbitals(c, eig):
    ao, av = eig.get("Ao", []), eig.get("Av", [])
    al = [v for v in ao + av]
    if None in al:
        return
    beta = "Bo" in eig or "Bv" in eig
    occ = 1.0 if beta else 2.0
    bo, bv = eig.get("Bo", []), eig.get("Bv", [])
    if beta and None in bo + bv:
        return
    c.orbitals = Orbitals(np.array(al), np.array([occ] * len(ao) + [0.0] * len(av)),
                          np.array(bo + bv) if beta else None,
                          np.array([1.0] * len(bo) + [0.0] * len(bv)) if beta else None, eig["line"])


def _charges(L, i, b, c, title):
    name = {"Mulliken": "Mulliken", "Lowdin": "Löwdin", "APT": "APT", "ESP": "ESP"}[title.split()[0]]
    q, sp, j = [], [], i + 2
    while j < b:
        m = re.match(r"\s*(\d+)\s+[A-Z][a-z]?\s+(-?\d+\.\d+)(?:\s+(-?\d+\.\d+))?\s*$", L[j])
        if not m or int(m.group(1)) != len(q) + 1:
            break
        q.append(float(m.group(2)))
        if m.group(3):
            sp.append(float(m.group(3)))
        j += 1
    if q:
        c.charges[name] = Property(np.array(q), "e", i + 1)
        if len(sp) == len(q):
            c.spins[name] = Property(np.array(sp), "e", i + 1)
    return j


def _hirshfeld(L, i, b, c):
    h, cm5, sp, j = [], [], [], i + 2
    while j < b:
        f = L[j].split()
        if len(f) < 8 or not f[0].isdigit():
            break
        h.append(num(f[2]))
        sp.append(num(f[3]))
        cm5.append(num(f[7]))
        j += 1
    if h and None not in h + cm5:
        c.charges["Hirshfeld"] = Property(np.array(h), "e", i + 1)
        c.charges["CM5"] = Property(np.array(cm5), "e", i + 1)
        if any(sp):
            c.spins["Hirshfeld"] = Property(np.array(sp), "e", i + 1)
    return j


# Entradas .gjf/.com ---------------------------------------------------------------------------------

def read_input(path, progress):
    from ..core.elements import atomic_number
    L = read_lines(path)
    doc = Document(path, "Gaussian", format="Entrada Gaussian")
    i = 0
    while i < len(L) and not L[i].startswith("#"):
        i += 1
    route = []
    while i < len(L) and L[i].strip():
        route.append(L[i].strip())
        i += 1
    while i < len(L) and not re.match(r"^\s*-?\d+[ ,]+\d+(\s|$)", L[i]):
        i += 1
    if i >= len(L):
        if re.search(r"geom\s*=?\s*\(?\s*(allcheck|check)", " ".join(route), re.I):
            raise ReadError("esta entrada busca a geometria no arquivo de checkpoint (geom=check). Abra o .fchk ou a saída (.log) do cálculo anterior")
        raise ValueError("entrada Gaussian sem carga e multiplicidade")
    q, m = [int(v) for v in re.findall(r"-?\d+", L[i])[:2]]
    z, xyz, froz = [], [], []
    i += 1
    start = i
    while i < len(L) and L[i].strip():
        f = re.split(r"[\s,]+", L[i].strip())
        sym = re.split(r"[(\-]", f[0])[0]
        vals = f[1:]
        if len(vals) >= 4 and vals[0] in ("0", "-1"):
            froz.append(vals[0] == "-1")
            vals = vals[1:]
        else:
            froz.append(False)
        try:
            p = [float(v) for v in vals[:3]]
        except ValueError:
            p = []
        if len(p) != 3 or not all("." in v for v in vals[:3]):
            return _zmatrix(doc, L, start, q, m, route)
        z.append(atomic_number(sym))
        xyz.append(p)
        i += 1
    c = Calculation("Estrutura de entrada", "entrada", [Frame(z, xyz, label="Entrada", line=start)], q, m, line=1)
    if any(froz):
        c.frames[0].info["congelados"] = [k for k, v in enumerate(froz) if v]
    _level(c, " ".join(route))
    doc.calculations = [c]
    return doc


def _zmatrix(doc, L, start, q, m, route):
    """Entrada em matriz Z: átomos até a linha vazia, depois variáveis e constantes. Uma variável com varredura vale o primeiro valor."""
    from .inputs import atoms, zmatrix_variables
    end = next((i for i in range(start, len(L)) if not L[i].strip()), len(L))
    rows = []
    for ln in L[start:end]:
        f = re.split(r"[\s,]+", ln.strip())
        if re.match(r"(variables|constants):?$", f[0], re.I):
            end = L.index(ln, start)
            break
        f[0] = re.split(r"[(\-]", f[0])[0]
        if len(rows) > 2 and len(f) > 7 and f[7] not in ("0",):
            raise ValueError("esta matriz Z usa dois ângulos no lugar do diedro, e não é lida")
        rows.append(f)
    rest = []
    for ln in L[end:]:
        t = ln.strip()
        if t and not re.match(r"[A-Za-z_]\w*(\s*=\s*|\s+)-?\d*\.?\d+", t) and not re.match(r"(variables|constants):?$", t, re.I):
            break
        rest.append(t)
    f = atoms(rows, zmatrix_variables(rest))
    if not f:
        raise ValueError("matriz Z sem átomos")
    f[0].label, f[0].line = "Entrada", start
    c = Calculation("Estrutura de entrada", "entrada", f, q, m, line=1)
    _level(c, " ".join(route))
    doc.calculations = [c]
    return doc


def _parts(L, j, b):
    """Amplitudes de um estado. O Gaussian normaliza a soma dos quadrados a ½ em camada fechada e a 1 em camada aberta."""
    out = []
    while j < b:
        m = re.match(r"\s*(\d+)([AB]?)\s*->\s*(\d+)([AB]?)\s+(-?\d+\.\d+)\s*$", L[j])
        if m:
            out.append((int(m[2] == "B"), int(m[1]) - 1, int(m[3]) - 1, float(m[5]) * (1 if m[2] else 2 ** 0.5)))
        elif "<-" not in L[j]:
            break
        j += 1
    return out
