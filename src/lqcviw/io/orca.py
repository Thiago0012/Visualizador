"""Leitor nativo de saídas ORCA (4.x, 5.x, 6.x), inclusive múltiplos jobs, NEB, IRC, scans e arquivos truncados."""
import re

import numpy as np

from ..core.model import (FAILED, INCOMPLETE, OK, Calculation, Document, Frame, Modes, Orbitals, Path_, Property,
                          Transitions)
from ..core.units import EV_CM, HARTREE_EV
from .text import last_float, matrix_blocks, num, read_lines, xyz_block

_JOB = re.compile(r"JOB NUMBER\s+(\d+)")
_COMPOUND = re.compile(r"^\s*(?:COMPOUND JOB|\*+\s*COMPOUND JOB)\s+(\d+)", re.I)
_MAYER = re.compile(r"B\(\s*(\d+)-\w+\s*,\s*(\d+)-\w+\s*\)\s*:\s*(-?\d+\.\d+)")
_METHODS = ("dlpno-ccsd(t)", "dlpno-ccsd(t1)", "dlpno-ccsd", "ccsd(t)", "ccsd", "ri-mp3", "mp3", "dlpno-mp2", "ri-mp2", "mp2", "casscf", "nevpt2",
            "gfn2-xtb", "gfn1-xtb", "gfn0-xtb", "xtb2", "xtb1", "xtb", "gfn-ff", "xtbff", "r2scan-3c", "b97-3c", "pbeh-3c", "hf-3c", "wb97x-3c",
            "b3lyp", "b3lyp/g", "pbe0", "pbe", "bp86", "bp", "blyp", "tpss", "tpssh", "tpss0", "m06", "m062x", "m06l", "m06-2x",
            "wb97x-d3bj", "wb97x-d3", "wb97x-d4", "wb97m-v", "wb97x-v", "wb97m-d3bj", "wb97m-d4", "wb97x", "wb97", "cam-b3lyp", "lc-blyp", "b2plyp", "revpbe0", "revpbe",
            "scan", "r2scan", "r2scan0", "r2scanh", "scan0", "scanh", "b97-d3", "b97-d", "pw6b95", "bhandhlyp", "x3lyp", "pwpb95", "dsd-blyp", "dsd-pbep86",
            "hf", "rhf", "uhf", "rohf", "am1", "pm3", "mndo", "svwn", "lda", "olyp", "opbe", "s12g", "s12h", "b1lyp", "b3pw91", "mpw1pw")
_BASIS = re.compile(r"^(?:ma-)?(?:def2?-?|x2c-|sarc-|zora-|dkh-|aug-|cc-|pc|apr-|may-|jun-|jul-|ano-|6-31|3-21|sto-|minix|lanl|epr|igl|saug-|vdz|sv|tz|qz|sdd|6-21|4-22)", re.I)
_AUX = re.compile(r"/(?:j|jk|c|cx|cbs)$|fit$|autoaux", re.I)


def looks_like(head):
    return "* O   R   C   A *" in head or "Program Version" in head and "O   R   C   A" in head


def read(path, progress):
    lines = read_lines(path)
    doc = Document(path, "ORCA", format="Saída ORCA")
    starts = []
    for i, ln in enumerate(lines):
        if "Program Version" in ln and not doc.version:
            doc.version = ln.split("Program Version")[1].split()[0]
        m = _JOB.search(ln) if "JOB NUMBER" in ln else None
        if m or (_COMPOUND.match(ln) if "OMPOUND JOB" in ln.upper() else None):
            starts.append(i)
    keywords = _keywords(lines)
    bounds = starts or [0]
    ends = bounds[1:] + [len(lines)]
    normal = any("ORCA TERMINATED NORMALLY" in ln for ln in lines[-60:])
    for n, (a, b) in enumerate(zip(bounds, ends)):
        progress(0.1 + 0.9 * a / max(1, len(lines)))
        calc = _parse(lines, a, b, progress)
        kw = keywords[min(n, len(keywords) - 1)] if keywords else ""
        _level(calc, kw)
        text = "\n".join(lines[max(a, b - 400):b])
        failed = "aborting the run" in text or "ORCA finished by error termination" in text or "SCF NOT CONVERGED" in text
        calc.status = FAILED if failed else OK if normal or b < len(lines) else INCOMPLETE
        if failed or calc.status == INCOMPLETE:
            calc.warnings.append("Cálculo sem término normal: os dados abaixo são os disponíveis até a interrupção.")
        calc.title = f"Etapa {n + 1}: {calc.kind}" if len(bounds) > 1 else calc.kind.capitalize()
        doc.calculations.append(calc)
        _companion_path(path, calc)
    return doc


def _keywords(lines):
    """Linhas '!' por job, a partir do eco do input."""
    out, current, active = [], [], False
    for ln in lines:
        if "INPUT FILE" in ln:
            active = True
        elif active:
            m = re.match(r"\|\s*\d+>\s?(.*)", ln)
            if m:
                body = m.group(1).strip()
                if body.lower().startswith("$new_job"):
                    out.append(" ".join(current))
                    current = []
                elif body.startswith("!"):
                    current.append(body[1:].split("#")[0])
                elif re.match(r"%?\s*(solvationmodel|solvent|smdsolvent|smd)\b", body, re.I):
                    current.append("%" + body)
            elif "END OF INPUT" in ln:
                break
    if current:
        out.append(" ".join(current))
    return out


def _level(calc, kw):
    words = kw.replace("/ ", "/").split()
    low = [w.lower() for w in words]
    if calc.method is None:
        for name in _METHODS:
            if name in low:
                calc.method = words[low.index(name)]
                break
        disp = next((w for w in words if re.fullmatch(r"d3(bj|zero|2)?|d4|nl", w, re.I)), None)
        if calc.method and disp:
            calc.method += "-" + disp.upper()
    basis = next((w for w in words if _BASIS.match(w) and not _AUX.search(w) and w.lower() not in _METHODS), None)
    if calc.basis is None or basis:
        calc.basis = basis or calc.basis
    if calc.method and calc.method.lower().endswith("-3c"):
        calc.basis = None
    m = re.search(r"\b(CPCM|SMD|C-PCM|ALPB|DDCOSMO|CPCMX)\s*\(\s*([^)]+?)\s*\)", kw, re.I)
    if m:
        calc.solvation = f"{m.group(1).upper()}, {m.group(2)}"
    if calc.kind == "ponto único":
        if any(w.startswith("neb") for w in low):
            calc.kind = "NEB"
        elif "irc" in low:
            calc.kind = "IRC"
    if "optts" in low and calc.kind.startswith("otimização"):
        calc.kind = calc.kind.replace("otimização", "otimização de TS")
    if any(w in ("optts", "neb-ts", "zoom-neb-ts", "scants") for w in low):
        calc.sought = "sela"
    elif any(re.fullmatch(r"(loose|normal|tight|verytight)?opt", w) for w in low):
        calc.sought = "mínimo"
    calc.add("Palavras-chave", kw.strip() or None)


def _parse(L, a, b, progress):
    c = Calculation(kind="ponto único", line=a + 1, end_line=b)
    states, soc, mixed, couplings = [], None, [], []
    frame = None
    freqs = freq_line = None
    vectors = ir = raman = vcd = None
    scf, optimized, tags, box = [], False, set(), []
    i = a
    while i < b:
        ln = L[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if (i & 8191) == 0:
            progress(0.1 + 0.9 * i / len(L))
        if s == "CARTESIAN COORDINATES (ANGSTROEM)":
            z, xyz, j = xyz_block(L, i + 2)
            if len(z):
                frame = Frame(z, xyz, label=f"Geometria {len(c.frames) + 1}", line=i + 1)
                c.frames.append(frame)
            i = j
            continue
        if s.startswith("FINAL SINGLE POINT ENERGY"):
            e = last_float(ln)
            if e is not None:
                if frame is not None:
                    frame.energy = e
                c.add("Energia eletrônica", e, "Eh", i + 1)
        elif s.startswith("Total Charge") and c.charge is None:
            c.charge = int(last_float(ln))
        elif s.startswith("Multiplicity") and "...." in s:
            c.multiplicity = int(last_float(ln))
        elif s.startswith("Number of Electrons") and "...." in s:
            c.add("Número de elétrons", int(last_float(ln)), "", i + 1)
        elif s.startswith("Your calculation utilizes the basis:"):
            c.basis = s.split(":", 1)[1].strip()
        elif s.startswith("SCF ITERATIONS") or s.startswith("Iteration    Energy (Eh)"):
            cyc, j = _scf(L, i, b)
            if cyc:
                scf.append(cyc)
                i = j
                continue
        elif "|Geometry convergence|" in s:
            crit = {}
            j = i + 3
            while j < b and "----" not in L[j] and "...." not in L[j]:
                m = re.match(r"\s*(.+?)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(YES|NO)", L[j])
                if m:
                    crit[m.group(1)] = (float(m.group(2)), float(m.group(3)), m.group(4) == "YES")
                j += 1
            if crit:
                c.convergence.append(crit)
                tags.add("opt")
        elif "THE OPTIMIZATION HAS CONVERGED" in s:
            optimized = True
        elif s == "VIBRATIONAL FREQUENCIES":
            freqs, freq_line = [], i + 1
            j = i + 1
            while j < b and not re.match(r"\s*\d+:", L[j]):
                j += 1
                if j > i + 12:
                    break
            while j < b:
                m = re.match(r"\s*\d+:\s+(-?\d+\.\d+)\s+cm", L[j])
                if not m:
                    break
                freqs.append((float(m.group(1)), j + 1))
                j += 1
            tags.add("freq")
            ir = raman = vcd = vectors = None
            mode_frame = frame
            i = j
            continue
        elif s == "NORMAL MODES" and freqs:
            j = i + 1
            while j < b and not re.match(r"\s*0\s+1\s", L[j]) and j < i + 15:
                j += 1
            m, i = matrix_blocks(L, j, len(freqs), len(freqs))
            if not np.isnan(m).any():
                vectors = m
            else:
                c.warnings.append("Modos normais truncados no arquivo: a animação está indisponível.")
            continue
        elif s == "IR SPECTRUM" and freqs:
            ir, i = _ir(L, i, b, len(freqs))
            continue
        elif s == "RAMAN SPECTRUM" and freqs:
            raman = np.full((len(freqs), 2), np.nan)
            j = i + 5
            while j < b:
                m = re.match(r"\s*(\d+):\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)(?:\s+(\d+\.\d+))?", L[j])
                if not m:
                    break
                raman[int(m.group(1))] = float(m.group(3)), float(m.group(4) or "nan")
                j += 1
            i = j
            continue
        elif s == "VCD SPECTRUM" and freqs:
            vcd = np.full(len(freqs), np.nan)
            j = i + 1
            while j < b and j < i + 8 and not re.match(r"\s*\d+:?\s+-?\d+\.\d+\s+-?\d+\.\d+", L[j]):
                j += 1
            while j < b and (m := re.match(r"\s*(\d+):?\s+(-?\d+\.\d+)\s+(-?\d+\.\d+(?:[eE][-+]?\d+)?)", L[j])) and int(m.group(1)) < len(freqs):
                vcd[int(m.group(1))] = float(m.group(3))
                j += 1
            i = j
            continue
        elif s == "ORBITAL ENERGIES":
            orb, i = _orbitals(L, i, b)
            if orb is not None:
                c.orbitals = orb
            continue
        elif s.startswith(("MULLIKEN ATOMIC CHARGES", "LOEWDIN ATOMIC CHARGES")) and frame is not None:
            i = _charges(L, i + 2, b, c, "Mulliken" if s[0] == "M" else "Löwdin", len(frame.numbers))
            continue
        elif s == "HIRSHFELD ANALYSIS" and frame is not None:
            j = i
            while j < b and "ATOM     CHARGE" not in L[j] and j < i + 15:
                j += 1
            i = _charges(L, j + 1, b, c, "Hirshfeld", len(frame.numbers))
            continue
        elif s == "CHELPG Charges" and frame is not None:
            i = _charges(L, i + 2, b, c, "CHELPG", len(frame.numbers))
            continue
        elif s.startswith("Mayer bond orders larger than"):
            found, j = {}, i + 1
            while j < b:
                hits = _MAYER.findall(L[j])
                if not hits:
                    break
                for p, q, v in hits:
                    found[(int(p), int(q))] = float(v)
                j += 1
            if found:
                c.bond_orders["Mayer"] = Property(found, "", i + 1, note=s)
            i = j
            continue
        elif s.startswith("Total Dipole Moment"):
            v = [num(t) for t in s.split(":")[1].split()[:3]]
            if len(v) == 3 and None not in v:
                c.add("Vetor dipolo", np.array(v), "ua", i + 1)
        elif s.startswith("Magnitude (Debye)"):
            c.add("Momento dipolar", last_float(ln), "D", i + 1)
        elif s.startswith("STATE ") and "cm**-1" in s:
            m = re.match(r"STATE\s+\d+\s*:.*?(-?\d+\.\d+)\s+cm\*\*-1", s)
            if m:
                states.append((float(m[1]), _parts(L, i + 1, b)))
        elif s.startswith("ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE"):
            t, i = _transitions(L, i, b, 2)
            if t is not None:
                found = _match(t.energies, states)
                if found:
                    t.parts = [p for p, _ in found]
                    t.amps = [a for _, a in found] if all(len(a) == len(p) for p, a in found) else None
                c.transitions = t
                tags.add("tddft")
            continue
        elif s.startswith("CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS"):
            found, i = _socme(L, i + 1, b)
            couplings = found or couplings
            continue
        elif (m := _SOC_STATE.match(s)) and (int(m[1]) == len(mixed) or int(m[1]) == 0):
            if int(m[1]) == 0:
                mixed = []
            part, i = _mixture(L, i + 1, b)
            mixed.append((float(m[2]), part))
            continue
        elif s.startswith(("SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE", "SPIN ORBIT CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE",
                           "SPIN-ORBIT CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE")):
            t, i = _soc_transitions(L, i, b)
            if t is not None:
                soc = t
            continue
        elif s.startswith("CD SPECTRUM") and "VELOCITY" not in s and c.transitions is not None:
            t, i = _transitions(L, i, b, 0)
            if t is not None and len(t.energies) == len(c.transitions.energies) and np.allclose(t.energies, c.transitions.energies, atol=2):
                c.transitions.rot = t.osc
            continue
        elif s.startswith("E(SCF)  =") and s.endswith("Eh"):
            c.add("Energia SCF do estado fundamental", num(s.split("=")[1].split()[0]), "Eh", i + 1)
        elif s.startswith("CHEMICAL SHIELDING SUMMARY"):
            rows, j = [], i + 1
            while j < b and (not rows or L[j].strip()):
                m = re.match(r"\s*(\d+)\s+([A-Z][a-z]?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", L[j])
                if m:
                    rows.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
                j += 1
                if j > i + 12 and not rows:
                    break
            if rows:
                c.shieldings = Property(rows, "ppm", i + 1)
                tags.add("nmr")
            i = j
            continue
        elif s == "CARTESIAN GRADIENT" and frame is not None:
            g, j = [], i + 3
            while j < b:
                m = re.match(r"\s*\d+\s+\w+\s*:\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", L[j])
                if not m:
                    break
                g.append([float(v) for v in m.groups()])
                j += 1
            if len(g) == len(frame.numbers):
                frame.gradient = np.array(g)
            i = j
            continue
        elif s.startswith("Temperature  ") and "..." in s:
            c.add("Temperatura", last_float(ln.replace(" K", "")), "K", i + 1)
        elif s.startswith("Pressure  ") and "..." in s:
            c.add("Pressão", last_float(ln), "atm", i + 1)
        elif s.startswith("Zero point energy") and "..." in s:
            c.add("Energia de ponto zero", num(s.split("...")[1].split()[0]), "Eh", i + 1)
        elif s.startswith("Total thermal energy"):
            c.add("Energia interna U", num(s.replace("...", " ").split()[3]), "Eh", i + 1)
        elif s.startswith("Total Enthalpy"):
            c.add("Entalpia H", num(s.split("...")[1].split()[0]), "Eh", i + 1)
        elif s.startswith("Final entropy term"):
            c.add("Termo entrópico T·S", num(s.split("...")[1].split()[0]), "Eh", i + 1)
        elif s.startswith(("Final Gibbs free energy", "Final Gibbs free enthalpy")):
            c.add("Energia livre G", num(s.split("...")[1].split()[0]), "Eh", i + 1)
        elif s.startswith("PATH SUMMARY"):
            p, i = _neb(L, i, b)
            if p is not None:
                c.path = p
            continue
        elif s.startswith("IRC PATH SUMMARY"):
            p, i = _irc(L, i, b)
            if p is not None:
                c.path = p
            continue
        elif s.startswith("The Calculated Surface using the 'Actual Energy'"):
            rows, j = [], i + 1
            while j < b and len(L[j].split()) >= 2:
                v = [num(t) for t in L[j].split()]
                if None in v:
                    break
                rows.append(v)
                j += 1
            if rows:
                c.path = Path_("scan", [], np.array([r[0] for r in rows]), "Coordenada varrida",
                               np.array([r[-1] for r in rows]), note="Energias do resumo do scan")
                c.path.line = i + 1
                names = box or [f"Coordenada {k + 1}" for k in range(len(rows[0]) - 1)]
                if len({len(r) for r in rows}) == 1 and len(rows[0]) == len(names) + 1:
                    c.path.scan = [(n, np.array([r[k] for r in rows])) for k, n in enumerate(names)]
                    c.path.x_label = names[0]
                    if len(names) > 1:
                        c.path.x, c.path.x_label = np.arange(1, len(rows) + 1.0), "Ponto da varredura"
                tags.add("scan")
            i = j
            continue
        elif "RELAXED SURFACE SCAN STEP" in s:
            tags.add("scan")
            if not box:
                box = _scan_names(L, i + 1, b)
            if frame is not None:
                frame.info["fim_de_ponto"] = True
        elif "EXPECTATION VALUE OF <S**2>" in s.upper() or s.startswith("Expectation value of <S**2>"):
            c.add("⟨S²⟩", last_float(ln), "", i + 1)
        i += 1
    c.scf_cycles = scf
    ground = c.props.get("Energia SCF do estado fundamental")
    if ground is not None and c.energy is not None and abs(c.energy - ground.value) > 1e-6:
        # Em TD-DFT/CIS, FINAL SINGLE POINT ENERGY inclui a energia de excitação da raiz seguida.
        c.props["Energia total da raiz seguida"] = c.props["Energia eletrônica"]
        c.props["Energia eletrônica"] = Property(ground.value, "Eh", ground.line, note="estado fundamental, E(SCF)")
    if freqs is not None and freqs:
        _modes(c, freqs, freq_line, vectors, ir, raman, mode_frame, vcd)
    _kind(c, tags, optimized)
    _finish_soc(c, soc, mixed, couplings)
    return c


def _kind(c, tags, optimized):
    if c.path is not None and c.path.kind == "scan":
        c.kind = "scan"
        # Última geometria de cada ponto, com energia igual à da tabela do scan.
        used, start = [], 0
        for e in c.path.energies:
            k = next((n for n in range(start, len(c.frames)) if c.frames[n].energy is not None and abs(c.frames[n].energy - e) < 2e-6), None)
            if k is None:
                used = []
                break
            while k + 1 < len(c.frames) and c.frames[k + 1].energy is not None and abs(c.frames[k + 1].energy - e) <= abs(c.frames[k].energy - e):
                k += 1
            used.append(c.frames[k])
            start = k + 1
        c.path.frames = used
        if not used:
            c.path.note += "; não foi possível associar cada ponto a uma geometria"
    elif c.path is not None:
        c.kind = {"neb": "NEB", "irc": "IRC"}[c.path.kind]
    elif "opt" in tags:
        c.kind = "otimização" + (" + frequências" if "freq" in tags else "")
        c.path = Path_("opt", c.frames, None, "Ciclo", None)
        c.add("Otimização", "convergida" if optimized else "não convergida")
    elif "freq" in tags:
        c.kind = "frequências"
    elif "tddft" in tags:
        c.kind = "estados excitados"
    elif "nmr" in tags:
        c.kind = "RMN"


def _scan_names(L, i, b):
    """Coordenadas varridas, do quadro impresso a cada passo. Átomos em base 1, como na interface."""
    kinds = {"Bond": ("d", "Å"), "Angle": ("∠", "°"), "Dihedral": ("φ", "°")}
    out = []
    for j in range(i, min(i + 12, b)):
        m = re.match(r"^\s*\*\s+(Bond|Angle|Dihedral)\s*\(([\d,\s]+)\)\s*:", L[j])
        if m:
            t, u = kinds[m[1]]
            ids = [int(v) + 1 for v in m[2].split(",")]
            out.append(f"{t}({'–'.join(map(str, ids[::-1]))}) ({u})")
        elif out:
            break
    return out


def _scf(L, i, b):
    j, cyc = i + 1, []
    limit = i + 600
    blank = 0
    while j < min(b, limit):
        s = L[j].strip()
        m = re.match(r"(\d+)\s+(-\d+\.\d+)\s", s)
        if m:
            cyc.append((int(m.group(1)), float(m.group(2))))
            blank = 0
        elif "SUCCESS" in s or "SCF CONVERGED" in s or s.startswith(("TOTAL SCF ENERGY", "----------------")) and cyc:
            break
        elif not s:
            blank += 1
            if blank > 3:
                break
        j += 1
    return cyc, max(j, i + 1)


def _ir(L, i, b, n):
    out = np.full(n, np.nan)
    j = i + 1
    header = ""
    while j < b and not re.match(r"\s*\d+:", L[j]):
        header += L[j]
        j += 1
        if j > i + 12:
            return None, i + 1
    while j < b:
        m = re.match(r"\s*(\d+):\s+(-?\d+\.\d+)\s+(\S+)(?:\s+(\d+\.\d+)\s+(\S+))?", L[j])
        if not m:
            break
        k = int(m.group(1))
        # ORCA ≥ 5: colunas eps, Int (km/mol). ORCA 4: T**2 já em km/mol.
        out[k] = float(m.group(4)) if "Int" in header and "eps" in header and m.group(4) else float(m.group(3))
        j += 1
    return out, j


def _orbitals(L, i, b):
    blocks, j, cur = [], i + 1, None
    line = i + 1
    while j < b:
        s = L[j].strip()
        if s.startswith("NO   OCC"):
            cur = []
            blocks.append(cur)
        elif cur is not None:
            f = s.split()
            if len(f) in (4, 5) and f[0].isdigit() and "." in f[1]:
                e, occ = num(f[2]), num(f[1])
                if e is None or occ is None:
                    break
                cur.append((occ, e))
            elif s.startswith(("*", "-")) or not s and cur:
                if len(blocks) == 2 or not any("SPIN DOWN" in L[k] for k in range(j, min(j + 4, b))):
                    break
                cur = None
        elif j > i + 8 and not blocks:
            break
        j += 1
    if not blocks or not blocks[0]:
        return None, max(j, i + 1)
    al = np.array(blocks[0])
    be = np.array(blocks[1]) if len(blocks) > 1 and blocks[1] else None
    return Orbitals(al[:, 1], al[:, 0], None if be is None else be[:, 1], None if be is None else be[:, 0], line), max(j, i + 1)


def _charges(L, i, b, c, name, n):
    q, sp, j = [], [], i
    while j < b and len(q) < n:
        m = re.match(r"\s*(\d+)\s+[A-Z][a-z]?\s*:?\s+(-?\d+\.\d+)(?:\s+(-?\d+\.\d+))?\s*$", L[j])
        if not m or int(m.group(1)) != len(q):
            break
        q.append(float(m.group(2)))
        if m.group(3):
            sp.append(float(m.group(3)))
        j += 1
    if len(q) == n:
        c.charges[name] = Property(np.array(q), "e", i + 1)
        if len(sp) == n and any(sp):
            c.spins[name] = Property(np.array(sp), "e", i + 1)
    return max(j, i + 1)


def _parts(L, j, b):
    """Excitações impressas de um estado de TD-DFT; o ORCA numera orbitais a partir de 0 e já imprime o peso e, com sinal, a amplitude."""
    out, amps = [], []
    while j < b:
        m = re.match(r"\s*(\d+)([ab])\s*->\s*(\d+)[ab]\s*:\s*(\d+\.\d+)(?:\s*\(c=\s*(-?\d+\.\d+)\))?", L[j])
        if m is None and "<-" not in L[j]:
            break
        if m:
            out.append((int(m[2] == "b"), int(m[1]), int(m[3]), float(m[4])))
            if m[5]:
                amps.append((*out[-1][:3], float(m[5])))
        j += 1
    return out, amps


def _match(energies, states):
    """Associa os blocos STATE às linhas do espectro pela energia: singletos e tripletos repetem a numeração."""
    free, out = list(states), []
    for e in energies:
        k = min(range(len(free)), key=lambda q: abs(free[q][0] - e), default=None)
        out.append(free.pop(k)[1] if k is not None and abs(free[k][0] - e) < 2 else ([], []))
    return out if any(p for p, _ in out) else None


_SOC_STATE = re.compile(r"State\s+(\d+)\s*:\s+(-?\d+\.\d+)(?:\s+cm\*\*-1.*)?$", re.I)
_PAIR = re.compile(r"\(\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\)")


def _socme(L, i, b):
    """[(tripleto, singleto, √Σ|⟨T_m|H|S⟩|²)]: a soma das três componentes não depende da base (Ms ou x, y, z)."""
    out, top = [], i + 8
    while i < b:
        m = re.match(r"\s*(\d+)\s+(\d+)\s+\(", L[i])
        v = _PAIR.findall(L[i]) if m else []
        if len(v) == 3:
            out.append((int(m[1]), int(m[2]), float(np.sqrt(sum(float(x) ** 2 for q in v for x in q)))))
        elif out or i > top:
            break
        i += 1
    return out, i


def _mixture(L, i, b):
    """Componentes ``peso  real  imag : raiz spin Ms`` de um estado com acoplamento spin–órbita."""
    out = []
    half = lambda t: float(t.split("/")[0]) / float(t.split("/")[1]) if "/" in t else float(t)
    while i < b and (m := re.match(r"\s*(\d+\.\d+)\s+-?\d+\.\d+\s+-?\d+\.\d+\s*:\s*(\d+)\s+([\d/.]+)\s+(-?[\d/.]+)\s*$", L[i])):
        out.append((int(m[2]), half(m[3]), half(m[4]), float(m[1])))
        i += 1
    return out, i


def _soc_transitions(L, i, b):
    """Espectro depois do acoplamento: só as linhas que partem do estado mais baixo; as demais são emissões entre níveis térmicos."""
    rows, final, j = [], [], i + 1
    while j < b:
        f = L[j].split()
        if len(f) > 7 and f[1] == "->":                     # ORCA 6: eV, cm⁻¹, nm, f
            v, a, z = [num(t) for t in (f[4], f[6])], f[0], re.match(r"\d+", f[2])
        elif len(f) >= 5 and f[0].isdigit() and f[1].isdigit():
            v, a, z = [num(t) for t in (f[2], f[4])], f[0], re.match(r"\d+", f[1])
        elif rows or j > i + 10:
            break
        else:
            j += 1
            continue
        if None in v or z is None:
            break
        if not rows:
            first = a
        if a == first and v[0] > 0:
            rows.append(v)
            final.append(int(z[0]))
        j += 1
    if not final:
        return None, max(j, i + 1)
    r = np.array(rows, float)
    return Transitions(r[:, 0], r[:, 1], labels=[str(k) for k in final], line=i + 1), j


def _finish_soc(c, soc, mixed, couplings):
    """Junta espectro, composição dos estados e elementos de matriz do acoplamento spin–órbita."""
    if c.transitions is None:
        return
    c.transitions.couplings = couplings or None
    if soc is None:
        return
    if mixed:
        pick = [min(range(len(mixed)), key=lambda k: (abs(mixed[k][0] - e), abs(k - int(n)))) for e, n in zip(soc.energies, soc.labels)]
        if all(abs(mixed[k][0] - e) < 1 for k, e in zip(pick, soc.energies)):
            soc.mix = [sorted(mixed[k][1], key=lambda q: -q[3]) for k in pick]
    if soc.mix is not None and any(soc.mix):
        by = [{} for _ in soc.mix]
        for d, m in zip(by, soc.mix):
            for _, spin, _, w in m:
                d[spin] = d.get(spin, 0) + w
        soc.labels = [" + ".join(f"{_SPIN.get(s, f'S = {s:g}')} {100 * w:.0f}%" for s, w in sorted(d.items(), key=lambda q: -q[1]) if w >= 0.005) for d in by]
    else:
        soc.labels = None
    c.transitions.soc = soc


_SPIN = {0: "singleto", 0.5: "dupleto", 1: "tripleto", 1.5: "quarteto", 2: "quinteto", 2.5: "sexteto", 3: "septeto"}


def _transitions(L, i, b, skip):
    rows, labels, j = [], [], i + 1
    header = ""
    while j < b and len(rows) < 5000:
        f = L[j].split()
        if "Transition" in L[j] or "Wavelength" in L[j]:
            header += L[j]
        # ORCA 6: '0-1A -> 1-1A  energia(eV) energia(cm-1) nm fosc ...'
        if len(f) > 6 and f[1] == "->":
            v = [num(t) for t in f[3:7]]
            if None in v:
                break
            rows.append((v[1], v[3]))
            labels.append(" ".join(f[:3]))
        elif len(f) >= 4 and f[0].isdigit():
            v = [num(t) for t in f[1:4]]
            if v[0] is None:
                break
            forbidden = "spin forbidden" in L[j]
            rows.append((v[0], 0.0 if forbidden else v[2] if v[2] is not None else np.nan))
            labels.append("proibida por spin" if forbidden else "")
        elif rows:
            break
        elif j > i + 10:
            break
        j += 1
    if not rows:
        return None, i + 1
    r = np.array(rows, float)
    return Transitions(r[:, 0], r[:, 1], labels=labels, line=i + 1), j


def _modes(c, freqs, line, vectors, ir, raman, frame, vcd=None):
    f = np.array([v for v, _ in freqs])
    keep = np.flatnonzero(f != 0.0)
    n = len(f) // 3
    vec = None
    if vectors is not None:
        vec = vectors.T.reshape(len(f), n, 3)[keep]
        norm = np.linalg.norm(vec.reshape(len(keep), -1), axis=1)
        vec = vec / np.where(norm > 0, norm, 1)[:, None, None]
    pick = lambda v: None if v is None or np.isnan(v[keep]).all() else v[keep]
    c.modes = Modes(f[keep], vec, pick(ir), pick(None if raman is None else raman[:, 0]), frame=frame, line=line, lines=[freqs[k][1] for k in keep], depolarization=pick(None if raman is None else raman[:, 1]), vcd=None if vcd is None or np.isnan(vcd[keep]).all() else np.nan_to_num(vcd[keep]))


def _neb(L, i, b):
    rows, ts, j = [], None, i + 1
    while j < b:
        m = re.match(r"\s*(\d+|TS)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)(.*)", L[j])
        if m:
            if m.group(1) != "TS":
                if "<= CI" in L[j]:
                    ts = len(rows)
                rows.append((float(m.group(2)), float(m.group(3))))
        elif rows:
            break
        elif j > i + 12:
            break
        j += 1
    if not rows:
        return None, i + 1
    r = np.array(rows)
    p = Path_("neb", [], r[:, 0], "Distância ao longo do caminho (Å)", r[:, 1], ts,
              "As geometrias das imagens ficam em *_MEP_trj.xyz. Com esse arquivo na mesma pasta, o LQCViw as associa ao abrir.")
    p.line = i + 1
    return p, j


def _irc(L, i, b):
    rows, ts, j = [], None, i + 1
    while j < b:
        m = re.match(r"\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\S+)", L[j])
        if m:
            if "<= TS" in L[j]:
                ts = len(rows)
            rows.append((float(m.group(1)), float(m.group(2))))
        elif rows:
            break
        elif j > i + 12:
            break
        j += 1
    if not rows:
        return None, i + 1
    r = np.array(rows)
    p = Path_("irc", [], r[:, 0], "Passo do IRC", r[:, 1], ts,
              "As geometrias do IRC ficam em *_IRC_Full_trj.xyz. Com esse arquivo na mesma pasta, o LQCViw as associa ao abrir.")
    p.line = i + 1
    return p, j


# Hessiana .hess -------------------------------------------------------------------------------------

def read_hess(path, progress):
    """Arquivo .hess: geometria (bohr), massas e Hessiana. Modos e frequências são os impressos pelo ORCA."""
    from ..core.units import BOHR
    L = read_lines(path)
    idx = {ln.strip(): i for i, ln in enumerate(L) if ln.startswith("$")}
    doc = Document(path, "ORCA", format="Hessiana ORCA (.hess)")
    c = Calculation("Hessiana", "frequências", status=OK, line=1)
    n = int(L[idx["$atoms"] + 1])
    rows = [ln.split() for ln in L[idx["$atoms"] + 2:idx["$atoms"] + 2 + n]]
    z, xyz, _ = xyz_block([f"{r[0]} {r[2]} {r[3]} {r[4]}" for r in rows], 0)
    frame = Frame(z, xyz * BOHR, label="Geometria da Hessiana", line=idx["$atoms"] + 1)
    c.frames = [frame]
    c.add("Massas", np.array([float(r[1]) for r in rows]), "u", idx["$atoms"] + 1)
    k = idx["$vibrational_frequencies"]
    m = int(L[k + 1])
    freqs = [(float(ln.split()[1]), k + 3 + q) for q, ln in enumerate(L[k + 2:k + 2 + m])]
    vec, _ = matrix_blocks(L, idx["$normal_modes"] + 2, m, m) if "$normal_modes" in idx else (None, 0)
    ir = None
    if "$ir_spectrum" in idx:
        q = idx["$ir_spectrum"]
        table = [[float(v) for v in ln.split()] for ln in L[q + 2:q + 2 + m]]
        # ORCA ≥ 5: freq, eps, Int(km/mol), T**2...; ORCA 4: freq, T**2(km/mol), TX, TY, TZ.
        col = 2 if len(table[0]) >= 7 else 1
        ir = np.array([t[col] for t in table])
    if vec is not None and np.isnan(vec).any():
        vec = None
    _modes(c, freqs, k + 1, vec, ir, None, frame)
    if "$hessian" in idx:
        h, _ = matrix_blocks(L, idx["$hessian"] + 2, m, m)
        if not np.isnan(h).any():
            c.add("Hessiana", h, "Eh/bohr²", idx["$hessian"] + 1)
            if vec is None:
                from ..science.vibrations import modes_from_hessian
                printed = c.modes.freqs
                derived = modes_from_hessian(h, frame, c.value("Massas"))
                if len(derived.freqs) == len(printed) and np.abs(derived.freqs - printed).max() < 0.5:
                    c.modes.vectors, c.modes.origin = derived.vectors, "vetores derivados da Hessiana do arquivo"
    doc.calculations = [c]
    if not {"$ir_spectrum", "$dipole_derivatives", "$orca_version"} & set(idx):     # outros programas gravam o mesmo formato, sem estas seções
        doc.program, doc.format = "", "Hessiana no formato do ORCA (.hess)"
    return doc


def _companion_path(path, calc):
    """Geometrias do NEB ou do IRC gravadas pelo ORCA ao lado da saída."""
    p = calc.path
    if p is None or p.frames or p.kind not in ("neb", "irc") or p.energies is None:
        return
    from .structures import read_xyz
    from .text import Progress
    end = {"neb": "_MEP_trj.xyz", "irc": "_IRC_Full_trj.xyz"}[p.kind]
    for q in sorted(path.parent.glob("*" + end), key=lambda q: q.name != path.name.split(".")[0] + end):
        try:
            attach_path_frames(calc, read_xyz(q, Progress()).calculations[0].frames)
        except Exception:       # arquivo de outro cálculo: segue sem geometrias
            continue
        p.note = f"Geometrias de {q.name}, associadas por número de pontos e energia"
        # A geometria final do cálculo continua sendo a última.
        calc.frames = p.frames + calc.frames[-1:] if calc.frames else list(p.frames)
        return


def attach_path_frames(calc, frames):
    """Associa geometrias de um arquivo auxiliar a um caminho NEB/IRC quando quantidade e energias conferem."""
    p = calc.path
    if p is None or p.energies is None or len(frames) != len(p.energies):
        raise ValueError("a quantidade de geometrias difere do número de pontos do caminho")
    e = np.array([np.nan if f.energy is None else f.energy for f in frames])
    if np.isnan(e).any() or np.abs(e - p.energies).max() > 2e-5:
        raise ValueError("as energias do arquivo auxiliar não correspondem às do caminho")
    p.frames = list(frames)
    p.note = "Geometrias associadas por número de pontos e energia"


ORCA_UNITS_NOTE = f"1 Eh = {HARTREE_EV} eV; 1 eV = {EV_CM:.3f} cm⁻¹"
