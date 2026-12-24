"""Leitores xTB (saída e auxiliares do mesmo diretório) e CREST."""
import re
from pathlib import Path

import numpy as np

from ..core.model import INCOMPLETE, OK, Calculation, Document, Modes, Orbitals, Path_, Property
from ..core.units import HARTREE_KCAL
from .text import last_float, num, read_lines


def looks_like(head):
    return "x T B" in head and "S. Grimme" in head


def looks_like_crest(head):
    return "C R E S T" in head or "Conformer-Rotamer Ensemble Sampling Tool" in head


def _block(L, i, b, stop=("::::", "----", "====")):
    j = i
    while j < b and not L[j].strip().startswith(stop):
        yield j
        j += 1


def read(path, progress):
    from .structures import read_xyz
    L = read_lines(path)
    c = Calculation(kind="ponto único", line=1, end_line=len(L))
    doc = Document(path, "xTB", format="Saída xTB", calculations=[c])
    q, freqs, red, ir, raman = [], [], [], [], []
    section = None
    wbo, orb, table_z, source = {}, None, [], None
    for i, ln in enumerate(L):
        if (i & 4095) == 0:
            progress(0.6 * i / len(L))
        s = ln.strip()
        if "* xtb version" in ln and not doc.version:
            doc.version = s.split("version")[1].split()[0]
        elif s.startswith("coordinate file") and ":" in s:
            source = s.split(":", 1)[1].strip()
        elif s.startswith(":  Hamiltonian") or s.startswith("Hamiltonian"):
            c.method = s.strip(":").split()[1]
        elif re.match(r":\s+net charge\s", s):
            v = last_float(s.replace(":", " "))
            c.charge = None if v is None else int(v)
        elif re.match(r":\s+unpaired electrons\s", s):
            c.multiplicity = int(last_float(s)) + 1
        elif s.startswith("spin") and "=" not in s and c.multiplicity is None and last_float(s) is not None and re.match(r"spin\s+\d+\.\d+$", s):
            c.multiplicity = int(round(2 * last_float(s))) + 1
        elif s.startswith("| TOTAL ENERGY") or s.startswith(":: total energy"):
            c.add("Energia eletrônica", num(re.search(r"-?\d+\.\d+", s).group()), "Eh", i + 1, note="energia total GFN")
        elif s.startswith("| TOTAL ENTHALPY"):
            c.add("Entalpia H", num(re.search(r"-?\d+\.\d+", s).group()), "Eh", i + 1)
        elif s.startswith("| TOTAL FREE ENERGY"):
            c.add("Energia livre G", num(re.search(r"-?\d+\.\d+", s).group()), "Eh", i + 1)
        elif s.startswith(":: zero point energy"):
            c.add("Energia de ponto zero", num(re.search(r"-?\d+\.\d+", s).group()), "Eh", i + 1)
        elif s.startswith("#    Occupation"):
            orb = _orbitals(L, i)
        elif re.match(r"#\s+Z\s+covCN\s+q", s):
            q, table_z = [], []
            for j in range(i + 1, len(L)):
                f = L[j].split()
                if len(f) < 7 or not f[0].isdigit():
                    break
                q.append(float(f[4]))
                table_z.append(int(f[1]))
            q_line = i + 1
        elif s.startswith("largest (>0.10) Wiberg"):
            wbo, wbo_line = _wbo(L, i), i + 1
        elif s.startswith("molecular dipole:"):
            f = L[i + 3].split() if i + 3 < len(L) else []
            if len(f) == 5 and f[0] == "full:":
                c.add("Vetor dipolo", np.array([float(v) for v in f[1:4]]), "ua", i + 4)
                c.add("Momento dipolar", float(f[4]), "D", i + 4)
        elif s.startswith("projected vibrational frequencies") or s.startswith("vibrational frequencies"):
            section, freqs, red, ir, raman, f_line = "f", [], [], [], [], i + 1
        elif section and s.startswith("eigval"):
            freqs += [(float(v), i + 1) for v in s.split(":")[1].split()]
        elif section and s.startswith("reduced masses"):
            section = "m"
        elif section and s.startswith("IR intensities"):
            section = "i"
        elif section and s.startswith("Raman intensities"):
            section = "r"
        elif section in ("m", "i", "r") and re.match(r"\d+:", s):
            {"m": red, "i": ir, "r": raman}[section].extend(float(v) for v in re.findall(r"\d+:\s+(-?\d+\.\d+)", s))
        elif section and s.startswith("output can be read"):
            section = None
        elif "GEOMETRY OPTIMIZATION CONVERGED" in s:
            c.add("Otimização", "convergida", "", i + 1)
            c.kind = "otimização"
        elif "FAILED TO CONVERGE GEOMETRY" in s:
            c.add("Otimização", "não convergida", "", i + 1)
            c.kind = "otimização"
        elif re.match(r":\s+Solvation model:|Solvation model:", s):
            c.solvation = s.split(":")[-2 if s.endswith(":") else -1].strip() or None
        elif re.match(r"\s*Solvent\s+(\w+)", ln) and c.solvation:
            c.solvation += ", " + s.split()[1]
        elif s.startswith("298.15    ") and "Temperatura" not in c.props and len(s.split()) == 5:
            f = s.split()
            c.add("Temperatura", 298.15, "K", i + 1)
            c.add("Termo entrópico T·S", num(f[3]), "Eh", i + 1)
    if c.method is None:
        m = next((re.search(r"(GFN[012](?:-xTB)?|GFN-FF)\b", ln) for ln in L if re.search(r"Hamiltonian\s+GFN|G F N", ln)), None)
        c.method = m.group(1) if m else None
        if c.method is None and any("G F N 2" in ln or "GFN2-xTB" in ln and "Hamiltonian" in ln for ln in L):
            c.method = "GFN2-xTB"
    if orb is not None:
        c.orbitals = orb
    if wbo:
        c.bond_orders["Wiberg"] = Property(wbo, "", wbo_line, note="impressos acima de 0,10")
    normal = any("finished run on" in ln or "normal termination" in ln for ln in L[-60:])
    c.status = OK if normal else INCOMPLETE
    # Geometrias: arquivos auxiliares no mesmo diretório, aceitos só quando a energia confere.
    folder, e = Path(path).parent, c.energy
    for name in ("xtbopt.log", "xtbopt.xyz"):
        f = folder / name
        if not f.is_file() or e is None:
            continue
        try:
            frames = read_xyz(f, progress).frames
        except ValueError:
            continue
        if frames and frames[-1].energy is not None and abs(frames[-1].energy - e) < 5e-6:
            for k, fr in enumerate(frames):
                fr.label, fr.info["arquivo"] = f"Geometria {k + 1}", name
            c.frames = frames
            if len(frames) > 1:
                en = [f.energy for f in frames]
                c.path = Path_("opt", frames, np.arange(1.0, len(frames) + 1), "Ciclo", None if None in en else np.array(en))
            break
    if not c.frames:
        fr = _setup_geometry(L)
        if fr is None and c.kind != "otimização" and source:
            fr = _input_geometry(folder / Path(source).name, table_z)
        if fr is not None:
            c.frames = [fr]
        else:
            c.warnings.append("A saída do xTB não contém a geometria e nenhum xtbopt.xyz/xtbopt.log de energia compatível "
                              "foi encontrado ao lado dela.")
    if (folder / "xtbscan.log").is_file():
        _scan(c, folder, progress)
    if q and c.frames and len(q) == len(c.frames[-1].numbers):
        c.charges["Mulliken (GFN)"] = Property(np.array(q), "e", q_line)
    if freqs:
        f = np.array([v for v, _ in freqs])
        keep = np.flatnonzero(np.abs(f) > 0.05)
        sel = lambda v: np.array(v)[keep] if len(v) == len(f) else None
        ram = sel(raman)
        c.modes = Modes(f[keep], None, sel(ir), ram if ram is not None and ram.any() else None, sel(red),
                        frame=c.frames[-1] if c.frames else None, line=f_line, lines=[freqs[k][1] for k in keep])
        _g98_vectors(c, folder / "g98.out", progress)
        c.kind = (c.kind + " + frequências") if c.kind == "otimização" else "frequências"
    c.title = c.kind.capitalize()
    return doc


def _orbitals(L, i):
    """A tabela do xTB é abreviada ('...'): só é usada quando completa."""
    occ, en, n = [], [], 0
    for j in range(i + 2, len(L)):
        s = L[j].strip()
        if s.startswith("---"):
            break
        if s.startswith("..."):
            occ, en = [], []
            if any(en):
                return None
            n = -1
            continue
        f = re.findall(r"-?\d+\.\d+|\d+", s.split("(")[0])
        if len(f) == 4:
            occ.append(float(f[1]))
            en.append(float(f[2]))
        elif len(f) == 3:
            occ.append(0.0)
            en.append(float(f[1]))
        if n == -1:
            n = int(f[0]) - 1
    if not en or 0.0 in occ and max(occ) == 0:
        return None
    if n > 0:       # lista parcial: índices reais ficam nos rótulos
        labels = [str(n + k + 1) for k in range(len(en))]
        return Orbitals(np.array(en), np.array(occ), line=i + 1, sym_alpha=labels)
    return Orbitals(np.array(en), np.array(occ), line=i + 1)


def _wbo(L, i):
    out, cur = {}, None
    for j in range(i + 5, len(L)):
        s = L[j]
        if s.strip().startswith("---"):
            break
        if "--" in s:
            left, s = s.split("--", 1)
            cur = int(left.split()[0]) - 1
        for a, v in re.findall(r"(\d+)\s+[A-Z][a-z]?\s+(\d+\.\d+)", s):
            k = int(a) - 1
            out[(min(cur, k), max(cur, k))] = float(v)
    return out


def _input_geometry(path, numbers):
    """Geometria de entrada ao lado da saída, aceita só quando os elementos coincidem com a tabela impressa."""
    from ..core.model import ReadError
    from .registry import load
    try:
        fr = load(path).first_structure()[1] if path.is_file() else None
    except (ReadError, OSError):
        return None
    if fr is None or not numbers or list(fr.numbers) != numbers:
        return None
    fr.label, fr.info["arquivo"], fr.energy = "Geometria de entrada", path.name, None
    return fr


def _setup_geometry(L):
    """Bloco 'final structure:' em formato XYZ ou $coord dentro da saída."""
    from ..core.model import Frame
    from .text import xyz_block
    for i, ln in enumerate(L):
        if ln.strip() == "final structure:":
            for j in range(i + 1, min(i + 6, len(L))):
                if L[j].strip().isdigit():
                    z, xyz, _ = xyz_block(L, j + 2)
                    if len(z) == int(L[j]):
                        return Frame(z, xyz, label="Estrutura final", line=j + 1)
    return None


def _scan(c, folder, progress):
    """Varredura relaxada: geometrias de xtbscan.log e valores impostos lidos do arquivo de controle, se existir."""
    from .structures import read_xyz
    fr = read_xyz(folder / "xtbscan.log", progress).frames
    if c.frames and (len(fr[0].numbers) != len(c.frames[-1].numbers) or (fr[0].numbers != c.frames[-1].numbers).any()):
        return
    x, label = np.arange(1, len(fr) + 1.0), "Ponto"
    ctl = folder / "xcontrol.inp"
    if ctl.is_file():
        t = ctl.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"\$scan\s+\d+:\s*(\S+?),\s*(\S+?),\s*(\d+)", t)
        k = re.search(r"(distance|angle|dihedral):\s*([\d,\s]+),", t)
        if m and int(m.group(3)) == len(fr):
            x = np.linspace(float(m.group(1)), float(m.group(2)), len(fr))
            label = "Coordenada"
            if k:
                label = {"distance": "Distância (Å) ", "angle": "Ângulo (°) ", "dihedral": "Diedro (°) "}[k.group(1)] + k.group(2).replace(",", "–")
    for k, f in enumerate(fr):
        f.label = f"Ponto {k + 1}"
    e = [f.energy for f in fr]
    c.frames, c.kind = fr, "varredura"
    c.path = Path_("scan", fr, x, label, np.array(e) if None not in e else None)


def _g98_vectors(c, path, progress):
    if not path.is_file() or not c.frames:
        return
    from . import gaussian
    try:
        g = gaussian.read(path, progress).calculations[-1]
    except (ValueError, IndexError):
        return
    if g.modes is None or g.modes.vectors is None or not g.frames:
        return
    f, m = c.modes.freqs, g.modes
    keep = np.flatnonzero(np.abs(m.freqs) > 0.05)
    if len(keep) == len(f) and np.abs(m.freqs[keep] - f).max() < 0.06 and np.array_equal(g.frames[-1].numbers, c.frames[-1].numbers):
        c.modes.vectors, c.modes.frame = m.vectors[keep], g.frames[-1]
        c.modes.origin = "g98.out (auxiliar do xTB)"


def read_crest(path, progress):
    from .structures import read_xyz
    L = read_lines(path)
    folder = Path(path).parent
    c = Calculation("Amostragem conformacional", "ensemble", line=1, end_line=len(L))
    doc = Document(path, "CREST", format="Saída CREST", calculations=[c])
    for i, ln in enumerate(L):
        m = re.search(r"Version\s+(\d+\.\d+\S*)", ln)
        if m and not doc.version:
            doc.version = m.group(1).rstrip(",")
        if ln.strip().startswith("number of unique conformers for further calc"):
            c.add("Confôrmeros únicos", int(last_float(ln)), "", i + 1)
        elif "ensemble entropy" in ln:
            c.add("Entropia do ensemble", last_float(ln.split(":")[-1]), "", i + 1, note=ln.strip())
        elif ln.strip().startswith("E lowest"):
            c.add("Energia eletrônica", last_float(ln), "Eh", i + 1, note="confôrmero mais estável")
    c.status = OK if any("CREST terminated normally" in ln for ln in L[-30:]) else INCOMPLETE
    f = folder / "crest_conformers.xyz"
    e = c.value("Energia eletrônica")
    if f.is_file():
        frames = read_xyz(f, progress).frames
        if e is None or frames[0].energy is not None and abs(frames[0].energy - e) < 1e-3:
            c.frames = frames
            c.path = ensemble_path(frames)
    if not c.frames:
        c.warnings.append("crest_conformers.xyz compatível não encontrado ao lado da saída.")
    return doc


def ensemble_path(frames):
    e = np.array([np.nan if f.energy is None else f.energy for f in frames])
    for k, f in enumerate(frames):
        f.label = f"Confôrmero {k + 1}"
        if np.isfinite(e).all():
            f.info["relativa_kcal"] = float((e[k] - e.min()) * HARTREE_KCAL)
    return Path_("ensemble", frames, np.arange(1, len(frames) + 1.0), "Confôrmero", e if np.isfinite(e).all() else None)
