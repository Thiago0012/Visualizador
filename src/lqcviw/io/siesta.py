"""SIESTA: saída, entrada .fdf, .XV, .bands, .EIG, .DOS e .PDOS."""
import re

import numpy as np

from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Path_, Property, ReadError
from ..core.units import BOHR, HARTREE_EV
from .periodic import FULL, Bands, StateDensity
from .solid import _document, _floats, _gap
from .text import read_lines

LAYER = "spdfgh"


def looks_like_out(h):
    return "WELCOME TO SIESTA" in h or bool(re.search(r"^(Siesta Version|Executable)\s*:\s*siesta", h, re.M | re.I))


def _z(n):
    """Número atômico de espécie do SIESTA: negativo para átomos fantasmas, acima de 200 para ligas sintéticas."""
    n = abs(int(n))
    return n - 200 if n > 200 else n


def read_out(path, progress):
    L = read_lines(path)
    text = "\n".join(L[:4000])
    c = Calculation("SIESTA", "cálculo", line=1, status=INCOMPLETE)
    doc = Document(path, "SIESTA", format="Saída SIESTA", calculations=[c])
    if m := re.search(r"^(?:Version|Siesta Version)\s*:\s*(\S+)", text, re.M | re.I):
        doc.version = m[1]
    species = {int(a): _z(b) for a, b in re.findall(r"Species number:\s*(\d+)\s+Atomic number:\s*(-?\d+)", text)}
    ghosts = {int(a) for a, b in re.findall(r"Species number:\s*(\d+)\s+Atomic number:\s*(-\d+)", text)}
    box = "Automatic unit cell vectors" in text
    pbc = (False,) * 3 if box else FULL
    alat = float(m[1]) * (BOHR if m[2].lower().startswith("bohr") else 1) if (m := re.search(r"Lattice Constant\s*=\s*([\d.]+)\s*(\w+)", text)) else None
    steps, cell, opt, md, cycles = [], None, False, False, []

    def vectors(i):
        r = [_floats(L[i + k]) for k in (1, 2, 3)] if i + 3 < len(L) else []
        return np.array(r) if len(r) == 3 and all(len(v) == 3 for v in r) else None
    i = 0
    while i < len(L):
        s = L[i].strip()
        if not i % 5000:
            progress(i / len(L))
        if s.startswith("outcell: Unit cell vectors (Ang)"):
            if (v := vectors(i)) is not None:
                cell = v
                if steps and steps[-1]["cell"] is None:
                    steps[-1]["cell"] = v
        elif s.startswith("siesta: Automatic unit cell vectors (Ang)") and (v := vectors(i)) is not None:
            cell = v
        elif s.startswith(("outcoor:", "siesta: Atomic coordinates (Bohr)")) and ":" in s:
            kind, rows, j = s.lower(), [], i + 1
            while j < len(L) and (m := re.match(r"\s*(?:siesta:)?((?:\s+-?\d+\.\d+){3})\s+(\d+)", L[j])):
                rows.append(([float(v) for v in m[1].split()], int(m[2])))
                j += 1
            if rows and (s.startswith("outcoor:") or not steps):
                steps.append({"x": np.array([r[0] for r in rows]), "s": [r[1] for r in rows], "u": "fractional" if "fractional" in kind else "bohr" if "bohr" in kind else "ang" if "ang" in kind else "alat",
                              "cell": None, "line": i + 1, "e": None, "f": None, "last": "final" in kind or "relaxed" in kind, "first": not s.startswith("outcoor:")})
            i = max(j, i + 1)
            continue
        elif s.startswith("siesta: E_KS(eV) =") and steps:
            steps[-1]["e"], steps[-1]["eline"] = float(s.split("=")[1]), i + 1
        elif s.startswith("siesta: Atomic forces (eV/Ang)") and steps:
            f, j = [], i + 1
            while j < len(L) and (m := re.match(r"\s*(?:siesta:)?\s*\d+((?:\s*-?\d+\.\d+){3})\s*$", L[j])):
                f.append(_floats(m[1]))
                j += 1
            if len(f) == len(steps[-1]["s"]):
                steps[-1]["f"] = np.array(f)
        elif re.match(r"Begin \S+ (opt\. move|MD step)|Begin (CG|Broyden|FIRE|MD|FC)\b", s):
            md |= "MD step" in s
            opt |= "opt" in s
        elif s.startswith("scf:") and (m := re.match(r"scf:\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", s)):
            if m[1] == "1" or not cycles:
                cycles.append([])
            cycles[-1].append((int(m[1]), float(m[3]) / HARTREE_EV))
        elif s.startswith("Mulliken Atomic Populations") or s.startswith("Hirshfeld Atomic Populations") or s.startswith("Voronoi Atomic Populations"):
            head = L[i + 1] if i + 1 < len(L) else ""
            r, j = [], i + 2
            while j < len(L) and re.match(r"\s*\d+\s+-?\d+\.\d+", L[j]):
                r.append(_floats(re.sub(r"[A-Za-z]\S*\s*$", "", L[j]))[1:])
                j += 1
            if r and "charge [q]" in head and steps and len(r) == len(steps[-1]["s"]):
                name = s.split()[0]
                c.charges[name] = Property(np.array([v[0] for v in r]), "e", i + 1)
                if "Sz [e]" in head:
                    c.spins[name] = Property(np.array([v[-1] for v in r]), "e", i + 1)
        elif s.startswith("spin moment:") and (m := re.search(r"\}\s*(-?\d+\.\d+)\s*$", s)):
            c.add("Momento magnético total", float(m[1]), "μB", i + 1)
        elif m := re.match(r"siesta:\s+Fermi\s*=\s*(-?\d+\.\d+)", s):
            c.add("Nível de Fermi", float(m[1]), "eV", i + 1)
        elif s.startswith("siesta: Electric dipole (Debye)"):
            v = _floats(s.split("=")[1])
            if len(v) == 3:
                c.add("Momento dipolar", float(np.linalg.norm(v)), "D", i + 1)
        elif m := re.match(r"redata: Net charge of the system\s*=\s*(-?\d+\.\d+)", s):
            c.charge = round(float(m[1])) if abs(float(m[1]) - round(float(m[1]))) < 1e-6 else None
        elif m := re.match(r"redata: Mesh Cutoff\s*=\s*([\d.]+)\s*(\w+)", s):
            c.add("Corte da malha", float(m[1]), m[2], i + 1)
        elif m := re.match(r"(?:xc_check|xc):\s*(GGA|LDA|Ceperley|Perdew|VDW)(.*)", s):
            c.method = (m[1] + m[2]).strip()
        elif re.match(r"(>> End of run|Job completed)", s):
            c.status = OK
        i += 1
    if not steps:
        raise ReadError("saída do SIESTA sem coordenadas atômicas")
    if len(steps) > 1 and steps[0]["first"]:
        del steps[0]        # eco da entrada, repetido no primeiro passo
    frames = []
    for q in steps:
        h = q["cell"] if q["cell"] is not None else cell
        if q["u"] == "fractional" and h is None or q["u"] == "alat" and alat is None:
            c.warnings.append("Geometria em unidades da rede sem a célula correspondente; o passo foi ignorado.")
            continue
        x = q["x"] @ h if q["u"] == "fractional" else q["x"] * {"ang": 1.0, "bohr": BOHR, "alat": alat}[q["u"]]
        if q["last"] and frames and len(x) == len(frames[-1].coords) and np.abs(x - frames[-1].coords).max() < 2e-6 * max(1.0, np.abs(x).max()):
            continue
        try:
            z = [species[k] for k in q["s"]]
        except KeyError:
            raise ReadError("a saída do SIESTA não informa o número atômico das espécies") from None
        f = Frame(z, x, h, pbc, energy=None if q["e"] is None else q["e"] / HARTREE_EV, label=f"Passo {len(frames) + 1}", line=q["line"])
        if q["f"] is not None:
            f.gradient = -q["f"] * BOHR / HARTREE_EV
        frames.append(f)
    if not frames:
        raise ReadError("saída do SIESTA sem célula para as coordenadas")
    if ghosts:
        c.warnings.append("Há átomos fantasmas (só funções de base) desenhados como átomos comuns.")
    c.frames, c.scf_cycles = frames, cycles
    e = [f.energy for f in frames]
    k = next((k for k in range(len(frames) - 1, -1, -1) if e[k] is not None), None)
    if k is not None:
        c.add("Energia eletrônica", e[k], "Eh", next(q.get("eline") for q in reversed(steps) if q["e"] is not None), note="E_KS do SIESTA, convertida de eV")
        if frames[-1].gradient is not None:
            c.add("Força máxima", float(np.abs(frames[-1].gradient).max() * HARTREE_EV / BOHR), "eV/Å", origin="derivado")
    if len(frames) > 1:
        c.kind, c.title = ("dinâmica", "Dinâmica molecular") if md else ("otimização", "Otimização")
        n = [k for k, v in enumerate(e) if v is not None]
        if len(n) > 1:
            c.path = Path_("md" if md else "opt", [frames[k] for k in n], np.arange(1, len(n) + 1.0), "Passo", np.array([e[k] for k in n]))
    label = re.search(r"System ?Label\s*[=:]?\s*(\S+)", text)
    _spectrum(doc, c, path, label[1] if label else path.stem)
    return doc


def _spectrum(doc, c, path, label):
    """Bandas, autovalores e DOS gravados pelo SIESTA ao lado da saída."""
    found = []
    for ext, fn in ((".bands", _bands), (".EIG", _eig)):
        p = path.with_name(label + ext)
        if c.bands is None and p.is_file():
            try:
                c.bands = fn(p, c.frames[-1])
                found.append(p.name)
            except (ValueError, IndexError, OSError, ReadError):
                c.warnings.append(f"{p.name} não pôde ser lido.")
    for ext, fn in ((".PDOS", _pdos), (".DOS", _dos)):
        p = path.with_name(label + ext)
        if c.dos is None and p.is_file():
            try:
                c.dos = fn(p)
                found.append(p.name)
            except (ValueError, IndexError, OSError, ReadError):
                c.warnings.append(f"{p.name} não pôde ser lido.")
    _gap(c)
    if found:
        doc.warnings.append(f"Também lidos, da mesma pasta: {', '.join(found)}.")


# Entrada -------------------------------------------------------------------------------------------------------------

def _fdf(path):
    """Rótulos (sem ., - e _) e blocos. O SIESTA vale-se da primeira ocorrência de cada um."""
    key = lambda t: re.sub(r"[-_.]", "", t).lower()
    v, blocks, cur = {}, {}, None
    for ln in read_lines(path):
        s = re.split(r"[#;!]", ln)[0].strip()
        if not s:
            continue
        f = s.split()
        if f[0].lower() == "%block":
            cur = blocks.setdefault(key(f[1]), []) if key(f[1]) not in blocks else []
        elif f[0].lower() == "%endblock":
            cur = None
        elif cur is not None:
            cur.append(f)
        else:
            v.setdefault(key(f[0]), [q for q in f[1:] if q not in ("=", ":")])
    return v, blocks


def looks_like_fdf(h, p):
    return p.suffix.lower() == ".fdf" and "atomiccoordinatesandatomicspecies" in re.sub(r"[-_.]", "", h).lower()


def read_fdf(path, progress):
    from .structures import cell_from_parameters
    v, b = _fdf(path)
    if "atomiccoordinatesandatomicspecies" not in b or "chemicalspecieslabel" not in b:
        raise ReadError("entrada do SIESTA sem AtomicCoordinatesAndAtomicSpecies ou ChemicalSpeciesLabel (podem estar em um arquivo incluído com %include)")
    a = v.get("latticeconstant")
    alat = float(a[0]) * (1.0 if len(a) > 1 and a[1].lower().startswith("ang") else BOHR) if a else None
    cell = None
    if alat:
        cell = np.eye(3) * alat
        if "latticevectors" in b:
            cell = np.array([[float(q) for q in r[:3]] for r in b["latticevectors"][:3]]) * alat
        elif "latticeparameters" in b:
            p = [float(q) for q in b["latticeparameters"][0][:6]]
            cell = cell_from_parameters(*(q * alat for q in p[:3]), *p[3:])
    fmt = re.sub(r"[-_.]", "", (v.get("atomiccoordinatesformat") or ["Bohr"])[0]).lower()
    x, z, sp = [], [], {int(r[0]): _z(r[1]) for r in b["chemicalspecieslabel"]}
    n = int((v.get("numberofatoms") or [10 ** 9])[0])
    for r in b["atomiccoordinatesandatomicspecies"][:n]:
        x.append([float(q) for q in r[:3]])
        z.append(sp[int(r[3])])
    x = np.array(x)
    if fmt in ("fractional", "scaledbylatticevectors"):
        if cell is None:
            raise ReadError("coordenadas fracionárias sem LatticeConstant")
        x = x @ cell
    elif fmt in ("lattice", "scaledcartesian"):
        if alat is None:
            raise ReadError("coordenadas em unidades da rede sem LatticeConstant")
        x = x * alat
    elif fmt in ("ang", "notscaledcartesianang"):
        pass
    elif fmt in ("bohr", "notscaledcartesianbohr"):
        x = x * BOHR
    else:
        raise ReadError(f"AtomicCoordinatesFormat desconhecido: {fmt}")
    name = " ".join(v.get("systemname") or v.get("systemlabel") or ["Geometria"])
    f = Frame(z, x, cell, FULL if cell is not None else (False,) * 3, label=name)
    q = v.get("netcharge")
    return Document(path, "SIESTA", format="Entrada SIESTA (.fdf)", calculations=[Calculation("Geometria", "geometria", [f], line=1, charge=round(float(q[0])) if q else None)])


def looks_like_xv(h, p):
    return p.suffix == ".XV" and len(_floats(h.splitlines()[0])) == 6


def read_xv(path, progress=None):
    L = read_lines(path)
    cell = np.array([_floats(ln)[:3] for ln in L[:3]]) * BOHR
    r = [_floats(ln) for ln in L[4:4 + int(L[3])]]
    f = Frame([_z(q[1]) for q in r], np.array([q[2:5] for q in r]) * BOHR, cell, FULL, label="Geometria")
    c = Calculation("Geometria", "geometria", [f], line=1)
    doc = Document(path, "SIESTA", format="Geometria do SIESTA (.XV)", calculations=[c])
    return doc


# Bandas e DOS ----------------------------------------------------------------------------------------------------------

def _filled(b):
    """Ocupações 0 ou 1 quando o mesmo número de bandas fica abaixo de Fermi em todos os pontos k: só então há gap."""
    n = (b.energies < b.fermi).sum(-1)
    if (n == n[:, :1]).all():
        b.occupations = (b.energies < b.fermi).astype(float)
    return b


def _bands(path, frame=None):
    v = []
    L = read_lines(path)
    fermi, head = _floats(L[0])[0], _floats(L[3])
    nb, ns, nk = (int(q) for q in head)
    i = 4
    need = nk * (1 + nb * ns)
    while i < len(L) and len(v) < need:
        v += _floats(L[i])
        i += 1
    if len(v) != need:
        raise ReadError("arquivo de bandas do SIESTA incompleto ou gravado com BandPoints, sem caminho")
    a = np.array(v).reshape(nk, 1 + nb * ns)
    x = a[:, 0] / BOHR
    b = Bands(np.full((nk, 3), np.nan), a[:, 1:].reshape(nk, ns, nb).transpose(1, 0, 2), None, fermi, x, line=1)
    for ln in L[i + 1:i + 1 + int(L[i].split()[0])] if i < len(L) else []:
        if m := re.match(r"\s*(-?[\d.]+)\s+'(.*)'", ln):
            t = m[2].strip().lstrip("\\")
            t = {"gamma": "Γ", "g": "Γ"}.get(t.lower(), t)
            k = int(np.abs(a[:, 0] - float(m[1])).argmin())
            if b.ticks and b.ticks[-1][0] == k:
                if b.ticks[-1][1] != t:
                    b.ticks[-1] = (k, f"{b.ticks[-1][1]}|{t}")
            else:
                b.ticks.append((k, t))
    return _filled(b)


def _eig(path, frame=None):
    L = read_lines(path)
    fermi, (nb, ns, nk) = _floats(L[0])[0], (int(q) for q in L[1].split()[:3])
    v = np.array([q for ln in L[2:] for q in _floats(ln)])
    if len(v) != nk * (1 + nb * ns):
        raise ReadError("arquivo .EIG do SIESTA incompleto")
    a = v.reshape(nk, 1 + nb * ns)
    kp = path.with_suffix(".KP")
    k = np.full((nk, 3), np.nan)
    if kp.is_file():
        r = [_floats(ln) for ln in read_lines(kp)[1:nk + 1]]
        if len(r) == nk and all(len(q) >= 4 for q in r):
            k = np.array([q[1:4] for q in r])
            if frame is not None and frame.cell is not None:        # 1/bohr, com 2π, para frações da célula recíproca
                k = k / BOHR @ frame.cell.T / (2 * np.pi)
    return _filled(Bands(k, a[:, 1:].reshape(nk, ns, nb).transpose(1, 0, 2), None, fermi, line=1))


def _both(v):
    """Sem polarização, o SIESTA grava a DOS de um spin só; os outros programas gravam a soma."""
    return 2 * v if len(v) == 1 else v


def _dos(path):
    a = np.array([q for ln in read_lines(path) if len(q := _floats(ln)) >= 2])
    fermi = None
    e = path.with_suffix(".EIG")
    if e.is_file():
        with open(e, encoding="utf-8", errors="replace") as st:
            fermi = _floats(st.readline())[0]
    return StateDensity(a[:, 0], _both(a[:, 1:3].T), {}, fermi)


def _pdos(path):
    import xml.etree.ElementTree as ET
    try:
        r = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ReadError(f"PDOS do SIESTA corrompido: {exc}") from exc
    ns = min(2, int(r.findtext("nspin")))
    e = np.array(r.findtext("energy_values").split(), float)
    f = r.findtext("fermi_energy")
    d = StateDensity(e, np.zeros((ns, len(e))), {}, float(f) if f else None)
    for o in r.iter("orbital"):
        v = _both(np.array(o.findtext("data").split(), float).reshape(len(e), -1)[:, :ns].T)
        d.total += v
        key = int(o.get("atom_index")) - 1, LAYER[int(o.get("l"))]
        d.partial[key] = d.partial.get(key, 0) + v
    return d


def _near_structure(path):
    """Geometria da mesma pasta, com o mesmo SystemLabel: .XV (final), .fdf ou a saída."""
    stem = path.name.split(".")[0]
    for q, fn in ((path.with_name(stem + ".XV"), read_xv), (path.with_name(stem + ".fdf"), read_fdf), *((p, read_fdf) for p in sorted(path.parent.glob("*.fdf")))):
        if q.is_file():
            try:
                return q, fn(q, None).calculations[0].frames[0]
            except (ReadError, ValueError, KeyError, IndexError):
                continue
    raise ReadError(f"falta a geometria: deixe {stem}.XV ou a entrada .fdf na pasta deste arquivo")


def looks_like_bands(h, p):
    L = h.splitlines()[:5]
    return p.suffix == ".bands" and len(L) == 5 and [len(_floats(q)) for q in L[:4]] == [1, 2, 2, 3] and re.fullmatch(r"\s*\d+\s+\d+\s+\d+\s*", L[3]) is not None


def looks_like_eig(h, p):
    L = h.splitlines()[:3]
    return p.suffix == ".EIG" and len(L) == 3 and len(_floats(L[0])) == 1 and re.fullmatch(r"\s*\d+\s+\d+\s+\d+\s*", L[1]) is not None


def looks_like_pdos(h, p):
    return "<pdos>" in h[:300] and "<nspin>" in h


def looks_like_dos(h, p):
    L = h.splitlines()[:6]
    return p.suffix == ".DOS" and len(L) == 6 and all(len(_floats(q)) in (2, 3) for q in L)


def _read(fn, what, title):
    def go(path, progress):
        src, frame = _near_structure(path)
        doc, c = _document(path, frame, src, "SIESTA", f"{title} do SIESTA", title, title.lower())
        setattr(c, what, fn(path, frame) if what == "bands" else fn(path))
        _gap(c)
        return doc
    return go


read_bands = _read(_bands, "bands", "Estrutura de bandas")
read_eig = _read(_eig, "bands", "Autovalores")
read_dos = _read(_dos, "dos", "Densidade de estados")
read_pdos = _read(_pdos, "dos", "Densidade de estados projetada")
