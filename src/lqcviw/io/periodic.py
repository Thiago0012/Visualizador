"""Programas periódicos: detalhes de VASP, Quantum ESPRESSO e CP2K que o ASE não expõe, DOS, bandas e CHGCAR."""
import re
from dataclasses import dataclass, field

import numpy as np

from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Path_, Property, ReadError
from ..core.units import BOHR, HARTREE_EV
from .text import num, read_lines
from .volume import Volume

RY = 0.5                    # Eh
FULL = (True, True, True)


@dataclass
class StateDensity:
    """DOS do arquivo. Energias em eV, absolutas; densidades em estados/eV por spin."""
    energies: np.ndarray
    total: np.ndarray                       # (spin, E)
    partial: dict = field(default_factory=dict)     # (átomo, camada) → (spin, E)
    fermi: float | None = None


@dataclass
class Bands:
    """Autovalores por ponto k. ``energies``: (spin, k, banda) em eV; ``k``: frações da célula recíproca ou unidades do arquivo."""
    k: np.ndarray
    energies: np.ndarray
    occupations: np.ndarray | None = None
    fermi: float | None = None
    path: np.ndarray | None = None          # distância acumulada, quando se conhece a célula recíproca
    ticks: list = field(default_factory=list)       # [(índice, rótulo)] das quebras de direção
    line: int | None = None
    unit: str = "eV"                        # "cm⁻¹": frequências de fônons, sem ocupação nem nível de Fermi

    @property
    def is_path(self):
        """Linha contínua no espaço recíproco (e não uma malha de integração)."""
        return self.path is not None and len(self.k) >= 8 and len(self.ticks) < 0.5 * len(self.k)

    def edges(self):
        """(topo da valência, fundo da condução, direto?) em eV, ou None quando há bandas parcialmente ocupadas."""
        if self.occupations is None:
            return None
        full = self.occupations > 0.5 * self.occupations.max()
        part = (self.occupations > 0.02 * self.occupations.max()) & (self.occupations < 0.98 * self.occupations.max())
        if part.any() or not full.any() or full.all():
            return None
        v, c = np.where(full, self.energies, -np.inf), np.where(full, np.inf, self.energies)
        top, low = float(v.max()), float(c.min())
        if low <= top:
            return None
        return top, low, bool(np.argwhere(v == top)[0][1] == np.argwhere(c == low)[0][1])

    def masses(self, tol=2e-3):
        """Massas efetivas nas bordas do gap, ao longo do caminho: [(portador, ponto, direção, banda, m*/mₑ)].

        1/m* = (d²E/dk²)/ħ². Num ponto especial a banda é par em k, e E(k) = E₀ + a k² + b k⁴ é ajustada para cada lado; num extremo dentro de um
        trecho, a parábola completa usa os vizinhos dos dois lados. Bandas degeneradas na borda aparecem em linhas próprias.
        """
        e = self.edges()
        if e is None or not self.is_path or self.unit != "eV":
            return []
        full, names, out = self.occupations > 0.5 * self.occupations.max(), dict(self.ticks), []
        jumps = {i for i in range(len(self.k) - 1) if self.path[i + 1] - self.path[i] < 1e-9}
        breaks = sorted(set(names) | jumps | {i + 1 for i in jumps} | {0, len(self.k) - 1})
        label = lambda i: next((names[q] for q in (i, i - 1, i + 1) if q in names and abs(self.path[q] - self.path[i]) < 1e-9 and names[q]), "")
        for kind, edge, occ in (("lacuna", e[0], True), ("elétron", e[1], False)):
            seen = set()
            for s, i, j in np.argwhere((np.abs(self.energies - edge) < tol) & (full == occ)):
                y = self.energies[s, :, j]
                a, z = max(0, i - 1), min(len(y), i + 2)
                if y[i] != (y[a:z].max() if occ else y[a:z].min()):
                    continue            # vizinho do extremo, dentro da tolerância
                spans = [(p, q) for p, q in zip(breaks[:-1], breaks[1:]) if p <= i <= q and q - p >= 3 and p not in jumps]
                for p, q in spans:
                    if p < i < q:
                        w = np.arange(max(p, i - 2), min(q, i + 2) + 1)
                        c = np.polyfit(self.path[w] - self.path[i], y[w], 2)[0] if len(w) >= 4 else None
                        at, to = f"{100 * (self.path[i] - self.path[p]) / (self.path[q] - self.path[p]):.0f} % de {label(p)}–{label(q)}", f"{label(p)}–{label(q)}"
                    else:
                        w = np.arange(i, i + 5) if i == p else np.arange(i, i - 5, -1)
                        w = w[(w >= p) & (w <= q)]
                        d = np.abs(self.path[w] - self.path[i])[1:]
                        c = np.linalg.lstsq(np.c_[d ** 2, d ** 4], y[w][1:] - y[i], rcond=None)[0][0] if len(d) >= 3 else None
                        at, to = label(i), f"{label(i)}–{label(q if i == p else p)}"
                    if c is None or abs(c) < 1e-6:
                        continue
                    m = HBAR2_ME / (2 * c) * (-1 if occ else 1)
                    key = (s, at, to, j)
                    if m > 0 and key not in seen:
                        seen.add(key)
                        out.append((kind + (" αβ"[1 + s] if len(self.energies) == 2 else ""), at, to, int(j), float(m)))
        return out


HBAR2_ME = 7.6199682        # ħ²/mₑ em eV·Å²


def _with_path(b, cell):
    """Distância acumulada e pontos em que a direção muda, a partir das coordenadas fracionárias."""
    if cell is None or len(b.k) < 2:
        return b
    g = 2 * np.pi * np.linalg.inv(cell).T
    d = np.diff(b.k @ g, axis=0)
    n = np.linalg.norm(d, axis=1)
    u = d / np.where(n > 1e-9, n, 1)[:, None]
    turn = [0] + [i + 1 for i in range(len(u) - 1) if n[i] < 1e-9 or n[i + 1] < 1e-9 or u[i] @ u[i + 1] < 0.999] + [len(b.k) - 1]
    if len(turn) < 0.5 * len(b.k):      # num caminho, um trecho de um passo só é um salto (U|K): os dois pontos ficam na mesma abscissa
        for i, j in zip(turn[1:-1], turn[2:]):
            if j == i + 1 and n[i] > 1e-9 and n[i - 1] > 1e-9 and (n[i + 1] > 1e-9 if j < len(n) else n[i] > 1.5 * n[i - 1]):
                n[i] = 0
    b.path = np.r_[0, np.cumsum(n)]
    sp = _special(cell) if b.is_path or len(turn) < 0.5 * len(b.k) else {}
    b.ticks = [(i, _name(b.k[i], sp)) for i in dict.fromkeys(turn)]
    b.ticks = merged_ticks(b.path, b.ticks)
    return b


def merged_ticks(path, ticks):
    """Pontos de mesma abscissa viram um só rótulo: o fim de um trecho e o começo do seguinte."""
    out = []
    for i, n in ticks:
        if out and abs(path[out[-1][0]] - path[i]) < 1e-9:
            j, m = out[-1]
            out[-1] = (j, m if m == n or not n else f"{m}|{n}" if m else n)
        else:
            out.append((i, n))
    return out


def _special(cell):
    """Pontos especiais da rede de Bravais (Setyawan e Curtarolo, 2010), na base da própria célula."""
    try:
        from ase.cell import Cell
        return {n: np.asarray(v) for n, v in Cell(cell).bandpath(npoints=0).special_points.items() if n != "G"}
    except Exception:
        return {}


def _name(k, special=None):
    if np.abs(k).max() < 1e-4:
        return "Γ"
    for n, v in (special or {}).items():
        if any(np.abs(d - np.round(d)).max() < 2e-3 for d in (k - v, k + v)):       # iguais a menos de um vetor da rede recíproca ou da inversão
            return n
    fr = {0.5: "½", 0.25: "¼", 0.75: "¾", 1 / 3: "⅓", 2 / 3: "⅔", 0.375: "⅜", 0.625: "⅝", 0.0: "0", 1.0: "1"}
    return " ".join(next((("−" if v < -1e-4 else "") + t for q, t in fr.items() if abs(abs(v) - q) < 2e-3), f"{v:.2f}") for v in k)


# VASP -----------------------------------------------------------------------------------------------------------------

def vasprun(path):
    """(DOS, bandas, detalhes) de um vasprun.xml. Leitura em fluxo; tolera arquivo interrompido."""
    import xml.etree.ElementTree as ET
    dos = bands = None
    info, cell, k, atoms = {}, None, None, []
    rows = lambda s: np.array([[float(v) for v in r.text.split()] for r in s.findall("r")])
    try:
        for _, el in ET.iterparse(str(path)):
            t = el.tag
            if t == "atominfo":
                a = el.find("array[@name='atoms']/set")
                atoms = [rc.find("c").text.strip() for rc in a] if a is not None else []
            elif t == "incar":
                info.update({i.get("name"): (i.text or "").strip() for i in el.findall("i")})
            elif t == "kpoints":
                v = el.find("varray[@name='kpointlist']")
                k = None if v is None else np.array([[float(q) for q in r.text.split()] for r in v])
            elif t == "structure":
                v = el.find("crystal/varray[@name='basis']")
                cell = None if v is None else np.array([[float(q) for q in r.text.split()] for r in v])
                if el.get("name") == "finalpos":
                    info["terminou"] = True
            elif t == "eigenvalues" and k is not None:
                sp = [np.array([rows(q) for q in s]) for s in el.findall("array/set/set")]
                if sp and all(s.ndim == 3 for s in sp):
                    m = np.array(sp)
                    bands = Bands(k[:m.shape[1]], m[..., 0], m[..., 1] if m.shape[-1] > 1 else None)
            elif t == "dos":
                f = el.find("i[@name='efermi']")
                tot = [rows(s) for s in el.findall("total/array/set/set")]
                if tot:
                    dos = StateDensity(tot[0][:, 0], np.array([s[:, 1] for s in tot]), {}, None if f is None else float(f.text))
                    names = [q.text.strip() for q in el.findall("partial/array/field")][1:]
                    for a, ion in enumerate(el.findall("partial/array/set/set")):
                        sp = np.array([rows(s) for s in ion.findall("set")])
                        if sp.ndim != 3:
                            continue
                        for l in "spdf":
                            cols = [i + 1 for i, n in enumerate(names) if n.startswith(l) or l == "d" and n.startswith(("x2", "dx2")) or l == "f" and n.startswith("f")]
                            cols = [i for i in cols if i < sp.shape[2]]
                            if cols:
                                dos.partial[a, l] = sp[:, :, cols].sum(2)
            if t in ("calculation", "scstep", "dos", "eigenvalues", "projected"):
                el.clear()
    except ET.ParseError:
        info["truncado"] = True
    if bands is not None:
        bands.fermi = dos.fermi if dos else None
        _with_path(bands, cell)
    return dos, bands, info, atoms


def _outcar(L, c):
    ef = next((k for k in range(len(L) - 1, -1, -1) if "E-fermi" in L[k]), None)
    if ef is not None:
        c.add("Energia de Fermi", num(L[ef].split(":")[1].split()[0]), "eV", ef + 1)
    for i, ln in enumerate(L[:4000]):
        if "ENCUT  =" in ln:
            c.add("Corte de energia", num(ln.split("=")[1].split()[0]), "eV", i + 1)
        elif ln.startswith("   ISPIN  ="):
            c.add("Polarização de spin", "sim" if ln.split("=")[1].split()[0] == "2" else "não", "", i + 1)
        elif "k-points           NKPTS" in ln:
            c.add("Pontos k irredutíveis", int(ln.split("=")[1].split()[0]), "", i + 1)
        elif ln.startswith("   GGA     ="):
            c.method = {"--": None, "PE": "PBE", "PS": "PBEsol", "RP": "RPBE", "91": "PW91"}.get(ln.split("=")[1].split()[0], ln.split("=")[1].split()[0])
        elif "TITEL" in ln and "PAW_PBE" in ln and c.method is None:
            c.method = "PBE"
    from ..science.elastic import vasp
    if (q := vasp(L)) is not None:
        c.add("Constantes elásticas", q[0], "GPa", q[1], note="notação de Voigt: xx, yy, zz, yz, xz, xy")
    scf, cyc = [], []
    for ln in L:
        m = re.match(r"^-+ Iteration\s+(\d+)\(\s*(\d+)\)", ln)
        if m:
            if int(m[2]) == 1 and cyc:
                scf.append(cyc)
                cyc = []
            continue
        if ln.lstrip().startswith("free energy    TOTEN") and "=" in ln:
            v = num(ln.split("=")[1].split()[0])
            if v is not None:
                cyc.append((len(cyc) + 1, v / HARTREE_EV))
    if cyc:
        scf.append(cyc)
    c.scf_cycles = scf
    c.status = OK if any("General timing and accounting" in ln for ln in L[-120:]) else INCOMPLETE


# Quantum ESPRESSO -----------------------------------------------------------------------------------------------------

def _espresso(L, c, cell):
    scf, cyc = [], []
    ks, eig, occ, fermi = [], [], [], None
    conv = []
    i = 0
    while i < len(L):
        ln = L[i]
        if "total energy              =" in ln:
            v = num(ln.split("=")[1].split()[0])
            cyc.append((len(cyc) + 1, v * RY))
            if ln.startswith("!"):
                scf.append(cyc)
                cyc = []
        elif "Exchange-correlation" in ln and "=" in ln and c.method is None:
            c.method = ln.split("=")[1].split("(")[0].strip() or None
        elif "kinetic-energy cutoff" in ln:
            c.add("Corte de energia", num(ln.split("=")[1].split()[0]), "Ry", i + 1)
        elif "charge density cutoff" in ln:
            c.add("Corte da densidade", num(ln.split("=")[1].split()[0]), "Ry", i + 1)
        elif "number of k points=" in ln:
            c.add("Pontos k", int(ln.split("=")[1].split()[0]), "", i + 1)
        elif "the Fermi energy is" in ln:
            fermi = num(ln.split("is")[1].split()[0])
            c.add("Energia de Fermi", fermi, "eV", i + 1)
        elif "highest occupied" in ln:
            v = [num(t) for t in re.findall(r"-?\d+\.\d+", ln)]
            if v:
                c.add("Topo da valência", v[0], "eV", i + 1)
            if len(v) > 1:
                c.add("Fundo da condução", v[1], "eV", i + 1)
        elif "Total force =" in ln:
            f = num(ln.split("=")[1].split()[0])
            conv.append(f)
        elif ln.strip().startswith("P=") or "P=" in ln and "total   stress" in ln:
            m = re.search(r"P=\s*(-?\d+\.\d+)", ln)
            if m:
                c.add("Pressão", num(m[1]), "kbar", i + 1)
        elif "End of self-consistent calculation" in ln or "End of band structure calculation" in ln:
            ks, eig, occ = [], [], []
        elif re.match(r"^\s+k =.*bands \(ev\)", ln):
            ks.append([float(v) for v in re.findall(r"-?\d+\.\d{4}", ln.split("(")[0])])
            i, v = _numbers(L, i + 2)
            eig.append(v)
            if i + 1 < len(L) and "occupation numbers" in L[i + 1] or i < len(L) and "occupation numbers" in L[i]:
                i, v = _numbers(L, i + (2 if "occupation numbers" in L[i + 1] else 1))
                occ.append(v)
            continue
        i += 1
    c.scf_cycles = scf + ([cyc] if cyc else [])
    if conv:
        c.add("Força total", conv[-1], "Ry/bohr")
    if eig and len({len(v) for v in eig}) == 1:
        # Coordenadas k do pw.x em 2π/alat: convertidas para frações da célula recíproca.
        alat = next((num(ln.split("=")[1].split()[0]) for ln in L[:200] if "lattice parameter (alat)" in ln), None)
        k = np.array(ks)
        if alat and cell is not None and k.shape[1:] == (3,):
            k = (k / (alat * BOHR)) @ np.asarray(cell).T
        full = np.array(occ) if len(occ) == len(eig) and len({len(v) for v in occ}) == 1 else None
        head = "\n".join(L[:400])
        ne = re.search(r"number of electrons\s*=\s*([\d.]+)", head)
        if full is None and ne and not re.search(r"smearing|tetrahedron", head) and "magnetization" not in head and "spin-orbit" not in head.lower():
            n = float(ne[1])                # ocupações fixas: as n/2 bandas mais baixas estão cheias
            if n % 2 == 0 and n / 2 < len(eig[0]):
                full = np.zeros((len(eig), len(eig[0])))
                full[:, :int(n / 2)] = 1.0
        c.bands = _with_path(Bands(k, np.array(eig)[None], None if full is None else full[None], fermi), cell)
    c.status = OK if any("JOB DONE" in ln for ln in L[-20:]) else INCOMPLETE


def _numbers(L, i):
    out = []
    while i < len(L) and L[i].strip():
        f = re.findall(r"-?\d+\.\d+", L[i])
        if not f:
            break
        out += [float(v) for v in f]
        i += 1
    return i, out


def enrich(doc, path):
    """Completa um documento lido pelo ASE com nível de teoria, estado, ciclos de SCF, DOS e bandas."""
    from .solid import kpoint_labels
    c = doc.calculations[0]
    cell = c.frames[-1].cell if c.frames else (c.path.frames[-1].cell if c.path else None)
    if doc.format == "vasprun.xml":
        dos, bands, info, _ = vasprun(path)
        c.dos, c.bands = dos, bands
        kpoint_labels(path.parent, bands)
        if dos is not None and dos.fermi is not None:
            c.add("Energia de Fermi", dos.fermi, "eV")
        c.method = {"PE": "PBE", "PS": "PBEsol", "RP": "RPBE", "91": "PW91"}.get(info.get("GGA", "").upper(), info.get("GGA") or None)
        c.add("Corte de energia", num(info.get("ENCUT", "")), "eV")
        c.status = OK if info.get("terminou") and not info.get("truncado") else INCOMPLETE
        if info.get("truncado"):
            c.warnings.append("vasprun.xml interrompido: foram lidos os passos completos.")
    elif doc.format == "OUTCAR":
        _outcar(read_lines(path), c)
    elif doc.format == "Saída pw.x":
        _espresso(read_lines(path), c, cell)
    e = c.bands.edges() if getattr(c, "bands", None) is not None else None
    if e:
        c.add("Gap de banda", e[1] - e[0], "eV", origin="derivado", note="direto, nos pontos k do arquivo" if e[2] else "indireto, nos pontos k do arquivo")
    if len(c.frames) > 1 or c.path is not None and len(c.path.frames) > 1:
        c.kind = "relaxação ou dinâmica"
        c.title = "Relaxação ou dinâmica"
    elif c.energy is not None:
        c.kind, c.title = "ponto único", "Ponto único"
    return doc


# CP2K -----------------------------------------------------------------------------------------------------------------

def read_cp2k(path, progress):
    L = read_lines(path)
    starts = [i for i, ln in enumerate(L) if "PROGRAM STARTED AT" in ln] or [0]
    doc = Document(path, "CP2K", format="Saída CP2K")
    for n, (a, b) in enumerate(zip(starts, starts[1:] + [len(L)])):
        progress(a / max(1, len(L)))
        c = Calculation(line=a + 1, end_line=b)
        cell, z, x, frames, e, scf, cyc = np.zeros((3, 3)), [], [], [], None, [], []
        pbc, i = FULL, a
        while i < b:
            ln = L[i]
            if ln.startswith(" CELL| Vector"):
                cell["abc".index(ln.split()[2])] = [float(v) for v in ln.split(":")[1].split("|")[0].split()[:3]]
            elif ln.startswith(" CELL| Periodicity") or "Periodicity" in ln and ln.startswith(" CELL"):
                t = ln.split()[-1]
                pbc = tuple(q in t.upper() for q in "XYZ")
            elif "ATOMIC COORDINATES IN" in ln.upper() and "MODULE" in ln:
                s = BOHR if "bohr" in ln.lower() else 1.0
                z, x, j = [], [], i + 1
                while j < b and not re.match(r"^\s+\d+\s+\d+\s+[A-Z]", L[j]):
                    j += 1
                while j < b and (m := re.match(r"^\s+\d+\s+\d+\s+([A-Z][a-z]?)\s+(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", L[j])):
                    z.append(int(m[2]))
                    x.append([float(m[k]) * s for k in (3, 4, 5)])
                    j += 1
                frames.append(Frame(z, x, cell.copy() if abs(np.linalg.det(cell)) > 1e-6 else None, pbc, label=f"Geometria {len(frames) + 1}", line=i + 1))
                i = j
                continue
            elif ln.startswith(" ENERGY| Total FORCE_EVAL"):
                e = num(ln.split()[-1])
                c.add("Energia eletrônica", e, "Eh", i + 1)
                if frames:
                    frames[-1].energy = e
                if cyc:
                    scf.append(cyc)
                    cyc = []
            elif ln.startswith(" GLOBAL| Run type"):
                c.kind = {"ENERGY": "ponto único", "ENERGY_FORCE": "ponto único", "GEO_OPT": "otimização", "CELL_OPT": "otimização de célula", "MD": "dinâmica", "VIBRATIONAL_ANALYSIS": "frequências", "BAND": "NEB"}.get(ln.split()[-1], ln.split()[-1].lower())
            elif ln.startswith(" FUNCTIONAL|") and c.method is None:
                c.method = ln.split("|")[1].strip(" :") or None
            elif ln.startswith(" DFT| Multiplicity"):
                c.multiplicity = int(ln.split()[-1])
            elif ln.startswith(" DFT| Charge"):
                c.charge = int(ln.split()[-1])
            elif re.match(r"^\s+\d+ \S+\s.*\s-?\d+\.\d+E[+-]\d+$|^\s+\d+ (OT|P_Mix|Broy|DIIS|Pulay)", ln) and (v := re.findall(r"-?\d+\.\d{8,}", ln)):
                cyc.append((int(ln.split()[0]), float(v[-1])))
            elif "The highest (occupied)" in ln or "Fermi energy:" in ln:
                v = num(ln.split()[-1])
                if v is not None and "Fermi" in ln:
                    c.add("Energia de Fermi", v * HARTREE_EV, "eV", i + 1, note="convertida de Eh")
            elif "Mulliken Population Analysis" in ln or "Hirshfeld Charges" in ln:
                q, j = [], i + 1
                while j < b and "otal charge" not in L[j] and "Total Charge" not in L[j] and j < i + 100000:
                    f = L[j].split()
                    if len(f) >= 5 and f[0].isdigit() and num(f[-1]) is not None:
                        q.append(float(f[-1]))
                    j += 1
                c.charges["Mulliken" if "Mulliken" in ln else "Hirshfeld"] = Property(np.array(q), "e", i + 1)
                i = j
            elif "SCF run NOT converged" in ln:
                c.warnings.append(f"SCF não convergido (linha {i + 1}).")
            i += 1
        if cyc:
            scf.append(cyc)
        if not frames or c.kind.startswith("otimização") or c.kind == "dinâmica":
            from .programs import cp2k_trajectory
            project = next((ln.split()[-1] for ln in L[a:min(b, a + 200)] if "GLOBAL| Project name" in ln), None)
            box = cell if abs(np.linalg.det(cell)) > 1e-6 else None
            more, src = cp2k_trajectory(path, project, box, pbc if box is not None else (False,) * 3)
            if more and (not frames or len(more[0].numbers) == len(frames[0].numbers)):
                frames = more
                c.warnings.append(f"As geometrias de cada passo foram lidas de {src.name}, na mesma pasta.")
        c.scf_cycles, c.frames = scf, frames
        c.status = OK if any("PROGRAM ENDED AT" in L[k] for k in range(max(a, b - 60), b)) else INCOMPLETE
        c.title = (f"Etapa {n + 1}: {c.kind}" if len(starts) > 1 else c.kind.capitalize())
        if len(frames) > 1:
            c.path = Path_("opt", frames, None, "Ciclo", None)
        elif frames and (c.kind.startswith("otimização") or c.kind == "dinâmica"):
            c.warnings.append("A saída do CP2K não repete a geometria a cada passo: abra o arquivo projeto-pos-1.xyz para ver a trajetória.")
        for k in [k for k, q in c.charges.items() if not frames or len(q.value) != len(frames[-1].numbers)]:
            del c.charges[k]
        if frames:
            doc.calculations.append(c)
        if not doc.version:
            doc.version = next((L[k].split("version")[-1].strip() for k in range(a, min(b, a + 80)) if "CP2K| version string" in L[k]), "")
    if not doc.calculations:
        raise ReadError("esta saída do CP2K não repete a geometria (PRINT_LEVEL LOW); deixe o arquivo projeto-pos-1.xyz na mesma pasta ou abra a entrada .inp")
    return doc


# Densidades do VASP ----------------------------------------------------------------------------------------------------

def looks_like_chgcar(head, path):
    """POSCAR seguido de uma linha com três inteiros (a grade)."""
    L = head.splitlines()
    try:
        k = 6 if all(t.isdigit() for t in L[6].split()) and L[6].split() else 5
        n = sum(int(t) for t in L[k].split())
        q = L[k + 2 + n:k + 5 + n]
        return any(len(r.split()) == 3 and all(t.isdigit() and int(t) > 1 for t in r.split()) for r in q)
    except (IndexError, ValueError):
        return path.name.upper().startswith(("CHGCAR", "CHG", "LOCPOT", "ELFCAR", "PARCHG", "AECCAR"))


def read_chgcar(path, progress):
    """CHGCAR, PARCHG, ELFCAR e LOCPOT. CHGCAR guarda ρ·V(Å³): aqui é convertido para e/bohr³."""
    from .structures import read_poscar
    doc = read_poscar(path, progress)
    f = doc.calculations[0].frames[0]
    with open(path, encoding="utf-8", errors="replace") as st:
        body = st.read()
    m = re.search(r"\n[ \t]*\r?\n?[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]*\r?\n", body[len("\n".join(body.splitlines()[:7])) + 20 * len(f.numbers):])
    if m is None:
        raise ValueError("grade não encontrada depois da estrutura")
    shape = tuple(int(v) for v in m.groups())
    count = int(np.prod(shape))
    tail = body[body.index(m.group(0), len(f.numbers) * 20) + len(m.group(0)):]
    key = f"{shape[0]} {shape[1]} {shape[2]}"
    blocks = re.split(r"\n[ \t]*" + r"[ \t]+".join(map(str, shape)) + r"[ \t]*\n", tail)
    name = path.name.upper()
    kind = "ELF" if "ELFCAR" in name else "potencial eletrostático" if "LOCPOT" in name else "densidade"
    scale = 1 / f_volume(f) * BOHR ** 3 if kind == "densidade" else -1 / HARTREE_EV if kind.startswith("potencial") else 1.0
    vols = []
    for n, b in enumerate(blocks[:2]):
        v = np.array(b.split("augmentation")[0].split()[:count], float)
        if len(v) < count:
            if n == 0:
                raise ValueError(f"arquivo truncado: {len(v)} de {count} valores")
            break
        q = "densidade de spin" if n and kind == "densidade" else kind
        vols.append(Volume(np.zeros(3), f.cell / np.array(shape)[:, None], v.reshape(shape, order="F") * scale, q, {"densidade": "e/bohr³", "densidade de spin": "e/bohr³", "ELF": ""}.get(q, "Eh/e"), (path.name,)))
    vols[0].others = vols[1:]
    c = Calculation(f"{kind.capitalize()} ({path.name})", "campo volumétrico", [f], line=1, volume=vols[0])
    c.add("Grade", key.replace(" ", " × "))
    if kind == "densidade":
        c.add("Integral na grade", vols[0].integral(), "e", origin="derivado", note="elétrons de valência; as cargas de aumento PAW não entram")
    return Document(path, "VASP", format="Densidade do VASP" if kind == "densidade" else f"{path.name} do VASP", calculations=[c])


def f_volume(frame):
    return abs(np.linalg.det(frame.cell))
