"""ABINIT anterior à versão 9 (texto) e arquivos NetCDF: histórico, densidade e potenciais, bandas de fônons e DOS de fônons."""
import re

import numpy as np

from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Modes, Path_, ReadError
from ..core.units import BOHR, EV_CM, HARTREE_EV
from .periodic import FULL, Bands, StateDensity, _with_path
from .volume import Volume

FIELDS = {"density": "densidade", "exchange_correlation_potential": "potencial de troca e correlação", "vxc": "potencial de troca e correlação",
          "vhartree": "potencial de Hartree", "vhxc": "potencial de Hartree, troca e correlação", "vtrial": "potencial local total",
          "elfr": "ELF", "elf": "ELF"}


class Variables(dict):
    """Variáveis de um NetCDF clássico, na memória, com o mesmo acesso do h5py."""


def open_netcdf(path):
    from scipy.io import netcdf_file
    try:
        with netcdf_file(str(path), mmap=False) as h:
            return Variables({k: np.array(v[:] if v.shape else v.getValue()).astype(v.data.dtype.newbyteorder("=")) for k, v in h.variables.items()})
    except (TypeError, ValueError, IndexError, OSError) as exc:
        raise ReadError(f"NetCDF corrompido ou incompleto: {exc}") from exc


def read_netcdf(path, progress):
    h = open_netcdf(path)
    if {"xcart", "rprimd", "typat", "znucl"} <= set(h):
        return _history(path, h)
    if {"primitive_vectors", "reduced_atom_positions", "atom_species", "atomic_numbers"} <= set(h):
        from .programs import read_etsf
        return read_etsf(path, h, progress)
    raise ReadError("NetCDF sem estrutura do ABINIT nem coordenadas do Amber")


def _history(path, h):
    """HIST.nc: todos os passos de uma relaxação ou dinâmica."""
    z = np.asarray(h["znucl"])[np.asarray(h["typat"]).astype(int) - 1].round().astype(int)
    x, r, e = h["xcart"], h["rprimd"], h.get("etotal")
    if x.ndim != 3:
        raise ReadError("este histórico reúne várias imagens e não é lido")
    frames = []
    for k in range(len(x)):
        f = Frame(z, x[k] * BOHR, r[k] * BOHR, FULL, None if e is None else float(e[k]), label=f"Passo {k + 1}")
        if "fcart" in h:
            f.gradient = -np.array(h["fcart"][k], float)
        frames.append(f)
    if not frames:
        raise ReadError("o histórico não tem passos")
    c = Calculation("Relaxação ou dinâmica", "relaxação ou dinâmica", frames, line=None, status=OK)
    c.add("Energia eletrônica", frames[-1].energy, "Eh")
    if len(frames) > 1:
        c.path = Path_("opt", frames, None, "Passo", None)
    return Document(path, "ABINIT", format="Histórico do ABINIT (HIST.nc)", calculations=[c], text=False)


def complete(c, h, name):
    """Acrescenta a um cálculo lido de um NetCDF ETSF os campos, os fônons e as correções GW que o arquivo tiver."""
    f = c.frames[0]
    vols = []
    for key, what in FIELDS.items():
        d = h.get(key)
        if d is None or np.ndim(d) != 5 or d.shape[-1] != 1:
            continue
        d = np.asarray(d, float)[..., 0].transpose(0, 3, 2, 1)
        unit = {"density": "e/bohr³", "elf": "", "elfr": ""}.get(key, "Eh")
        parts = [(d[0], what)]
        if key == "density" and len(d) == 2:
            parts.append((2 * d[1] - d[0], "densidade de spin"))
        elif len(d) == 2:
            parts = [(d[0], what + ", spin α"), (d[1], what + ", spin β")]
        vols += [Volume(np.zeros(3), f.cell / np.array(v.shape)[:, None], v, q, unit, (name,)) for v, q in parts]
    if vols:
        c.kind, c.title, c.volume = "campo volumétrico", f"{vols[0].quantity.capitalize()} ({name})", vols[0]
        vols[0].others = vols[1:]
    if "phfreqs" in h and "qpoints" in h:
        _phonons(c, h)
    if "wmesh" in h and "phdos" in h:
        c.kind, c.title = "fônons", "DOS de fônons"
        c.dos = StateDensity(np.asarray(h["wmesh"], float), np.asarray(h["phdos"], float)[None])
    gap, ks = h.get("egwgap"), h.get("e0gap")
    if gap is not None and ks is not None and gap.shape == ks.shape and np.abs(gap).max() < 1e3:
        s, k = np.unravel_index(np.argmin(gap), gap.shape)
        c.kind, c.title = "GW", "Correção GW"
        c.add("Menor gap direto GW", float(gap[s, k]), "eV")
        c.add("Gap direto de Kohn–Sham no mesmo ponto k", float(ks[s, k]), "eV")


def _phonons(c, h):
    from .solid import _acoustic
    f, q, e = c.frames[0], np.asarray(h["qpoints"], float), np.asarray(h["phfreqs"], float) * EV_CM
    c.kind, c.title = "fônons", "Fônons"
    c.bands = _with_path(Bands(q, e[None], unit="cm⁻¹"), f.cell)
    c.add("Pontos q", len(q))
    c.add("Menor frequência de fônon", float(e.min()), "cm⁻¹")
    c.add("Maior frequência de fônon", float(e.max()), "cm⁻¹")
    g = next((k for k in range(len(q)) if np.abs(q[k]).max() < 1e-6), None)
    d = h.get("phdispl_cart")
    if g is None or d is None:
        return
    w = np.asarray(d[g], float)
    w = (w[..., 0] + 1j * w[..., 1]).reshape(len(e[g]), -1)
    top = w[np.arange(len(w)), np.abs(w).argmax(1)]
    w = (w * np.exp(-1j * np.angle(top))[:, None]).real
    size = np.linalg.norm(w, axis=1)
    if (size > 0).all():
        c.modes = Modes(_acoustic(e[g]), (w / size[:, None]).reshape(len(w), -1, 3), frame=f, line=None, limit=5.0, phonon=True)


# Texto ------------------------------------------------------------------------------------------------

def _echo(L):
    """{variável: [valores]} do eco final das variáveis, ou do inicial quando o cálculo não terminou."""
    start = next((i for i in range(len(L) - 1, -1, -1) if "outvars: echo values of variables after" in L[i]), None)
    done = start is not None
    if start is None:
        start = next((i for i, ln in enumerate(L) if "outvars: echo values of preprocessed input variables" in ln), None)
    if start is None:
        return {}, False
    out, key = {}, None
    for ln in L[start + 1:]:
        if ln.startswith("====") or ln.startswith("- ") and "outvars" in ln:
            break
        t = ln[1:].split() if ln[:1] in "-P" else ln.split()
        if not t:
            continue
        if re.match(r"[A-Za-z]", t[0]):
            key, t = t[0], t[1:]
            out[key] = []
        for w in t:
            try:
                out.setdefault(key, []).append(float(w.replace("D", "E")))
            except ValueError:
                break
    return out, done


def read_old(L, doc, methods):
    """Saída das versões 6 a 8: a geometria final, a energia e as forças de cada conjunto de dados vêm do eco final das variáveis."""
    v, done = _echo(L)
    if not {"natom", "znucl"} <= set(v) and not any(k.startswith("natom") for k in v):
        return doc
    starts = [i for i, ln in enumerate(L) if ln.startswith("== DATASET")]
    number = [int(re.search(r"DATASET\s+(\d+)", L[i])[1]) for i in starts] or [1]
    for n, (d, a, b) in enumerate(zip(number, starts or [0], (starts[1:] if starts else []) + [len(L)])):
        def get(name, size=None):
            q = v.get(f"{name}{d}", v.get(name))
            return None if q is None or size is not None and len(q) < size else np.array(q[:size])
        natom = int((get("natom") if get("natom") is not None else [1])[0])
        kinds, z = get("typat"), get("znucl")
        rprim, acell = get("rprim", 9), get("acell", 3)
        x = get("xcart", 3 * natom)
        cell = (np.eye(3) if rprim is None else rprim.reshape(3, 3)) * (np.ones(3) if acell is None else acell)[:, None] * BOHR
        if x is None and get("xred", 3 * natom) is not None:
            x = get("xred", 3 * natom).reshape(-1, 3) @ cell / BOHR
        x = np.zeros(3) if x is None and natom == 1 else x
        if x is None or z is None:
            continue
        kinds = np.ones(natom) if kinds is None else np.resize(kinds, natom)
        numbers = z[kinds.astype(int) - 1].round().astype(int)
        c = Calculation(line=a + 1, end_line=b, status=OK if done else INCOMPLETE)
        e, g = get("etotal", 1), get("fcart", 3 * natom)
        task = get("optdriver", 1)
        if task is not None and task[0] or any(get(k, 1) is not None and get(k, 1)[0] for k in ("rfphon", "rfelfd", "rfddk", "rfstrs")) or e is not None and not e[0]:
            if len(starts) > 1:         # resposta linear, GW e outros: o etotal deles não é a energia do estado fundamental
                continue
            e = g = None
        f = Frame(numbers, x.reshape(-1, 3) * BOHR, cell, FULL, None if e is None else float(e[0]), label="Geometria", line=a + 1)
        if g is not None:
            f.gradient = -g.reshape(-1, 3)
        steps, scf = _steps(L, a, b, f)
        c.frames, c.scf_cycles = steps + [f] if len(steps) < 2 else steps[:-1] + [f], scf
        if len(steps) == 1:
            c.frames = [f]
        c.add("Energia eletrônica", f.energy, "Eh")
        ecut = get("ecut", 1)
        c.add("Corte de energia", None if ecut is None else float(ecut[0]), "Eh")
        for i in range(a, b):
            if m := re.search(r"Fermi \(or HOMO\) energy \(hartree\) =\s*(-?[\d.]+)", L[i]):
                c.add("Energia de Fermi", float(m[1]) * HARTREE_EV, "eV", i + 1, note="convertida de Eh")
            elif m := re.search(r"- ixc=(-?\d+)", L[i]):
                c.method = methods.get(int(m[1]), f"ixc = {m[1]}")
            elif "was not enough SCF cycles to converge" in L[i]:
                c.warnings.append(f"SCF não convergido (linha {i + 1}).")
        if len(c.frames) > 1:
            c.path = Path_("opt", c.frames, None, "Ciclo", None)
        kind = "relaxação ou dinâmica" if len(c.frames) > 1 else "ponto único"
        c.kind, c.title = kind, (f"Dataset {d}: {kind}" if len(starts) > 1 else kind.capitalize())
        doc.calculations.append(c)
    return doc


def _steps(L, a, b, last):
    """Geometrias intermediárias impressas em cada passo, e os ciclos de SCF."""
    steps, scf, cyc, n = [], [], [], len(last.numbers)
    cell = last.cell
    for i in range(a, b):
        ln = L[i]
        if m := re.match(r"\s*ETOT\s*(\d+)\s+(-?\d+\.\d+)", ln):
            if int(m[1]) == 1 and cyc:
                scf.append(cyc)
                cyc = []
            cyc.append((int(m[1]), float(m[2])))
        elif "Cartesian coordinates (xcart) [bohr]" in ln:
            try:
                x = np.array([[float(v) for v in q.split()[:3]] for q in L[i + 1:i + 1 + n]])
            except ValueError:
                continue
            if x.shape == (n, 3):
                steps.append(Frame(last.numbers, x * BOHR, cell, FULL, label=f"Ciclo {len(steps) + 1}", line=i + 1))
        elif "(rprimd) [bohr]" in ln and steps:
            try:
                r = np.array([[float(v) for v in q.split()[:3]] for q in L[i + 1:i + 4]])
            except ValueError:
                continue
            if r.shape == (3, 3):
                steps[-1].cell = r * BOHR
        elif steps and (m := re.search(r"Total energy \(etotal\) \[Ha\]=\s*(-?[\d.E+-]+)", ln)):
            steps[-1].energy = float(m[1])
    steps = [f for k, f in enumerate(steps) if not k or not np.allclose(f.coords, steps[k - 1].coords, atol=1e-9)]     # o log repete a geometria
    return steps, scf + [cyc] if cyc else scf
