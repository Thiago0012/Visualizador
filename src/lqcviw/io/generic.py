"""Adaptador cclib para os demais programas (GAMESS, NWChem, Psi4, Q-Chem, Molpro, Turbomole, ADF, DALTON…)."""
import logging
import re
import types

import numpy as np

from ..core.elements import atomic_number
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Modes, Orbitals, Path_, Property, ReadError, Transitions
from ..core.units import AU_DEBYE, BOHR
from . import text_orbitals, text_paths
from .text import read_lines

HARTREE_EV = 27.21138505        # constante com que o cclib 1.8 converte as energias; desfaz a conversão sem erro


def read(path, progress):
    try:
        import cclib
    except ImportError as exc:
        raise ValueError("formato não reconhecido pelos leitores nativos e o pacote cclib não está instalado") from exc
    progress(0.1)
    try:
        parser = cclib.io.ccopen(str(path), loglevel=logging.CRITICAL)
    except Exception as exc:
        raise ValueError(f"o cclib não abriu o arquivo: {exc}") from exc
    if parser is None:
        raise ValueError("formato não reconhecido")
    # Um trecho que o cclib não entende não deve impedir a leitura do restante: ele é pulado e contado.
    extract, skipped = parser.extract, []

    def tolerant(_, inputfile, line):       # o cclib exige três argumentos, contando o objeto
        try:
            extract(inputfile, line)
        except StopIteration:
            raise
        except Exception as exc:
            if len(skipped) >= 50:
                raise
            skipped.append((" ".join(line.split())[:60], type(exc).__name__))
    if type(parser).__name__ == "Psi4":             # versões de desenvolvimento têm número fora do padrão, e o cclib para de ler nelas
        from packaging.version import Version
        parser.package_version = Version("1.9")
    parser.extract = types.MethodType(tolerant, parser)
    try:
        d = parser.parse()
    except Exception as exc:        # o cclib propaga erros internos variados em arquivos truncados
        raise ValueError(f"o cclib não conseguiu interpretar o arquivo ({type(exc).__name__}: {exc})") from exc
    finally:                        # depois de um erro o cclib deixa o arquivo aberto, e o Windows não apaga arquivos abertos
        try:
            parser.inputfile.close()
        except Exception:
            pass
    progress(0.8)
    g = lambda k: getattr(d, k, None)
    meta = g("metadata") or {}
    if (g("atomcoords") is None or g("atomnos") is None) and meta.get("package"):
        raise ReadError(f"esta saída do {meta['package']} não traz a geometria dos átomos. Abra a entrada ou a saída de outra etapa do mesmo cálculo")
    if g("atomcoords") is None or g("atomnos") is None:
        raise ValueError("o arquivo não contém geometria legível")
    z = np.asarray(d.atomnos)
    e = None
    for k in ("ccenergies", "mpenergies", "scfenergies"):
        v = g(k)
        if v is not None and len(v):
            v = np.asarray(v)
            e = (v[:, -1] if v.ndim == 2 else v) / HARTREE_EV
            break
    frames = [Frame(z, x, label=f"Geometria {k + 1}") for k, x in enumerate(d.atomcoords)]
    extra = _molpro(path, z, frames) if meta.get("package") == "Molpro" else {}
    if e is None and extra.get("energies"):
        e = np.array(extra["energies"])
    if extra.get("total") is not None:
        e = np.array([extra["total"]])
    if e is not None and len(e) == len(frames):
        for f, v in zip(frames, e):
            f.energy = float(v)
    elif e is not None:
        frames[-1].energy = float(e[-1])
    c = Calculation(kind="ponto único", frames=frames, charge=g("charge"), multiplicity=g("mult"), line=1,
                    status=OK if meta.get("success") else INCOMPLETE)
    c.method = meta.get("functional") or (meta.get("methods") or [None])[-1]
    c.method = extra.get("method") or c.method
    c.basis = meta.get("basis_set")
    if e is not None:
        c.add("Energia eletrônica", float(e[-1]), "Eh", note="via cclib")
    for key, name in (("enthalpy", "Entalpia H"), ("freeenergy", "Energia livre G"), ("zpve", "Energia de ponto zero"), ("temperature", "Temperatura"), ("pressure", "Pressão")):
        if g(key) is not None:
            c.add(name, float(g(key)), {"temperature": "K", "pressure": "atm"}.get(key, "Eh"), note="via cclib")
    mu = _dipole(path, meta.get("package"))
    if mu is None and g("moments") is not None and len(d.moments) > 1:
        mu = np.asarray(d.moments[1], float), None
    if mu is not None and np.isfinite(mu[0]).all():
        note = "via cclib" if mu[1] is None else ""
        c.add("Vetor dipolo", mu[0], "D", mu[1], note=note)
        c.add("Momento dipolar", float(np.linalg.norm(mu[0])), "D", mu[1], note=note)
    if g("vibfreqs") is not None:
        f = np.asarray(d.vibfreqs, float)
        n = len(f)
        same = lambda k: np.asarray(g(k), float) if g(k) is not None and len(g(k)) == n else None
        v = same("vibdisps")
        if v is not None:
            norm = np.linalg.norm(v.reshape(n, -1), axis=1)
            v = v / np.where(norm > 0, norm, 1)[:, None, None]
        keep = np.abs(f) > 0.5 if n == 3 * len(z) else np.full(n, True)       # NWChem lista também translações e rotações, com zero
        c.modes = Modes(f, v, same("vibirs"), same("vibramans"), same("vibrmasses"), None, frames[-1], origin="cclib")
        if not keep.all():
            c.modes = Modes(f[keep], *(None if q is None else q[keep] for q in (v, c.modes.ir, c.modes.raman, c.modes.reduced_mass)), None, frames[-1], origin="cclib")
        c.kind = "frequências"
    if g("moenergies") is not None and g("homos") is not None:
        en = [np.asarray(m, float) / HARTREE_EV for m in d.moenergies]
        occ = []
        homos, core = [int(h) for h in d.homos], g("coreelectrons")
        lost = 0 if core is None else int(np.sum(core))
        if lost and c.charge is not None and sum(h + 1 for h in homos) * (2 if len(homos) == 1 else 1) == int(z.sum()) - c.charge:
            homos = [h - lost // 2 for h in homos]          # GAMESS com pseudopotencial: o cclib conta também os elétrons do caroço
        for k, m in enumerate(en):
            h = homos[min(k, len(homos) - 1)]
            o = np.zeros(len(m))
            o[:h + 1] = 2.0 if len(en) == 1 else 1.0
            if len(en) == 1 and len(homos) == 2:
                o[homos[1] + 1:h + 1] = 1.0
            occ.append(o)
        c.orbitals = Orbitals(en[0], occ[0], en[1] if len(en) > 1 else None, occ[1] if len(en) > 1 else None)
        try:
            c.wavefunction = text_orbitals.build(d, z, frames[-1].coords, en, occ, str(path))
            if c.wavefunction is not None:
                c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
        except Exception as exc:        # orbitais impressos em parte ou em convenção desconhecida: o resto do arquivo continua válido
            c.warnings.append(f"Os coeficientes dos orbitais deste arquivo não foram usados: {exc}.")
    elif extra.get("orbitals"):
        c.orbitals = Orbitals(*extra["orbitals"])
    if g("etenergies") is not None:
        n = len(d.etenergies)
        full = lambda k: np.asarray(g(k), float) if g(k) is not None and len(g(k)) == n else None         # há programas que só imprimem f dos singletos
        c.transitions = Transitions(np.asarray(d.etenergies, float), full("etoscs"), full("etrotats"), list(g("etsyms")) if g("etsyms") is not None and len(g("etsyms")) == n else None)
        c.transitions.parts, c.transitions.amps = _parts(g("etsecs"), len(d.etenergies), meta.get("package") == "ADF", len(c.orbitals.alpha) if c.orbitals and c.orbitals.beta is None else 0)
        c.kind = "estados excitados"
    for scheme, q in (g("atomcharges") or {}).items():
        if len(q) == len(z):
            c.charges[scheme.capitalize()] = Property(np.asarray(q, float), "e", note="via cclib")
    for scheme, q in (g("atomspins") or {}).items():
        if len(q) == len(z):
            c.spins[scheme.capitalize()] = Property(np.asarray(q, float), "e", note="via cclib")
    if len(frames) > 1:
        c.kind = "otimização" + (" + frequências" if c.modes else "")
        if g("optdone") is not None:
            c.add("Otimização", "convergida" if d.optdone else "não convergida")
        c.path = Path_("opt", frames, None, "Ciclo", None)
    p = text_paths.find(path, meta.get("package"))
    if p is not None and np.array_equal(p.frames[0].numbers, z):
        c.path, c.kind = p, "IRC"
    c.title = c.kind if c.kind.isupper() else c.kind.capitalize()
    if skipped:
        c.warnings.append(f"O cclib não interpretou {len(skipped)} trecho(s) deste arquivo, que foram pulados. O primeiro começa em: “{skipped[0][0]}”.")
    if meta.get("package") == "Psi4":
        _sapt(path, c)
    return Document(path, meta.get("package", ""), str(meta.get("package_version", "")), "Saída via cclib", [c])


def _dipole(path, package):
    """(vetor em debye, linha) do último dipolo impresso, onde o cclib não o lê (NWChem, Psi4, Molcas) ou o lê errado (DALTON: repete a componente x)."""
    if package not in ("NWChem", "DALTON", "Psi4", "OpenMolcas", "Molcas"):
        return None
    L, out = read_lines(path), None
    for i, ln in enumerate(L):
        s = ln.strip()
        try:
            if package == "NWChem" and s == "Multipole analysis of the density":
                rows = [r.split() for r in L[i + 1:i + 14]]
                v = [float(next(r[4] for r in rows if r[:4] == ["1", *k])) for k in (("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1"))]
                out = np.array(v) * AU_DEBYE, i + 1
            elif package == "Psi4" and re.match(r"Dipole Moment: (\[e a0\]|\(a\.u\.\))$", s):
                out = np.array([float(v) for v in re.findall(r"[XYZ]:\s*(-?\d+\.\d+)", L[i + 1])[:3]]) * AU_DEBYE, i + 1
            elif package.endswith("Molcas") and s == "Dipole Moment (Debye):":
                out = np.array([float(v) for v in re.findall(r"[XYZ]=\s*(-?\d\.\d+E[+-]\d+)", L[i + 2])[:3]]), i + 1
            elif package == "DALTON" and s == "Dipole moment components":
                rows = {r.split()[0]: float(r.split()[2]) for r in L[i + 1:i + 10] if len(r.split()) == 4 and r.split()[0] in ("x", "y", "z")}
                zero = any("zero by symmetry" in r for r in L[i + 1:i + 5])
                if rows or zero:
                    out = np.array([rows.get(k, 0.0) for k in "xyz"]), i + 1
        except (ValueError, IndexError, StopIteration):
            continue
    return out if out is not None and len(out[0]) == 3 else None


def _molpro(path, z, frames):
    """O que o cclib não lê nas saídas do Molpro 2015 em diante: energias, funcional, geometria final e energias dos orbitais."""
    out, tables, energies, kind = {}, {}, [], None
    L = read_lines(path)
    k = 0
    while k < len(L):
        ln = L[k]
        if ln.startswith(" !"):
            if m := re.match(r" !\w+ STATE\s+\d+\.\d+ Energy\s+(-?\d+\.\d+)", ln):
                energies.append(float(m[1]))
            elif m := re.match(r" !(\S+) total energy\s+(-?\d+\.\d+)", ln):
                out["method"], out["total"] = m[1], float(m[2])
        elif ln.startswith(" Density functional group"):
            out["method"] = ln.split()[3].partition("=")[0]
        elif ln.startswith(" Current geometry (xyz format, in Angstrom)") and k + 3 + len(z) < len(L):
            rows = [q.split() for q in L[k + 4:k + 4 + len(z)]]
            if L[k + 2].strip() == str(len(z)) and all(len(r) >= 4 for r in rows):
                x = np.array([[float(v) for v in r[1:4]] for r in rows])
                if np.abs(x - frames[-1].coords).max() > 1e-5:
                    frames.append(Frame(z, x, label=f"Geometria {len(frames) + 1}", line=k + 1))
        elif m := re.match(r" (ELECTRON|NATURAL\s\w+) ORBITALS(?: FOR (ALPHA|BETA) SPIN)?", ln):
            kind = (m[2] or "ALPHA") if m[1] == "ELECTRON" else None
        elif kind and re.match(r"\s+Orbital\s+Occupation\s+Energy", ln):
            rows, k = [], k + 1
            while k < len(L) and L[k].strip():
                if m := re.match(r"\s+\d+\.\d+\s+(\d\.\d+)\s+(-?\d+\.\d+)\s", L[k] + " "):
                    rows.append((float(m[2]), float(m[1])))
                k += 1
            tables[kind], kind = sorted(rows), None
        k += 1
    out["energies"] = energies
    a, b = tables.get("ALPHA"), tables.get("BETA")
    if a:
        out["orbitals"] = [np.array(q) for t in (a, b) if t for q in zip(*t)]
    return out


def _sapt(path, c):
    """Em uma saída de SAPT, os valores soltos são de um dos monômeros: ficam a geometria e a interação."""
    from .decomposition import sapt
    L = read_lines(path)
    q = sapt(L)
    if q is None:
        return
    for i, ln in enumerate(L):          # a primeira geometria sem átomos fantasmas é a do dímero
        if ln.strip().startswith("Geometry (in") and "charge" in ln:
            rows = []
            for r in L[i + 4:]:
                t = r.split()
                if len(t) < 4:
                    break
                rows.append(t)
            if rows and not any(t[0].startswith("Gh(") for t in rows):
                k = 1.0 if "Angstrom" in ln else BOHR
                c.frames[:] = [Frame([atomic_number(t[0]) for t in rows], np.array([[float(v) for v in t[1:4]] for t in rows]) * k, label="Dímero", line=i + 1)]
                break
    c.method, c.kind, t = q[0], "interação entre fragmentos", q[1]
    for f in c.frames:
        f.energy = None
    c.props.clear()
    c.charges.clear()
    c.orbitals = c.wavefunction = None
    for n, v in t.bars:
        c.add(f"SAPT: {n.lower()}", v, "kcal/mol", next(k for r, k in zip(t.rows, t.lines) if r[1] == v))


def _parts(secs, n, weights, closed):
    """Transições entre orbitais com pesos. As amplitudes de Gaussian e afins somam 1/2 em camada fechada; as dos outros, 1.

    ``weights``: o arquivo já traz pesos (ADF). ``closed``: os orbitais α e β são os mesmos, e as duas metades são somadas."""
    if secs is None or len(secs) != n:
        return None, None
    try:
        parts = [[(int(a[1]), int(a[0]), int(b[0]), float(v) if weights else float(v) ** 2) for a, b, v in s] for s in secs]
        amps = None if weights else [[(int(a[1]), int(a[0]), int(b[0]), float(v)) for a, b, v in s] for s in secs]
    except (TypeError, ValueError, IndexError):
        return None, None
    if not any(parts) or any(not np.isfinite(p[3]) or min(p[1:3]) < 0 for s in parts for p in s):
        return None, None
    if closed:
        for k, s in enumerate(parts):
            w = {}
            for _, i, a, v in s:
                w[i, a] = w.get((i, a), 0.0) + v
            parts[k] = [(0, *q, v) for q, v in w.items()]
            if amps:
                sign = {(i, a): 1.0 if v >= 0 else -1.0 for _, i, a, v in reversed(amps[k])}
                amps[k] = [(0, *q, sign[q] * v ** 0.5) for q, v in w.items()]
    total = [sum(p[3] for p in s) for s in parts]
    if max(total) > 1.05:
        return None, None
    f = 2.0 if max(total) < 0.51 else 1.0
    return [sorted(((sp, i, a, f * w) for sp, i, a, w in s), key=lambda p: -p[3]) for s in parts], amps and [[(sp, i, a, f ** 0.5 * v) for sp, i, a, v in s] for s in amps]
