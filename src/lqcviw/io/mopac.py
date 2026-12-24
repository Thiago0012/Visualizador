"""MOPAC: saída de texto (.out), arquivo auxiliar (.aux), entrada (.mop) e arquivo final (.arc).

As energias do MOPAC são calores de formação. Nas geometrias elas aparecem em Eh, só para que as diferenças fiquem corretas; o valor em
kcal/mol fica em "Calor de formação".

O .aux traz os coeficientes na base ortogonalizada do NDDO. Eles são levados à base de Slater por S^(-1/2), como o próprio programa faz ao
gravar o .mgf, e cada Slater é ajustada por gaussianas para o cálculo da grade (erro de norma abaixo de 1e-5).
"""
import re
from functools import lru_cache

import numpy as np

from ..core.elements import atomic_number
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Modes, Orbitals, Path_, Property, ReadError
from ..core.units import BOHR, HARTREE_EV
from .text import num, read_lines

KCAL = 627.5094740631
MULT = {"SINGLET": 1, "DOUBLET": 2, "TRIPLET": 3, "QUARTET": 4, "QUINTET": 5, "SEXTET": 6, "SEPTET": 7, "OCTET": 8, "NONET": 9}
METHODS = r"PM7-TS|PM7|PM6-D3H4X|PM6-D3H4|PM6-DH\+|PM6-DH2X?|PM6-D3|PM6-ORG|PM6|PM3|AM1|RM1|MNDOD|MNDO"


def looks_like(h):
    return "START OF MOPAC FILE" not in h[:400] and bool(re.search(r"\*\*\s+MOPAC v|MOPAC2\d{3}|MOPAC\s+(?:V|v|Version)", h[:8000]) or "CALCULATION DONE:" in h and "MOPAC" in h)


def looks_like_aux(h):
    return "START OF MOPAC FILE" in h or "START OF MOPAC PROGRAM" in h


def _keywords(c, text):
    if m := re.search(rf"(?<![\w-])({METHODS})(?![\w-])", text):
        c.method = m[1]
    c.charge = int(m[1]) if (m := re.search(r"\bCHARGE\s*=\s*([+-]?\d+)", text)) else 0
    c.multiplicity = next((v for k, v in MULT.items() if re.search(rf"\b{k}\b", text)), None)
    c.basis = "valência mínima de Slater"


def _finish(c, heats, steps, z):
    """Trajetória da otimização, tipo de cálculo e calor de formação."""
    if heats:
        c.add("Calor de formação", heats[-1], "kcal/mol")
        c.frames[-1].energy = heats[-1] / KCAL
    if len(steps) > 1:
        fr = [Frame(z, x, label=f"Geometria {k + 1}", energy=None if e is None else e / KCAL) for k, (x, e) in enumerate(steps)]
        c.frames = fr
        c.path = Path_("opt", fr, None, "Ciclo", None)
    k = ["otimização"] if len(steps) > 1 or c.value("Otimização") else []
    c.kind = " + ".join(k + (["frequências"] if c.modes else [])) or "ponto único"
    if c.multiplicity is None:
        odd = (int(np.sum(z)) - (c.charge or 0)) % 2
        c.multiplicity = 2 if odd else 1


# Saída ----------------------------------------------------------------------------------------------------------------

def _table(L, i, n):
    """Colunas numeradas em blocos (autovetores, coordenadas normais) a partir da linha com "Root No."; devolve (valores, colunas, próxima linha)."""
    heads, rows = [], [[] for _ in range(n)]
    while i < len(L):
        while i < len(L) and not L[i].strip():
            i += 1
        if i >= len(L) or "Root No." not in L[i]:
            break
        cols = len(L[i].split()) - 2
        i += 1
        while i < len(L) and not re.fullmatch(r"[\s\d.*-]+", L[i] or "x"):     # rótulos de simetria, quando existem
            i += 1
        heads += [float(v) for v in re.findall(r"-?\d+\.\d+", L[i])][:cols]
        i += 1
        k = 0
        while i < len(L) and k < n:
            v = re.findall(r"-?\d+\.\d+", L[i])
            if len(v) == cols:
                rows[k] += map(float, v)
                k += 1
            elif L[i].strip():
                break
            i += 1
        if k < n:
            break
    m = min(map(len, rows), default=0)
    return np.array([r[:m] for r in rows]), np.array(heads[:m]), i


def _xyz(L, i):
    """Tabela "número símbolo x y z", com ou sem os asteriscos das variáveis de otimização."""
    out = []
    while i < len(L):
        f = L[i].replace("*", " ").split()
        if len(f) >= 5 and f[0].isdigit() and re.fullmatch(r"[A-Z][a-z]?(\(.*\))?", f[1]) and all(num(v) is not None for v in f[-3:]):
            out.append((atomic_number(re.match(r"[A-Z][a-z]?", f[1])[0]), [float(v) for v in f[-3:]]))
        elif out or L[i].strip() and not re.search(r"ATOM|NUMBER|SYMBOL|ANGSTROMS", L[i]):
            break
        i += 1
    return out


def read_out(path, progress):
    L = read_lines(path)
    starts = [i for i, ln in enumerate(L) if "CALCULATION DONE:" in ln] or [0]
    head = "\n".join(L[:12])
    v = re.search(r"MOPAC\s*v?(\d[\d.]*\w*)", head)
    doc = Document(path, "MOPAC", v[1] if v else "", "Saída MOPAC")
    for n, (a, b) in enumerate(zip(starts, starts[1:] + [len(L)])):
        progress(a / len(L))
        c = _job(L, a, b)
        if c is not None:
            c.title = f"Etapa {n + 1}: {c.kind}" if len(starts) > 1 else c.kind.capitalize()
            doc.calculations.append(c)
    if not doc.calculations:
        raise ValueError("saída do MOPAC sem geometria")
    return doc


def _job(L, a, b):
    c = Calculation(line=a + 1, end_line=b)
    _keywords(c, "\n".join(ln for ln in L[a:a + 60] if ln.startswith(" *")).upper())
    geo, heats, cyc, i = [], [], [], a
    alpha = beta = None
    na = nb = None
    while i < b:
        ln = L[i]
        s = ln.strip()
        if s.startswith("CARTESIAN COORDINATES") or re.match(r"NUMBER\s+SYMBOL\s+\(ANGSTROMS\)", s):
            g = _xyz(L, i + 1)
            if g:
                geo.append(g)
        elif m := re.search(r"HEAT OF FORMATION\s*=\s*(-?[\d.]+)\s*KCAL", ln):
            heats.append(float(m[1]))
        elif m := re.match(r"\s*CYCLE:\s*(\d+).*HEAT:\s*(-?[\d.]+)", ln):
            cyc.append((int(m[1]), float(m[2])))
        elif m := re.search(r"TOTAL ENERGY\s*=\s*(-?[\d.]+)\s*EV", ln):
            c.add("Energia eletrônica", float(m[1]) / HARTREE_EV, "Eh", i + 1, note="convertida de eV")
        elif re.search(r"GEOMETRY OPTIMI[SZ]ED|GRADIENTS WERE INITIALLY ACCEPTABLY SMALL", ln):
            c.add("Otimização", "convergida")
        elif "GRADIENT NORM" in ln and (m := re.search(r"=\s*([\d.]+)", ln)):
            c.add("Norma do gradiente", float(m[1]), "kcal/mol/Å", i + 1)
        elif m := re.search(r"IONIZATION POTENTIAL\s*=\s*(-?[\d.]+)", ln):
            c.add("Potencial de ionização", float(m[1]), "eV", i + 1, note="−E(HOMO)")
        elif m := re.search(r"NO\. OF (?:FILLED|DOUBLY OCCUPIED) LEVELS\s*=\s*(\d+)", ln):
            na = nb = int(m[1])
        elif m := re.search(r"NO\. OF ALPHA ELECTRONS\s*=\s*(\d+)", ln):
            na = int(m[1])
        elif m := re.search(r"NO\. OF BETA\s+ELECTRONS\s*=\s*(\d+)", ln):
            nb = int(m[1])
        elif re.fullmatch(r"(ALPHA |BETA )?(EIGENVALUES|EIGENVECTORS)", s):
            e = []
            if s.endswith("VALUES"):
                j = i + 1
                while j < b and re.fullmatch(r"[\s\d.-]+", L[j] or "x"):
                    e += [float(q) for q in re.findall(r"-?\d+\.\d+", L[j])]
                    j += 1
            else:
                j = i + 1
                k = next((k for k in range(j, min(b, j + 10)) if "Root No." in L[k]), None)
                while k is not None:            # só as energias: os coeficientes completos estão no .aux
                    ln2 = next((q for q in L[k + 1:k + 7] if re.fullmatch(r"\s*(-?\d+\.\d+\s*)+", q)), "")
                    e += [float(q) for q in ln2.split()]
                    nxt = next((q for q in range(k + 1, b) if "Root No." in L[q] or re.fullmatch(r"\s*[A-Z][A-Z ]{8,}\s*", L[q])), None)
                    k = nxt if nxt is not None and "Root No." in L[nxt] else None
            if e:
                if s.startswith("BETA"):
                    beta = np.array(e) / HARTREE_EV
                else:
                    alpha = np.array(e) / HARTREE_EV
        elif s.startswith("NET ATOMIC CHARGES"):
            q = _column(L, i + 1, 2)
            c.charges["Coulson (NDDO)"] = Property(np.array(q), "e", i + 1)
        elif s.startswith("MULLIKEN POPULATIONS AND CHARGES"):
            c.charges["Mulliken"] = Property(np.array(_column(L, i + 1, -1)), "e", i + 1)
        elif s.startswith("SUM ") and len(f := s.split()) == 5 and num(f[4]) is not None:
            c.add("Momento dipolar", float(f[4]), "D", i + 1)
            if not c.charge:
                c.add("Vetor dipolo", np.array([float(q) for q in f[1:4]]), "D", i + 1)
        elif m := re.search(r"ZERO POINT ENERGY\s+(-?[\d.]+)\s*KCAL", ln):
            c.add("Energia de ponto zero", float(m[1]) / KCAL, "Eh", i + 1, note="convertida de kcal/mol")
        elif "ORIENTATION OF MOLECULE IN FORCE CALCULATION" in ln:
            g = _xyz(L, i + 1)
            if g:
                geo.append(g)
        elif s.startswith("NORMAL COORDINATE ANALYSIS") and geo:
            k = next((k for k in range(i, min(b, i + 12)) if "Root No." in L[k]), None)
            if k is not None:
                v, f, _ = _table(L, k, 3 * len(geo[-1]))
                if len(f) and v.shape[1]:
                    v = v.T.reshape(len(f), -1, 3)
                    c.modes = Modes(f, v / np.maximum(np.linalg.norm(v.reshape(len(f), -1), axis=1), 1e-12)[:, None, None], line=i + 1)
        elif (m := re.match(r"\s*TRANSITION DIPOLE\s+([\d.]+)", ln)) and c.modes is not None:
            c._td = [*getattr(c, "_td", []), float(m[1])]
        elif m := re.match(r"\s*REDUCED MASS\s+(-?[\d.]+)", ln):
            c._mu = [*getattr(c, "_mu", []), float(m[1])]
        elif "SYMMETRY" not in s and re.search(r"UNABLE TO ACHIEVE SELF-CONSISTENCE|FAILED TO ACHIEVE SCF", ln):
            c.warnings.append(f"SCF não convergido (linha {i + 1}).")
        i += 1
    if not geo:
        return None
    z = [q[0] for q in geo[-1]]
    f = Frame(z, [q[1] for q in geo[-1]], label="Geometria")
    c.frames = [f]
    if c.modes is not None:
        c.modes.frame = f
        if len(getattr(c, "_mu", [])) == len(c.modes.freqs):
            c.modes.reduced_mass = np.array(c._mu)
    if alpha is not None and na is not None:
        occ = lambda e, n, w: np.r_[np.full(min(n, len(e)), w), np.zeros(max(0, len(e) - n))]
        c.orbitals = Orbitals(alpha, occ(alpha, na, 1.0 if beta is not None else 2.0), beta, None if beta is None else occ(beta, nb, 1.0))
    if na is not None and nb is not None and na != nb:
        c.multiplicity = na - nb + 1
    c.scf_cycles = []
    n_ = len(z)
    for k in [k for k, p in c.charges.items() if len(p.value) != n_]:
        del c.charges[k]
    _finish(c, heats, [], z)
    if len(cyc) > 1:
        c.kind = "otimização" + (" + frequências" if c.modes else "")
        c.add("Ciclos da otimização", len(cyc))
        c.warnings.append("O MOPAC não escreve as geometrias intermediárias na saída. Abra o .aux do mesmo cálculo para ver a otimização inteira.")
    c.status = OK if any("JOB ENDED NORMALLY" in q or "MOPAC DONE" in q for q in L[a:b]) else INCOMPLETE
    return c


def _column(L, i, k):
    out = []
    while i < len(L):
        f = L[i].split()
        if len(f) >= 3 and f[0].isdigit() and re.fullmatch(r"[A-Z][a-z]?", f[1]) and num(f[k]) is not None:
            out.append(float(f[k]))
        elif out:
            break
        elif L[i].strip().startswith("DIPOLE"):
            break
        i += 1
    return out


# Arquivo auxiliar -----------------------------------------------------------------------------------------------------

def _aux_blocks(L):
    """[(chave, valor em texto, linha)], na ordem do arquivo. A quantidade entre colchetes não é usada: os valores bastam."""
    out = []
    for i, ln in enumerate(L):
        m = re.match(r"\s([A-Z][A-Z0-9_.\- ]*?)(?::([^\[=]*))?(?:\[(\d+)\])?=\s*(.*)$", ln)
        if m:
            out.append([m[1].strip(), [m[4]], i + 1])
        elif re.match(r"\s*(#|START OF|END OF)", ln):
            if "START OF MOPAC FILE" in ln:
                out.append(["_INÍCIO", [], i + 1])
        elif out:
            out[-1][1].append(ln)
    return out


def _nums(lines):
    s = " ".join(q for q in lines if not q.lstrip().startswith("#")).replace("D+", "E+").replace("D-", "E-")
    return np.array([float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:E[-+]?\d+)?", s)])


@lru_cache(maxsize=512)
def slater_fit(n, l, zeta):
    """Expoentes e coeficientes (primitivas normalizadas) de N r^(n-1) e^(-ζr) em 14 gaussianas de tipo l: mínimos quadrados exatos na métrica radial."""
    ex = 0.02 * 2.2 ** np.arange(14) * (2.0 / (n + 1)) ** 2 * zeta ** 2
    t, w = np.polynomial.legendre.leggauss(400)
    r = (t + 1) / (1 - t + 1e-14)
    w = w * 2 / (1 - t + 1e-14) ** 2
    keep = r < 60 * n / zeta
    r, w = r[keep], w[keep] * r[keep] ** 2
    s = r ** (n - 1) * np.exp(-zeta * r)
    s /= np.sqrt((w * s * s).sum())
    g = r[:, None] ** l * np.exp(-ex * r[:, None] ** 2)
    k = np.sqrt((w[:, None] * g * g).sum(0))
    q = np.sqrt(w)
    c, *_ = np.linalg.lstsq(q[:, None] * g / k, q * s, rcond=1e-12)
    f = (g / k) @ c
    c /= np.sqrt((w * f * f).sum())
    return ex, c


def _wavefunction(b, z, x, source, energies, occ):
    from ..science.wavefunction import Shell, Wavefunction
    at = _nums(b["AO_ATOMINDEX"]).astype(int) - 1
    ty = " ".join(b["ATOM_SYMTYPE"]).split()
    ze, pq = _nums(b["AO_ZETA"]), _nums(b["ATOM_PQN"]).astype(int)
    n = len(at)
    S = np.zeros((n, n))
    S[np.tril_indices(n)] = _nums(b["OVERLAP_MATRIX"])
    S = S + S.T - np.diag(np.diag(S))
    w, v = np.linalg.eigh(S)
    if w.min() < 1e-3:
        raise ReadError("a matriz de sobreposição do arquivo é quase singular")
    half = v @ np.diag(w ** -0.5) @ v.T
    order_p, order_d = {"PX": 0, "PY": 1, "PZ": 2}, {"XY": 0, "YZ": 1, "Z2": 2, "XZ": 3, "X2": 4}
    shells, take, i = [], [], 0
    while i < n:
        l = {"S": 0, "P": 1}.get(ty[i][0], 2)
        size = 2 * l + 1
        ex, co = slater_fit(int(pq[i]), l, float(ze[i]))
        shells.append(Shell(int(at[i]), l, ex, co, l == 2))
        names = ty[i:i + size]
        idx = {(order_p if l == 1 else order_d)[t]: i + k for k, t in enumerate(names)} if l else {0: i}
        take += [idx[k] for k in range(size)]
        i += size
    coefs = [(c @ half)[:, take] for c in b["_mo"]]
    w = Wavefunction(z, x, shells, coefs, energies, occ, source, ecp=_nums(b["ATOM_CORE"]))
    err = float(np.abs(w.overlap()[np.ix_(np.argsort(take), np.argsort(take))] - S).max())       # confere base, ordem e sinais com o próprio arquivo
    if err > 2e-2:
        raise ReadError(f"a sobreposição da base não combina com a do arquivo (desvio {err:.1e}); os coeficientes não foram usados")
    w.convention = "NDDO levado à base de Slater por S^(-1/2); elétrons de valência"
    return w


def read_aux(path, progress):
    L = read_lines(path)
    all_ = _aux_blocks(L)
    cut = [k for k, q in enumerate(all_) if q[0] == "_INÍCIO"] or [0]
    doc = Document(path, "MOPAC", format="Arquivo auxiliar do MOPAC (.aux)")
    for n, (a, z_) in enumerate(zip(cut, cut[1:] + [len(all_)])):
        progress(n / len(cut))
        c = _aux_job(all_[a:z_], path, doc)
        if c is not None:
            c.title = f"Etapa {len(doc.calculations) + 1}: {c.kind}" if len(cut) > 1 else c.kind.capitalize()
            doc.calculations.append(c)
    if not doc.calculations:
        raise ValueError(".aux sem geometria")
    if "END OF MOPAC" not in "\n".join(L[-5:]):
        doc.calculations[-1].status = INCOMPLETE
    return doc


def _aux_job(items, path, doc):
    b, line, steps, h, mos = {}, {}, [], None, []
    for k, v, i in items:
        if k == "HEAT_OF_FORM_UPDATED":
            h = _nums(v)[0]
        elif k == "ATOM_X_UPDATED":
            steps.append((_nums(v).reshape(-1, 3), h))
        elif k in ("EIGENVECTORS", "ALPHA_EIGENVECTORS", "BETA_EIGENVECTORS"):
            mos.append(_nums(v))
        b[k], line[k] = v, i
    if "ATOM_EL" not in b:
        return None
    z = [atomic_number(s) for s in " ".join(b["ATOM_EL"]).split()]
    n = len(z)
    last = next((k for k in ("ORIENTATION_ATOM_X", "ATOM_X_OPT", "ATOM_X_FORCE", "ATOM_X") if k in b and len(_nums(b[k])) >= 3 * n), None)
    x = _nums(b[last])[:3 * n].reshape(-1, 3) if last else steps[-1][0]
    text = lambda k: " ".join(b.get(k, [])).strip(' "')
    doc.version = doc.version or text("MOPAC_VERSION")
    c = Calculation(line=items[0][2], end_line=items[-1][2], status=OK)
    _keywords(c, (text("METHOD") + " " + text("KEYWORDS")).upper())
    c.frames = [Frame(z, x, label="Geometria", line=line.get(last))]
    if "ATOM_X_OPT" in b:
        c.add("Otimização", "convergida")
    one = lambda k: float(_nums(b[k])[0]) if k in b and len(_nums(b[k])) else None
    if one("ENERGY_ELECTRONIC") is not None and one("ENERGY_NUCLEAR") is not None:
        c.add("Energia eletrônica", (one("ENERGY_ELECTRONIC") + one("ENERGY_NUCLEAR")) / HARTREE_EV, "Eh", note="convertida de eV")
    for k, t, u in (("GRADIENT_NORM", "Norma do gradiente", "kcal/mol/Å"), ("DIPOLE", "Momento dipolar", "D"), ("IONIZATION_POTENTIAL", "Potencial de ionização", "eV")):
        if one(k) is not None:
            c.add(t, one(k), u, line[k])
    if "DIP_VEC" in b and not c.charge:
        c.add("Vetor dipolo", _nums(b["DIP_VEC"])[:3], "D", line["DIP_VEC"])
    for k, t in (("ATOM_CHARGES", "Coulson (NDDO)"), ("MULLIKEN_ATOM_CHARGES", "Mulliken")):
        if k in b and len(_nums(b[k])) == n:
            c.charges[t] = Property(_nums(b[k]), "e", line[k])
    if "GRADIENTS" in b and len(_nums(b["GRADIENTS"])) == 3 * n and "ATOM_X_OPT" in b:
        c.frames[0].gradient = _nums(b["GRADIENTS"]).reshape(-1, 3) / KCAL * BOHR
    e = [_nums(b[k]) / HARTREE_EV for k in ("EIGENVALUES", "ALPHA_EIGENVALUES", "BETA_EIGENVALUES") if k in b]
    o = [_nums(b[k]) for k in ("MOLECULAR_ORBITAL_OCCUPANCIES", "ALPHA_MOLECULAR_ORBITAL_OCCUPANCIES", "ALPHA_M.O._OCCUPANCIES", "BETA_MOLECULAR_ORBITAL_OCCUPANCIES", "BETA_M.O._OCCUPANCIES") if k in b]
    if e and len(o) == len(e) and all(len(p) == len(q) for p, q in zip(e, o)):
        c.orbitals = Orbitals(e[0], o[0], e[1] if len(e) > 1 else None, o[1] if len(e) > 1 else None, line=line.get("EIGENVALUES"))
        if len(e) > 1:
            c.multiplicity = int(round(o[0].sum() - o[1].sum())) + 1
        nao = len(_nums(b.get("AO_ATOMINDEX", [])))
        if len(mos) >= len(e) and nao and all(len(m) == nao * len(q) for m, q in zip(mos[-len(e):], e)) and "OVERLAP_MATRIX" in b:
            b["_mo"] = [m.reshape(-1, nao) for m in mos[-len(e):]]
            try:
                c.wavefunction = _wavefunction(b, z, x, path, e, o)
            except (ReadError, KeyError, ValueError) as exc:
                c.warnings.append(f"Orbitais não desenhados: {exc}")
        elif "OVERLAP_MATRIX" not in b:
            c.warnings.append("Para desenhar orbitais e densidades, rode o MOPAC com a palavra AUX.")
    f = next((_nums(b[k]) for k in ("VIB._FREQ", "VIB_FREQ") if k in b), None)
    if f is not None:
        v = next((_nums(b[k]) for k in ("NORMAL_MODES", "VIB._EIGENVECTORS") if k in b), None)
        vec = None
        if v is not None and len(v) == len(f) * 3 * n:
            m = _nums(b["ISOTOPIC_MASSES"]) if "ISOTOPIC_MASSES" in b else None
            vec = v.reshape(len(f), n, 3) / (1 if m is None or len(m) != n else np.sqrt(m)[None, :, None])      # o arquivo traz coordenadas ponderadas pela massa
            vec = vec / np.maximum(np.linalg.norm(vec.reshape(len(f), -1), axis=1), 1e-12)[:, None, None]
        mu = _nums(b["VIB._RED_MASS"]) if "VIB._RED_MASS" in b else None
        s = np.linalg.svd(x - x.mean(0), compute_uv=False)
        k = len(f) - (5 if s[1] < 1e-3 else 6) if len(f) == 3 * n else len(f)           # as vibrações vêm antes das translações e rotações
        c.modes = Modes(f[:k], None if vec is None else vec[:k], reduced_mass=mu[:k] if mu is not None and len(mu) == len(f) else None, frame=c.frames[0])
    if "BOND_ORDERS" in b and len(q := _nums(b["BOND_ORDERS"])) == n * (n + 1) // 2:
        i, j = np.tril_indices(n)
        c.bond_orders["Wiberg (NDDO)"] = Property({(int(p), int(r)): float(v) for p, r, v in zip(j, i, q) if p != r and v > 0.05}, "", line["BOND_ORDERS"])
    if one("ZERO_POINT_ENERGY") is not None:
        c.add("Energia de ponto zero", one("ZERO_POINT_ENERGY") / KCAL, "Eh", note="convertida de kcal/mol")
    _finish(c, [v for v in [one("HEAT_OF_FORMATION")] if v is not None], steps, z)
    return c


# Entrada e .arc -------------------------------------------------------------------------------------------------------

def _rows(L, i):
    out = []
    while i < len(L) and L[i].strip():
        f = re.sub(r"\([^)]*\)", "", L[i]).split()
        if not re.match(r"[A-Za-z]{1,2}\d*$|\d{1,3}$", f[0]):
            break
        out.append(f)
        i += 1
    return out


def looks_like_input(h, p):
    if p.suffix.lower() == ".arc":
        return "FINAL GEOMETRY OBTAINED" in h
    L = h.splitlines()
    if p.suffix.lower() in (".mop", ".mopac") and len(L) > 3 and any(re.match(r"\s*[A-Za-z]{1,2}\S*(\s+[-+]?\d+\.\d*\s+\+?[-01]){3}", q) for q in L[3:6]):
        return True         # sem palavra de método, o MOPAC usa o PM7
    return p.suffix.lower() in (".mop", ".mopac", ".dat", ".zmt") and bool(re.search(rf"(?<![\w-])({METHODS})(?![\w-])", "\n".join(h.splitlines()[:3]).upper()))


def read_input(path, progress):
    """Entrada .mop e geometria final do .arc, em coordenadas cartesianas ou internas."""
    L = read_lines(path)
    k = next((i for i, ln in enumerate(L) if "FINAL GEOMETRY OBTAINED" in ln), -1)
    key = k + 1
    n = 1
    while n < 3 and re.search(r"[+&]\s", L[key + n - 1] + " "):         # palavras-chave continuadas
        n += 1
    rows = _rows(L, key + n + 2)
    if not rows:
        raise ValueError("entrada do MOPAC sem átomos")
    z = [int(r[0]) if r[0].isdigit() else atomic_number(re.match(r"[A-Za-z]+", r[0])[0].capitalize()) for r in rows]
    val = [[float(v) for v in r[1:7:2]] if len(r) >= 7 else [float(v) for v in r[1:4]] if len(r) == 4 else [float(v) for v in r[1::2]][:3] for r in rows]
    if len(rows) > 1 and all(len(r) >= 10 and all(t.isdigit() for t in r[7:10]) for r in rows[1:]) and rows[1][7] == "1":
        val = _cartesian(val, [[int(t) - 1 for t in r[7:10]] if len(r) >= 10 else None for r in rows])
    if any(len(v) != 3 for v in val):
        raise ValueError("geometria do MOPAC não reconhecida")
    cell = [x for x, a in zip(val, z) if a in (None, 0, 107)]
    real = [k for k, a in enumerate(z) if a not in (None, 0, 107)]
    c = Calculation("Geometria", "geometria", line=key + 1)
    _keywords(c, " ".join(L[key:key + n]).upper())
    f = Frame([z[k] for k in real], [val[k] for k in real], np.array(cell) if len(cell) == 3 else None, (True,) * 3 if len(cell) == 3 else (False,) * 3, label="Geometria")
    c.frames = [f]
    if k >= 0 and (h := next((float(m[1]) for ln in L if (m := re.search(r"HEAT OF FORMATION\s*=\s*(-?[\d.]+)\s*KCAL", ln))), None)) is not None:
        c.add("Calor de formação", h, "kcal/mol")
        f.energy = h / KCAL
        c.status = OK
    if c.multiplicity is None:
        c.multiplicity = 1 if (sum(f.numbers) - c.charge) % 2 == 0 else 2
    return Document(path, "MOPAC", format=".arc do MOPAC" if k >= 0 else "Entrada MOPAC", calculations=[c])


def _cartesian(v, ref):
    x = []
    for k, (d, a, t) in enumerate(v):
        a, t = np.radians(a), np.radians(t)
        if k == 0:
            x.append(np.zeros(3))
        elif k == 1:
            x.append(np.array([d, 0, 0]))
        elif k == 2:
            i, j = ref[k][:2] if ref[k] and ref[k][0] >= 0 and ref[k][1] >= 0 and ref[k][0] != ref[k][1] else (1, 0)
            u = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
            x.append(x[i] + d * (np.cos(a) * u + np.sin(a) * np.array([-u[1], u[0], 0])))
        else:
            i, j, m = (x[q] for q in ref[k])
            u = (j - i) / np.linalg.norm(j - i)
            w = np.cross(u, m - j)
            if np.linalg.norm(w) < 1e-8:
                raise ValueError(f"diedro indefinido no átomo {k + 1}: três átomos alinhados")
            w /= np.linalg.norm(w)
            p = np.cross(w, u)
            x.append(i + d * (np.cos(a) * u + np.sin(a) * (np.cos(t) * p + np.sin(t) * w)))
    return [list(q) for q in x]
