"""JSON do ORCA 6 em diante, gerado por ``orca_2json``: funções de onda (nome.json) e propriedades (nome.property.json).

Os nomes dos campos são os do próprio programa. Os orbitais só são aceitos quando ficam ortonormais na base lida.
"""
import json
import re

import numpy as np

from ..core.elements import SYMBOLS, atomic_number
from ..core.model import INCOMPLETE, OK, Calculation, Document, Frame, Modes, Orbitals, Path_, Property, ReadError, Transitions
from ..core.units import BOHR
from .report import Report, Table

_L = "spdfghik"
AU_DEBYE = 2.541746473


def looks_like(h):
    return h.lstrip().startswith("{") and ('"ORCA Header"' in h or bool(re.search(r'"Calculation_(Info|Status)"\s*:', h)) or '"Atoms"' in h and '"NuclearCharge"' in h or '"Geometries"' in h and '"Geometry"' in h)


def read(path, progress):
    d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if "Geometries" in d:
        return _properties(path, d)
    if "Molecule" not in d:
        raise ReadError("JSON do ORCA sem molécula")
    return _wavefunction(path, d, progress)


def _flat(v):
    return np.array(v, float).reshape(-1)


def _items(v):
    return v if isinstance(v, list) else [] if v is None else [v]


def _wavefunction(path, d, progress):
    from .wfn import select_convention
    m = d["Molecule"]
    unit = BOHR if m.get("CoordinateUnits", "Angs").lower().startswith(("bohr", "a.u")) else 1.0
    at = m["Atoms"]
    z = np.array([a["ElementNumber"] for a in at])
    frame = Frame(z, np.array([a["Coords"] for a in at], float) * unit, label="Geometria")
    c = Calculation("Função de onda", "função de onda", [frame], status=OK, charge=m.get("Charge"), multiplicity=m.get("Multiplicity"), method=m.get("HFTyp"))
    doc = Document(path, "ORCA", str((d.get("ORCA Header") or {}).get("Version", "")), "JSON do ORCA (orca_2json)", [c])
    for key, name in (("MullikenCharge", "Mulliken"), ("LoewdinCharge", "Löwdin"), ("MayerCharge", "Mayer"), ("HirshfeldCharge", "Hirshfeld"), ("CHELPGCharge", "CHELPG")):
        if all(a.get(key) is not None for a in at):
            c.charges[name] = Property(np.array([a[key] for a in at], float), "e")
    mos = (m.get("MolecularOrbitals") or {}).get("MOs") or []
    pairs = {}
    if mos and all("MOCoefficients" in q for q in mos) and all(a.get("Basis") for a in at):
        from ..science.wavefunction import Shell
        shells = [Shell(k, _L.index(b["Shell"].lower()), np.array(b["Exponents"], float), np.array(b["Coefficients"], float)) for k, a in enumerate(at) for b in a["Basis"]]
        nbf = sum(s.size for s in shells)
        co = np.array([q["MOCoefficients"] for q in mos], float)
        if co.shape[1] != nbf:
            raise ReadError(f"{co.shape[1]} coeficientes por orbital para {nbf} funções de base")
        two = len(mos) == 2 * nbf and str(m.get("HFTyp", "")).upper().startswith("U")
        cut = [slice(0, nbf), slice(nbf, None)] if two else [slice(None)]
        e, occ = np.array([q.get("OrbitalEnergy", np.nan) for q in mos], float), np.array([q.get("Occupancy", 0) for q in mos], float)
        # o ORCA leva a camada interna escolhida (XAS) para o fim dos ocupados, mas numera as excitações na ordem de energia
        sort = np.arange(len(mos))
        for k in cut:
            busy = sort[k][occ[k] > 1e-3]
            if len(busy) and np.isfinite(e[busy]).all() and np.allclose(occ[busy], np.round(occ[busy])) and (np.diff(e[busy]) < -1e-6).any():
                sort[busy] = busy[np.argsort(e[busy], kind="stable")]
                c.warnings.append("Os orbitais ocupados estavam fora da ordem de energia no arquivo e foram reordenados.")
        mos, co, e, occ = [mos[k] for k in sort], co[sort], e[sort], occ[sort]
        order, off = np.zeros(nbf, int), 0
        for s in shells:        # m = 0, +1, −1, +2, −2…, inclusive em p (z, x, y)
            canon = [2, 0, 1] if s.l == 1 else [s.l] + [k for q in range(1, s.l + 1) for k in (s.l + q, s.l - q)]
            order[off + np.array(canon)] = off + np.arange(s.size)
            off += s.size
        coefs = [co[k][:, order] for k in cut]
        sym = [q.get("OrbitalSymLabel") for q in mos]
        c.orbitals = Orbitals(e[cut[0]], occ[cut[0]], *((e[cut[1]], occ[cut[1]]) if two else ()), sym_alpha=sym[cut[0]] if len(set(sym)) > 1 else None, sym_beta=sym[cut[1]] if two and len(set(sym)) > 1 else None)
        valence = np.array([a.get("NuclearCharge", q) for a, q in zip(at, z)])
        try:
            c.wavefunction = select_convention(z, frame.coords, shells, coefs, [e[k] for k in cut], [occ[k] for k in cut], doc.format, None if np.allclose(valence, z) else valence)
        except ReadError as exc:
            c.warnings.append(f"Função de onda não carregada: {exc}")
        pairs = {"n": len(cut)}
    elif not mos:
        c.warnings.append("O arquivo não traz orbitais. Gere-o com MOCoefficients e Basis ligados em orca_2json.")
    td = [q for q in m.get("TD-DFT") or [] if len(q.get("OrbWin") or ()) >= 4]
    roots = (m.get("STEOM") or {}).get("SingletRoots") or []
    if td and len(roots) > len(td) and all(np.ndim(r.get("Xia")) == 3 for r in roots):        # as demais raízes, na mesma janela
        td = [{"Energy": r["Energy"], "OrbWin": td[0]["OrbWin"], "X": r["Xia"][0]} for r in roots]
    if td:
        c.transitions = Transitions(np.array([q["Energy"] for q in td]) * 219474.6313632, labels=None, parts=[_weights(q) for q in td] if pairs.get("n") == 1 else None)
        if not any(c.transitions.parts or ()):
            c.transitions.parts = None
        c.transitions.amps = [_weights(q, True) for q in td] if c.transitions.parts else None
    side = path.with_name(path.name[:-5] + ".property.json") if path.name.lower().endswith(".json") else None
    if side and side.is_file():
        _merge(doc, c, side)
    if doc.report is None:
        doc.report = _report(doc, [])
    return doc


def _weights(q, signed=False):
    """Composição de um estado em camada fechada: X é a matriz ocupado × virtual da janela de orbitais, com norma 1."""
    a, b, v, w = q["OrbWin"][:4]
    x = q.get("X") or []
    rows = [r for r in x if isinstance(r, list)]
    x = np.array(rows if rows else x, float)
    if x.size != (b - a + 1) * (w - v + 1):
        return []
    p = x.reshape(b - a + 1, w - v + 1) ** 2
    if not p.sum():
        return []
    if signed:
        x = x.reshape(p.shape) / np.sqrt(p.sum())
        return [(0, a + int(i), v + int(j), float(x[i, j])) for i, j in np.argwhere(np.abs(x) > 1e-3)]
    p /= p.sum()
    return sorted(((0, a + int(i), v + int(j), float(p[i, j])) for i, j in np.argwhere(p > 0.01)), key=lambda t: -t[3])


def _merge(doc, c, side):
    """Energia e propriedades do nome.property.json vizinho, quando é da mesma molécula."""
    try:
        q = _properties(side, json.loads(side.read_text(encoding="utf-8")))
    except (ReadError, OSError, ValueError, KeyError, TypeError, IndexError):
        return
    o = q.calculations[-1]
    f, g = c.frames[0], o.frames[-1]
    if len(f.numbers) != len(g.numbers) or (f.numbers != g.numbers).any() or np.abs(f.coords - g.coords).max() > 1e-3:
        return
    t = c.transitions
    if t is not None and t.parts and o.transitions is not None:       # o JSON dos orbitais pode trazer só parte dos estados
        d = np.abs(o.transitions.energies[:, None] - t.energies)
        o.transitions.parts = [t.parts[k] if v[k] < 5 else [] for v, k in zip(d, d.argmin(1))]
        o.transitions.amps = [t.amps[k] if v[k] < 5 else [] for v, k in zip(d, d.argmin(1))]
    for k in ("wavefunction", "orbitals", "warnings"):
        setattr(o, k, getattr(c, k))
    o.charges = {**c.charges, **o.charges}
    o.transitions = o.transitions or t
    o.charge, o.multiplicity = c.charge, c.multiplicity
    if o.modes is None and o.path is None:
        o.title, o.kind = c.title, c.kind
    doc.calculations, doc.report = q.calculations, q.report
    doc.warnings.append(f"Energia e propriedades de {side.name}, na mesma pasta.")


# Propriedades ------------------------------------------------------------------------------------------------

def _best(items):
    """Densidade relaxada do último método, a que o ORCA usa nas propriedades finais."""
    return _items(items)[-1] if items else None


def _properties(path, d):
    info, state = _items(d.get("Calculation_Info")), _items(d.get("Calculation_Status"))
    info, state = info[-1] if info else {}, state[-1] if state else {}
    geoms = [g for g in _items(d["Geometries"]) if "Geometry" in g]
    if not geoms:
        raise ReadError("propriedades do ORCA sem geometria")
    c = Calculation("Propriedades", "propriedades", charge=info.get("Charge"), multiplicity=info.get("Mult"), status=OK if "NORMAL" in str(state.get("Status", "")).upper() else INCOMPLETE)
    doc = Document(path, "ORCA", str(state.get("version", "")), "Propriedades do ORCA (orca_2json)", [c])
    for k, g in enumerate(geoms):
        q = g["Geometry"]
        co = q["Coordinates"]
        unit = BOHR if str(co.get("Units", "a.u.")).lower().startswith(("a.u", "bohr")) else 1.0
        rows = [r for r in co["Cartesians"] if re.sub(r"[^A-Za-z]", "", r[0]).upper() not in ("Q", "DA", "X")]        # cargas pontuais e centros fictícios
        dropped = len(rows) != len(co["Cartesians"])
        z = np.array([atomic_number(re.sub(r"[^A-Za-z]", "", r[0])) for r in rows])
        f = Frame(z, np.array([r[1:4] for r in rows], float) * unit, label=f"Geometria {k + 1}" if len(geoms) > 1 else "Geometria")
        f.energy = _energy(g)
        gr = _best(g.get("Nuclear_Gradient"))
        if gr and len(_flat(gr["grad"])) == 3 * len(z):
            f.gradient = _flat(gr["grad"]).reshape(-1, 3)
        c.frames.append(f)
    if len(c.frames) > 1:
        c.title = "Otimização"
        c.kind = "otimização"
        e = [f.energy for f in c.frames]
        if None not in e:
            c.path = Path_("opt", c.frames, np.arange(1, len(e) + 1.0), "Passo", np.array(e))
    _fill(c, geoms)
    t = _tables(c, geoms[-1]) if not dropped else []
    if dropped:         # a numeração do arquivo conta os centros retirados
        c.charges, c.spins, c.bond_orders, c.shieldings = {}, {}, {}, None
        c.warnings.append("Cargas pontuais e centros fictícios não são desenhados, e as propriedades por átomo deste arquivo não foram usadas.")
    doc.report = _report(doc, t)
    times = _items(d.get("Calculation_Timings"))
    if times:
        doc.report.timings = [(k, float(v), None) for k, v in times[-1].items() if isinstance(v, (int, float)) and k != "SUM"]
        if "SUM" in times[-1]:
            doc.report.wall = float(times[-1]["SUM"])
    return doc


def _energy(g):
    v = (g.get("Single_Point_Data") or {}).get("FinalEnergy")
    if v is None:
        for q in _items(g.get("Energy")):
            t = _flat(q.get("totalEnergy", []))
            v = float(t[0]) if len(t) and t[0] else v
    return v


def _fill(c, geoms):
    g = geoms[-1]
    n = len(c.frames[-1].numbers)
    c.add("Energia eletrônica", _energy(g), "Eh")
    methods = []
    for q in _items(g.get("Energy")):
        e, name = _flat(q.get("totalEnergy", [])), str(q.get("Method", ""))
        methods.append(name)
        if name == "SCF" and len(e):
            c.add("Energia SCF", float(e[0]), "Eh")
            if q.get("S2"):
                c.add("⟨S²⟩", float(_flat(q["S2"])[0]))
        elif name.startswith(("MP2", "MDCI", "AUTOCI", "CASSCF IC")) and len(e) and e[0]:
            c.add(f"Energia {name}", float(e[0]), "Eh")
    c.method = " + ".join(dict.fromkeys(methods)) or None
    for key, name in (("Mulliken", "Mulliken"), ("Loewdin", "Löwdin"), ("Mayer", "Mayer"), ("Hirshfeld", "Hirshfeld"), ("CHELPG", "CHELPG"), ("MBIS", "MBIS"), ("RESP", "RESP"), ("NPA", "NPA")):
        q = next((_best(x[f"{key}_Population_Analysis"]) for x in reversed(geoms) if x.get(f"{key}_Population_Analysis")), None)
        if not q:
            continue
        v = q.get("AtomicCharges", q.get("QA"))
        if v is not None and len(_flat(v)) == n:
            c.charges[name] = Property(_flat(v), "e")
        if q.get("AtomicSpin") is not None and len(_flat(q["AtomicSpin"])) == n:
            c.spins[name] = Property(_flat(q["AtomicSpin"]), "e")
        if key == "Mayer" and q.get("BondOrders"):
            c.bond_orders["Mayer"] = Property({(int(i), int(j)): float(b) for (i, _, j, _), b in zip(q["components"], _flat(q["BondOrders"]))}, note=f"Ordens acima de {q.get('bondThresh', 0.1)}")
    if q := _best(g.get("Dipole_Moment")):
        v = _flat(q["dipoleTotal"])
        c.add("Vetor dipolo", v, "ua")
        c.add("Momento dipolar", float(np.linalg.norm(v)) * AU_DEBYE, "D")
    if q := _best(g.get("Polarizability")):
        w = np.sort(_flat(q["diagonalizedTensor"]))
        c.add("Polarizabilidade isotrópica", float(q["isotropicPolar"]), "bohr³")
        c.add("Anisotropia da polarizabilidade", float(np.sqrt(((w[0] - w[1]) ** 2 + (w[1] - w[2]) ** 2 + (w[2] - w[0]) ** 2) / 2)), "bohr³")
    if q := g.get("Solvation_Details"):
        c.solvation = str(q.get("Solvent", "")).capitalize() or None
    if q := _best(g.get("Chemical_Shift")):
        c.shieldings = Property([(int(a), float(s), float(t)) for a, s, t in zip(q["NUC"], _flat(q["siso"]), _flat(q["saniso"]))], "ppm")
    if q := _best(g.get("THERMOCHEMISTRY_Energies")):
        for k, name, u in (("temperature", "Temperatura", "K"), ("pressure", "Pressão", "atm"), ("zpe", "Energia de ponto zero", "Eh"), ("innerEnergyU", "Energia interna U", "Eh"), ("enthalpyH", "Entalpia H", "Eh"),
                           ("entropyS", "Termo entrópico T·S", "Eh"), ("freeEnergyG", "Energia livre G", "Eh")):
            if q.get(k) is not None:
                c.add(name, float(q[k]), u)
        f = _flat(q["FREQ"])
        if len(f) == 3 * n:
            h = g.get("Hessian") or {}
            v = np.array(h["MODES"], float) if h.get("MODES") else None
            keep = np.flatnonzero(f)
            vec = None
            if v is not None and v.shape == (3 * n, 3 * n):
                vec = v.T[keep].reshape(len(keep), n, 3)
                vec = vec / np.maximum(np.linalg.norm(vec.reshape(len(keep), -1), axis=1), 1e-30)[:, None, None]
            ir = next((_flat(h[k]) for k in ("IR_INTENSITY", "IntensityIR") if k in h), None)
            c.modes = Modes(f[keep], vec, ir[keep] if ir is not None and len(ir) == len(f) else None, frame=c.frames[-1])
            c.kind, c.title = "frequências", "Frequências" if c.path is None else "Otimização e frequências"
            if h.get("HESSIAN"):
                c.add("Hessiana", np.array(h["HESSIAN"], float), "Eh/bohr²")
    length = [q for x in geoms[-1:] for q in _items(x.get("Absorption_Spectrum")) if q.get("Representation", "Length") == "Length"]
    if length:
        a = np.array(length[0]["ExcitationEnergies"], float)
        k = np.argsort(a[:, 1], kind="stable")
        c.transitions = Transitions(a[k, 1], a[k, 3])
        cd = [q for q in _items(g.get("ECD_Spectrum")) if q.get("Representation", "Length") == "Length"]
        if cd:
            r = np.array(cd[0]["ExcitationEnergies"], float)
            if r.shape[0] == len(a) and np.allclose(r[:, 1], a[:, 1], atol=1):
                c.transitions.rot = r[k, 3]
        if len(length) > 1:
            c.warnings.append(f"O arquivo tem {len(length)} espectros de absorção na representação de comprimento; o gráfico mostra o primeiro ({length[0].get('Density_name', 'sem nome')}).")
    if q := g.get("BROKEN_SYMMETRY"):
        c.add("E(alto spin)", float(q["enHighSpin"]), "Eh")
        c.add("E(simetria quebrada)", float(q["enBrokenSym"]), "Eh")
        d = q["S2HighSpin"] - q["S2BrokenSym"]
        if d > 0.1:
            c.add("J (Yamaguchi)", float(-(q["enHighSpin"] - q["enBrokenSym"]) / d * 219474.6313632), "cm⁻¹", origin="derivado", note="H = −2J S_A·S_B")
    if q := _best(g.get("D_Tensor")):
        c.add("Desdobramento de campo zero D", float(q["D"]), "cm⁻¹")
        c.add("E/D", abs(float(q["E"]) / float(q["D"])) if q["D"] else None)
    if q := _best(g.get("G_Tensor")):
        c.add("g isotrópico", float(q["g_iso"]))
        c.add("g principais", _flat(q["g_Tot"]))


def _tables(c, g):
    z = c.frames[-1].numbers
    name = lambda k: f"{SYMBOLS[z[k]]}{k + 1}"
    out = []
    if q := _best(g.get("A_Tensor")):
        t = Table("hfc", "RPE: acoplamento hiperfino", ["Átomo", "Isótopo", "A iso (MHz)", "A₁ (MHz)", "A₂ (MHz)", "A₃ (MHz)"])
        for k, iso, a, w in zip(q["NUC"], q["Isotope"], q["AIso"], q["AEigenvalues"]):
            t.add([name(k), f"{iso:.0f}{SYMBOLS[z[k]]}", float(a), *map(float, _flat(w))], None, (k,))
        out.append(t)
    if q := _best(g.get("EFG_Tensor")):
        t = Table("efg", "Gradiente de campo elétrico nos núcleos", ["Átomo", "Isótopo", "V₁ (ua)", "V₂ (ua)", "V₃ (ua)", "η", "Q (barn)", "e²qQ/h (MHz)"], note="|V₃| ≥ |V₂| ≥ |V₁|; η = |V₁ − V₂|/|V₃|. 1 ua × 1 barn = 234,965 MHz.")
        for k, iso, w, qf in zip(q["NUC"], q["Isotope"], q["VEigenvalues"], q["QFAC"]):
            v = np.array(sorted(_flat(w), key=abs))
            t.add([name(k), f"{iso:.0f}{SYMBOLS[z[k]]}", *map(float, v), float(abs(v[0] - v[1]) / abs(v[2])) if v[2] else None, float(qf), float(v[2] * qf * 234.9647)], None, (k,))
        out.append(t)
    if q := _best(g.get("Spin_Spin_Coupling")):
        t = Table("j", "RMN: constantes de acoplamento J", ["Átomo A", "Átomo B", "J (Hz)"])
        for (a, _, b, _), v in zip(q["pairsInfo"], _flat(q["pairsTotalSSCIso"])):
            t.add([name(int(a)), name(int(b)), float(v)], None, (int(a), int(b)))
        out.append(t)
    e = Table("energia", "Componentes da energia", ["Componente", "Valor (Eh)"])
    for q in _items(g.get("Energy")):
        v = _flat(q.get("totalEnergy", []))
        if len(v) and v[0]:
            e.add([f"{q.get('Method')}" + (" (primeira raiz)" if len(v) > 1 else ""), float(v[0])], None)
    for k, f, label in (("DFT_Energy", "eExchange", "Troca"), ("DFT_Energy", "eCorr", "Correlação"), ("VdW_Correction", "vdW", "Dispersão"), ("gCP_Energy", "gCP_Energy", "Contrapoise geométrico (gCP)"),
                        ("DBOC_Energy", "DBOC_Energy", "Correção diagonal de Born–Oppenheimer"), ("Solvation_Details", "CPCMDielEnergy", "Dielétrico CPCM")):
        q = _best(g.get(k))
        if q and q.get(f):
            e.add([label, float(q[f])], None)
    if e.rows:
        out.append(e)
    if q := g.get("MDCI_LED"):
        t = Table("led", "Decomposição local da energia (LED)", ["Fragmentos", "Referência (Eh)", "Correlação (Eh)", "Dispersão (Eh)", "Total (Eh)"], note="Diagonal: energia intrafragmento. Fora dela: interação do par.")
        r, k, s, w = (np.array(q[f], float) for f in ("refInt", "corrInt", "dispContr", "totInt"))
        for i in range(len(r)):
            for j in range(i, len(r)):
                t.add([f"{i + 1}" if i == j else f"{i + 1}–{j + 1}", *(float(m[i, j]) for m in (r, k, s, w))], None)
        out.append(t)
    return out


def _report(doc, tables):
    from .report import _derived
    r = Report(tables=[t for t in tables if t.rows])
    _derived(doc, r)
    return r
