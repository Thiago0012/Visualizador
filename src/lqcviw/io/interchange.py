"""Formatos de troca: mmCIF, PQR, CML, CJSON, QCSchema, SMILES, InChI, CDXML, Tinker, dados do LAMMPS, gradient do Turbomole, chk do PySCF e os lidos pelo ASE."""
import json
import re

import numpy as np

from ..core.elements import NUMBER, atomic_number
from ..core.geometry import cell_from_parameters
from ..core.model import OK, Bond, Calculation, Document, Frame, Orbitals, Path_, Property, ReadError
from ..core.units import BOHR
from . import lammps
from .structures import _FULL, _cif_tokens, _doc
from .text import MAX_TEXT, num, read_lines

MAX_DRAWN = 200         # moléculas geradas a partir de um arquivo de SMILES


def _tables(L):
    """{categoria: [linhas como dicionário]} do primeiro bloco de um mmCIF."""
    out, toks, i = {}, list(_cif_tokens(L)), 0
    seen = False
    while i < len(toks):
        kind, t, _ = toks[i]
        i += 1
        if kind == "data":
            if seen:
                break
            seen = True
        elif kind == "loop":
            tags = []
            while i < len(toks) and toks[i][0] == "tag":
                tags.append(toks[i][1].lower())
                i += 1
            a = i
            while i < len(toks) and toks[i][0] == "v":
                i += 1
            if tags:
                vals, n = [q[1] for q in toks[a:i]], len(tags)
                names = [q.split(".", 1)[-1] for q in tags]
                out[tags[0].split(".")[0]] = {k: vals[j::n] for j, k in enumerate(names)}
        elif kind == "tag" and i < len(toks) and toks[i][0] == "v":
            cat, _, name = t.lower().partition(".")
            out.setdefault(cat, {})[name] = [toks[i][1]]
            i += 1
    return out


def read_mmcif(path, progress):
    T = _tables(read_lines(path))
    progress(0.6)
    a = T.get("_atom_site")
    if not a or "cartn_x" not in a:
        raise ValueError("mmCIF sem coordenadas")
    n = len(a["cartn_x"])
    col = lambda *ks: next((a[k] for k in ks if k in a), [""] * n)
    elem, names = col("type_symbol"), col("auth_atom_id", "label_atom_id")
    res, chain, seq, ins = col("auth_comp_id", "label_comp_id"), col("auth_asym_id", "label_asym_id"), col("auth_seq_id", "label_seq_id"), col("pdbx_pdb_ins_code")
    alt, model, group = col("label_alt_id"), col("pdbx_pdb_model_num"), col("group_pdb")
    clean = lambda v: "" if v in (".", "?") else v
    xyz = np.array([col("cartn_x"), col("cartn_y"), col("cartn_z")], float).T
    keep = [k for k in range(n) if clean(alt[k]) in ("", "A", "1")]
    cell = None
    if "_cell" in T:
        p = [num(T["_cell"].get(k, ["0"])[0]) or 0 for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")]
        cell = cell_from_parameters(*p) if min(p[:3]) > 1.5 and min(p[3:]) > 0 else None
    ss = []
    for cat, letter in (("_struct_conf", "H"), ("_struct_sheet_range", "E")):
        s = T.get(cat, {})
        for k, c in enumerate(s.get("beg_auth_asym_id", [])):
            if letter == "E" or s.get("conf_type_id", ["HELX"] * (k + 1))[k].upper().startswith("HELX"):
                ss.append((letter, c, s["beg_auth_seq_id"][k], s["end_auth_seq_id"][k]))
    thermal = _mmcif_displacements(T, a, n)
    frames = []
    for m in dict.fromkeys(model[k] for k in keep):
        ids = [k for k in keep if model[k] == m]
        f = Frame([atomic_number(elem[k].capitalize()) or 0 for k in ids], xyz[ids], cell, (False,) * 3)
        f.info["resíduos"] = [(names[k], res[k], clean(chain[k]), clean(seq[k]) + clean(ins[k]), group[k] == "HETATM") for k in ids]
        f.info["secundária"] = ss
        if np.isfinite(thermal[ids]).any():
            f.info["U"] = thermal[ids]
        frames.append(f)
    doc = _doc(path, "mmCIF", frames)
    title = T.get("_struct", {}).get("title", [""])[0]
    doc.calculations[0].add("Título", clean(title) or None)
    if len(keep) < n:
        doc.warnings.append("Conformações alternativas (altLoc) além da primeira foram omitidas.")
    return doc


def _mmcif_displacements(T, a, n):
    """U cartesiano (Å²) por átomo: _atom_site_anisotrop e, em estruturas de difração, o fator B."""
    out = np.full((n, 3, 3), np.nan)
    if any("DIFFRACTION" in m.upper() or "CRYSTALLOGRAPHY" in m.upper() for m in T.get("_exptl", {}).get("method", [])):
        for k, t in enumerate(a.get("b_iso_or_equiv", [])):
            if (b := num(t)) and b > 0:
                out[k] = b / (8 * np.pi ** 2) * np.eye(3)
    q = T.get("_atom_site_anisotrop", {})
    where = {t: k for k, t in enumerate(a.get("id", []))}
    cols = [q.get(f"u[{i}][{j}]") for i, j in ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))]
    if "id" in q and None not in cols:
        for t, *u in zip(q["id"], *cols):
            v = [num(x) for x in u]
            if t in where and None not in v:
                out[where[t]] = [[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]]
    return out


def read_pqr(path, progress):
    """PQR: ATOM serial nome resíduo [cadeia] número x y z carga raio, separados por espaço."""
    z, xyz, q, atoms = [], [], [], []
    for ln in read_lines(path):
        f = ln.split()
        if f and f[0] in ("ATOM", "HETATM"):
            v = [num(t) for t in f[-5:]]
            z.append(NUMBER.get(re.sub(r"[^A-Za-z]", "", f[2])[:1].upper(), 0) if not (f[0] == "HETATM" and re.sub(r"[^A-Za-z]", "", f[2]).capitalize() in NUMBER) else NUMBER[re.sub(r"[^A-Za-z]", "", f[2]).capitalize()])
            xyz.append(v[:3])
            q.append(v[3])
            atoms.append((f[2], f[3], f[4] if len(f) > 10 else "", f[-6], f[0] == "HETATM"))
    f = Frame(z, xyz)
    f.info["resíduos"] = atoms
    doc = _doc(path, "PQR", [f])
    doc.calculations[0].charges["PQR"] = Property(np.array(q, float), "e", 1)
    return doc


def read_cml(path, progress):
    import xml.etree.ElementTree as ET
    if path.stat().st_size > MAX_TEXT:
        raise ReadError("arquivo CML grande demais")
    head = path.read_bytes()
    if b"<!ENTITY" in head:
        raise ReadError("o CML declara entidades XML, que não são aceitas")
    frames = []
    local = lambda e: e.tag.rsplit("}", 1)[-1]
    for mol in (e for e in ET.fromstring(head).iter() if local(e) == "molecule"):
        atoms = [e for e in mol.iter() if local(e) == "atom"]
        if not atoms or atoms[0].get("x3") is None:
            continue
        index = {e.get("id"): k for k, e in enumerate(atoms)}
        bonds = []
        for e in mol.iter():
            if local(e) == "bond" and e.get("atomRefs2"):
                p, q = e.get("atomRefs2").split()[:2]
                bonds.append(Bond(index[p], index[q], {"S": 1.0, "D": 2.0, "T": 3.0, "A": 1.5}.get(e.get("order", "1"), num(e.get("order", "1")) or 1.0), "covalent", "arquivo"))
        frames.append(Frame([atomic_number(e.get("elementType")) for e in atoms], [[float(e.get(k)) for k in ("x3", "y3", "z3")] for e in atoms], label=mol.get("title") or mol.get("id") or "", bonds=bonds or None))
    if not frames:
        raise ValueError("CML sem coordenadas 3D")
    return _doc(path, "CML", frames)


# JSON -----------------------------------------------------------------------------------------------

def json_kind(head, path):
    if not head.lstrip().startswith("{"):
        return None
    if '"chemicalJson"' in head or '"chemical json"' in head:
        return "cjson"
    if re.search(r'"schema_name"\s*:\s*"qc', head) or '"molecule"' in head and '"symbols"' in head and '"geometry"' in head:
        return "qcschema"
    return None


def read_cjson(path, progress):
    d = json.loads(path.read_text(encoding="utf-8"))
    at = d["atoms"]
    z = at["elements"]["number"] if "number" in at["elements"] else [atomic_number(s) for s in at["elements"]["type"]]
    co = at["coords"]
    cell = None
    uc = d.get("unitCell") or d.get("unit cell")
    if uc and "cellVectors" in uc:
        cell = np.reshape(uc["cellVectors"], (3, 3))
    elif uc and "a" in uc:
        cell = cell_from_parameters(*(uc[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")))
    if "3d" in co:
        x = np.reshape(co["3d"], (-1, 3))
    elif "3dFractional" in co and cell is not None:
        x = np.reshape(co["3dFractional"], (-1, 3)) @ cell
    else:
        raise ValueError("CJSON sem coordenadas 3D")
    b = d.get("bonds")
    bonds = None
    if b and b.get("connections", {}).get("index"):
        ij = np.reshape(b["connections"]["index"], (-1, 2))
        bonds = [Bond(int(i), int(j), float(o), "covalent", "arquivo") for (i, j), o in zip(ij, b.get("order", [1] * len(ij)))]
    sets = co.get("3dSets")
    frames = [Frame(z, np.reshape(s, (-1, 3)), cell, _FULL if cell is not None else (False,) * 3, bonds=bonds) for s in (sets or [x])]
    doc = _doc(path, "Chemical JSON", frames)
    c = doc.calculations[0]
    p = d.get("properties", {})
    c.charge, c.multiplicity = p.get("totalCharge"), p.get("totalSpinMultiplicity")
    c.add("Título", d.get("name"))
    v = d.get("vibrations")
    if v and v.get("frequencies"):
        from ..core.model import Modes
        n = len(v["frequencies"])
        vec = v.get("eigenVectors")
        vec = None if not vec or len(vec) != n else np.array(vec, float).reshape(n, -1, 3)
        if vec is not None:
            vec = vec / np.linalg.norm(vec.reshape(n, -1), axis=1)[:, None, None]
        c.modes = Modes(np.array(v["frequencies"], float), vec, np.array(v["intensities"], float) if len(v.get("intensities", [])) == n else None, frame=frames[-1])
    for name, q in (at.get("partialCharges") or {}).items():
        if len(q) == len(z):
            c.charges[name] = Property(np.array(q, float), "e", 1)
    return doc


def read_qcschema(path, progress):
    """QCSchema do MolSSI: Molecule, AtomicResult e OptimizationResult (Psi4, QCEngine, QCArchive). Tudo em ua."""
    d = json.loads(path.read_text(encoding="utf-8"))

    def frame(m, e=None):
        f = Frame([atomic_number(s) for s in m["symbols"]], np.reshape(m["geometry"], (-1, 3)) * BOHR, energy=e)
        if m.get("connectivity"):
            f.bonds = [Bond(int(a), int(b), float(o), "covalent", "arquivo") for a, b, o in m["connectivity"]]
        return f
    mol = d.get("final_molecule") or d.get("molecule") or d
    p, model = d.get("properties") or {}, d.get("model") or (d.get("input_specification") or {}).get("model") or {}
    e = p.get("return_energy", p.get("scf_total_energy"))
    steps = d.get("trajectory") or []
    if steps:
        en = d.get("energies") or [s["properties"].get("return_energy") for s in steps]
        frames = [frame(s["molecule"], v) for s, v in zip(steps, en)]
        e = en[-1]
    else:
        frames = [frame(mol, e)]
    prov = d.get("provenance") or {}
    c = Calculation(kind="ponto único", frames=frames, charge=int(mol.get("molecular_charge", 0)), multiplicity=int(mol.get("molecular_multiplicity", 1)), line=1,
                    status=OK if d.get("success", True) else "interrompido")
    c.method, c.basis = model.get("method"), model.get("basis") if isinstance(model.get("basis"), str) else None
    c.add("Energia eletrônica", e, "Eh")
    for k, name in (("scf_total_energy", "Energia SCF"), ("mp2_total_energy", "Energia MP2"), ("ccsd_total_energy", "Energia CCSD"), ("ccsd_prt_pr_total_energy", "Energia CCSD(T)"), ("nuclear_repulsion_energy", "Repulsão nuclear")):
        if p.get(k) is not None:
            c.add(name, float(p[k]), "Eh")
    mu = p.get("scf_dipole_moment")
    if mu is not None:
        from ..core.units import AU_DEBYE
        c.add("Vetor dipolo", np.array(mu, float), "ua")
        c.add("Momento dipolar", float(np.linalg.norm(mu) * AU_DEBYE), "D", origin="derivado")
    r, n3 = d.get("return_result"), 3 * len(frames[-1].numbers)
    if d.get("driver") == "gradient" and r is not None and np.size(r) == n3:
        frames[-1].gradient = np.reshape(r, (-1, 3)).astype(float)
    if d.get("driver") == "hessian" and r is not None and np.size(r) == n3 * n3:
        from ..science.vibrations import modes_from_hessian
        h = np.reshape(r, (n3, n3)).astype(float)
        c.add("Hessiana", h, "Eh/bohr²")
        c.modes, c.kind = modes_from_hessian(h, frames[-1]), "frequências"
    if len(frames) > 1:
        c.kind, c.path = "otimização", Path_("opt", frames, None, "Ciclo", None)
    c.title = c.kind.capitalize()
    return Document(path, prov.get("creator", ""), str(prov.get("version", "")), "QCSchema", [c])


# Fórmulas sem coordenadas ---------------------------------------------------------------------------

def _embed(mol):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(mol)
    o = AllChem.ETKDGv3()
    o.randomSeed = 7
    if AllChem.EmbedMolecule(m, o) != 0:
        o.useRandomCoords = True
        if AllChem.EmbedMolecule(m, o) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=500) if AllChem.MMFFHasAllMoleculeParams(m) else AllChem.UFFOptimizeMolecule(m, maxIters=500)
    except ValueError:
        pass
    Chem.Kekulize(m, clearAromaticFlags=False)
    kinds = {Chem.BondType.DATIVE: ("coordination", 1.0)}
    bonds = [Bond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 1.5 if b.GetIsAromatic() else kinds.get(b.GetBondType(), (0, b.GetBondTypeAsDouble()))[1], kinds.get(b.GetBondType(), ("covalent",))[0], "arquivo") for b in m.GetBonds()]
    return Frame([a.GetAtomicNum() for a in m.GetAtoms()], m.GetConformer().GetPositions(), bonds=bonds)


def _drawn(path, title, mols, progress):
    from rdkit import Chem
    calcs, bad = [], 0
    for k, (m, name) in enumerate(mols[:MAX_DRAWN]):
        f = _embed(m) if m is not None else None
        progress((k + 1) / min(len(mols), MAX_DRAWN))
        if f is None:
            bad += 1
            continue
        f.label = name or f"Molécula {k + 1}"
        c = Calculation(f.label, "estrutura", [f], line=k + 1, charge=Chem.GetFormalCharge(m), multiplicity=1 + sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()))
        c.add("SMILES", Chem.MolToSmiles(m))
        calcs.append(c)
    if not calcs:
        raise ValueError("nenhuma molécula pôde ser montada")
    doc = Document(path, "", format=title, calculations=calcs)
    doc.warnings.append("O arquivo não tem coordenadas 3D: a geometria foi gerada pelo LQCViw (ETKDG e campo de força) e precisa ser otimizada."
                        + (f" {bad} entrada(s) não puderam ser montadas." if bad else "") + (f" Só as {MAX_DRAWN} primeiras foram abertas." if len(mols) > MAX_DRAWN else ""))
    return doc


def looks_like_smiles(head, path):
    if path.suffix.lower() not in (".smi", ".smiles", ".inchi", ".can", ".ism"):
        return False
    return bool(head.strip())


def read_smiles(path, progress):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mols = []
    for ln in read_lines(path):
        f = ln.split(None, 1)
        if not f or f[0].startswith("#"):
            continue
        m = Chem.MolFromInchi(f[0]) if f[0].startswith("InChI=") else Chem.MolFromSmiles(f[0])
        if m is None and not mols and f[0].lower() in ("smiles", "canonical_smiles", "smile"):        # cabeçalho
            continue
        mols.append((m, f[1].strip() if len(f) > 1 else ""))
    return _drawn(path, "SMILES e InChI", mols, progress)


def read_cdxml(path, progress):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return _drawn(path, "CDXML (ChemDraw)", [(m, "") for m in Chem.MolsFromCDXMLFile(str(path)) if m is not None], progress)


# Programas ------------------------------------------------------------------------------------------

def read_tinker(path, progress):
    L = read_lines(path)
    n, frames, i = int(L[0].split()[0]), [], 0
    while i < len(L) and L[i].split():
        n, i = int(L[i].split()[0]), i + 1
        cell = None
        if len(L[i].split()) == 6 and all(num(v) is not None for v in L[i].split()):
            cell, i = cell_from_parameters(*(float(v) for v in L[i].split())), i + 1
        rows = [ln.split() for ln in L[i:i + n]]
        if len(rows) < n:
            break
        z = [NUMBER.get(r[1].capitalize()) or NUMBER.get(r[1][:1].upper(), 0) for r in rows]
        bonds = [Bond(k, int(t) - 1, 1.0, "covalent", "arquivo") for k, r in enumerate(rows) for t in r[6:] if int(t) - 1 > k]
        frames.append(Frame(z, [[float(v) for v in r[2:5]] for r in rows], cell, _FULL if cell is not None else (False,) * 3, bonds=bonds or None, line=i))
        i += n
        progress(i / len(L))
    return _doc(path, "Tinker XYZ", frames, "Tinker")


def looks_like_tinker(head, path):
    L = head.splitlines()
    k = 2 if len(L) > 2 and len(L[1].split()) == 6 and all(num(v) is not None for v in L[1].split()) else 1
    f = L[k].split() if len(L) > k else []
    return bool(L and L[0].split() and L[0].split()[0].isdigit()) and len(f) >= 6 and f[0] == "1" and not f[1][:1].isdigit() and all("." in v for v in f[2:5]) and f[5].isdigit()


_ATOM_STYLES = {"atomic": (1, 2, None), "charge": (1, 3, 2), "molecular": (2, 3, None), "bond": (2, 3, None), "angle": (2, 3, None), "full": (2, 4, 3),
                "sphere": (1, 4, None), "ellipsoid": (1, 4, None), "dipole": (1, 3, 2), "hybrid": (1, 2, None), "body": (1, 4, None),
                "peri": (1, 4, None), "electron": (1, 5, 2), "template": (1, 5, None), "line": (2, 5, None), "tri": (2, 5, None)}      # colunas do tipo, de x e da carga


def read_lammps_data(path, progress, choice=None):
    """Arquivo de dados do LAMMPS. Os elementos saem das massas; o estilo dos átomos, do comentário ou do número de colunas."""
    L = [ln.split("#") for ln in read_lines(path)]
    text = [q[0].strip() for q in L]
    heads = {"Atoms", "Masses", "Bonds", "Velocities", "Angles", "Dihedrals", "Impropers", "Ellipsoids", "Pair", "Bond", "Angle", "Dihedral", "Improper", "PairIJ", "Atom"}
    sec = {}
    for i, t in enumerate(text):
        if t.split()[:1] and t.split()[0] in heads:
            rows, k = [], i + 1
            while k < len(text) and (not text[k] or text[k][0].isdigit() or text[k][0] == "-" or t == "Masses" and re.fullmatch(r"\S+\s+[\d.eE+-]+", text[k])):
                if text[k]:
                    rows.append(text[k].split())
                k += 1
            sec[t] = (rows, L[i][1].strip().split("/")[0] if len(L[i]) > 1 else "")
    labels = {r[1]: r[0] for r in sec.get("Atom Type Labels", ([],))[0]}       # tipos com nome, dos LAMMPS recentes
    mass = {int(labels.get(r[0], r[0])): float(r[1]) for r in sec["Masses"][0]} if "Masses" in sec else {}
    count = next((int(t.split()[0]) for t in text[:60] if t.endswith("atom types")), len(mass))
    kinds = {str(k) for k in range(1, count + 1)} | set(labels)
    element = {t: lammps.by_mass(m) for t, m in mass.items()}
    rows, style = sec["Atoms"]
    if style.split()[:1] and style.split()[0] in _ATOM_STYLES:
        style = style.split()[0]
    else:           # comentário livre, ou nenhum: vale o número de colunas
        style = {5: "atomic", 6: "molecular", 7: "full", 8: "atomic", 9: "molecular", 10: "full"}.get(len(rows[0]), "")
        if style == "molecular" and not all(r[2] in kinds for r in rows):      # a terceira coluna não é um tipo: é a carga
            style = "charge"
    if not style:
        raise ValueError("o arquivo não informa o estilo dos átomos, e o número de colunas não corresponde a nenhum dos conhecidos")
    col = _ATOM_STYLES[style]
    for r in rows:
        r[col[0]] = labels.get(r[col[0]], r[col[0]])
    if lammps.is_choice(choice):
        from ..core.elements import atomic_number
        element.update({t: atomic_number(q) for t, q in lammps.unpack(choice).items()})
    elif not mass:
        raise lammps.NeedsElements(path, sorted({int(r[col[0]]) for r in rows}))
    rows.sort(key=lambda r: int(r[0]))
    get = lambda a, b: next((([float(v) for v in t.split()[:2]]) for t in text if t.endswith(f"{a} {b}")), None)
    box = [get(f"{k}lo", f"{k}hi") for k in "xyz"]
    tilt = next(([float(v) for v in t.split()[:3]] for t in text if t.endswith("xy xz yz")), [0, 0, 0])
    cell = org = None
    if None not in box:
        s = [b - a for a, b in box]
        cell, org = np.array([[s[0], 0, 0], [tilt[0], s[1], 0], [tilt[1], tilt[2], s[2]]]), np.array([a for a, _ in box])
    x = np.array([[float(v) for v in r[col[1]:col[1] + 3]] for r in rows]) - (org if org is not None else 0)
    where = {int(r[0]): k for k, r in enumerate(rows)}
    f = Frame([element.get(int(r[col[0]]), 0) for r in rows], x, cell, _FULL if cell is not None else (False,) * 3)
    if "Bonds" in sec:
        f.bonds = [Bond(where[int(r[2])], where[int(r[3])], 1.0, "covalent", "arquivo") for r in sec["Bonds"][0]]
    doc = _doc(path, "Dados do LAMMPS", [f], "LAMMPS")
    odd = sorted({int(r[col[0]]) for r, q in zip(rows, f.numbers) if not q})
    if odd:
        doc.warnings.append(f"Tipos sem elemento correspondente à massa: {', '.join(map(str, odd[:12]))}. Aparecem como X (átomo unido, grão grosso ou massa em outra unidade).")
    if col[2] is not None:
        doc.calculations[0].charges["LAMMPS"] = Property(np.array([float(r[col[2]]) for r in rows]), "e", 1)
    return doc


def read_gradient(path, progress):
    """Arquivo ``gradient`` do Turbomole: geometria, energia e gradiente de cada ciclo."""
    L = read_lines(path)
    frames, i = [], 0
    while i < len(L):
        m = re.search(r"cycle\s*=\s*\d+.*?energy\s*=\s*(-?\d+\.\d+)", L[i])
        i += 1
        if not m:
            continue
        x, g, z = [], [], []
        while i < len(L) and len(L[i].split()) >= 4 and re.match(r"[A-Za-z]", L[i].split()[3]):
            f = L[i].split()
            x.append([num(v) for v in f[:3]])
            z.append(atomic_number(f[3].capitalize()))
            i += 1
        while i < len(L) and len(g) < len(x) and len(L[i].split()) == 3:
            g.append([num(v) for v in L[i].split()])
            i += 1
        f = Frame(z, np.array(x, float) * BOHR, energy=float(m[1]), line=i)
        if len(g) == len(x):
            f.gradient = np.array(g, float)
        frames.append(f)
    if not frames:
        raise ValueError("nenhum ciclo legível")
    doc = _doc(path, "Turbomole gradient", frames, "Turbomole")
    c = doc.calculations[0]
    c.add("Energia eletrônica", frames[-1].energy, "Eh")
    if c.path is not None:
        c.kind, c.title, c.path.kind, c.path.x_label = "otimização", "Otimização", "opt", "Ciclo"
    return doc


def read_pyscf_chk(path, progress):
    """chkfile do PySCF (HDF5). A molécula é lida das tabelas da libcint: o carregador do PySCF executaria o texto do arquivo."""
    from ..science.wavefunction import Shell, _df, cartesian_powers, radial_norm
    from .wfn import select_convention
    try:
        import h5py
    except ImportError as exc:
        raise ReadError("este formato requer o pacote h5py") from exc
    with h5py.File(path, "r") as h:
        if all(k in h for k in ("primitive_vectors", "reduced_atom_positions", "atom_species", "atomic_numbers")):
            from .programs import read_etsf
            return read_etsf(path, h, progress)
        if "mol" not in h or "scf" not in h:
            raise ReadError("arquivo HDF5 ou NetCDF sem função de onda do PySCF e sem estrutura no padrão ETSF")
        raw = h["mol"][()]
        mol = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        s = {k: np.asarray(h["scf"][k][()]) for k in ("mo_coeff", "mo_energy", "mo_occ", "e_tot") if k in h["scf"]}
    if np.iscomplexobj(s["mo_coeff"]) or s["mo_coeff"].ndim > 3:
        raise ReadError("orbitais complexos ou por ponto k não são desenhados")
    atm, bas, env = np.array(mol["_atm"]), np.array(mol["_bas"]), np.array(mol["_env"], float)
    xyz = np.array([env[a[1]:a[1] + 3] for a in atm]) * BOHR
    eff = atm[:, 0].astype(float)
    symbols = mol.get("elements") or []
    if not symbols and isinstance(mol.get("_atom"), list):
        symbols = [a[0] for a in mol["_atom"]]
    z = np.array([atomic_number(re.sub(r"[^A-Za-z].*", "", str(q)).capitalize()) or 0 for q in symbols]) if len(symbols) == len(atm) else eff.astype(int)
    shells, cart = [], bool(mol.get("cart"))
    for b in bas:
        l, np_, nc = int(b[1]), int(b[2]), int(b[3])
        ex = env[b[5]:b[5] + np_]
        co = env[b[6]:b[6] + np_ * nc].reshape(nc, np_)
        for c in co:
            shells.append(Shell(int(b[0]), l, ex.copy(), c / radial_norm(ex, l), not cart or l < 2))
    n = sum(q.size for q in shells)
    m = s["mo_coeff"]
    if cart:        # d em diante a libcint normaliza só a parte radial: x^i y^j z^k tem norma² 4π (2i-1)!!(2j-1)!!(2k-1)!!/(2l+1)!!
        f = np.concatenate([[np.sqrt(4 * np.pi * _df(2 * i - 1) * _df(2 * j - 1) * _df(2 * k - 1) / _df(2 * q.l + 1)) for i, j, k in cartesian_powers(q.l)] if q.l > 1 else np.ones(q.size) for q in shells])
        m = m * f[:, None]
    sets = [m] if m.ndim == 2 else list(m)
    en = [np.atleast_2d(s["mo_energy"])[min(k, len(np.atleast_2d(s["mo_energy"])) - 1)] for k in range(len(sets))]
    occ = [np.atleast_2d(s["mo_occ"])[k] for k in range(len(sets))]
    if any(len(q) != n for q in sets):
        raise ReadError("a base e os coeficientes do arquivo não combinam")
    c = Calculation("Função de onda", "função de onda", [Frame(z, xyz, energy=float(s["e_tot"]) if "e_tot" in s else None, label="Geometria")], charge=mol.get("charge"), multiplicity=int(mol.get("spin") or 0) + 1, line=1, status=OK)
    c.add("Energia eletrônica", c.frames[0].energy, "Eh")
    c.basis = mol.get("basis") if isinstance(mol.get("basis"), str) and len(mol["basis"]) < 40 and "{" not in mol["basis"] else None
    c.basis = c.basis.strip("'\"") if c.basis else None
    c.orbitals = Orbitals(en[0], occ[0], en[1] if len(en) > 1 else None, occ[1] if len(occ) > 1 else None)
    try:
        c.wavefunction = select_convention(z, xyz, shells, [q.T for q in sets], en, occ, str(path), None if np.allclose(z, eff) else eff)
        c.add("Convenção dos orbitais", c.wavefunction.convention, origin="derivado")
    except ReadError as exc:
        c.warnings.append(str(exc))
    return Document(path, "PySCF", format="chkfile do PySCF", calculations=[c])


# ASE ------------------------------------------------------------------------------------------------

# Formatos que o ASE reconhece sozinho e que não executam nada do arquivo: {nome no ASE: (título, programa)}.
ASE = {"traj": ("Trajetória do ASE", "ASE"), "json": ("Banco de dados do ASE", "ASE"), "db": ("Banco de dados do ASE", "ASE"), "aims": ("geometry.in", "FHI-aims"), "aims-output": ("Saída FHI-aims", "FHI-aims"),
       "castep-castep": ("Saída CASTEP", "CASTEP"), "castep-cell": ("CASTEP cell", "CASTEP"), "castep-geom": ("CASTEP geom", "CASTEP"), "castep-md": ("CASTEP md", "CASTEP"), "gen": ("DFTB+ gen", "DFTB+"),
       "dftb": ("Entrada DFTB+", "DFTB+"), "siesta-xv": ("SIESTA XV", "SIESTA"), "struct_out": ("SIESTA STRUCT_OUT", "SIESTA"), "crystal": ("CRYSTAL fort.34", "CRYSTAL"), "gpaw-out": ("Saída GPAW", "GPAW"),
       "gromos": ("GROMOS g96", "GROMOS"), "res": ("SHELX res", ""), "magres": ("Magres", ""), "abinit-in": ("Entrada ABINIT", "ABINIT"), "abinit-out": ("Saída ABINIT", "ABINIT"), "elk": ("Entrada Elk", "Elk"),
       "octopus-in": ("Entrada Octopus", "Octopus"), "onetep-out": ("Saída ONETEP", "ONETEP"), "onetep-in": ("Entrada ONETEP", "ONETEP"), "v-sim": ("V_Sim", ""),
       "struct": ("WIEN2k struct", "WIEN2k"), "xtd": ("Materials Studio xtd", ""), "xsd": ("Materials Studio xsd", ""), "dmol-car": ("DMol³ car", "DMol³"), "dmol-incoor": ("DMol³ incoor", "DMol³"),
       "cfg": ("AtomEye cfg", ""), "eon": ("EON con", "EON"), "acemolecule-out": ("Saída ACE-Molecule", "ACE-Molecule"), "dlp4": ("DL_POLY", "DL_POLY"), "dlp-history": ("DL_POLY HISTORY", "DL_POLY"), "mustem": ("muSTEM", ""),
       "rmc6f": ("RMC6f", ""), "sys": ("Qball sys", "Qball"), "turbomole": ("Turbomole coord", "Turbomole"), "jsv": ("JSV", ""), "proteindatabank": ("PDB", ""), "cp2k-restart": ("CP2K restart", "CP2K"), "vasp-xdatcar": ("XDATCAR", "VASP")}


# Os que o ASE só abre com o nome do formato: extensão e o que precisa aparecer no início do arquivo.
_BY_EXT = {".gen": ("gen", r"^\s*\d+\s+[CSFH]\b"), ".struct": ("struct", r"NONEQUIV"), ".res": ("res", r"(?m)^CELL\s"), ".magres": ("magres", r"\$magres"), ".xsd": ("xsd", r"<XSD"), ".xtd": ("xtd", r"<XSD"),
           ".cfg": ("cfg", r"^\s*Number of particles"), ".sys": ("sys", r"(?m)^\s*set cell"), ".struct_out": ("struct_out", r"\d"), ".incoor": ("dmol-incoor", r"\$cell"), ".jsv": ("jsv", r"asymmetric_unit_cell"),
           ".abo": ("abinit-out", r"ABINIT"), ".dat": ("onetep-in", r"(?i)%block\s+lattice_cart")}


def read_by_ase(path, progress):
    """Último recurso antes de recusar: os formatos de texto que o ASE identifica pelo conteúdo ou pelo nome."""
    from ase.io.formats import filetype

    from .structures import read_ase
    try:
        kind = filetype(str(path), read=True, guess=False)
    except Exception:
        kind = None
    if kind not in ASE:
        kind, mark = _BY_EXT.get(path.suffix.lower(), (None, ""))
        with open(path, "rb") as f:
            head = f.read(20000).decode("latin-1")
        kind = kind if kind and re.search(mark, head) else None
    if kind is None:
        raise ValueError("formato não reconhecido")
    doc = read_ase(kind, *ASE[kind])(path, progress)
    if not any(len(f.numbers) for c in doc.calculations for f in c.frames):       # o ASE aceita como geometry.in quase qualquer .in
        raise ValueError("formato não reconhecido")
    return doc
