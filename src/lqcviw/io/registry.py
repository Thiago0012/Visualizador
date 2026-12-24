"""Reconhecimento por conteúdo e despacho para o leitor adequado. A extensão só desempata."""
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..core.model import Cancelled, Document, ReadError, display_name
from . import abinit, adts, adts_search, aim, bundle, companion, dynamics, gamess_dat, gaussian, generic, inputs, interchange, lammps, lobster, mopac, orca, orca_json, periodic, programs, pyscf_result, report, siesta, solid, structures, trajectory, turbomole, volume, wannier, wfn, xtb
from .text import MAX_TEXT, Progress

log = logging.getLogger("lqcviw")


@dataclass(frozen=True)
class Format:
    key: str
    title: str
    extensions: tuple
    detect: object          # (cabeçalho, caminho) → bool
    reader: object


def _first(head, n):
    L = head.splitlines()
    return L[n] if len(L) > n else ""


def _is_xyz(h, p):
    return _first(h, 0).strip().isdigit() and len(_first(h, 2).split()) >= 4 and _first(h, 2).split()[0][:1].isalpha()


def _is_mol(h, p):
    return bool(re.match(r"^[ \d]{3}[ \d]{3}.*V[23]000", _first(h, 3)))


def _is_poscar(h, p):
    L = h.splitlines()
    if len(L) < 8:
        return False
    try:
        [float(v) for v in L[1].split()]
        return bool(L[1].split()) and all(len([float(v) for v in L[k].split()[:3]]) == 3 for k in (2, 3, 4)) and \
            (all(t.isdigit() for t in L[6].split()) and bool(L[6].split()) or all(t.isdigit() for t in L[5].split()) and bool(L[5].split()))
    except ValueError:
        return False


def _is_cube(h, p):
    try:
        L = h.splitlines()
        f = [L[k].split() for k in (2, 3, 4, 5)]
        return len(f[0]) in (4, 5) and all(len(r) == 4 for r in f[1:]) and all(re.fullmatch(r"-?\d+", r[0]) for r in f) and \
            all("." in v for r in f for v in r[1:4])
    except IndexError:
        return False


def _is_adts(h, p):
    if not h.lstrip().startswith("{") or p.suffix.lower() != ".json":
        return False
    try:
        return adts.looks_like(json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, OSError):
        return False


def _has(*words):
    return lambda h, p: any(w in h for w in words)


# Leitores que aceitam a estrutura ou os elementos indicados pelo usuário.
ASKS = {"trajectory", "lammps", "lammps_data", "mdcrd", "inpcrd", "card", "coor", "gromos", "h5md"}

FORMATS = [
    Format("bundle", "Conjunto de arquivos do LQCViw", (bundle.SUFFIX,), lambda h, p: bundle.looks_like(h), bundle.read_saved),
    Format("adts", "Rede reacional ADTS", (".json",), _is_adts, adts.read),
    Format("adts_out", "Saída do ADTS", (".out",), lambda h, p: adts_search.looks_like_out(h), adts_search.read_out),
    Format("adts_log", "Rota ou vibrações do ADTS", (".log",), lambda h, p: adts_search.looks_like_log(h), adts_search.read_log),
    Format("adts_page", "Página de caminhos do ADTS", (".html",), lambda h, p: adts_search.looks_like_page(h), adts_search.read_page),
    Format("adts_inp", "Entrada do ADTS", (".inp",), lambda h, p: adts_search.looks_like_input(h), adts_search.read_input),
    Format("adts_xyz", "Rota do ADTS em XYZ", (".xyz",), lambda h, p: adts_search.looks_like_xyz(h), adts_search.read_xyz),
    Format("pyscf", "Resultado PySCF", (".lqcres",), lambda h, p: pyscf_result.looks_like(h), pyscf_result.read),
    Format("crest", "Saída CREST", (".out", ".log"), lambda h, p: xtb.looks_like_crest(h), xtb.read_crest),
    Format("turbomole", "Pasta do Turbomole (control, coord, basis, mos, energy, gradient)", ("control", "mos", "basis"), turbomole.looks_like, turbomole.read),
    Format("orca", "Saída ORCA", (".out", ".log"), lambda h, p: orca.looks_like(h), orca.read),
    Format("orca_hess", "Hessiana ORCA", (".hess",), _has("$orca_hessian_file"), orca.read_hess),
    Format("gaussian", "Saída Gaussian", (".log", ".out"), lambda h, p: gaussian.looks_like(h), gaussian.read),
    Format("mopac_in", "Entrada e .arc do MOPAC", (".mop", ".arc"), lambda h, p: mopac.looks_like_input(h, p), mopac.read_input),
    Format("mopac", "Saída MOPAC", (".out",), lambda h, p: mopac.looks_like(h), mopac.read_out),
    Format("mopac_aux", "Arquivo auxiliar do MOPAC", (".aux",), lambda h, p: mopac.looks_like_aux(h), mopac.read_aux),
    Format("xtb", "Saída xTB", (".out", ".log"), lambda h, p: xtb.looks_like(h), xtb.read),
    Format("molden", "Molden", (".molden", ".input", ".mold"), lambda h, p: "[molden format]" in h.lower(), wfn.read_molden),
    Format("fchk", "FCHK (Gaussian/Q-Chem)", (".fchk", ".fch"),
           lambda h, p: bool(re.search(r"^Number of atoms\s+I\s+\d+", h, re.M)), wfn.read_fchk),
    Format("gamess_dat", "Arquivo .dat do GAMESS", (".dat",), gamess_dat.looks_like, gamess_dat.read),
    Format("wfn", "WFN (AIMPAC)", (".wfn",), lambda h, p: aim.looks_like_wfn(h), aim.read_wfn),
    Format("wfx", "WFX (AIMAll)", (".wfx",), _has("<Number of Occupied Molecular Orbitals>", "<Number of Nuclei>"), aim.read_wfx),
    Format("mwfn", "MWFN (Multiwfn)", (".mwfn",), lambda h, p: aim.looks_like_mwfn(h), aim.read_mwfn),
    Format("cp2k_pdos", "PDOS do CP2K", (".pdos",), lambda h, p: programs.looks_like_cp2k_pdos(h), programs.read_cp2k_pdos),
    Format("cube", "Gaussian CUBE", (".cube", ".cub"), _is_cube, volume.read_cube),
    Format("xyz", "XYZ / extXYZ", (".xyz", ".allxyz", ".extxyz", ".trj"), _is_xyz, structures.read_xyz),
    Format("mol", "MOL / SDF", (".mol", ".sdf", ".sd"), _is_mol, structures.read_mol),
    Format("mol2", "MOL2", (".mol2",), _has("@<TRIPOS>MOLECULE"), structures.read_mol2),
    Format("lammps", "Dump LAMMPS", (".lammpstrj", ".dump"), _has("ITEM: TIMESTEP"), lammps.read),
    Format("xsf", "XSF (XCrySDen)", (".xsf",), lambda h, p: bool(re.search(r"^\s*(PRIMVEC|PRIMCOORD)\s*$", h, re.M) or re.match(r"(\s*#.*\n|\s*\n)*\s*ATOMS\s*\n", h)), structures.read_xsf),
    Format("mmcif", "mmCIF (PDBx)", (".mmcif",), lambda h, p: "_atom_site.cartn_x" in h.lower() or bool(re.search(r"^_entry\.id\s", h, re.M)), interchange.read_mmcif),
    Format("cif", "CIF", (".cif",), lambda h, p: bool(re.search(r"^data_", h, re.M)) and "_cell_length_a" in h, structures.read_cif),
    Format("pqr", "PQR", (".pqr",), lambda h, p: p.suffix.lower() == ".pqr" and bool(re.search(r"^(ATOM|HETATM)", h, re.M)), interchange.read_pqr),
    Format("pdb", "PDB", (".pdb", ".ent"), lambda h, p: bool(re.search(r"^((ATOM  |HETATM)[^:]{20,}|CRYST1|HEADER)", h, re.M)), structures.read_pdb),
    Format("vasprun", "vasprun.xml", (".xml",), _has('program" type="string">vasp', "<modeling>"), structures.read_ase("vasp-xml", "vasprun.xml", "VASP")),
    Format("outcar", "OUTCAR", ("OUTCAR",), lambda h, p: bool(re.match(r"\s*vasp\.\d", h)), structures.read_ase("vasp-out", "OUTCAR", "VASP")),
    Format("wout", "Saída do Wannier90", (".wout",), lambda h, p: p.suffix.lower() == ".wout" and "WANNIER90" in h, wannier.read),
    Format("aims", "Saída FHI-aims", (".out",), _has("Invoking FHI-aims", "Reading geometry description geometry.in", "Basic array size parameters:"), structures.read_ase("aims-output", "Saída FHI-aims", "FHI-aims")),
    Format("qe_out", "Saída Quantum ESPRESSO (pw.x)", (".out", ".pwo"), _has("Program PWSCF"), structures.read_ase("espresso-out", "Saída pw.x", "Quantum ESPRESSO")),
    Format("qe_in", "Entrada Quantum ESPRESSO", (".in", ".pwi"), lambda h, p: "&control" in h.lower() and "atomic_positions" in h.lower(),
           solid.read_qe_input),
    Format("cp2k", "Saída CP2K", (".out", ".log"), _has("CP2K| version string", "CP2K|"), periodic.read_cp2k),
    Format("cp2k_in", "Entrada CP2K", (".inp",), lambda h, p: programs.looks_like_cp2k_input(h), programs.read_cp2k_input),
    Format("abinit", "Saída ABINIT", (".abo",), lambda h, p: programs.looks_like_abinit(h), programs.read_abinit),
    Format("abinit_in", "Entrada ABINIT", (".abi",), programs.looks_like_abinit_input, programs.read_abinit_input),
    Format("elk_in", "Entrada Elk", ("elk.in", "GEOMETRY.OUT"), lambda h, p: p.name in ("elk.in", "GEOMETRY.OUT") and "avec" in h and "atoms" in h, programs.read_elk_input),
    Format("abinit_eig", "Autovalores do ABINIT", ("*_EIG",), lambda h, p: programs.looks_like_abinit_eig(h) and not programs.looks_like_abinit(h), programs.read_abinit_eig),
    Format("dftb", "detailed.out do DFTB+", ("detailed.out",), lambda h, p: programs.looks_like_dftb(h), programs.read_dftb),
    Format("elk", "Bandas e DOS do Elk", ("BAND.OUT", "TDOS.OUT"), programs.looks_like_elk, programs.read_elk),
    Format("nwchem_in", "Entrada NWChem", (".nw", ".nwi"), programs.looks_like_nwchem_input, programs.read_nwchem_input),
    Format("inputs", "Entradas de GAMESS, Q-Chem, Psi4, Molpro, OpenMolcas, Jaguar, ADF, DALTON, CFOUR e GAMESS-UK", (".inp", ".in", ".com", ".adfin", ".dal"), inputs.looks_like, inputs.read),
    Format("coord", "Turbomole/xTB coord", (), lambda h, p: h.lstrip().startswith("$coord"), structures.read_coord),
    Format("orca_inp", "Entrada ORCA", (".inp",), lambda h, p: bool(re.search(r"^\s*\*\s*(xyz(file)?|int|internal|gzmt)\s", h, re.M | re.I)), structures.read_orca_input),
    Format("gjf", "Entrada Gaussian", (".gjf", ".com"), lambda h, p: bool(re.search(r"^#", h, re.M)) and p.suffix.lower() in (".gjf", ".com") or bool(re.match(r"(\s*%.*\n)*#[^\n]*/[^\n]*\n(#?[^\n]+\n)*\s*\n([^\n]+\n)+\s*\n\s*-?\d+[ ,]+\d+\s*\n\s*[A-Za-z]", h)), gaussian.read_input),
    Format("chgcar", "CHGCAR / PARCHG / ELFCAR / LOCPOT (VASP)", ("CHGCAR", "PARCHG", "ELFCAR", "LOCPOT"), lambda h, p: _is_poscar(h, p) and periodic.looks_like_chgcar(h, p), periodic.read_chgcar),
    Format("poscar", "POSCAR / CONTCAR / XDATCAR", ("POSCAR", "CONTCAR", "XDATCAR", ".vasp"), _is_poscar, structures.read_poscar),
    Format("lobster_doscar", "DOSCAR do LOBSTER", (".lobster",), lobster.looks_like_doscar, lobster.read_doscar),
    Format("lobster", "COHP, COOP e COBI do LOBSTER", (".lobster",), lambda h, p: lobster.looks_like(h), lobster.read_curves),
    Format("lobster_list", "ICOHPLIST, ICOOPLIST e ICOBILIST do LOBSTER", (".lobster",), lambda h, p: lobster.looks_like_list(h), lobster.read_list),
    Format("doscar", "DOSCAR (VASP)", ("DOSCAR",), lambda h, p: solid.looks_like_doscar(h), solid.read_doscar),
    Format("eigenval", "EIGENVAL (VASP)", ("EIGENVAL",), lambda h, p: solid.looks_like_eigenval(h), solid.read_eigenval),
    Format("siesta", "Saída SIESTA", (".out",), lambda h, p: siesta.looks_like_out(h), siesta.read_out),
    Format("siesta_in", "Entrada SIESTA", (".fdf",), siesta.looks_like_fdf, siesta.read_fdf),
    Format("siesta_xv", "Geometria do SIESTA", (".XV",), siesta.looks_like_xv, siesta.read_xv),
    Format("siesta_bands", "Bandas do SIESTA", (".bands",), siesta.looks_like_bands, siesta.read_bands),
    Format("siesta_eig", "Autovalores do SIESTA", (".EIG",), siesta.looks_like_eig, siesta.read_eig),
    Format("siesta_pdos", "PDOS do SIESTA", (".PDOS",), siesta.looks_like_pdos, siesta.read_pdos),
    Format("siesta_dos", "DOS do SIESTA", (".DOS",), siesta.looks_like_dos, siesta.read_dos),
    Format("qe_bands", "Bandas do bands.x (Quantum ESPRESSO)", (".bands",), lambda h, p: solid.looks_like_qe_bands(h), solid.read_qe_bands),
    Format("qe_dos", "DOS do dos.x e do projwfc.x (Quantum ESPRESSO)", (".dos", ".pdos_tot", "*.pdos_atm*"), lambda h, p: solid.looks_like_qe_dos(h), solid.read_qe_dos),
    Format("qe_dyn", "Matriz dinâmica do ph.x (Quantum ESPRESSO)", (".dyn",), lambda h, p: solid.looks_like_qe_dyn(h), solid.read_qe_dyn),
    Format("qe_modes", "Modos do matdyn.x e do dynmat.x", (".modes",), lambda h, p: solid.looks_like_qe_modes(h), solid.read_qe_modes),
    Format("phonopy", "Fônons do phonopy", (".yaml",), lambda h, p: solid.looks_like_phonopy(h), solid.read_phonopy),
    Format("cjson", "Chemical JSON", (".cjson",), lambda h, p: interchange.json_kind(h, p) == "cjson", interchange.read_cjson),
    Format("orca_json", "JSON do ORCA (orca_2json)", (".json",), lambda h, p: orca_json.looks_like(h), orca_json.read),
    Format("qcschema", "QCSchema (MolSSI)", (".json",), lambda h, p: interchange.json_kind(h, p) == "qcschema", interchange.read_qcschema),
    Format("cml", "CML", (".cml",), lambda h, p: "<molpro" not in h[:3000] and "<molecule" in h and ("<atomArray" in h or "cml" in h[:2000].lower()), interchange.read_cml),
    Format("cdxml", "CDXML (ChemDraw)", (".cdxml",), _has("<CDXML"), interchange.read_cdxml),
    Format("gradient", "Turbomole gradient", ("gradient",), lambda h, p: h.lstrip().startswith("$grad"), interchange.read_gradient),
    Format("lammps_data", "Dados do LAMMPS", (".data", ".lmp", ".lammps"), lambda h, p: bool(re.search(r"^\s*\d+\s+atoms\s*$", h, re.M) and re.search(r"xlo\s+xhi", h)), interchange.read_lammps_data),
    Format("tinker", "Tinker XYZ", (".txyz", ".arc"), lambda h, p: interchange.looks_like_tinker(h, p), interchange.read_tinker),
    Format("smiles", "SMILES e InChI", (".smi", ".smiles", ".inchi"), lambda h, p: interchange.looks_like_smiles(h, p), interchange.read_smiles),
    Format("inpcrd", "Coordenadas do Amber", (".inpcrd", ".rst7", ".restrt"), dynamics.looks_like_inpcrd, dynamics.read_inpcrd),
    Format("mdcrd", "Trajetória do Amber (mdcrd)", (".mdcrd", ".trj", ".crd"), dynamics.looks_like_mdcrd, dynamics.read_mdcrd),
    Format("card", "Coordenadas do CHARMM", (".crd", ".cor"), dynamics.looks_like_card, dynamics.read_card),
    Format("gromos", "Trajetória do GROMOS", (".trc", ".cnf", ".g96"), dynamics.looks_like_gromos, dynamics.read_gromos),
    Format("gro", "GRO (GROMACS)", (".gro",), lambda h, p: p.suffix.lower() == ".gro", structures.read_gro),
    Format("dlpoly", "CONFIG e HISTORY do DL_POLY", ("CONFIG", "REVCON", "HISTORY"), dynamics.looks_like_dlpoly, dynamics.read_dlpoly),
]


def detect(path):
    path = Path(path)
    with open(path, "rb") as st:
        head = st.read(65536)
    kind = trajectory.looks_like(head)
    if kind:
        return Format("trajectory", f"Trajetória {kind}", tuple(trajectory.KINDS), None, lambda p, ctx, top=None: trajectory.read(p, ctx, kind, top))
    if head[:8] == b"- of Ulm":
        return Format("ase_traj", "Trajetória do ASE", (".traj",), None, structures.read_ase("traj", "Trajetória do ASE", "ASE"))
    if head[:15] == b"SQLite format 3":
        if dynamics.is_dms(path):
            return Format("dms", "DMS (Desmond)", (".dms",), None, dynamics.read_dms)
        return Format("ase_db", "Banco de dados do ASE", (".db",), None, structures.read_ase("db", "Banco de dados do ASE", "ASE"))
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        kind = dynamics.is_dynamics_hdf5(path)
        if kind:
            return Format(kind, "H5MD" if kind == "h5md" else "Trajetória do MDTraj", (".h5md", ".h5"), None, dynamics.read_h5md if kind == "h5md" else dynamics.read_mdtraj)
        return Format("pyscf_chk", "chkfile do PySCF", (".chk", ".h5"), None, interchange.read_pyscf_chk)
    if head[:4] == b"PK\x03\x04" and (path.suffix.lower() in (".adts", ".zip") or adts_search.container(path)):
        return Format("adts_zip", "Busca do ADTS", (".adts", ".zip"), None, adts_search.read)
    if head[:3] == b"CDF":
        return Format("abinit_nc", "NetCDF do ABINIT", (".nc",), None, abinit.read_netcdf)
    if b"VERSION" in head[:40] and path.suffix.lower() == ".tpr":
        return Format("tpr", "Entrada do GROMACS (TPR)", (".tpr",), None, dynamics.read_chemfiles("TPR", "TPR do GROMACS", "GROMACS"))
    if path.suffix.lower() == ".mmtf":
        return Format("mmtf", "MMTF", (".mmtf",), None, dynamics.read_chemfiles("MMTF", "MMTF", ""))
    if dynamics.looks_like_coor(head, path):
        return Format("coor", "Coordenadas do NAMD", (".coor",), None, dynamics.read_coor)
    if path.suffix.lower() == ".edr":
        raise ReadError("as energias do GROMACS (.edr) são binárias. Extraia as que quer ver com “gmx energy -f arquivo.edr -o energia.xvg” e abra o XVG, que vira gráfico")
    if b"\0" in head[:4096] and head[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        from .convert import refusal
        raise refusal(path)
    text = head.decode("utf-16" if head[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="replace")
    if "%FLAG POINTERS" in text or text.startswith("PSF") and "!N" in text:
        raise ReadError("este arquivo é uma topologia, sem coordenadas. Abra a trajetória ou a estrutura correspondente; o LQCViw usa a topologia para os elementos.")
    if re.search(r"class\s+gridpositions\s+counts", text):
        raise ReadError("uma grade OpenDX não guarda átomos. Abra a estrutura e importe a grade no painel Superfícies")
    for f in FORMATS:
        if f.detect(text, path):
            return f
    return None


_PACKED = {".gz": "gzip", ".bz2": "bz2", ".xz": "lzma"}


def unpacked(path):
    """Conteúdo de um arquivo de texto, descompactado em memória quando preciso."""
    import importlib
    path = Path(path)
    if path.suffix.lower() not in _PACKED:
        return path.read_bytes()
    with importlib.import_module(_PACKED[path.suffix.lower()]).open(path, "rb") as st:
        return st.read(MAX_TEXT)


def _beside(path, inner):
    """Deixa os vizinhos do arquivo compactado à vista da leitura: DOSCAR, COHPCAR e outros tiram a geometria de um deles."""
    if inner.suffix.lower() == ".lqcres":
        return
    for k, p in enumerate(path.parent.iterdir()):
        q = inner.with_name(p.name)
        if k >= 1000:
            break
        if p.is_file() and p != path and not q.exists():
            try:
                q.symlink_to(p.resolve())
            except OSError:         # sistema de arquivos ou Windows sem permissão para atalhos: copia os pequenos
                if p.stat().st_size <= 1 << 25:
                    shutil.copyfile(p, q)


def _unpacked(path, progress, cancelled, topology=None):
    """Abre um arquivo compactado sem gravar nada ao lado do original."""
    import importlib
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="lqcviw-", ignore_cleanup_errors=True) as d:
        inner = Path(d) / path.stem
        size = 0
        try:
            with importlib.import_module(_PACKED[path.suffix.lower()]).open(path, "rb") as a, open(inner, "wb") as b:
                while chunk := a.read(1 << 22):
                    size += len(chunk)
                    if size > MAX_TEXT:
                        raise ReadError("conteúdo compactado grande demais")
                    b.write(chunk)
                    if cancelled is not None and cancelled():
                        raise Cancelled("leitura cancelada")
        except (OSError, EOFError) as exc:
            raise ReadError(f"arquivo compactado corrompido: {exc}") from exc
        except Exception as exc:
            if isinstance(exc, (Cancelled, ReadError)):
                raise
            raise ReadError(f"arquivo compactado corrompido: {exc}") from exc
        _beside(path, inner)
        doc = load(inner, progress, cancelled, topology)
    doc.path, doc.name = path, display_name(path)
    return doc


_SIDE = {n: "Abra a saída do xTB (.out), que traz os mesmos dados junto com a estrutura" for n in ("charges", "wbo")} | {
    n: "Abra o g98.out, com os modos normais, ou a saída do xTB (.out)" for n in ("hessian", "vibspectrum")}


def adts_result(folder):
    """O resultado mais completo de uma busca do ADTS em uma pasta: o .adts, a saída ou a página de caminhos. None quando não há, ou há mais de uma busca."""
    files = [p for p in sorted(Path(folder).iterdir()) if p.is_file()]
    tests = ((".adts", lambda p: adts_search.container(p) == "adts"), (".out", lambda p: adts_search.looks_like_out(_head(p))), (".html", lambda p: adts_search.looks_like_page(_head(p))))
    for ext, test in tests:
        found = [p for p in files if p.suffix.lower() == ext and test(p)]
        if found:
            return found[0] if len(found) == 1 else None
    return None


def _head(path):
    with open(path, "rb") as st:
        return st.read(65536).decode("utf-8", "replace")


def load(path, progress=None, cancelled=None, topology=None) -> Document:
    """Abre um arquivo. Lança ``ReadError`` com mensagem para o usuário, ou ``Cancelled``.

    ``topology`` é a estrutura que dá os elementos a uma trajetória binária, ou os elementos de cada tipo do LAMMPS (``lammps.pack``);
    sem ela, procura-se na mesma pasta.
    """
    path = Path(path)
    ctx = Progress(progress, cancelled)
    if path.is_dir():
        for name in ("network/network.json", "results/network/network.json", "control"):
            if (path / name).is_file():
                path = path / name
                break
        else:
            found = adts_result(path)
            if found is None:
                raise ReadError("a pasta não contém resultados do ADTS (um .adts, um .out do ADTS ou network/network.json) nem um cálculo do Turbomole (control)")
            path = found
    if not path.is_file():
        raise ReadError(f"arquivo inexistente: {path}")
    if path.stat().st_size == 0:
        raise ReadError("o arquivo está vazio")
    if path.suffix.lower() in _PACKED:
        return _unpacked(path, progress, cancelled, topology)
    fmt = detect(path)
    own = path.with_name("resultado.lqcres")
    if fmt is None and path.name == "calc.out" and own.is_file():      # texto de um cálculo do LQCViw: o resultado está ao lado
        path, fmt = own, detect(own)
    reader = fmt.reader if fmt else generic.read
    try:
        doc = reader(path, ctx, topology) if fmt and fmt.key in ASKS else reader(path, ctx)
    except (Cancelled, ReadError):
        raise
    except MemoryError as exc:
        raise ReadError("memória insuficiente para abrir este arquivo") from exc
    except Exception as exc:
        if fmt is None:
            try:
                return interchange.read_by_ase(path, ctx)
            except Cancelled:
                raise
            except Exception:       # o motivo útil é o primeiro
                log.info("O ASE também não abriu %s", path)
            if path.name in _SIDE:
                raise ReadError(f"o arquivo {path.name} é auxiliar e não traz a geometria. {_SIDE[path.name]}") from exc
            raise ReadError("formato não reconhecido. A lista de programas e extensões está em Ajuda, Formatos de arquivo") from exc
        title = fmt.title
        raise ReadError(f"{title}: {exc}" if str(exc) else f"{title}: arquivo corrompido ({type(exc).__name__})") from exc
    if not doc.calculations or not any(c.frames or c.path or c.modes for c in doc.calculations):
        why = next((w for c in doc.calculations for w in c.warnings), "")
        raise ReadError("o arquivo foi reconhecido, mas não contém estrutura nem resultados legíveis" + (f". {why}" if why else ""))
    if doc.bundle is not None:          # cada arquivo dele já passou por aqui
        return doc
    for a, b in zip(doc.calculations, doc.calculations[1:]):        # frequências feitas em uma etapa seguinte à otimização
        if b.sought is None and b.modes is not None and b.path is None:
            b.sought = a.sought
    companion.attach(doc, path, fmt.key if fmt else None, load)
    if fmt and fmt.key in ("orca", "gaussian", "xtb", "crest") and path.stat().st_size < 20_000_000:
        try:
            report.attach(doc)
        except Exception:       # leitura complementar: nunca impede a abertura do arquivo
            log.exception("Relatório complementar de %s", path)
            doc.report = report.Report()
            doc.warnings.append("O diagnóstico complementar deste arquivo não pôde ser montado.")
    return doc


def file_filter():
    ext = sorted({e for f in FORMATS for e in f.extensions} | set(trajectory.KINDS))
    ext += [".adts", ".zip", ".gz", ".bz2", ".xz", ".gbw", ".db", ".traj", ".gen", ".cell", ".castep", ".res", ".XV", ".xsd", ".cfg", ".bxsf"]
    pats = " ".join(f"*{e}" if e.startswith(".") else e for e in ext)
    return f"Arquivos químicos ({pats});;Todos os arquivos (*)"
