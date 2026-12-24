"""Formatos de troca e de outros programas: cada arquivo é escrito por um programa independente e lido de volta, com comparação numérica."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.model import ReadError
from lqcviw.io import aim
from lqcviw.io.registry import load

BOHR = 0.529177210903


def last(p):
    return load(p).calculations[-1]


def density(w, p):
    a = w.ao(p)
    return np.einsum("pi,ij,pj->p", a, w.dm(), a)


@pytest.fixture
def water(tmp_path):
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    def make(basis="cc-pvdz", charge=0, spin=0, cart=False):
        m = gto.M(atom="O 0 0 0; H .96 0 0; H -.24 .93 0", basis=basis, charge=charge, spin=spin, cart=cart, verbose=0)
        mf = (scf.UHF if spin else scf.RHF)(m)
        mf.chkfile = str(tmp_path / f"agua{spin}{cart}.chk")
        mf.kernel()
        p = np.random.default_rng(1).uniform(-3, 3, (100, 3))
        a, d = m.eval_gto("GTOval", p), mf.make_rdm1()
        return mf, p, np.einsum("pi,ij,pj->p", a, d[0] + d[1] if spin else d, a)
    return make


@pytest.mark.parametrize("basis, charge, spin, cart", [("cc-pvtz", 0, 0, False), ("cc-pvqz", 1, 1, False), ("6-31g*", 0, 0, True)])
def test_funcoes_de_onda_em_primitivas(water, tmp_path, basis, charge, spin, cart):
    """chk e WFN do PySCF, e WFX e Molden gravados pelo LQCViw: a mesma densidade em 100 pontos."""
    mf, p, ref = water(basis, charge, spin, cart)
    c = last(mf.chkfile)
    assert np.allclose(density(c.wavefunction, p), ref, atol=1e-9) and np.isclose(c.energy, mf.e_tot) and (c.charge, c.multiplicity) == (charge, spin + 1)
    (tmp_path / "a.wfx").write_text(aim.wfx(c.wavefunction, energy=mf.e_tot))
    (tmp_path / "a.molden").write_text(aim.molden(c.wavefunction))
    for n in ("a.wfx", "a.molden"):
        w = last(tmp_path / n)
        assert np.allclose(density(w.wavefunction, p), ref, atol=1e-9) and w.charge == charge
    x = last(tmp_path / "a.wfx")
    assert x.multiplicity == spin + 1 and np.isclose(x.energy, mf.e_tot) and x.wavefunction.unrestricted == bool(spin)
    if not spin and not cart:
        from pyscf.tools import wfn_format
        o = mf.mo_occ > 0
        with open(tmp_path / "a.wfn", "w") as f:
            wfn_format.write_mo(f, mf.mol, mf.mo_coeff[:, o], mf.mo_energy[o], mf.mo_occ[o])
        assert np.allclose(density(last(tmp_path / "a.wfn").wavefunction, p), ref, atol=1e-6)


def test_wfn_truncado_e_recusado(water, tmp_path):
    mf, *_ = water()
    t = aim.wfx(last(mf.chkfile).wavefunction)
    (tmp_path / "x.wfx").write_text(t[:len(t) // 2])
    with pytest.raises(ReadError):
        load(tmp_path / "x.wfx")


def test_mwfn(water, tmp_path):
    """Arquivo montado segundo a descrição do formato: a ortonormalidade confere a ordem das funções."""
    from lqcviw.io.wfn import cart_order, pure_order
    mf, p, ref = water("cc-pvtz")
    w = last(mf.chkfile).wavefunction
    f = lambda v, n=5: "\n".join(" ".join(f"{x:.12E}" for x in v[k:k + n]) for k in range(0, len(v), n))
    out = ["Wfntype= 0", "Charge= 0.000000", "Naelec= 5", "Nbelec= 5", f"E_tot= {mf.e_tot:.8f}", "Ncenter= 3", "$Centers"]
    out += [f"{k + 1} {s} {z} {float(z)} " + " ".join(f"{v:.10f}" for v in x * BOHR) for k, (s, z, x) in enumerate(zip("OHH", (8, 1, 1), w.coords))]
    out += [f"Nbasis= {w.nbf}", f"Nshell= {len(w.shells)}", f"Nprimshell= {sum(len(s.exps) for s in w.shells)}", "$Shell types", " ".join(str(-s.l if s.l > 1 else s.l) for s in w.shells),
            "$Shell centers", " ".join(str(s.atom + 1) for s in w.shells), "$Shell contraction degrees", " ".join(str(len(s.exps)) for s in w.shells),
            "$Primitive exponents", f(np.concatenate([s.exps for s in w.shells])), "$Contraction coefficients", f(np.concatenate([s.coefs for s in w.shells]))]
    pick = np.concatenate([o + np.array(pure_order(s.l) if s.pure else cart_order(s.l, "fchk")) for s, o in zip(w.shells, w.offsets)])
    for k in range(w.nbf):
        out += [f"Index= {k + 1:5d}", "Type= 0", f"Energy= {w.energies[0][k]:.10E}", f"Occ= {w.occ[0][k]:.6f}", "Sym= ?", "$Coeff", f(w.coefs[0][k, pick]), ""]
    (tmp_path / "a.mwfn").write_text("\n".join(out))
    c = last(tmp_path / "a.mwfn")
    assert np.allclose(density(c.wavefunction, p), ref, atol=1e-8) and np.isclose(c.energy, mf.e_tot, atol=1e-7)


CIF = """data_TESTE
_struct.title 'Dipeptídeo de teste'
_cell.length_a 20.0
_cell.length_b 21.0
_cell.length_c 22.0
_cell.angle_alpha 90
_cell.angle_beta 95
_cell.angle_gamma 90
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_auth_asym_id
_struct_conf.beg_auth_seq_id
_struct_conf.end_auth_asym_id
_struct_conf.end_auth_seq_id
HELX_P H1 A 1 A 2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . GLY A 1 ? 1.000 2.000 3.000 1 A 1
ATOM 2 C CA A GLY A 1 ? 2.400 2.000 3.000 1 A 1
ATOM 3 C CA B GLY A 1 ? 2.500 2.100 3.000 1 A 1
HETATM 4 ZN ZN . ZN B . ? 6.000 2.000 3.000 201 A 1
ATOM 1 N N . GLY A 1 ? 1.100 2.000 3.000 1 A 2
ATOM 2 C CA A GLY A 1 ? 2.500 2.000 3.000 1 A 2
HETATM 4 ZN "ZN" . ZN B . ? 6.100 2.000 3.000 201 A 2
#
"""


def test_mmcif(tmp_path):
    (tmp_path / "a.cif").write_text(CIF, encoding="utf-8")
    d = load(tmp_path / "a.cif")
    f = d.calculations[0].frames
    assert d.format == "mmCIF" and len(f) == 2 and f[0].symbols == ["N", "C", "Zn"] and np.allclose(f[1].coords[2], [6.1, 2, 3])
    assert f[0].info["resíduos"][2] == ("ZN", "ZN", "A", "201", True) and f[0].info["secundária"] == [("H", "A", "1", "2")] and "altLoc" in d.warnings[0]


def test_moleculas_sem_coordenadas(tmp_path):
    (tmp_path / "a.smi").write_text("smiles nome\nCCO etanol\nc1ccccc1 benzeno\nisto_nao_e\n[NH4+] amônio\n", encoding="utf-8")
    d = load(tmp_path / "a.smi")
    assert [c.title for c in d.calculations] == ["etanol", "benzeno", "amônio"] and [c.frames[0].formula for c in d.calculations][:2] == ["C2H6O", "C6H6"]
    assert d.calculations[2].charge == 1 and "gerada" in d.warnings[0] and "1 entrada" in d.warnings[0]
    (tmp_path / "a.inchi").write_text("InChI=1S/CH4/h1H4")
    assert last(tmp_path / "a.inchi").frames[0].formula == "CH4"
    (tmp_path / "a.cdxml").write_text('<?xml version="1.0"?><CDXML><page id="1"><fragment id="2"><n id="3" p="0 0"/><n id="4" p="20 10"/><n id="5" p="40 0" Element="8" NumHydrogens="1"/>'
                                      '<b id="6" B="3" E="4"/><b id="7" B="4" E="5"/></fragment></page></CDXML>')
    assert last(tmp_path / "a.cdxml").frames[0].formula == "C2H6O"


def test_json_e_cml(tmp_path):
    x = [0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0]
    (tmp_path / "a.cjson").write_text(json.dumps({"chemicalJson": 1, "name": "água", "atoms": {"elements": {"number": [8, 1, 1]}, "coords": {"3d": x}}, "bonds": {"connections": {"index": [0, 1, 0, 2]}, "order": [1, 1]},
                                                  "properties": {"totalCharge": 0, "totalSpinMultiplicity": 1}, "vibrations": {"frequencies": [1600.0], "intensities": [70.0], "eigenVectors": [x]}}))
    c = last(tmp_path / "a.cjson")
    assert np.allclose(c.frames[0].coords.ravel(), x) and len(c.frames[0].bonds) == 2 and c.modes.ir[0] == 70 and c.multiplicity == 1
    mol = {"schema_name": "qcschema_molecule", "symbols": ["O", "H", "H"], "geometry": (np.array(x) / BOHR).tolist(), "molecular_charge": 0, "molecular_multiplicity": 1}
    step = {"molecule": mol, "properties": {"return_energy": -76.0}}
    (tmp_path / "a.json").write_text(json.dumps({"schema_name": "qcschema_output", "molecule": mol, "driver": "hessian", "model": {"method": "hf", "basis": "sto-3g"}, "return_result": np.eye(9).ravel().tolist(),
                                                 "properties": {"return_energy": -76.0}, "provenance": {"creator": "Psi4"}, "success": True}))
    d = load(tmp_path / "a.json")
    c = d.calculations[0]
    assert d.program == "Psi4" and c.energy == -76 and np.allclose(c.frames[0].coords.ravel(), x) and c.modes is not None and c.level == "hf/sto-3g"
    (tmp_path / "b.json").write_text(json.dumps({"schema_name": "qcschema_optimization_output", "final_molecule": mol, "trajectory": [step, step], "energies": [-75.0, -76.0], "success": True}))
    assert last(tmp_path / "b.json").path.kind == "opt"
    (tmp_path / "a.cml").write_text('<molecule xmlns="http://www.xml-cml.org/schema"><atomArray><atom id="a1" elementType="C" x3="0" y3="0" z3="0"/><atom id="a2" elementType="O" x3="1.2" y3="0" z3="0"/></atomArray>'
                                    '<bondArray><bond atomRefs2="a1 a2" order="2"/></bondArray></molecule>')
    c = last(tmp_path / "a.cml")
    assert c.frames[0].formula == "CO" and c.frames[0].bonds[0].order == 2


@pytest.mark.parametrize("fmt, name", [("traj", "a.traj"), ("db", "a.db"), ("json", "a.json"), ("aims", "geometry.in"), ("castep-cell", "a.cell"), ("gen", "a.gen"), ("struct", "a.struct"), ("res", "a.res"),
                                       ("abinit-in", "a.abi"), ("lammps-data", "a.data"), ("crystal", "fort.34"), ("magres", "a.magres"), ("xsd", "a.xsd"), ("gromos", "a.g96"), ("rmc6f", "a.rmc6f"), ("eon", "a.con"), ("dlp4", "CONFIG"),
                                       ("nwchem-in", "a.nwi"), ("cfg", "a.cfg"), ("sys", "a.sys"), ("onetep-in", "a.dat")])
def test_formatos_escritos_pelo_ase(tmp_path, fmt, name):
    build = pytest.importorskip("ase.build")
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    a = build.bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    if fmt == "traj":
        a.calc = SinglePointCalculator(a, energy=-27.211386, forces=np.full((8, 3), 0.1))
    kw = {"masses": True} if fmt == "lammps-data" else {}
    try:
        write(tmp_path / name, a, format=fmt, **kw)
    except (ValueError, NotImplementedError, KeyError, TypeError, AttributeError) as exc:
        pytest.skip(f"o ASE não grava este formato para o NaCl: {exc}")
    c = last(tmp_path / name)
    f = c.frames[-1]
    assert sorted(f.numbers.tolist()) == [11] * 4 + [17] * 4
    d = lambda x: np.sort(np.linalg.norm(x[:, None] - x, axis=-1).ravel())
    if fmt not in ("struct",):
        assert np.allclose(d(f.coords), d(a.positions), atol=1e-2)
    if fmt == "traj":
        assert np.isclose(c.energy, -1, atol=1e-6) and np.allclose(f.gradient, -0.1 / 27.211386 * BOHR, rtol=1e-6)


def test_tinker_lammps_pqr_e_turbomole(tmp_path):
    (tmp_path / "a.txyz").write_text("  3  water\n 1  O  0.0 0.0 0.0  63 2 3\n 2  H  0.96 0.0 0.0  64 1\n 3  H  -0.24 0.93 0.0  64 1\n")
    c = last(tmp_path / "a.txyz")
    assert c.frames[0].formula == "H2O" and len(c.frames[0].bonds) == 2
    (tmp_path / "w.data").write_text("LAMMPS\n\n3 atoms\n2 bonds\n2 atom types\n\n1.0 11.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\nMasses\n\n1 15.9994\n2 1.008\n\nAtoms # full\n\n1 1 1 -0.8 1.0 0.0 0.0\n3 1 2 0.4 0.76 0.93 0.0\n2 1 2 0.4 1.96 0.0 0.0\n\n"
                                     "Bonds\n\n1 1 1 2\n2 1 1 3\n")
    c = last(tmp_path / "w.data")
    f = c.frames[0]
    assert f.symbols == ["O", "H", "H"] and np.allclose(f.coords[1], [0.96, 0, 0]) and np.allclose(c.charges["LAMMPS"].value, [-0.8, 0.4, 0.4]) and len(f.bonds) == 2 and np.allclose(np.diag(f.cell), 10)
    (tmp_path / "a.pqr").write_text("ATOM 1 N ALA 1 0.0 0.0 0.0 -0.3 1.8\nATOM 2 CA ALA 1 1.45 0.0 0.0 0.1 1.9\nATOM 3 HN1 ALA 1 -0.5 0.8 0.0 0.2 1.0\n")
    c = last(tmp_path / "a.pqr")
    assert c.frames[0].symbols == ["N", "C", "H"] and np.allclose(c.charges["PQR"].value, [-0.3, 0.1, 0.2])
    row = "  0.00000000000000      0.00000000000000      0.00000000000000      o\n  1.81413723000000      0.00000000000000      0.00000000000000      h\n"
    (tmp_path / "gradient").write_text("$grad          cartesian gradients\n" + "".join(f"  cycle =      {k}    SCF energy =      {e}   |dE/dxyz| =  0.1\n{row}  0.10000000D-01  0.0D+00  0.0D+00\n -0.10000000D-01  0.0D+00  0.0D+00\n" for k, e in ((1, -75.5), (2, -75.6))) + "$end\n")
    c = last(tmp_path / "gradient")
    assert len(c.path.frames) == 2 and c.energy == -75.6 and np.allclose(c.frames[0].coords[1, 0], 0.96) and np.isclose(c.frames[1].gradient[0, 0], 0.01)


# Cálculos pequenos feitos com cada programa (exemplos/programas) ---------------------------------------------------------

PROG = Path(__file__).parents[1] / "exemplos" / "programas"


def test_quantum_espresso_bandas_dos_e_fonons():
    d = PROG / "quantum_espresso"
    a, b = last(d / "si.bands.out"), last(d / "si.bands.dat")
    assert a.bands.is_path and np.allclose(a.bands.energies, b.bands.energies, atol=2e-3) and np.allclose(a.bands.k, b.bands.k, atol=2e-3)
    assert [n for _, n in a.bands.ticks] == ["L", "Γ", "X", "U|K"]
    c = last(d / "si.pdos_tot")
    s = sum(c.dos.partial.values())
    e, f = c.dos.energies, c.dos.fermi
    assert np.isclose(f, 6.4834) and set(c.dos.partial) == {(0, "s"), (0, "p"), (1, "s"), (1, "p")} and np.isclose(np.trapezoid(np.where(e < f + 0.1, c.dos.total[0], 0), e), 8, atol=0.15)
    assert np.isclose(np.trapezoid(s[0], e), sum(np.trapezoid(v[0], e) for v in c.dos.partial.values()))
    fe = last(PROG / "quantum_espresso_ferro" / "fe.pdos_tot").dos
    assert fe.total.shape[0] == 2 and {k[1] for k in fe.partial} == {"s", "d"}
    dyn, out = last(d / "si.dynG"), last(d / "dynmat.out")
    assert np.allclose(dyn.modes.freqs, out.modes.freqs, atol=1e-3) and np.isclose(dyn.value("Constante dielétrica ε∞ (média)"), 13.8485, atol=1e-3)
    assert np.allclose(dyn.modes.ir[:3] / 42.2561, 0.0093, atol=1e-4) and np.allclose(dyn.modes.ir[3:], 0, atol=1e-3)     # coluna IR do dynmat.x, em (D/Å)²/u
    p, q = last(d / "si.scf.in").frames[0], last(d / "si.scf.out").frames[0]
    assert np.allclose(p.cell, q.cell, atol=1e-4) and np.allclose(p.coords[1] - q.coords[1], np.round((p.coords[1] - q.coords[1]) @ np.linalg.inv(q.cell)) @ q.cell, atol=1e-4)
    assert np.isclose(last(d / "si.rho.xsf").volume.integral(), 8, atol=1e-3)


def test_celulas_do_quantum_espresso():
    from lqcviw.io.solid import ibrav_cell
    vol = {1: 1, 2: 1 / 4, 3: 1 / 2, -3: 1 / 2, 6: 1.5, 7: 0.75, 8: 1.8, 9: 0.9, -9: 0.9, 91: 0.9, 10: 0.45, 11: 0.9}
    for k, v in vol.items():
        assert np.isclose(abs(np.linalg.det(ibrav_cell(k, [2.0, 1.2, 1.5]))) / 8, v), k
    for k in (5, -5):
        c = ibrav_cell(k, [2.0, 0, 0, 0.3])
        n = np.linalg.norm(c, axis=1)
        assert np.allclose(n, 2) and np.allclose([c[0] @ c[1] / 4, c[0] @ c[2] / 4, c[1] @ c[2] / 4], 0.3)
    with pytest.raises(ReadError):
        ibrav_cell(15, [1.0])


def test_phonopy():
    c = last(PROG / "phonopy" / "band.yaml.gz")
    assert c.bands.unit == "cm⁻¹" and [n for _, n in c.bands.ticks] == ["Γ", "X", "M", "Γ", "Z|R", "A"] and np.allclose(c.modes.freqs[3:], np.array([3.99906609, 3.99906609, 5.09279602]) * 33.35641, atol=1e-3)
    v = c.modes.vectors[0]
    assert np.allclose(v[0], v[1], atol=1e-4)                           # modo acústico: os dois átomos juntos, apesar das massas
    assert not last(PROG / "phonopy" / "mesh.yaml").bands.is_path


def test_mopac():
    d = PROG / "mopac"
    a, o = last(d / "agua.aux"), last(d / "agua.out")
    assert np.allclose(a.modes.freqs, [1414.35, 2801.11, 2855.26]) and np.allclose(a.modes.freqs, o.modes.freqs, atol=0.06)
    assert all(abs(abs((p * q).sum()) - 1) < 1e-3 for p, q in zip(a.modes.vectors, o.modes.vectors)) and np.isclose(o.modes.reduced_mass[0], 0.5445)
    w = a.wavefunction
    assert w.orthonormality() < 1e-3 and np.isclose(np.trace(w.dm() @ w.overlap()), 8, atol=1e-2)
    f, g = last(d / "formal.aux"), last(d / "formal.out")
    assert len(f.path.frames) == 6 and np.isclose(f.value("Calor de formação"), -20.6981) and np.isclose(g.value("Calor de formação"), -20.69805) and np.allclose(f.frames[-1].coords, g.frames[-1].coords, atol=1e-3)
    assert np.allclose(g.charges["Coulson (NDDO)"].value, [0.236571, -0.422498, 0.092963, 0.092963]) and np.allclose(g.charges["Mulliken"].value[0], 0.176143)
    assert np.allclose(g.orbitals.alpha[5] * 27.2114, -10.204, atol=1e-3) and g.orbitals.occ_alpha.sum() == 12
    u = last(d / "cation_uhf.aux")
    assert (u.charge, u.multiplicity, u.wavefunction.unrestricted) == (1, 2, True)
    assert last(d / "formal.arc").frames[0].formula == "CH2O" and last(d / "agua.mop").method == "PM7"


def test_mopac_coordenadas_internas(tmp_path):
    (tmp_path / "a.mop").write_text("PM7 CHARGE=0\nmetanol\n\nC 0 0 0 0 0 0\nO 1.42 1 0 0 0 0 1 0 0\nH 0.96 1 108 1 0 0 2 1 0\nH 1.09 1 110 1 60 1 1 2 3\nH 1.09 1 110 1 -60 1 1 2 3\nH 1.09 1 110 1 180 1 1 2 3\n")
    x = last(tmp_path / "a.mop").frames[0].coords
    n1, n2 = np.cross(x[3] - x[0], x[1] - x[0]), np.cross(x[0] - x[1], x[2] - x[1])
    c = n1 @ n2 / np.linalg.norm(n1) / np.linalg.norm(n2)
    assert np.isclose(np.linalg.norm(x[2] - x[1]), 0.96) and np.isclose(abs(c), 0.5, atol=1e-6)


def test_cp2k_dftb_abinit_e_elk():
    d = PROG / "cp2k"
    c = last(d / "w.out")
    assert len(c.path.frames) == 3 and np.isclose(c.path.frames[0].energy, -17.1443955289) and c.frames[-1].pbc == (False,) * 3 and np.isclose(c.charges["Mulliken"].value.sum(), 0, atol=1e-4)
    i = last(d / "w.inp")
    assert i.method == "PBE" and np.allclose(i.frames[0].coords[1], [3.96, 3, 3])
    dos = last(d / "w-k2-1.pdos").dos
    assert np.isclose(np.trapezoid(dos.total[0], dos.energies), 8, atol=0.6)          # 4 orbitais ocupados, projeções de Mulliken
    f = last(PROG / "dftb" / "detailed.out")
    assert np.isclose(f.energy, -5.0705444053) and np.isclose(f.charges["Mulliken"].value[0], -0.56471776) and f.orbitals.occ_alpha.sum() == 8
    a = last(PROG / "abinit" / "rx.abo")
    assert len(a.path.frames) == 4 and np.isclose(a.energy, -8.76715451) and np.allclose(a.frames[0].gradient[0], [-1.97600572e-2, -1.97600572e-2, 2.36703190e-3], atol=1e-9)
    p, q = last(PROG / "abinit" / "si.abi").frames[0], last(PROG / "abinit" / "si.abo").frames[0]
    assert np.allclose(p.cell, q.cell, atol=1e-6) and np.allclose(p.coords, q.coords, atol=1e-6)
    e = last(PROG / "abinit" / "sio_DS1_EIG")
    assert e.bands.energies.shape == (1, 3, 6) and np.isclose(e.bands.fermi, 0.23173 * 27.211386, atol=1e-4)
    k = last(PROG / "elk" / "BAND.OUT")
    assert k.bands.is_path and np.isclose(np.linalg.norm(last(PROG / "elk" / "elk.in").frames[0].coords[1]), 2.35098, atol=1e-4) and k.frames[0].formula == "Si2"
    t = last(PROG / "elk" / "TDOS.OUT").dos
    assert np.isclose(np.trapezoid(np.where(t.energies < 0, t.total[0], 0), t.energies), 8, atol=1.0)


def test_nwchem_e_psi4():
    """Saídas em que o cclib falha em um trecho: o restante precisa ser lido, e o trecho pulado, avisado."""
    c = last(PROG / "nwchem" / "agua.out.gz")
    assert np.allclose(c.modes.freqs, [1710.835, 3721.064, 3844.86]) and len(c.transitions.energies) == 3 and "pulados" in c.warnings[0]
    assert np.isclose(last(PROG / "nwchem" / "oh.out").energy, -75.393766793131)
    assert last(PROG / "nwchem" / "agua.nw").method == "b3lyp"
    p = last(PROG / "psi4" / "agua.out")
    assert np.isclose(p.energy, -76.208973315962) and len(p.modes.freqs) == 3


def test_doscar_e_eigenval(tmp_path):
    """Escritos no formato fixo do VASP. O pymatgen leu o EIGENVAL e o ASE leu o DOSCAR com os mesmos valores durante o desenvolvimento."""
    (tmp_path / "CONTCAR").write_text("Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n.25 .25 .25\n")
    head = "    2    2    1    1\n  0.2001E+02  0.38E-09  0.38E-09  0.38E-09  0.5E-15\n  1.0E-004\n  CAR \n Si\n"
    e = np.linspace(-10, 10, 101)
    g = np.exp(-e ** 2)
    row = lambda v: " ".join(f"{q:11.4E}" for q in v) + "\n"
    tot = f"{10.0:16.8f}{-10.0:16.8f}{101:5d}{1.25:16.8f}{1.0:16.8f}\n"
    body = tot + "".join(row([x, 2 * y, 0]) for x, y in zip(e, g))
    for _ in range(2):
        body += tot + "".join(row([x, y, *[y / 10] * 3, *[y / 100] * 5]) for x, y in zip(e, g))
    (tmp_path / "DOSCAR").write_text(head + body)
    d = load(tmp_path / "DOSCAR")
    p = d.calculations[0].dos
    assert "CONTCAR" in d.warnings[0] and p.fermi == 1.25 and np.allclose(p.partial[1, "p"][0], 0.3 * g, atol=1e-4) and np.allclose(p.partial[0, "d"][0], 0.05 * g, atol=1e-4)
    ks = [(t, 0, t) for t in np.linspace(0, 0.5, 6)] + [(0.375 - 0.075 * i, 0.375 - 0.075 * i, 0.75 - 0.15 * i) for i in range(6)]
    s = head + f"      8     {len(ks)}      4\n"
    for i, k in enumerate(ks):
        s += "\n" + " ".join(f"{q:14.7E}" for q in (*k, 0.1)) + "\n" + "".join(f"{b + 1:5d} {-5 + 3 * b + (3 if b > 1 else 0) + 0.1 * i:14.6f} {1.0 if b < 2 else 0.0:9.6f}\n" for b in range(4))
    (tmp_path / "EIGENVAL").write_text(s)
    (tmp_path / "KPOINTS").write_text("caminho\n6\nLine-mode\nReciprocal\n0 0 0 ! \\Gamma\n0.5 0 0.5 ! X\n\n0.375 0.375 0.75 ! K\n0 0 0 ! \\Gamma\n")
    b = last(tmp_path / "EIGENVAL").bands
    assert b.is_path and [n for _, n in b.ticks] == ["Γ", "X|K", "Γ"] and np.isclose(b.edges()[1] - b.edges()[0], 6 - 1.1) and b.fermi == 1.25
    (tmp_path / "CONTCAR").unlink()
    with pytest.raises(ReadError, match="CONTCAR"):
        load(tmp_path / "EIGENVAL")


def test_opendx(tmp_path, water):
    """Ordem dos eixos (z varia mais rápido), passo e origem; o arquivo é escrito aqui conforme a documentação do APBS."""
    from lqcviw.io.volume import read_dx, read_grid
    o, h, n = np.array([-2., -1, 0]), np.array([.5, .4, .3]), (4, 5, 6)
    g = np.stack(np.meshgrid(*(o[k] + h[k] * np.arange(n[k]) for k in range(3)), indexing="ij"), -1)
    f = g[..., 0] + 10 * g[..., 1] + 100 * g[..., 2]
    v = [f"{q:.6e}" for q in f.ravel()]
    s = f"# {{}}\nobject 1 class gridpositions counts {n[0]} {n[1]} {n[2]}\norigin {o[0]} {o[1]} {o[2]}\n" + "".join("delta " + " ".join(f"{q:e}" for q in r) + "\n" for r in np.diag(h)) + \
        f"object 2 class gridconnections counts {n[0]} {n[1]} {n[2]}\nobject 3 class array type double rank 0 items {f.size} data follows\n" + "\n".join(" ".join(v[i:i + 3]) for i in range(0, f.size, 3)) + \
        '\nattribute "dep" string "positions"\nobject "regular positions regular connections" class field\n'
    p = tmp_path / "campo.dx"
    p.write_text(s.format("ELECTRON DENSITY"))
    q, frame = read_grid(p)
    assert frame is None and np.allclose(q.values, f, atol=1e-4) and np.allclose(q.origin, o) and np.allclose(np.diag(q.axes), h)
    p.write_text(s.format("POTENTIAL (kT/e)"))
    q = read_dx(p)
    assert q.quantity == "potencial eletrostático" and np.allclose(q.values, f * 8.314462618 * 298.15 / 2625499.63948, rtol=2e-5, atol=1e-8)
    with pytest.raises(ReadError, match="importe a grade"):
        load(p)
    p.write_text(s.format("x")[:600])
    with pytest.raises(ReadError, match="truncada|incompleta"):
        read_dx(p)


def test_jcamp_comprimido():
    """O exemplo da norma: a mesma linha nas quatro formas de compressão (McDonald e Wilks, 1988)."""
    from lqcviw.science.spectra import _asdf, _jcamp
    y = [0, 1, 2, 3, 3, 2, 1, 0, -1, -2, -3]
    for form in ("0 1 2 3 3 2 1 0 -1 -2 -3", "+1+2+3+3+2+1+0-1-2-3", "@ABCCBA@abc", "@ABCTBA@abc", "@JJJ%jjjjjj", "@JU%jX"):
        got = _asdf(["1 " + form])
        assert got == (y[1:] if form.startswith("+1") else y), form
    assert _asdf(["1 @JU", "4 C%jX", "11 c"]) == y           # conferência entre linhas em DIF
    with pytest.raises(ValueError, match="corrompido"):
        _asdf(["1 @JU", "4 D%jX"])
    head = "##TITLE=x\n##JCAMP-DX=4.24\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n##FIRSTX=100\n##LASTX=110\n##XFACTOR=1\n##YFACTOR=0.5\n##NPOINTS=11\n##XYDATA=(X++(Y..Y))\n"
    r = _jcamp(head + "100@JU%jX\n##END=\n")
    assert np.allclose(r[:, 0], np.arange(100, 111)) and np.allclose(r[:, 1], np.array(y) / 2)
    with pytest.raises(ValueError, match="anuncia 11"):
        _jcamp(head + "100@JU\n##END=\n")


def test_tabelas_de_numeros(tmp_path):
    from lqcviw.io.columns import read, read_columns
    p = tmp_path / "t"
    p.write_text("tempo;energia\n0,5;1.234,5\n1,0;-2,25\n1,5;3\n")
    t = read_columns(p)
    assert t.names == ["tempo", "energia"] and np.allclose(t.blocks[0], [[.5, 1234.5], [1, -2.25], [1.5, 3]])
    p.write_text("0 1.0D+00\n1 2.0D+00\n\n0 3\n1 4\n")
    t = read_columns(p)
    assert len(t.blocks) == 2 and t.blocks[0][1, 1] == 2
    s, = read(p)
    assert np.isnan(s.data[2]).all() and len(s.data) == 5
    p.write_text('@ title "RMSD"\n@ xaxis label "ns"\n@ s0 legend "A"\n0 1\n1 2\n2 3\n')
    t = read_columns(p)
    assert t.names == ["ns", "A"] and t.title == "RMSD"
    p.write_text("a,b\n1,2\n3,4\n5,6\n")
    assert read_columns(p).blocks[0].tolist() == [[1, 2], [3, 4], [5, 6]]
    p.write_text("# energia\n1.5\n2.5\n")
    assert read_columns(p).blocks[0].tolist() == [[1, 1.5], [2, 2.5]]
    p.write_text("um texto qualquer\nsem números\nde nenhum tipo 3\n")
    with pytest.raises(ReadError):
        read_columns(p)


@pytest.mark.parametrize("suffix, name", [(".gbw", "orca_2mkl"), (".chk", "formchk")])
def test_binarios_convertidos(tmp_path, monkeypatch, suffix, name):
    """Um utilitário de mentira no lugar do original, que não pode ser distribuído: confere argumentos, pasta e limpeza."""
    import sys
    from lqcviw.io import convert
    root = Path(__file__).parents[1]
    src = next(iter(sorted((root / "exemplos").rglob("*.molden"))), None) if suffix == ".gbw" else root / "vendor/cclib/data/FChk/basicGaussian16/water_ccsdt.fchk"
    if src is None or not src.is_file() or sys.platform == "win32":
        pytest.skip("sem arquivo de exemplo")
    tool = tmp_path / "bin" / name
    tool.parent.mkdir()
    target = '"$1.molden.input"' if suffix == ".gbw" else '"$2"'
    tool.write_text(f'#!/bin/sh\necho "$PWD $@" > {tmp_path}/args\ncp {src} {target}\n')
    tool.chmod(0o755)
    f = tmp_path / ("mol" + suffix)
    f.write_bytes(b"\1\0\2\0" * 100)
    monkeypatch.setattr(convert, "tool_for", lambda s: str(tool))
    with pytest.raises(convert.NeedsConversion) as e:
        load(f)
    d = convert.load(f, e.value.tool)
    where, *args = (tmp_path / "args").read_text().split()
    assert args == (["entrada", "-molden"] if suffix == ".gbw" else ["entrada.chk", "entrada.fchk"])
    assert d.path == f and d.name.endswith(f.name) and not Path(where).exists() and d.calculations[0].wavefunction is not None
    tool.write_text("#!/bin/sh\necho falhou por outro motivo\n")
    with pytest.raises(ReadError, match="falhou por outro motivo"):
        convert.convert(f, str(tool))
    monkeypatch.setattr(convert, "tool_for", lambda s: None)
    with pytest.raises(ReadError, match="Converta-o"):
        load(f)


def test_siesta():
    d = PROG / "siesta"
    c = last(d / "si.out")
    e = [f.energy * 27.211386 for f in c.frames]
    assert len(e) == 7 and np.isclose(e[0], -229.7134, atol=2e-4) and np.isclose(e[-1], -229.755354, atol=2e-4) and c.path.kind == "opt"
    x = last(d / "si.XV").frames[0]         # gravado pelo SIESTA em outra unidade
    assert np.allclose(c.frames[-1].coords, x.coords, atol=1e-6) and np.allclose(c.frames[-1].cell, x.cell, atol=1e-6)
    assert [t for _, t in c.bands.ticks] == ["L", "Γ", "X"] and np.isclose(c.value("Gap de banda"), 0.377, atol=0.002)
    # O comprimento de L–Γ vem do arquivo em 1/bohr; a mesma distância sai da célula.
    g = 2 * np.pi * np.linalg.inv(x.cell).T
    assert np.isclose(c.bands.path[20], np.linalg.norm([.5, .5, .5] @ g), rtol=1e-4)
    assert np.allclose(c.charges["Mulliken"].value, 0, atol=1e-4) and np.abs(c.frames[0].gradient).max() * 51.42206747 == pytest.approx(0.745767, abs=1e-5)
    s = last(d / "si.fdf").frames[0]
    assert np.allclose(s.coords, c.frames[0].coords, atol=1e-6) and s.formula == "Si2"
    d = PROG / "siesta_ferro"
    p, q = last(d / "fe.PDOS").dos, last(d / "fe.DOS").dos
    assert np.allclose(p.total, q.total, atol=1e-4) and p.total.shape == (2, 300) and {k[1] for k in p.partial} == {"s", "p", "d"} and np.isclose(p.fermi, -4.891618, atol=1e-5)
    f = last(d / "fe.out")
    assert np.isclose(f.spins["Mulliken"].value[0], 2.231108) and f.value("Momento magnético total") == 2.23111 and f.dos is not None
    b = last(d / "fe.EIG").bands
    assert b.energies.shape == (2, 132, 13) and b.edges() is None


ORCA_JSON = Path(os.environ.get("LQCVIW_CORPUS", "/inexistente")) / "orca_json"


def test_json_do_orca(water, tmp_path):
    """Mesmo esquema do orca_2json, escrito aqui a partir de orbitais do PySCF: ordem m = 0, +1, −1…, inclusive em p."""
    mf, p, ref = water("cc-pvtz")
    m = mf.mol
    basis, order, off = [[] for _ in range(m.natm)], [], 0
    for b in range(m.nbas):
        l, n = m.bas_angular(b), 2 * m.bas_angular(b) + 1
        for k in range(m.bas_nctr(b)):
            co = m._libcint_ctr_coeff(b)[:, k] / np.array([m.gto_norm(l, a) for a in m.bas_exp(b)])
            basis[m.bas_atom(b)].append({"Shell": "spdf"[l], "Exponents": m.bas_exp(b).tolist(), "Coefficients": co.tolist()})
            order += [off + j for j in ([2, 0, 1] if l == 1 else [l] + [q for t in range(1, l + 1) for q in (l + t, l - t)])]
            off += n
    j = {"Molecule": {"Atoms": [{"ElementNumber": int(m.atom_charge(a)), "ElementLabel": m.atom_symbol(a), "NuclearCharge": float(m.atom_charge(a)), "Coords": (m.atom_coord(a) * BOHR).tolist(), "Basis": basis[a], "MullikenCharge": 0.1 * a} for a in range(3)],
                      "CoordinateUnits": "Angs", "Charge": 0, "Multiplicity": 1, "HFTyp": "RHF",
                      "MolecularOrbitals": {"MOs": [{"MOCoefficients": mf.mo_coeff[order, i].tolist(), "Occupancy": float(mf.mo_occ[i]), "OrbitalEnergy": float(mf.mo_energy[i]), "OrbitalSymLabel": "A"} for i in range(off)]},
                      "TD-DFT": [{"Energy": 0.3, "OrbWin": [1, 4, 5, 8], "X": [[0.0, 0, 0, 0], [0, 0, 0, 0], [0, 0.6, 0, 0], [0.8, 0, 0, 0]]}]}, "ORCA Header": {"Version": "6.1.0"}}
    f = tmp_path / "agua.json"
    f.write_text(json.dumps(j))
    c = last(f)
    assert np.allclose(density(c.wavefunction, p), ref, atol=1e-6) and c.transitions.parts[0] == [(0, 4, 5, pytest.approx(.64)), (0, 3, 6, pytest.approx(.36))]


@pytest.mark.skipif(not ORCA_JSON.is_dir(), reason="arquivos de teste do pacote orca-pi (GPL), não redistribuídos")
def test_json_real_do_orca():
    """Saídas do ORCA 7 publicadas pela FACCTs: cargas de Mulliken recalculadas dos orbitais lidos, e modos recalculados da Hessiana."""
    from lqcviw.science.vibrations import modes_from_hessian
    for name in ("065_pyscf_roundtrip_job", "087_avas_cocl4", "013_bs_job", "011_epr_job"):       # até g, metal de transição e camada aberta
        c = last(ORCA_JSON / f"test_exmp{name}.json")
        q = c.wavefunction.mulliken()
        assert np.allclose(np.ravel(q[0] if isinstance(q, tuple) else q), c.charges["Mulliken"].value, atol=1e-7), name
    c = last(ORCA_JSON / "test_exmp009_rama_job.property.json")
    m = modes_from_hessian(c.value("Hessiana"), c.frames[-1], None)
    assert np.allclose(m.freqs[-3:], c.modes.freqs, atol=0.5) and np.allclose([abs((a * b).sum()) / np.linalg.norm(b) for a, b in zip(c.modes.vectors, m.vectors[-3:])], 1, atol=1e-3)
    d = load(ORCA_JSON / "test_exmp011_epr_job.property.json")
    t = next(t for t in d.report.tables if t.key == "hfc")
    assert [r[0] for r in t.rows] == ["H2", "H3", "H4"] and np.isclose(t.rows[0][2], -66.7279, atol=1e-3)
    c = last(ORCA_JSON / "test_exmp010_uvvis_job.json")
    assert len(c.transitions.energies) == 31 and c.transitions.osc[0] == pytest.approx(0.0394956, abs=1e-6) and c.transitions.parts[0][0][:3] == (0, 4, 5)


# Programas lidos com apoio do cclib ---------------------------------------------------------------------------------

CCLIB = Path(__file__).resolve().parents[1] / "vendor/cclib/data"
real = pytest.mark.skipif(not CCLIB.is_dir(), reason="submódulo vendor/cclib ausente")


@real
@pytest.mark.parametrize("name, tol", [
    ("GAMESS/basicGAMESS-US2018/Trp_polar_tdhf.out", 1e-5), ("GAMESS/basicGAMESS-US2018/MoOCl4-sp.out", 1e-5), ("GAMESS/basicFirefly8.0/dvb_un_sp.out", 1e-5),
    ("GAMESS-UK/basicGAMESS-UK8.0/dvb_un_sp_ks.out", 1e-5), ("NWChem/basicNWChem7.0/dvb_un_sp_ks.out", 1e-4), ("Psi4/basicPsi4-1.7/dvb_sp_rks.out", 1e-5),
    ("Psi4/basicPsi4-1.2.1/dvb_sp_uhf.out", 1e-5), ("QChem/basicQChem5.4/dvb_sp_un.out", 1e-4), ("QChem/basicQChem5.1/dvb_sp.out", 1e-4), ("Molcas/basicOpenMolcas18.0/dvb_sp.out", 1e-3)])
def test_orbitais_de_saida_de_texto(name, tol):
    """Os orbitais impressos na saída reproduzem as cargas de Mulliken calculadas pelo próprio programa."""
    c = load(CCLIB / name).calculations[0]
    q = c.wavefunction.mulliken()
    assert np.allclose(np.ravel(q[0] if isinstance(q, tuple) else q), c.charges["Mulliken"].value, atol=tol)


@real
def test_transicoes_e_molpro_novo():
    for name in ("QChem/basicQChem5.4/dvb_td.out", "GAMESS/basicGAMESS-US2018/dvb_td.out"):
        t = load(CCLIB / name).calculations[0].transitions
        assert t.parts[0][0][:3] == (0, 34, 35) and sum(q[3] for q in t.parts[0]) == pytest.approx(1, abs=0.03)
    c = load(CCLIB / "Molpro/basicMolpro2018/dvb_gopt.xml").calculations[0]
    assert c.method == "B3LYP" and c.energy == pytest.approx(-382.048357882605, abs=1e-9) and len(c.frames) == 2 and c.orbitals.homo() == 34
    assert load(CCLIB / "Molpro/basicMolpro2018/h2o_ccsdt.out").calculations[0].energy == pytest.approx(-76.240838058396, abs=1e-9)
    with pytest.raises(ReadError, match="não traz a geometria"):
        load(CCLIB / "DALTON/basicDALTON-2015/dvb_td.out")


@real
@pytest.mark.parametrize("name, out", [
    ("GAMESS/basicFirefly8.0/dvb_sp.inp", ".out"), ("GAMESS/basicGAMESS-US2018/water_mp2.inp", ".out"), ("QChem/basicQChem5.4/water_mp2.in", ".out"), ("QChem/basicQChem5.4/dvb_sp_un.in", ".out"),
    ("Psi4/basicPsi4-1.7/water_mp2.in", ".out"), ("Molpro/basicMolpro2018/dvb_sphf.com", ".out"), ("Molpro/basicMolpro2006/dvb_sphf.com", ".out"), ("Molpro/basicMolpro2018/Trp_polar.in", ".out"),
    ("Molcas/basicOpenMolcas18.0/dvb_sp.in", ".out"), ("Jaguar/basicJaguar8.3/dvb_sp_hf.in", ".out"), ("DALTON/basicDALTON-2015/water_mp2.dal", ".out"),
    ("NWChem/basicNWChem6.5/water_mp2.nw", ".out"), ("NWChem/basicNWChem7.0/dvb_sp_hf.in", ".out"), ("ADF/basicADF2013.01/dvb_sp.adfin", ".adfout")])
def test_entradas_de_outros_programas(name, out):
    """A geometria da entrada é a mesma que o programa imprimiu na saída, a menos de rotação."""
    a, b = (load(p).calculations[0].frames[0] for p in (CCLIB / name, (CCLIB / name).with_suffix(out)))
    d = [np.sort(np.linalg.norm(f.coords[:, None] - f.coords[None], axis=-1).ravel()) for f in (a, b)]
    assert sorted(a.numbers) == sorted(b.numbers) and np.allclose(*d, atol=2e-4)


def test_entrada_cfour_e_grupos_do_gamess(tmp_path):
    from lqcviw.io.inputs import expand, group_operations
    (tmp_path / "ZMAT").write_text("agua\nO\nH 1 R*\nH 1 R* 2 A*\n\nR=0.96\nA=104.5\n\n*CFOUR(CALC=CCSD(T),BASIS=PVTZ\nCHARGE=0,MULT=1)\n\n")
    f = load(tmp_path / "ZMAT").calculations[0]
    x = f.frames[0].coords
    assert f.multiplicity == 1 and np.isclose(np.linalg.norm(x[1] - x[2]), 2 * .96 * np.sin(np.radians(52.25)))
    for g, n, order in (("CNV", 3, 6), ("DNH", 6, 24), ("DND", 3, 12), ("S2N", 2, 4), ("TD", 0, 24), ("OH", 0, 48), ("CS", 0, 2)):
        assert len(group_operations(g, n)) == order
    assert len(expand([1], [[.63, .63, .63]], group_operations("TD"))[0]) == 4 and len(expand([9], [[0, 0, 1.6]], group_operations("OH"))[0]) == 6


@real
def test_dat_do_gamess():
    base = CCLIB / "GAMESS/basicGAMESS-US2018"
    for name in ("dvb_ir", "nh3_ts_ir"):
        a, b = (load(base / (name + e)).calculations[0].modes for e in (".dat", ".out"))
        assert np.allclose(a.freqs, b.freqs, atol=0.06) and np.allclose(a.ir, b.ir, rtol=5e-5, atol=0.01)
    a, b = (load(base / ("dvb_gopt_a" + e)).calculations[0] for e in (".dat", ".out"))
    assert np.allclose([f.energy for f in a.frames], [f.energy for f in b.frames], atol=1e-8)
    p = np.random.default_rng(2).uniform(-6, 6, (50, 3))
    assert np.allclose(density(a.wavefunction, p), density(b.wavefunction, p), atol=2e-5)
    assert load(base / "water_mp2.dat").calculations[0].energy == pytest.approx(load(base / "water_mp2.out").calculations[0].energy, abs=1e-7)


@real
def test_pasta_do_turbomole():
    base = CCLIB / "Turbomole"
    c = load(base / "basicTurbomole5.9/dvb_ir").calculations[0]           # frequências e intensidades impressas pelo aoforce
    assert np.allclose(c.modes.freqs[:6], [53.33, 88.32, 146.85, 171.70, 251.75, 289.44], atol=0.1)
    assert np.allclose(c.modes.ir[[0, 2, 3, 8, 9]], [0.05, 0.39, 0.28, 6.66, 1.76], atol=0.02) and c.wavefunction.orthonormality() < 1e-7
    c = load(base / "basicTurbomole7.4/CO_TD_un/alpha").calculations[0]
    assert c.wavefunction.orthonormality() < 1e-9 and len(c.wavefunction.coefs) == 2 and len(c.transitions.energies) == 10
    c = load(base / "basicTurbomole7.5/dvb_gopt/energy").calculations[0]
    assert len(c.frames) == 7 and c.energy == pytest.approx(-382.0507296275) and c.frames[0].energy == pytest.approx(-382.0499050173) and c.frames[0].gradient is not None
    assert load(base / "basicTurbomole7.4/water_cc2_gopt/control").calculations[0].charge == 0


@real
def test_funcao_de_onda_vizinha(tmp_path):
    """nome.out sem coeficientes ganha os orbitais de nome.molden, só quando átomos, geometria e energias coincidem."""
    import shutil
    c = load(CCLIB / "QChem/basicQChem5.4/dvb_sp.out").calculations[0]
    text = [ln for ln in (CCLIB / "QChem/basicQChem5.4/dvb_sp.out").read_text().splitlines()]
    a, b, k = (next(i for i, ln in enumerate(text) if q in ln) for q in ("Final Alpha MO Coefficients", "Orbital Energies (a.u.) and Symmetries", "MOLECULAR ORBITAL COEFFICIENTS"))
    (tmp_path / "a.out").write_text("\n".join(text[:a] + text[b - 1:k]))
    assert load(tmp_path / "a.out").calculations[0].wavefunction is None
    (tmp_path / "a.molden").write_text(aim.molden(c.wavefunction))
    d = load(tmp_path / "a.out").calculations[0]
    p = np.random.default_rng(3).uniform(-5, 5, (40, 3))
    assert d.value("Função de onda") == "a.molden" and np.allclose(density(d.wavefunction, p), density(c.wavefunction, p), atol=1e-5)
    shutil.copy(tmp_path / "a.out", tmp_path / "b.out")
    c.wavefunction.coords = c.wavefunction.coords + 0.1
    (tmp_path / "b.molden").write_text(aim.molden(c.wavefunction))
    assert load(tmp_path / "b.out").calculations[0].wavefunction is None


@real
def test_buraco_e_eletron():
    """Forças do oscilador do CIS recalculadas com as amplitudes e os orbitais lidos da saída; somas e simetrias da análise."""
    from lqcviw.science import excitation
    c = load(CCLIB / "GAMESS/basicGAMESS-US2018/water_cis_saps.out").calculations[0]
    t = c.transitions
    for k in (0, 2, 3):
        f = t.osc[k]
        x = excitation.analyse(c.wavefunction, t.amps[k])
        assert f > 0.003 and excitation.oscillator_strength(x, t.energies[k] / 219474.63, True) == pytest.approx(f, rel=0.01)
        assert x.hole.sum() == pytest.approx(1) and x.electron.sum() == pytest.approx(1) and x.transfer.sum() == pytest.approx(1)
        assert np.allclose(x.transfer.sum(1), x.hole) and np.allclose(x.transfer.sum(0), x.electron) and np.isclose(x.hole[1], x.hole[2], atol=1e-3)
        assert 0 < x.charge_transfer([0, 1, 1]) <= x.charge_transfer() + 1e-9 < 1 and x.pairs.orthonormality() < 1e-4
    c = load(CCLIB / "GAMESS/basicGAMESS-US2018/dvb_td.out").calculations[0]       # molécula com centro de inversão: centróides coincidem
    assert excitation.analyse(c.wavefunction, c.transitions.amps[0]).distance < 1e-3


def test_nomes_usados_entre_modulos_existem():
    """Cada ``modulo.nome`` do código aponta para algo que existe: um nome apagado em outro arquivo só apareceria ao clicar."""
    import ast
    import importlib
    import types
    src = Path(__file__).resolve().parents[1] / "src"
    missing = []
    for p in sorted((src / "lqcviw").rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        parts = p.relative_to(src).with_suffix("").parts
        package = parts[:-1]
        mods, other = {}, {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("lqcviw")):
                base = ".".join([*(package[:len(package) - n.level + 1] if n.level else ()), *((n.module or "").split(".") if n.module else ())])
                m = importlib.import_module(base)
                for a in n.names:
                    if not hasattr(m, a.name):
                        try:
                            importlib.import_module(f"{base}.{a.name}")
                        except ModuleNotFoundError:
                            missing.append(f"{p.name}:{n.lineno} {base}.{a.name}")
                            continue
                    q = getattr(m, a.name)
                    if isinstance(q, types.ModuleType):
                        mods.setdefault(a.asname or a.name, set()).add(q)
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in mods and n.value.id not in other:
                if not any(hasattr(q, n.attr) for q in mods[n.value.id]):
                    missing.append(f"{p.name}:{n.lineno} {n.value.id}.{n.attr}")
    assert not missing, missing


def test_coeficientes_so_dos_primeiros_orbitais():
    """O Q-Chem imprime 60 energias e os coeficientes de 40: rótulos e desenho respeitam a diferença."""
    from lqcviw.science import fields, irreps
    p = Path(__file__).resolve().parents[1] / "vendor/cclib/data/QChem/basicQChem5.4/dvb_sp_un.out"
    if not p.is_file():
        pytest.skip("dados de teste do cclib ausentes")
    c = load(p).calculations[-1]
    irreps.assign(c)
    o, w = c.orbitals, c.wavefunction
    assert len(o.beta) == 60 and len(w.coefs[1]) == 39
    assert all(q is None or len(q) == 60 for q in (o.sym_alpha, o.sym_beta))
    with pytest.raises(ValueError, match="só vão até o 39"):
        fields.compute(w, "orbital", (1, 50), 0.5)
