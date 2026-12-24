"""Escrita e leitura de ida e volta, cristais e formatos biomoleculares."""
import gzip

import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.geometry import cell_from_parameters, cell_parameters, measure
from lqcviw.core.model import Frame, ReadError
from lqcviw.io import writers
from lqcviw.io.registry import load


@pytest.mark.parametrize("ext,tol", [(".xyz", 1e-7), (".mol", 1e-4), (".sdf", 1e-4), (".pdb", 1e-3), (".coord", 1e-7)])
def test_ida_e_volta(abrir, tmp_path, ext, tol):
    f = abrir("moleculas/aspirina.xyz").first_structure()[1]
    b = perceive(f)
    p = tmp_path / f"a{ext}"
    writers.export(p, [f], [b])
    c, g = load(p).first_structure()
    assert (g.numbers == f.numbers).all()
    assert np.abs(g.coords - f.coords).max() <= tol
    if ext in (".mol", ".sdf"):
        def orders(bs):
            return {(q.a, q.b): 1.5 if q.kind == "aromatic" else q.order for q in bs}
        assert orders(perceive(g)) == orders(b)


def test_quadros_multiplos_com_energia(abrir, tmp_path):
    fr = abrir("butano_diedro_xtb/xtbscan.log").calculations[-1].path.frames
    for ext in (".xyz", ".sdf", ".pdb"):
        p = tmp_path / f"b{ext}"
        writers.export(p, fr, [perceive(f) for f in fr])
        d = load(p)
        got = max((c.path.frames if c.path is not None else c.frames for c in d.calculations), key=len)
        assert len(got) == len(fr), ext
        if ext != ".pdb":
            assert np.allclose([f.energy for f in got], [f.energy for f in fr], atol=1e-9)


@pytest.mark.parametrize("ext", [".cif", ".vasp", ".xyz"])
def test_celula_triclinica(tmp_path, ext):
    cell = cell_from_parameters(5.1, 6.2, 7.3, 81, 95, 103)
    f = Frame([14, 8, 8], np.array([[.1, .2, .3], [.4, .5, .6], [.9, .8, .7]]) @ cell, cell, (True,) * 3)
    p = tmp_path / f"c{ext}"
    writers.export(p, [f], [[]])
    g = load(p).first_structure()[1]
    assert np.allclose(cell_parameters(g.cell), cell_parameters(cell), atol=1e-5)
    from scipy.spatial.distance import pdist
    assert sorted(g.numbers) == sorted(f.numbers)
    assert np.allclose(np.sort(pdist(g.coords)), np.sort(pdist(f.coords)), atol=1e-5)
    assert all(g.pbc)


def test_mais_de_999_atomos(tmp_path):
    n = 12
    x = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)], float) * 3
    f = Frame([18] * len(x), x)
    writers.export(tmp_path / "g.mol", [f], [[]])
    g = load(tmp_path / "g.mol").first_structure()[1]
    assert len(g.numbers) == n ** 3 and np.allclose(g.coords, x)


MOL2 = """@<TRIPOS>MOLECULE
acetamida
 9 8 1
SMALL
USER_CHARGES
@<TRIPOS>ATOM
 1 C1 0.000 0.000 0.000 C.3 1 ACM -0.10
 2 C2 1.510 0.000 0.000 C.2 1 ACM 0.60
 3 O1 2.120 1.060 0.000 O.2 1 ACM -0.55
 4 N1 2.130 -1.190 0.000 N.am 1 ACM -0.80
 5 H1 -0.370 1.027 0.000 H 1 ACM 0.05
 6 H2 -0.370 -0.513 0.890 H 1 ACM 0.05
 7 H3 -0.370 -0.513 -0.890 H 1 ACM 0.05
 8 H4 3.140 -1.230 0.000 H 1 ACM 0.35
 9 H5 1.620 -2.060 0.000 H 1 ACM 0.35
@<TRIPOS>BOND
 1 1 2 1
 2 2 3 2
 3 2 4 am
 4 1 5 1
 5 1 6 1
 6 1 7 1
 7 4 8 1
 8 4 9 1
"""


def test_mol2(tmp_path):
    (tmp_path / "a.mol2").write_text(MOL2)
    c, f = load(tmp_path / "a.mol2").first_structure()
    assert f.formula == "C2H5NO"
    b = {(q.a, q.b): q.order for q in f.bonds}
    assert b[(1, 2)] == 2 and len(b) == 8
    assert np.isclose(sum(next(iter(c.charges.values())).value), 0)


PDB = """CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
HELIX    1   1 ALA A    1  ALA A    2  1                                   2
ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N
ATOM      2  CA AALA A   1      11.639   6.071  -5.147  0.60  0.00           C
ATOM      3  CA BALA A   1      11.700   6.000  -5.100  0.40  0.00           C
ATOM      4  C   ALA A   1      12.686   7.158  -4.945  1.00  0.00           C
ATOM      5  O   ALA A   1      12.456   8.325  -5.262  1.00  0.00           O
HETATM    6 ZN    ZN A 101      15.000   7.158  -4.945  1.00  0.00          ZN2+
HETATM    7  O   HOH A 201      20.000  10.000  10.000  1.00  0.00           O
CONECT    4    5    5
END
"""


def test_pdb_alternativas_e_metais(tmp_path):
    (tmp_path / "p.pdb").write_text(PDB)
    d = load(tmp_path / "p.pdb")
    f = d.first_structure()[1]
    assert f.symbols.count("Zn") == 1
    assert f.symbols.count("C") == 2, "a conformação alternativa B não deve duplicar o Cα"
    assert f.info["resíduos"][0][1] == "ALA"
    assert f.info.get("secundária")


def test_gro_e_xsf(tmp_path):
    (tmp_path / "w.gro").write_text("agua t= 1.0\n    3\n    1SOL     OW    1   0.126   1.624   1.679  0.1227 -0.0580  0.0434\n"
                                    "    1SOL    HW1    2   0.190   1.661   1.747  0.8085  0.3191 -0.7791\n    1SOL    HW2    3   0.177   1.568   1.613 -0.9045 -2.6469  1.3180\n"
                                    "   1.82060   1.82060   1.82060\n")
    f = load(tmp_path / "w.gro").first_structure()[1]
    assert f.formula == "H2O" and np.allclose(f.coords[0], [1.26, 16.24, 16.79]) and np.allclose(np.diag(f.cell), 18.206)
    (tmp_path / "s.xsf").write_text("CRYSTAL\nPRIMVEC\n 0.0 2.715 2.715\n 2.715 0.0 2.715\n 2.715 2.715 0.0\nPRIMCOORD\n 2 1\n14 0.0 0.0 0.0\n14 1.3575 1.3575 1.3575\n")
    f = load(tmp_path / "s.xsf").first_structure()[1]
    assert f.formula == "Si2" and np.isclose(abs(np.linalg.det(f.cell)), 2 * 2.715 ** 3)


@pytest.mark.parametrize("name,formula,z,cn,dist", [("cod_1011097.cif", "O6Si3", 14, 4, 1.61), ("cod_9004141.cif", "O4Ti2", 22, 6, 1.96)])
def test_simetria_cif(abrir, name, formula, z, cn, dist):
    f = abrir("cristais/" + name).first_structure()[1]
    assert f.formula == formula
    b = perceive(f)
    for i in np.flatnonzero(f.numbers == z):
        near = [q for q in b if i in (q.a, q.b) and q.kind not in ("hbond", "contact")]
        assert len(near) == cn
        d = [np.linalg.norm(f.coords[q.b] + np.array(q.shift) @ f.cell - f.coords[q.a]) for q in near]
        assert abs(np.mean(d) - dist) < 0.04


def test_compactado_equivale_ao_original(abrir, arq, tmp_path):
    p = tmp_path / "x.xyz.gz"
    p.write_bytes(gzip.compress(arq("moleculas/cafeina.xyz").read_bytes()))
    assert np.allclose(load(p).first_structure()[1].coords, abrir("moleculas/cafeina.xyz").first_structure()[1].coords)


@pytest.mark.parametrize("data", [b"", b"\x00\x01\x02" * 50, b"3\nincompleto\nC 0 0 0\n", b"texto qualquer\nsem quimica\n", b"%PDF-1.4 \xff\xfe"])
def test_arquivo_corrompido_da_mensagem(tmp_path, data):
    p = tmp_path / "ruim.xyz"
    p.write_bytes(data)
    try:
        d = load(p)
    except ReadError as exc:
        assert str(exc)
    else:       # leitura parcial só é aceita com aviso explícito
        assert d.warnings or any(c.warnings or c.status != "concluído" for c in d.calculations)


def test_original_nunca_e_alterado(arq):
    p = arq("etilenoglicol_xtb/calc.out")
    a, t = p.read_bytes(), p.stat().st_mtime_ns
    load(p)
    assert p.read_bytes() == a and p.stat().st_mtime_ns == t


def test_medidas_contra_referencia():
    x = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1.0]])
    assert np.isclose(measure(x, (0, 1)), 1) and np.isclose(measure(x, (0, 1, 2)), 90) and np.isclose(abs(measure(x, (0, 1, 2, 3))), 90)


def test_ferroceno_aneis_aromaticos(abrir):
    c = abrir("ferroceno_xtb/calc.out").calculations[-1]
    for b in (perceive(c.frames[-1].copy(bonds=None)), perceive(c.frames[-1].copy(bonds=None), bond_orders=c.bond_orders)):
        assert sum(x.kind == "aromatic" for x in b) == 10 and sum(x.kind == "coordination" for x in b) == 10
