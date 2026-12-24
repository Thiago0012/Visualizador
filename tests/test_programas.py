"""Arquivos que cada programa grava por padrão: dinâmica clássica, entradas em matriz Z, saídas interrompidas e Wannier90.

Os arquivos são escritos aqui nas colunas de cada formato, com posições conhecidas. A comparação com arquivos reais fica em docs/testes.md.
"""
import struct

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from lqcviw.core.model import ReadError
from lqcviw.io.registry import load
from lqcviw.io.trajectory import NeedsTopology

WATER = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
N = 4
X = np.concatenate([WATER + [3.0 * k, 1, 2] for k in range(N)])
NAMES = ["OW", "HW1", "HW2"] * N


def pdb(path):
    path.write_text("".join(f"ATOM  {i + 1:5d}  {NAMES[i]:<3s} SOL A{i // 3 + 1:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00           {NAMES[i][0]}\n" for i, x in enumerate(X)) + "END\n")


def first(path):
    c = load(path).calculations[0]
    return c, c.frames[0]


def columns(v, width, per, prec):
    v = np.ravel(v)
    return "".join("".join(f"{q:{width}.{prec}f}" for q in v[k:k + per]) + "\n" for k in range(0, len(v), per))


def test_mdcrd_com_celula(tmp_path):
    pdb(tmp_path / "agua.pdb")
    (tmp_path / "agua.mdcrd").write_text("titulo\n" + "".join(columns(X + k, 8, 10, 3) + columns([20.0, 21, 22], 8, 10, 3) for k in range(3)))
    c, f = first(tmp_path / "agua.mdcrd")
    assert len(c.frames) == 3 and f.symbols[:3] == ["O", "H", "H"]
    np.testing.assert_allclose(c.frames[2].coords, X + 2, atol=6e-4)
    np.testing.assert_allclose(np.diag(f.cell), [20, 21, 22])


def test_mdcrd_sem_estrutura_pede(tmp_path):
    (tmp_path / "agua.mdcrd").write_text("titulo\n" + columns(X, 8, 10, 3) * 2)
    with pytest.raises(NeedsTopology):
        load(tmp_path / "agua.mdcrd")


def test_inpcrd(tmp_path):
    pdb(tmp_path / "agua.pdb")
    (tmp_path / "agua.rst7").write_text(f"titulo\n{len(X):6d}\n" + columns(X, 12, 6, 7) + columns([20.0, 21, 22, 90, 90, 90], 12, 6, 7))
    c, f = first(tmp_path / "agua.rst7")
    np.testing.assert_allclose(f.coords, X, atol=1e-6)
    assert f.cell is not None and f.formula == "H8O4"


def test_charmm_crd(tmp_path):
    rows = "".join(f"{i + 1:5d}{i // 3 + 1:5d} {'TIP3':<4s} {('OH2', 'H1', 'H2')[i % 3]:<4s}{x[0]:10.5f}{x[1]:10.5f}{x[2]:10.5f} {'WAT':<4s} {i // 3 + 1:<4d}{0:10.5f}\n" for i, x in enumerate(X))
    (tmp_path / "a.crd").write_text(f"* titulo\n*\n{len(X):5d}\n" + rows)
    c, f = first(tmp_path / "a.crd")
    np.testing.assert_allclose(f.coords, X, atol=1e-5)
    assert f.symbols[:3] == ["O", "H", "H"]


@pytest.mark.parametrize("e", "<>")
def test_namd_coor(tmp_path, e):
    pdb(tmp_path / "a.pdb")
    (tmp_path / "a.coor").write_bytes(struct.pack(e + "i", len(X)) + np.asarray(X, e + "f8").tobytes())
    np.testing.assert_allclose(first(tmp_path / "a.coor")[1].coords, X)


def test_dlpoly_history(tmp_path):
    s = f"titulo\n{0:10d}{1:10d}{len(X):10d}\n"
    for k in range(3):
        s += f"timestep{k * 10:10d}{len(X):10d}{0:10d}{1:10d}{0.001:12.6f}{k * 0.01:12.6f}\n" + "".join("".join(f"{v:20.8f}" for v in r) + "\n" for r in np.eye(3) * 12)
        for i, x in enumerate(X - 6 + k * 0.1):
            s += f"{NAMES[i]:<8s}{i + 1:10d}{(15.999, 1.008, 1.008)[i % 3]:12.6f}{0:12.6f}\n" + "".join(f"{v:20.8f}" for v in x) + "\n"
    (tmp_path / "HISTORY").write_text(s)
    c, f = first(tmp_path / "HISTORY")
    assert len(c.frames) == 3 and f.symbols[:3] == ["O", "H", "H"]
    np.testing.assert_allclose(pdist(f.coords), pdist(X), atol=1e-6)
    np.testing.assert_allclose(c.frames[2].coords - f.coords, 0.2, atol=1e-6)


def test_gromos_cnf(tmp_path):
    rows = "".join(f"{i // 3 + 1:5d} {'SOLV':<5s} {NAMES[i]:<6s}{i + 1:6d}" + "".join(f"{v / 10:15.9f}" for v in x) + "\n" for i, x in enumerate(X))
    (tmp_path / "a.cnf").write_text("TITLE\nagua\nEND\nPOSITION\n" + rows + "END\nGENBOX\n 1\n 2.0 2.0 2.0\n 90 90 90\n 0 0 0\n 0 0 0\nEND\n")
    c, f = first(tmp_path / "a.cnf")
    np.testing.assert_allclose(f.coords, X, atol=1e-7)
    np.testing.assert_allclose(np.diag(f.cell), 20)


def test_gro_de_graos_nao_vira_atomo(tmp_path):
    names = ["BB", "SC1", "SC2", "BB", "NC3", "GL1", "W"]
    res = ["PHE", "PHE", "PHE", "ALA", "POPC", "POPC", "W"]
    (tmp_path / "m.gro").write_text("martini\n    7\n" + "".join(f"{i + 1:5d}{r:<5s}{n:>5s}{i + 1:5d}{i * .5:8.3f}{0:8.3f}{0:8.3f}\n" for i, (r, n) in enumerate(zip(res, names))) + "   5.0 5.0 5.0\n")
    doc = load(tmp_path / "m.gro")
    assert set(doc.frames[0].symbols) == {"X"} and doc.warnings


GEOM = {
    "a.gjf": "%mem=1GB\n#p HF/STO-3G opt\n\nagua\n\n0 1\nO\nH 1 R1\nH 1 R1 2 A1\n\nR1=0.96\nA1=104.5\n\n",
    "b.com": "# B3LYP/6-31G*\n\nagua\n\n0,1\nO\nH,1,0.96\nH,1,0.96,2,104.5\n\n",
    "c.gjf": "#n HF/3-21G\n\nagua\n\n0 1\n O\n H    1    B1\n H    1    B2    2    A1\n\n   B1     0.96000000\n   B2     0.96000000\n   A1   104.50000000\n\n 1 2 1.0 3 1.0\n 2\n 3\n",
    "d.in": "%nproc=4\n#p HF/STO-3G\n\nagua\n\n0 1\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24036480 0.92942173 0.0\n\n",
    "e.inp": "! HF STO-3G\n%paras\n r = 0.96, 1.5, 10\n a = 104.5\nend\n* int 0 1\nO 0 0 0 0 0 0\nH 1 0 0 {r} 0 0\nH 1 2 0 {r} {a} 0\n*\n",
    "f.inp": "! HF STO-3G\n* gzmt 0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5\n*\n",
    "g.mop": " LARGE CHARGE=0\nagua\n\n O 0.0 1 0.0 1 0.0 1\n H 0.96 1 0.0 1 0.0 1\n H -0.24036480 1 0.92942173 1 0.0 1\n",
    "h.in": "TITLE\nagua\nCHARGE 0\nGEOMETRY ANGSTROM\n0.0 0.0 0.0 8.0 o\n0.96 0.0 0.0 1.0 h\n-0.24036480 0.92942173 0.0 1.0 h\nEND\nBASIS STO3G\nENTER\n",
    "i.in": "TITLE\nagua\nZMATRIX ANGSTROM\no\nh 1 r\nh 1 r 2 a\nVARIABLES\nr 0.96\na 104.5\nEND\nBASIS STO3G\nENTER\n",
}


@pytest.mark.parametrize("name", GEOM)
def test_entradas(tmp_path, name):
    (tmp_path / name).write_text(GEOM[name])
    c, f = first(tmp_path / name)
    assert f.symbols == ["O", "H", "H"]
    np.testing.assert_allclose(pdist(f.coords), [0.96, 0.96, 2 * 0.96 * np.sin(np.radians(52.25))], atol=1e-6)
    assert c.charge in (0, None)


def test_geometria_no_checkpoint_e_explicada(tmp_path):
    (tmp_path / "a.gjf").write_text("%chk=a.chk\n#p HF/STO-3G freq geom=allcheck guess=read\n\n")
    with pytest.raises(ReadError, match="checkpoint"):
        load(tmp_path / "a.gjf")


def test_auxiliar_do_xtb_indica_a_saida(tmp_path):
    (tmp_path / "wbo").write_text("           1           2  0.98\n")
    with pytest.raises(ReadError, match="saída do xTB"):
        load(tmp_path / "wbo")


WOUT = """             |                             WANNIER90                             |
                              Lattice Vectors (Ang)
                    a_1    -2.800000   0.000000   2.800000
                    a_2     0.000000   2.800000   2.800000
                    a_3    -2.800000   2.800000   0.000000
 |   Site       Fractional Coordinate          Cartesian Coordinate (Ang)     |
 | Ga   1   0.00000   0.00000   0.00000   |    0.00000   0.00000   0.00000    |
 | As   1   0.25000   0.25000   0.25000   |   -1.40000   1.40000   1.40000    |
                                K-POINT GRID
 Final State
  WF centre and spread    1  ( -0.866253,  1.973841,  1.973841 )     1.10000000
  WF centre and spread    2  ( -1.973841,  0.866253,  1.973841 )     1.20000000
  Sum of centres and spreads ( -2.840094,  2.840094,  3.947682 )     2.30000000
         Spreads (Ang^2)       Omega I      =     2.000000000
        ================       Omega D      =     0.100000000
                               Omega OD     =     0.200000000
 All done: wannier90 exiting
"""


def test_wannier90(tmp_path):
    (tmp_path / "a.wout").write_text(WOUT)
    a, w = load(tmp_path / "a.wout").calculations
    np.testing.assert_allclose(a.frames[0].coords[1], [-1.4, 1.4, 1.4])
    assert w.frames[0].symbols == ["Ga", "As", "X", "X"] and w.value("Espalhamento total") == pytest.approx(2.3)
    assert w.value("Espalhamento invariante (ΩI)") == 2 and w.value("Espalhamento fora da diagonal (ΩOD)") == 0.2


def test_vasprun_interrompido(tmp_path):
    (tmp_path / "vasprun.xml").write_text(VASPRUN)
    c, f = first(tmp_path / "vasprun.xml")
    assert len(c.frames) == 2 and f.formula == "Si2" and c.warnings


E = '<energy><i name="e_fr_energy">-10.8</i><i name="e_wo_entrp">-10.8</i><i name="e_0_energy">-10.8</i></energy>'


def _calc(x):
    s = f"""<structure><crystal><varray name="basis"><v>0 2.7 2.7</v><v>2.7 0 2.7</v><v>2.7 2.7 0</v></varray><i name="volume">39.366</i></crystal>
<varray name="positions"><v>0 0 0</v><v>{x} .25 .25</v></varray></structure>"""
    return s, f"""<calculation>{s}<varray name="forces"><v>0 0 0</v><v>0 0 0</v></varray><varray name="stress"><v>0 0 0</v><v>0 0 0</v><v>0 0 0</v></varray>
{E.join(("<scstep>", "</scstep>"))}{E}</calculation>\n"""


VASPRUN = """<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling><generator><i name="program" type="string">vasp </i><i name="version" type="string">6.3.0 </i></generator>
<incar></incar><kpoints><varray name="kpointlist"><v>0 0 0</v></varray><varray name="weights"><v>1</v></varray></kpoints>
<parameters></parameters>
<atominfo><atoms>2</atoms><types>1</types><array name="atoms"><dimension dim="1">ion</dimension><field type="string">element</field><field type="int">atomtype</field>
<set><rc><c>Si</c><c>1</c></rc><rc><c>Si</c><c>1</c></rc></set></array>
<array name="atomtypes"><dimension dim="1">type</dimension><field>atomspertype</field><field>element</field><field>mass</field><field>valence</field><field>pseudopotential</field>
<set><rc><c>2</c><c>Si</c><c>28.085</c><c>4.0</c><c>PAW_PBE Si 05Jan2001</c></rc></set></array></atominfo>
""" + _calc(0.25)[0].replace("<structure>", '<structure name="initialpos">') + _calc(0.25)[1] + _calc(0.26)[1] + "<calculation><structure><crystal><varray"


@pytest.mark.parametrize("name, atoms, frames, symbols", [
    ("md/Amber/ache.mdcrd", 252, 11, {"C", "H", "N", "O", "S"}),
    ("md/adk_open.coor", 3341, 1, {"C", "H", "N", "O", "S"}),
    ("md/dlpoly/HISTORY_order", 3, 3, {"K"}),
    ("md/martini_dppc_chol_bilayer.gro", None, 1, {"X"}),
    ("md/adk_closed.dms", 3341, 1, {"C", "H", "N", "O", "S"}),
])
def test_amostras_de_dinamica(abrir, name, atoms, frames, symbols):
    c = abrir(name).calculations[0]
    f = c.frames[0]
    assert len(c.frames) == frames and set(f.symbols) == symbols and atoms in (None, len(f.numbers))


@pytest.mark.parametrize("name, electrons", [("abinit/si_ebands/si_DEN.nc", 8), ("abinit/ni_ebands/ni_666k_DEN.nc", 18)])
def test_densidade_do_abinit_integra_os_eletrons(abrir, name, electrons):
    assert abrir(name).calculations[0].volume.integral() == pytest.approx(electrons, abs=0.01)


def test_fonons_do_abinit(abrir):
    c = next(c for c in abrir("abinit/alas_phonons/trf2_5.out_PHBST.nc").calculations if c.modes)
    assert np.sort(c.modes.freqs)[-1] > 340 and c.bands.unit == "cm⁻¹"
    d = next(c.dos for c in abrir("abinit/alas_phonons/trf2_5.out_PHDOS.nc").calculations if c.dos)
    assert np.trapezoid(d.total[0], d.energies) == pytest.approx(6, abs=0.05)


@pytest.mark.parametrize("name", ["abinit.log", "gs_dfpt.abo", "sic_relax_HIST.nc", "si_g0w0/si_g0w0ppm_nband30_SIGRES.nc"])
def test_outras_saidas_do_abinit(abrir, name):
    assert abrir("abinit/" + name).calculations[0].frames[-1].cell is not None
