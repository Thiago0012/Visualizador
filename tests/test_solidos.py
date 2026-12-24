"""Ligação em sólidos (LOBSTER), massa efetiva e equação de estado."""
from pathlib import Path

import numpy as np
import pytest

from lqcviw.io.periodic import HBAR2_ME, Bands
from lqcviw.io.registry import load
from lqcviw.science import eos

DADOS = Path(__file__).parent / "dados/lobster"


def test_cohp_do_gaas(arq):
    c = load(arq("lobster_gaas/COHPCAR.lobster.gz")).calculations[0]
    b = c.cohp
    assert b.kind == "COHP" and b.fermi == 2.31259 and [p[:2] for p in b.pairs] == [(0, 1)]
    assert b.totals[0, 0] == -4.36062              # valor que o AbiPy publica para o mesmo cálculo
    assert len(b.orbitals[0]) == 16
    assert sum(q[2][0] for q in b.orbitals[0]) == pytest.approx(b.totals[0, 0], abs=1e-3)       # os orbitais somam o par
    assert np.allclose(sum(q[1] for q in b.orbitals[0]), b.curves[:, 0], atol=2e-4)
    f = c.frames[0]
    s = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ f.cell
    assert np.linalg.norm(f.coords[1] + s - f.coords[0], axis=1).min() == pytest.approx(b.pairs[0][2], abs=1e-4)


def test_cohp_com_spin_e_coop():
    b = load(DADOS / "Fe/COHPCAR.lobster").calculations[0].cohp
    assert b.totals.shape == (2, 2) and b.pairs[1][:2] == (7, 8) and b.totals[:, 1].tolist() == [-0.28485, -0.58279]
    b = load(DADOS / "Bi2Se3/COOPCAR.lobster").calculations[0].cohp
    assert b.kind == "COOP" and len(b.pairs) == 11 and b.totals[0, 0] == 0.14245


def test_cohp_sem_geometria_ou_truncado(tmp_path):
    t = (DADOS / "Fe/COHPCAR.lobster").read_text()
    (tmp_path / "COHPCAR.lobster").write_text(t)
    with pytest.raises(Exception, match="falta a geometria"):
        load(tmp_path / "COHPCAR.lobster")
    (tmp_path / "POSCAR").write_text((DADOS / "Bi2Se3/POSCAR").read_text())         # outro cristal: não serve
    with pytest.raises(Exception, match="falta a geometria"):
        load(tmp_path / "COHPCAR.lobster")
    (tmp_path / "POSCAR").write_text((DADOS / "Fe/POSCAR").read_text())
    (tmp_path / "COHPCAR.lobster").write_text(t[:len(t) // 2])
    with pytest.raises(Exception, match="truncado"):
        load(tmp_path / "COHPCAR.lobster")


def test_listas_e_dos_do_lobster(tmp_path):
    (tmp_path / "POSCAR").write_text((DADOS / "Fe/POSCAR").read_text())
    head = "  COHP#  atomMU  atomNU     distance     translation  ICOHP (at) eF   for spin  {}\n"
    row = "      1     Fe8     Fe7      2.83189       0   0   0       {}\n      2     Fe8     Fe9      2.45249       0   0   0       {}\n"
    (tmp_path / "ICOHPLIST.lobster").write_text(head.format(1) + row.format(-0.10218, -0.28485) + head.format(2) + row.format(-0.19701, -0.58279))
    b = load(tmp_path / "ICOHPLIST.lobster").calculations[0].cohp
    assert b.curves is None and b.totals.tolist() == [[-0.10218, -0.28485], [-0.19701, -0.58279]]
    (tmp_path / "ICOOPLIST.lobster").write_text("COOP#  atomMU  atomNU  distance  ICOOP (at) eF  No.Bonds\n 1 Fe1 Fe2 2.45249 0.12345 4\n")     # versão 2
    assert load(tmp_path / "ICOOPLIST.lobster").calculations[0].cohp.totals.tolist() == [[0.12345]]
    e = np.linspace(-5, 5, 6)
    block = lambda h, cols: h + "\n" + "\n".join(" ".join(f"{v:.5f}" for v in (x, *cols)) for x in e)
    atoms = [block("5.0 -5.0 6 0.0 1.0; Z= 26; 4s 3d_xy 3d_yz", (0.1, 0.2, 0.3))] * 16
    (tmp_path / "DOSCAR.lobster").write_text("\n".join(["16 16 1 0", "x", "x", "CAR", "LOBSTER", block("5.0 -5.0 6 0.0 1.0", (9.6, 1.0)), *atoms]) + "\n")
    d = load(tmp_path / "DOSCAR.lobster").calculations[0].dos
    assert np.allclose(d.partial[3, "d"], 0.5) and np.allclose(d.partial[3, "s"], 0.1) and np.allclose(sum(d.partial.values()), d.total)


def test_massa_efetiva(arq):
    k = np.linspace(0, 0.5, 26)
    x = 2 * k                       # Å⁻¹
    val, con = -HBAR2_ME * x ** 2 / (2 * 0.5), 1 + HBAR2_ME * (x - 0.6) ** 2 / (2 * 0.2)
    b = Bands(np.c_[k, 0 * k, 0 * k], np.stack([val, con], 1)[None], np.tile([1.0, 0.0], (26, 1))[None], path=x, ticks=[(0, "Γ"), (25, "X")])
    m = b.masses()
    assert [(q[0], q[3]) for q in m] == [("lacuna", 0), ("elétron", 1)]
    assert m[0][4] == pytest.approx(0.5, rel=1e-6) and m[1][4] == pytest.approx(0.2, rel=1e-6)
    q = load(arq("programas/quantum_espresso/si.bands.out")).calculations[0].bands.masses()
    long = next(t[4] for t in q if t[0] == "elétron")
    assert 0.90 < long < 1.0                        # massa longitudinal do silício: 0,92 medida, 0,95 em DFT
    assert sorted(round(t[4], 2) for t in q if t[0] == "lacuna" and t[2] == "Γ–X") == [0.18, 0.27, 0.27]


@pytest.mark.parametrize("model, name", [("bm", "birchmurnaghan"), ("murnaghan", "murnaghan"), ("vinet", "vinet")])
def test_equacao_de_estado_igual_a_do_ase(model, name):
    from ase.eos import EquationOfState
    v = np.linspace(34, 47, 9)
    e = eos.energy("vinet", v, -10.8, 40.9, 0.55, 4.3) + 2e-4 * np.sin(7 * v)
    f, (v0, e0, b0) = eos.fit(v, e, model), EquationOfState(v, e, name).fit()
    assert f.v0 == pytest.approx(v0, rel=1e-6) and f.e0 == pytest.approx(e0, abs=1e-7) and f.b0 == pytest.approx(b0, rel=1e-5)
    h = 1e-4
    assert np.allclose(-(f.curve(v + h) - f.curve(v - h)) / (2 * h) * eos.GPA, f.pressure(v), atol=1e-6)


def test_pressao_de_transicao_e_a_tangente_comum():
    v, w = np.linspace(34, 47, 9), np.linspace(24, 34, 9)
    a, b = eos.fit(v, eos.energy("bm", v, -10.8, 40.9, 0.6, 4)), eos.fit(w, eos.energy("bm", w, -10.5, 30, 0.7, 4))
    p = eos.transition(a, b)
    x, y = a.volume(p), b.volume(p)
    assert p == pytest.approx((b.curve(y) - a.curve(x)) / (x - y) * eos.GPA, rel=1e-6)
    with pytest.raises(ValueError, match="5 volumes"):
        eos.fit([1, 2, 3], [1, 0, 1])
    with pytest.raises(ValueError, match="não tem mínimo"):
        eos.fit(v, -(v - 40) ** 2)


def test_texto_da_equacao_de_estado():
    q = eos.parse("diamante ; 2\n36,2 ; −10,741\n38.5 -10.808\n\nbeta estanho\n24 -10.4  # comentário")
    assert q == [("diamante", 2.0, [36.2, 38.5], [-10.741, -10.808]), ("beta estanho", 1.0, [24.0], [-10.4])]
    with pytest.raises(ValueError, match="linha 1"):
        eos.parse("1 2 3")


def test_sterimol_igual_ao_morfeus():
    """Valores do morfeus 0.8.0 para as mesmas geometrias e raios: metila e t-butila ideais (C–C 1,54 Å; C–H 1,09 Å; tetraédricos)."""
    from lqcviw.core.model import Frame
    from lqcviw.science.coordination import sterimol
    t = 1 / np.sqrt(3)
    v = np.array([[t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]])
    x = [1.09 * v[0], np.zeros(3), *(1.09 * v[1:])]
    s = sterimol(Frame(np.array([1, 6, 1, 1, 1]), np.array(x)), 0, 1, [1, 2, 3, 4])
    assert s.narrow == pytest.approx(1.7, abs=1e-6)                                 # só o carbono limita
    assert s.wide == pytest.approx(1.09 * np.sin(np.arccos(-1 / 3)) + 1.10, abs=1e-6)
    assert s.length == pytest.approx(1.09 + max(1.7, 1.09 / 3 + 1.10) + 0.40, abs=1e-6)
    assert abs(s.directions[1] @ s.directions[0]) < 1e-9 and abs(s.directions[2] @ s.directions[0]) < 1e-9
