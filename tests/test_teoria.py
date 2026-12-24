"""Química teórica: cada resultado é comparado a um valor exato, a outro programa ou a uma identidade."""
import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.model import Frame
from lqcviw.io import registry
from lqcviw.science import aromaticity, coordination, fields, hirshfeld, kinetics, localize, reactivity
from lqcviw.science.molecule import symmetry_number


def last(p):
    return registry.load(p).calculations[-1]


# Cinética -------------------------------------------------------------------------------------------

def _transmission(E, v1, v2, w):
    """|T|² pela barreira de Eckart, com ħ = m = 1, integrando a equação de Schrödinger pelo método de Numerov."""
    a, b = v1 - v2, (v1 ** 0.5 + v2 ** 0.5) ** 2
    size = 2 * np.pi * np.sqrt(2) / w / (v1 ** -0.5 + v2 ** -0.5)
    x = np.linspace(2.2 * size, -2.2 * size, 20001)
    y = np.exp(2 * np.pi * x / size)
    h, k1, k2 = x[1] - x[0], np.sqrt(2 * E), np.sqrt(2 * (E - a))
    c = 1 + h * h / 6 * (E[None] - (a * y / (1 + y) + b * y / (1 + y) ** 2)[:, None])
    p, q = np.exp(1j * k2 * x[0]), np.exp(1j * k2 * x[1])
    for i in range(1, len(x) - 1):
        p, q = q, ((12 - 10 * c[i]) * q - c[i - 1] * p) / c[i + 1]
    e, f = np.exp(1j * k1 * x[-2]), np.exp(1j * k1 * x[-1])
    incoming = (q / f.conj() - p / e.conj()) / (f / f.conj() - e / e.conj())
    return k2 / k1 / abs(incoming) ** 2


def test_tunel_de_eckart():
    from lqcviw.core.units import C, HARTREE_CM, KB, H
    kt = KB * 300 / (H * C * 100)
    for u, v1, v2 in ((3, 15, 24), (5, 12, 20), (6, 20, 14)):       # em unidades de k_B T
        E = np.linspace(max(0, v1 - v2) + 1e-4, v1 + 25, 400)
        exact = np.trapezoid(_transmission(E, v1, v2, u) * np.exp(v1 - E), E)
        assert kinetics.eckart(u * kt, v1 * kt / HARTREE_CM, v2 * kt / HARTREE_CM, 300) == pytest.approx(exact, rel=2e-3)


def test_efeito_isotopico(arq):
    r, ts = (kinetics.Species.of(last(arq(f"hcn_hnc/{n}/resultado.lqcres")), n) for n in ("hcn", "ts"))
    p = kinetics.Species.of(last(arq("hcn_hnc/hnc/resultado.lqcres")), "hnc")
    h = [int(np.flatnonzero(q.frame.numbers == 1)[0]) for q in (r, ts, p)]
    kie = lambda T, **k: kinetics.isotope_effect([r], ts, [[i] for i in h], 2.01410177784, T, [p], **k)[0]
    assert kie(298.15) == pytest.approx(3.10, abs=0.05)
    assert kie(298.15, kind="eckart") > kie(298.15)
    # Bigeleisen: em temperatura alta sobra a razão entre as frequências imaginárias.
    assert kie(20000.0) == pytest.approx(abs(ts.reference().imaginary / ts.labelled([h[1]], 2.01410177784).imaginary), rel=2e-3)


def test_arrhenius_e_ciclo():
    from lqcviw.core.units import HARTREE_KCAL, KB, H, R
    T = np.linspace(250, 400, 8)
    ea, ln_a, r2 = kinetics.arrhenius(T, 1e12 * np.exp(-0.03 / (3.1668115634556e-6 * T)))
    assert ea == pytest.approx(0.03, rel=1e-5) and ln_a == pytest.approx(np.log(1e12)) and r2 == pytest.approx(1)
    # Um só intermediário e um só TS: TOF = k_B T/h · exp(−ΔG‡/RT) para reação muito exergônica.
    g = np.array([0, 20, -30]) / HARTREE_KCAL
    tof, span, i, t, control = kinetics.energetic_span(["mínimo", "sela", "mínimo"], g)
    assert span * HARTREE_KCAL == pytest.approx(20) and (i, t) == (0, 1) and control == pytest.approx({0: 1, 1: 1})
    assert tof == pytest.approx(KB * 298.15 / H * np.exp(-20 * 4184 / (R * 298.15)), rel=1e-6)


# Simetria -------------------------------------------------------------------------------------------

def test_numero_de_simetria(arq):
    a = np.arange(6) * np.pi / 3
    benzene = Frame([6] * 6 + [1] * 6, np.vstack([np.c_[r * np.cos(a), r * np.sin(a), 0 * a] for r in (1.39, 2.47)]))
    t = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 0.629
    assert symmetry_number(benzene) == 12
    assert symmetry_number(Frame([6, 1, 1, 1, 1], np.vstack([[0, 0, 0], t]))) == 12
    assert symmetry_number(Frame([8, 1, 1], [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])) == 2
    assert symmetry_number(Frame([7, 7], [[0, 0, 0], [0, 0, 1.1]])) == 2


# Hirshfeld e reatividade ----------------------------------------------------------------------------

def test_atomos_livres():
    r = np.geomspace(1e-3, 24, 800)
    for z in (1, 6, 8, 17, 26, 53, 79):
        rho = hirshfeld.free_atoms(np.c_[r, 0 * r, 0 * r], np.zeros((1, 3)), [z])[:, 0]
        assert np.trapezoid(rho * 4 * np.pi * r ** 3, np.log(r)) == pytest.approx(z, abs=0.01)
    h = hirshfeld.free_atoms(np.array([[1.0, 0, 0]]), np.zeros((1, 3)), [1])[0, 0]
    assert h == pytest.approx(np.exp(-2) / np.pi, rel=2e-3)
    with pytest.raises(ValueError):
        hirshfeld.free_atoms(np.zeros((1, 3)), np.zeros((1, 3)), [100])


def test_cargas_de_hirshfeld(arq):
    w = last(arq("agua_cation_uhf/orbitais.molden")).wavefunction
    q, s, n = hirshfeld.charges(w)
    assert q.sum() == pytest.approx(1, abs=5e-3) and s.sum() == pytest.approx(1, abs=5e-3) and n == pytest.approx(9, abs=5e-3)
    assert q[1] == pytest.approx(q[2], abs=1e-4)


def test_reatividade(arq):
    c = last(arq("formaldeido_fukui/resultado.lqcres"))
    r = c.reactivity
    assert r.ionization * 27.211386 == pytest.approx(10.88, abs=0.2)        # experimental, 10,88 eV
    assert r.fukui.sum(0) == pytest.approx([1, 1], abs=2e-3)
    assert r.fukui[:, 0].argmax() == 0 and r.fukui[:, 1].argmax() == 1      # nucleófilo ataca o C; eletrófilo, o O
    f = reactivity.fukui_frontier(c.wavefunction)
    assert f.sum(0) == pytest.approx([1, 1], abs=2e-3) and f[:, 0].argmax() == 0 and f[:, 1].argmax() == 1
    i = reactivity.indices(0.4, 0.1)
    assert i["Potencial químico"][0] == -0.25 and i["Dureza"][0] == pytest.approx(0.3) and i["Eletrofilicidade"][0] == pytest.approx(0.25 ** 2 / 0.6)
    assert i["Poder doador"][0] - i["Poder aceitador"][0] == pytest.approx(0.25)     # ω⁻ − ω⁺ = χ
    with pytest.raises(ValueError):
        reactivity.indices(0.1, 0.2)
    # A superfície usa as três densidades e integra a zero no descritor dual.
    v = fields.compute(c.wavefunction, "fukui+", None, 0.25, 5.0)
    assert v.values.sum() * (0.25 / 0.529177) ** 3 == pytest.approx(1, abs=0.05)
    assert reactivity.koopmans(c.orbitals)[0] < r.ionization


def test_orbitais_localizados(arq):
    for f in ("formaldeido_b3lyp/orbitais.molden", "agua_cation_uhf/orbitais.molden"):
        w = last(arq(f)).wavefunction
        loc, orb, names, pops = localize.pipek_mezey(w)
        assert np.abs(loc.dm("total") - w.dm("total")).max() < 1e-10
        S = w.overlap()
        for c in loc.coefs:
            assert np.abs(c @ S @ c.T - np.eye(len(c))).max() < 1e-6
    w = last(arq("formaldeido_b3lyp/orbitais.molden")).wavefunction
    names = localize.pipek_mezey(w)[2][0]
    assert sorted(names[:8]) == ["caroço C2", "caroço O1", "ligação C2–H3", "ligação C2–H4", "ligação O1–C2", "ligação O1–C2", "par isolado O1", "par isolado O1"]


def test_orbitais_intrinsecos(tmp_path):
    """Cargas IAO iguais às do PySCF e ligações de três centros no diborano; a densidade não muda."""
    gto = pytest.importorskip("pyscf.gto")
    from pyscf import lo, scf
    from pyscf.tools import molden
    b2h6 = "B 0 0 .88; B 0 0 -.88; H 0 .97 0; H 0 -.97 0; H 1.04 0 1.47; H -1.04 0 1.47; H 1.04 0 -1.47; H -1.04 0 -1.47"
    for atoms, spin in ((b2h6, 0), ("O 0 0 0; H 0 0 .97", 1)):
        m = gto.M(atom=atoms, basis="def2-svp", spin=spin, verbose=0)
        f = (scf.UHF if spin else scf.RHF)(m).run()
        molden.from_scf(f, str(tmp_path / "a.molden"))
        w = last(tmp_path / "a.molden").wavefunction
        q, s = localize.iao_charges(w)
        S, ref = m.intor("int1e_ovlp"), m.atom_charges().astype(float)
        at = [int(t.split()[0]) for t in lo.iao.reference_mol(m).ao_labels()]
        for C, n in ([(f.mo_coeff[k][:, f.mo_occ[k] > 0], 1) for k in (0, 1)] if spin else [(f.mo_coeff[:, f.mo_occ > 0], 2)]):
            A = lo.vec_lowdin(lo.iao.iao(m, C), S)
            ref -= n * np.bincount(at, ((A.T @ S @ C) ** 2).sum(1), m.natm)
        assert np.allclose(q, ref, atol=1e-9) and (s is None) == (not spin)
        loc, _, names, share = localize.ibo(w)
        assert np.abs(loc.dm("total") - w.dm("total")).max() < 1e-10
        assert np.allclose(share[0][np.array(w.occ[0]) > 0].sum(1), 1)
        if not spin:
            assert sorted(n for n in names[0] if "desl" in n) == ["deslocalizado B1–B2–H3", "deslocalizado B1–B2–H4"]
    w.numbers = np.array([92, 1])
    with pytest.raises(ValueError, match="referência para U"):
        localize.iao_charges(w)


# Coordenação ----------------------------------------------------------------------------------------

def test_medidas_de_forma():
    s = coordination.SHAPES
    assert coordination.shape_measure(s[4]["Tetraédrica"], s[4]["Quadrada plana"]) == pytest.approx(33.33, abs=0.01)     # valores publicados (SHAPE)
    assert coordination.shape_measure(s[6]["Octaédrica"], s[6]["Prisma trigonal"]) == pytest.approx(16.74, abs=0.01)
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    p = np.array(s[6]["Octaédrica"])[[3, 1, 5, 0, 2, 4]] @ q * 2.1
    assert coordination.shape_measure(p, s[6]["Octaédrica"]) == pytest.approx(0, abs=1e-9)


def _complex(vectors, metal=28, ligand=17, d=2.2):
    from lqcviw.core.model import Bond
    f = Frame([metal] + [ligand] * len(vectors), np.vstack([[0, 0, 0], np.array(vectors) * d]))
    return f, [Bond(0, k + 1, 1.0, "coordination") for k in range(len(vectors))]


def test_indices_de_geometria():
    s = coordination.SHAPES
    at = lambda n, k: coordination.sphere(*_complex(s[n][k]), 0)
    assert (at(4, "Tetraédrica").tau4, at(4, "Tetraédrica").tau4p) == pytest.approx((1, 1)) and at(4, "Quadrada plana").tau4 == pytest.approx(0, abs=1e-6)
    assert at(5, "Bipirâmide trigonal").tau5 == pytest.approx(1) and at(5, "Pirâmide quadrada (octaedro sem um vértice)").tau5 == pytest.approx(0, abs=1e-6)
    assert at(6, "Octaédrica").sigma == pytest.approx(0, abs=1e-5) and at(6, "Prisma trigonal").sigma > 100
    with pytest.raises(ValueError):
        coordination.sphere(*_complex(s[2]["Linear"][:1]), 0)


def test_volume_enterrado(arq):
    # Uma esfera que toca o centro: volume da interseção de duas esferas, com fórmula fechada.
    f = Frame([28, 17], [[0, 0, 0], [0, 0, 3.0]])
    b = coordination.buried_volume(f, 0, scale=1.0, step=0.05)
    R, r, d = 3.5, 1.75, 3.0
    v = np.pi * (R + r - d) ** 2 * (d * d + 2 * d * (r + R) - 3 * (r - R) ** 2) / (12 * d)
    from lqcviw.core import elements as el
    if el.VDW[17] == r:
        assert b.percent == pytest.approx(100 * v / (4 / 3 * np.pi * R ** 3), abs=0.1)
    assert np.ptp(b.quadrants) < 0.1 and np.nanmax(b.height) <= 0
    c = last(arq("complexos/aucl_pph3.xyz"))
    f = c.frames[-1]
    bonds = perceive(f)
    au, p, cl = (int(np.flatnonzero(f.numbers == z)[0]) for z in (79, 15, 17))
    b = coordination.buried_volume(f, au, exclude=(cl,), axis=(p,))
    assert 27 < b.percent < 37      # PPh₃ em complexos de Au(I): cerca de 30 a 35%
    assert 135 < coordination.cone_angle(f, bonds, au, p)[0] < 170


def test_cone_de_tolman():
    x = 1.42 * np.array([[np.sin(np.radians(122.7)) * np.cos(a), np.sin(np.radians(122.7)) * np.sin(a), -np.cos(np.radians(122.7))] for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
    f = Frame([15, 1, 1, 1, 28], np.vstack([[0, 0, 0], x, [0, 0, -2.28]]))
    assert coordination.cone_angle(f, perceive(f), 4, 0)[0] == pytest.approx(87, abs=2)      # PH₃ de Tolman


# Aromaticidade --------------------------------------------------------------------------------------

def test_homa_e_nics(arq):
    c = last(arq("benzeno_nics/resultado.lqcres"))
    f = c.frames[-1]
    r, = aromaticity.rings(f, perceive(f))
    assert len(r.atoms) == 6 and r.homa == pytest.approx(1, abs=0.01) and r.planarity < 1e-6
    (atoms, v), = c.nics
    assert atoms == r.atoms
    assert v[0] == pytest.approx(-9.7, abs=0.4) and v[3] == pytest.approx(-29, abs=1.5)     # literatura, B3LYP/6-31G(d) e bases maiores
    a = np.arange(6) * np.pi / 3
    chair = Frame([6] * 6, np.c_[1.45 * np.cos(a), 1.45 * np.sin(a), 0.25 * (-1) ** np.arange(6)])
    r, = aromaticity.rings(chair, perceive(chair))
    assert r.homa < -1 and r.planarity > 0.2


def test_energia_de_interacao(arq):
    c = last(arq("dimero_agua/resultado.lqcres"))
    cp, raw, bsse = (c.value(k) for k in ("ΔE interação (CP)", "ΔE interação", "BSSE"))
    assert cp - raw == pytest.approx(bsse) and bsse > 0
    assert cp == pytest.approx(-5.0, abs=0.7)       # referência CCSD(T): −5,0 kcal/mol
    assert "D3(BJ)" in c.method


def test_orbitais_naturais_de_transicao(arq):
    t = last(arq("formaldeido_nto/resultado.lqcres")).transitions
    assert all(t.nto)
    for f, parts in zip(t.nto, t.parts):
        assert sum(p[3] for p in parts) == pytest.approx(1, abs=0.05)
        w = last(f).wavefunction
        assert w.occ[0][0::2] == pytest.approx(w.occ[0][1::2]) and w.occ[0][0::2].sum() == pytest.approx(1, abs=0.05)
        assert np.abs(w.coefs[0] @ w.overlap() @ w.coefs[0].T - np.eye(len(w.coefs[0]))).max() < 1e-6


# Dinâmica -------------------------------------------------------------------------------------------

def test_difusao_e_espectro_da_trajetoria():
    from lqcviw.science import dynamics
    # Passeio aleatório com D conhecido: ⟨Δx²⟩ = 2 D Δt em cada eixo.
    D, dt = 2.3e-5, 0.05        # cm²/s, ps
    steps = np.random.default_rng(3).normal(scale=np.sqrt(2 * D * 1e4 * dt), size=(3000, 300, 3))
    d, r2 = dynamics.diffusion(*dynamics.msd(np.cumsum(steps, 0)[::10], dt * 10))
    assert d == pytest.approx(D, rel=0.10) and r2 > 0.99
    # Oscilador a 1800 cm⁻¹ e translação: um único pico, no lugar certo.
    t = np.arange(4000) * 0.5
    x = np.zeros((4000, 2, 3))
    q = 0.05 * np.cos(2 * np.pi * 1800 * 299792458e2 * 1e-15 * t)
    x[:, 0, 0], x[:, 1, 0] = 16 / 28 * q, -12 / 28 * q + 1.2
    nu, s = dynamics.vibrational_dos(x + 0.001 * t[:, None, None], 0.5, [12.0, 16.0])
    assert nu[s.argmax()] == pytest.approx(1800, abs=5) and np.trapezoid(s, nu) == pytest.approx(1)
