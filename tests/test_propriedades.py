"""RPE, hiperpolarizabilidade, VCD e constantes elásticas: comparação com outros programas, com a solução exata ou com a literatura."""
import gzip
import os
import re
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.elements import SYMBOLS
from lqcviw.io import report
from lqcviw.io.registry import load
from lqcviw.science import elastic, epr, nlo, spectra

ROOT = Path(__file__).resolve().parents[1]
CC = ROOT / "vendor/cclib/data"


def last(p):
    return load(p).calculations[-1]


def cclib(name):
    p = CC / name
    if not p.is_file():
        pytest.skip("dados de teste do cclib ausentes")
    return p


# RPE ------------------------------------------------------------------------------------------------

def test_hiperfina_igual_a_do_gaussian():
    c = last(cclib("FChk/basicGaussian16/dvb_un_sp.fchk"))
    L = cclib("Gaussian/basicGaussian16/dvb_un_sp.log").read_text().splitlines()
    n = len(c.frames[-1].numbers)
    i = max(k for k, ln in enumerate(L) if "Isotropic Fermi Contact Couplings" in ln)
    ref = np.array([[float(x) for x in ln.split()[-4:]] for ln in L[i + 2:i + 2 + n]])      # ua, MHz, G, 10⁻⁴ cm⁻¹
    i = max(k for k, ln in enumerate(L) if "Anisotropic Spin Dipole Couplings in Principal Axis System" in ln)
    t = np.array([float(m[1]) for ln in L[i:] if (m := re.search(r"B(?:aa|bb|cc)\s+\S+\s+(-?\d+\.\d+)", ln))]).reshape(-1, 3)
    got = epr.couplings(c.wavefunction, [SYMBOLS[z] for z in c.frames[-1].numbers])
    assert len(got) == n
    iso = np.array([np.trace(a) / 3 for *_, a in got])
    assert np.abs([g[2] for g in got] - ref[:, 0]).max() < 2e-5
    assert np.abs(iso - ref[:, 1]).max() < 0.01
    assert np.abs(iso / (epr.GE * epr.BETA) * 10 - ref[:, 2]).max() < 0.005
    assert np.abs(np.array([np.linalg.eigvalsh(a - np.eye(3) * np.trace(a) / 3) for *_, a in got]) - t).max() < 0.01


def _exact(spin, a, ghz):
    """Campos de ressonância de um elétron e um núcleo por diagonalização do hamiltoniano completo."""
    from scipy.optimize import brentq
    S, I = epr._spin_matrices(0.5), epr._spin_matrices(spin)
    n = int(2 * spin + 1)
    h, z = sum(a * np.kron(x, y) for x, y in zip(S, I)), np.kron(S[2], np.eye(n)) * epr.GE * epr.BETA

    def gap(b, k):
        w = np.linalg.eigvalsh(h + b * z)
        return w[n + k] - w[n - 1 - k] - ghz * 1e3
    return np.sort([brentq(gap, 150, 600, args=(k,)) for k in range(n)])


@pytest.mark.parametrize("isotope,a", [("51V", 300.0), ("55Mn", 250.0), ("1H", 60.0)])
def test_solucao_em_segunda_ordem(isotope, a):
    x, w = epr.solution(epr.System(nuclei=epr.parse(f"1 {isotope} ; {a}")), 9.5)
    assert np.abs(np.sort(x) - _exact(epr.NUCLEI[isotope][0], a, 9.5)).max() < 0.02
    assert w.sum() == pytest.approx(1)


def test_nucleos_equivalentes():
    b, w = epr.solution(epr.System(nuclei=epr.parse("3 1H ; −0,01")), 9.5)       # sem segunda ordem apreciável
    k = np.round((b - b.mean()) / (0.01 / (epr.GE * epr.BETA)) * 2).astype(int)
    assert {int(q): round(float(w[k == q].sum()), 6) for q in set(k)} == {-3: 0.125, -1: 0.375, 1: 0.375, 3: 0.125}
    assert sum(m * (2 * f + 1) for f, m in epr.totals(1, 4)) == 3 ** 4


def test_po_axial_e_tripleto():
    x = np.linspace(280, 345, 6500)
    y = epr.powder(epr.System(g=np.diag([2.05, 2.05, 2.3])), 9.5, x)
    c = np.linspace(0, 1, 400001)
    g = np.sqrt(2.05 ** 2 * (1 - c ** 2) + 2.3 ** 2 * c ** 2)
    ref = np.trapezoid((2.05 ** 2 * 2.3 ** 2 / g ** 2 + 2.05 ** 2) / 4 / (g * epr.BETA), c)
    assert np.trapezoid(y, x) == pytest.approx(ref, rel=1e-4)
    on = x[y > 0]
    assert on[0] == pytest.approx(9500 / (2.3 * epr.BETA), abs=0.05) and on[-1] == pytest.approx(9500 / (2.05 * epr.BETA), abs=0.05)
    # Tripleto axial: as bordas ficam em B₀ ± D/gβ e os máximos em B₀ ± D/2gβ, mais segunda ordem.
    d = 0.02 * epr.CM
    x = np.linspace(300, 380, 8000)
    y = epr.powder(epr.System(1.0, d=d), 9.5, x)
    b0, z = 9500 / (epr.GE * epr.BETA), d / (epr.GE * epr.BETA)
    on = x[y > 0]
    assert on[0] == pytest.approx(b0 - z, abs=0.2) and on[-1] == pytest.approx(b0 + z, abs=0.2)
    assert x[np.argmax(y * (x < b0))] == pytest.approx(b0 - z / 2, abs=0.6)


@pytest.mark.parametrize("s,geff", [(1.5, 4.0), (2.5, 6.0)])
def test_spin_alto_com_d_grande(s, geff):
    """Dubleto ±1/2 isolado: g efetivo perpendicular de 4 (S = 3/2) e 6 (S = 5/2)."""
    x, y, _ = epr.spectrum(epr.System(s, d=10 * epr.CM), 9.5, 1.0, (50, 400), solid=True, temperature=10)
    assert 9500 / epr.BETA / x[np.argmax(np.abs(y))] == pytest.approx(geff, abs=0.06)


def test_ajuste_e_entrada_invalida():
    s = epr.System(nuclei=epr.parse("3 1H ; −64,5\n1 14N ; 30"))
    x, y, _ = epr.spectrum(s, 9.5, 0.12)
    start = epr.System(g=np.eye(3) * (epr.GE + 2e-4), nuclei=epr.parse("3 1H ; −63,5\n1 14N ; 31"))
    q, w, r = epr.fit(start, 9.5, 0.15, x, y + np.random.default_rng(0).normal(0, 0.02, len(y)))
    assert abs(q.nuclei[0].iso + 64.5) < 0.3 and abs(q.nuclei[1].iso - 30) < 0.3 and w == pytest.approx(0.12, abs=0.01) and r > 0.95
    for t in ("3 1H", "1 12C ; 3", "1 1H ; a", "1 1H ; 1 2", "0 1H ; 3"):
        with pytest.raises(ValueError):
            epr.parse(t)
    with pytest.raises(ValueError):
        epr.couplings(last(ROOT / "exemplos/formaldeido_b3lyp/orbitais.molden").wavefunction, list("COHH"))


# Hiperpolarizabilidade ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["Gaussian/basicGaussian16/Trp_polar.log", "Gaussian/basicGaussian09/Trp_polar.log", "FChk/basicGaussian16/Trp_polar.fchk"])
def test_beta_do_gaussian(name):
    d = load(cclib(name))
    report.attach(d)
    c = d.calculations[-1]
    assert c.value("Polarizabilidade isotrópica") == pytest.approx(74.1242, abs=1e-3)
    assert c.value("Anisotropia da polarizabilidade") == pytest.approx(66.2059, abs=1e-3)
    assert 0.6 * c.value("Hiperpolarizabilidade β total") == pytest.approx(51.5144, abs=1e-3)      # “||” impresso
    assert c.value("Hiperpolarizabilidade β∥") == pytest.approx(-23.7296, abs=1e-3)                # “|| (z)” na orientação do dipolo


def test_beta_hrs_de_um_componente():
    """Molécula linear com um só β_zzz: ⟨β²_ZZZ⟩ = β²/7, ⟨β²_XZZ⟩ = β²/35 e razão 5."""
    b = np.zeros((3, 3, 3))
    b[2, 2, 2] = 10
    h, r = nlo.hrs(b)
    assert h == pytest.approx(10 * np.sqrt(6 / 35)) and r == pytest.approx(5)


def test_beta_calculado_contra_o_dipolo_no_campo():
    from pyscf import gto, scf

    from lqcviw.engines.polar import hyperpolarizability

    def build():
        return scf.RHF(gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0))

    def dipole(f):
        q = build()
        h = q.get_hcore() + f * q.mol.intor("int1e_r")[2]
        q.get_hcore, q.conv_tol = (lambda *_: h), 1e-12
        q.kernel()
        return q.dip_moment(unit="AU", verbose=0)[2]
    b, err = hyperpolarizability(build)
    assert err < 0.01
    assert b[2, 2, 2] == pytest.approx((dipole(0.004) + dipole(-0.004) - 2 * dipole(0)) / 0.004 ** 2, rel=2e-3)


def test_ir_e_raman_do_fchk():
    a, b = last(cclib("FChk/basicGaussian16/dvb_raman.fchk")).modes, last(cclib("Gaussian/basicGaussian16/dvb_raman.out")).modes
    assert np.abs(a.freqs - b.freqs).max() < 1e-3 and np.abs(a.ir - b.ir).max() < 1e-3
    assert np.abs(a.raman - b.raman).max() < 1e-2 and np.nanmax(np.abs(a.depolarization - b.depolarization)) < 1e-3


# VCD ------------------------------------------------------------------------------------------------

def test_vcd(tmp_path):
    """Saída real com as linhas de VCD acrescentadas no formato do Gaussian: não há arquivo de VCD livre no conjunto de teste."""
    L, k = [], 0
    for ln in gzip.open(ROOT / "exemplos/programas/gaussian/dvb_ir.log.gz", "rt").read().splitlines():
        L.append(ln)
        if ln.startswith(" IR Inten    --"):
            n = len(ln.split("--")[1].split())
            L += [" Dip. str.   --" + "".join(f"{1.0:12.4f}" for _ in range(n)), " Rot. str.   --" + "".join(f"{(-1) ** q * (q + 1):12.4f}" for q in range(k, k + n)), " E-M angle   --" + "".join(f"{90.0:12.4f}" for _ in range(n))]
            k += n
    p = tmp_path / "vcd.log"
    p.write_text("\n".join(L))
    m = last(p).modes
    assert m.vectors is not None and len(m.vcd) == len(m.freqs) == k and m.vcd[1] == -2 and m.vcd[-1] == (-1) ** (k - 1) * k
    sp = spectra.vcd(m)
    x = np.linspace(*spectra.limits(sp), 40000)
    y = spectra.curve(sp, x)
    assert np.trapezoid(y[x > 1] / x[x > 1], x[x > 1]) == pytest.approx(sp.heights.sum() * 1e-4 / 22.97, rel=1e-3)


# Constantes elásticas --------------------------------------------------------------------------------

SI = "165.7 63.9 63.9 0 0 0\n165.7 63.9 0 0 0\n165.7 0 0 0\n79.6 0 0\n79.6 0\n79.6"


def test_silicio():
    """Constantes de J. J. Hall (1967); E por direção em W. A. Brantley (1973)."""
    c = elastic.parse(SI)
    m = elastic.moduli(c)
    r = np.sqrt
    assert np.allclose(elastic.young(c, [[1, 0, 0], [1 / r(2), 1 / r(2), 0], [1 / r(3)] * 3]), [130.1, 169.1, 187.9], atol=0.2)
    assert m.bulk == pytest.approx((97.83,) * 3, abs=0.01) and m.zener == pytest.approx(1.564, abs=1e-3) and m.stable
    assert elastic.debye(m, 2.329, 8, 8 * 28.0855)[3] == pytest.approx(645, abs=8)
    d = elastic.sphere(20)
    assert np.allclose(elastic.compressibility(c, d), 1e3 / 3 / m.bulk[0])
    g = elastic.shear(c, d)
    assert g[0].min() == pytest.approx(50.9, abs=0.1) and g[1].max() == pytest.approx(79.6, abs=0.1)


def test_elastica_entradas_e_vasp():
    full = elastic.parse(SI)
    assert np.allclose(elastic.parse("\n".join(";".join(str(v).replace(".", ",") for v in r) for r in full)), full)
    for t in ("1 2 3", "1 2 x 4 5 6\n" * 6):
        with pytest.raises(ValueError):
            elastic.parse(t)
    assert not elastic.moduli(np.diag([1.0, 1, 1, 1, 1, -1])).stable
    c = np.diag([10.0, 20, 30, 4, 5, 6])          # o VASP escreve XY antes de YZ e ZX, em kbar
    o = [0, 1, 2, 5, 3, 4]
    q = c[np.ix_(o, o)] * 10
    L = [" TOTAL ELASTIC MODULI (kBar)", " Direction    XX  YY  ZZ  XY  YZ  ZX", " ----"] + [f" {n}  " + " ".join(f"{v:12.4f}" for v in r) for n, r in zip(("XX", "YY", "ZZ", "XY", "YZ", "ZX"), q)]
    assert np.allclose(elastic.vasp(L)[0], c)


# Decomposição de energia -----------------------------------------------------------------------------

def test_sapt_do_psi4():
    d = load(ROOT / "exemplos/programas/psi4/sapt_agua.out")
    c = d.calculations[-1]
    assert c.frames[-1].formula == "H4O2" and c.energy is None and c.method == "SAPT0"
    v = [c.value(f"SAPT: {k}") for k in ("eletrostática", "troca", "indução", "dispersão")]
    assert sum(v) == pytest.approx(c.value("SAPT: total"), abs=1e-6) and c.value("SAPT: total") == pytest.approx(-5.08403755)
    t = next(t for t in report.attach(d).tables if t.key == "sapt")
    assert len(t.rows) == 18 and t.bars[-1] == ("Total", c.value("SAPT: total"))


def test_decomposicao_do_adf():
    t = next(t for t in report.attach(load(cclib("ADF/basicADF2013.01/dvb_sp.adfout"))).tables if t.key == "eda")
    v = dict(t.bars)
    assert v["Repulsão de Pauli"] + v["Eletrostática"] + v["Interação orbital"] == pytest.approx(v["Energia de ligação total"], abs=0.05)


# Interação entre fragmentos --------------------------------------------------------------------------

def test_igm():
    from lqcviw.core.model import Frame
    from lqcviw.science import igm
    d, e = np.array([[0.3, 0.5, -0.7], [1.0, 2.0, 1.5], [0.02, 0.0, 0.01]]), 1e-4
    for z in (1, 8, 26):
        _, g, h = igm.atom_density(z, d[:2] if z > 1 else d)
        for k in range(3):
            v = np.eye(3)[k] * e
            q = d[:2] if z > 1 else d
            a, b = igm.atom_density(z, q + v), igm.atom_density(z, q - v)
            assert np.allclose((a[0] - b[0]) / (2 * e), g[:, k], rtol=1e-3, atol=1e-6)
            assert np.allclose((a[1] - b[1]) / (2 * e), h[:, :, k], rtol=1e-3, atol=1e-5)
    f = last(ROOT / "exemplos/programas/psi4/sapt_agua.out").frames[-1]
    dg, l2 = igm.interaction(f, [[0, 1, 2], [3, 4, 5]], step=0.2)
    p = dg.origin + np.unravel_index(dg.values.argmax(), dg.values.shape) @ dg.axes
    assert dg.values.min() >= 0 and 0.03 < dg.values.max() < 0.1 and np.linalg.norm(p - (f.coords[2] + f.coords[3]) / 2) < 0.5
    assert l2.sample(p[None])[0] < 0            # ligação de hidrogênio: atração
    far = Frame(f.numbers, f.coords + np.repeat([[0, 0, 0], [30, 0, 0]], 3, axis=0))
    with pytest.raises(ValueError, match="longe"):
        igm.interaction(far, [[0, 1, 2], [3, 4, 5]])
    with pytest.raises(ValueError):
        igm.interaction(f, [[0, 1, 2], [3, 4]])


def test_igmh_com_densidade_promolecular():
    """Com os orbitais dos próprios átomos livres, IGMH e IGM coincidem: aqui, dois hélios com 1s² cada."""
    from pyscf import gto, scf
    from pyscf.tools import molden

    from lqcviw.core.model import Frame
    from lqcviw.science import igm
    import tempfile
    x = [[0, 0, 0], [0, 0, 2.4]]
    m = scf.RHF(gto.M(atom=[["He", c] for c in x], basis="def2-tzvp", verbose=0)).run()
    with tempfile.TemporaryDirectory() as t:
        molden.from_scf(m, f"{t}/a.molden")
        w = last(f"{t}/a.molden").wavefunction
    a = igm.interaction(Frame([2, 2], x), [[0], [1]], step=0.2)[0].values
    b = igm.interaction(Frame([2, 2], x), [[0], [1]], w, step=0.2)[0].values
    assert abs(a.max() - b.max()) < 0.15 * a.max()


def test_raios_x():
    from lqcviw.core.model import Transitions
    from lqcviw.core.units import EV_CM
    t = Transitions(np.array([5.0, 550.0]) * EV_CM, np.array([0.2, 0.06]), np.zeros(2))
    a, b = spectra.uvvis(t), spectra.xas(t)
    assert a.ids == [0] and b.ids == [1] and abs(b.x[0] - 550) < 1e-9
    x = np.linspace(*spectra.limits(b), 4000)
    assert abs(np.trapezoid(spectra.curve(b, x), x) / (109.761 * 0.06) - 1) < 1e-3
    p = os.environ.get("LQCVIW_CORPUS")
    p = p and Path(p, "orca_json", "test_exmp086_xray_xas_o1s.json")
    if p and p.is_file():           # o ORCA guarda o 1s do oxigênio no fim dos ocupados
        from lqcviw.science import excitation
        c = last(p)
        e = c.orbitals.alpha
        assert (np.diff(e) > -1e-6).all() and abs(e[c.orbitals.homo()] + 0.549) < 1e-3
        h = excitation.analyse(c.wavefunction, c.transitions.amps[0])
        assert h.hole[1] > 0.95


# Difração --------------------------------------------------------------------------------------------

# 2θ e intensidade do pymatgen 2026 para λ = 1,54184 Å, sem fator térmico
XRD = {"cod_1011097.cif": (152, 9, [(20.878, 21.87), (26.666, 100), (36.580, 8.14), (39.508, 9.23), (40.331, 4.58), (42.493, 6.40), (45.840, 3.51), (50.192, 11.69)]),
       "cod_9004141.cif": (136, 6, [(27.463, 100), (36.109, 45.75), (39.229, 6.79), (41.275, 18.98), (44.088, 6.87), (54.372, 58.31), (56.685, 17.46)]),
       "nacl.vasp": (225, 2, [(27.389, 8.08), (31.729, 100), (45.486, 65.63), (53.915, 1.95), (56.521, 21.22), (66.286, 9.32), (73.138, 0.91), (75.362, 24.75), (84.074, 18.23)])}


@pytest.mark.parametrize("name", XRD)
def test_po_e_grupo_espacial(name):
    from lqcviw.science import crystal, diffraction
    f = last(ROOT / "exemplos/cristais" / name).frames[-1]
    number, primitive, ref = XRD[name]
    g = diffraction.space_group(f)
    assert g.number == number and len(diffraction.standard_cell(f, primitive=True).numbers) == primitive
    p = diffraction.powder(f, 1.54184, b=0)
    for (t, i), a, b in zip(ref, p.two_theta, p.intensity):
        assert abs(t - a) < 0.002 and abs(i - b) < 0.3
    q = diffraction.powder(crystal.supercell(f, 2, 1, 1), 1.54184, b=0)         # a supercélula é o mesmo cristal
    assert np.allclose(p.two_theta, q.two_theta) and np.allclose(p.intensity, q.intensity, atol=1e-6)


def test_fatores_de_espalhamento():
    """Tabelas Internacionais de Cristalografia, vol. C (átomos neutros)."""
    from lqcviw.science.diffraction import form_factor
    for z, ref in ((6, [5.999, 5.403, 4.165, 2.362, 1.494]), (17, [17.0, 15.825, 13.291, 9.256, 6.344]), (26, [25.99, 24.412, 21.486, 16.178, 9.249])):
        assert np.allclose(form_factor(z, [0, 1, 2, 4, 8]), ref, rtol=0.01)


def test_difracao_de_moleculas():
    from lqcviw.core.model import Frame
    from lqcviw.science import diffraction
    f = Frame([17, 17], [[0, 0, 0], [0, 0, 1.988]])
    q = np.array([1e-4])
    assert abs(diffraction.debye(f, q)[0] - 34 ** 2) < 0.1
    s, r = np.linspace(0.05, 30, 3000), np.linspace(1, 4, 3001)
    y = diffraction.radial(s, diffraction.electrons(f, s, 0.05), r)
    assert abs(r[y.argmax()] - 1.988) < 0.01
    with pytest.raises(ValueError):
        diffraction.powder(f)


def test_amplitudes_de_vibracao_da_agua():
    """Valores conhecidos da difração de elétrons: l(OH) ≈ 0,067 Å e l(H···H) ≈ 0,11 Å."""
    from lqcviw.science import diffraction
    c = last(ROOT / "exemplos/programas/nwchem/agua.out.gz")
    assert np.allclose(diffraction.mean_amplitudes(c.modes, c.frames[-1]), [0.067, 0.067, 0.11], atol=0.004)


def test_diagrama_nci():
    from lqcviw.science import fields
    r = np.random.default_rng(1)
    x, y = r.uniform(-0.1, 0.1, 200000), r.uniform(0, 4, 200000)
    x[7], y[7] = 0.0123, 0.001              # o pico mais baixo não pode sumir na redução
    a, b = fields.scatter(x, y, (-0.05, 0.05), (0, 2))
    assert len(a) < 60000 and b.min() < 2 / 260 and abs(a).max() < 0.05 and b.max() < 2
    g = np.linspace(-2, 2, 41)
    q = np.linalg.norm(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1), axis=-1)
    v = fields.Volume(np.full(3, -2.0), np.eye(3) * 0.1, q, "RDG", "", ())
    assert abs(fields.surface_statistics(v, fields.isosurface(v, 1.0), 1.0)[1] - 4.18879) < 0.05        # esfera onde o campo é baixo


def test_superficie_de_hirshfeld_do_cristal():
    """Contatos publicados para o mesmo cristal: Acta Cryst. (2019) E75, doi:10.1107/S2056989019006972."""
    from lqcviw.core.bonding import perceive
    from lqcviw.science import crystal_surface as cs
    f = last(ROOT / "exemplos/cristais/metoxiacetanilida.cif").frames[0]
    b = perceive(f)
    mols = cs.components(len(f.numbers), b)
    assert [len(m) for m in mols] == [23] * 8
    r = cs.surface(f, b, mols[0], 0.2)
    got = {n: 100 * a for n, a, _ in r.contacts}
    for name, value in {"H···H": 53.9, "C···H": 21.4, "O···H": 21.4, "N···H": 1.7}.items():
        assert abs(got[name] - value) < 0.7
    assert abs(sum(got.values()) - 100) < 1e-6 and 0.93 < 8 * r.enclosed / abs(np.linalg.det(f.cell)) < 1
    assert r.dnorm.min() < -0.45 and abs(r.fingerprint(high=4)[1].sum() - 100) < 0.01
    # As moléculas são equivalentes por simetria: a superfície é a mesma, também quando a face da célula corta a molécula.
    q = cs.surface(f, b, mols[5], 0.2)
    assert abs(q.area - r.area) < 0.5 and abs(q.enclosed - r.enclosed) < 0.5
    g, n = cs.cluster(f, b, mols[0], r.neighbours)
    assert n == 14 and len(g.numbers) == 23 * 15 and g.cell is None and len(cs.components(len(g.numbers), perceive(g))) == 15
    f.info["ocupação"][3] = 0.5
    for frame, atoms in ((f, mols[0]), (last(ROOT / "exemplos/moleculas/cafeina.mol").frames[0], [0])):
        with pytest.raises(ValueError):
            cs.surface(frame, perceive(frame), atoms)


def test_curvaturas_da_superficie():
    from lqcviw.io.volume import Volume
    from lqcviw.science.crystal_surface import _curvatures
    g = np.arange(-3, 3.01, 0.12)
    x = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
    v = lambda q: Volume(np.full(3, g[0]), np.eye(3) * 0.12, q)
    assert np.allclose(_curvatures(v(2 - np.linalg.norm(x, axis=-1)), np.array([[1.2, 1.6, 0]])), 0.5, atol=2e-3)       # esfera de raio 2
    assert np.allclose(np.ravel(_curvatures(v(2 - np.linalg.norm(x[..., :2], axis=-1)), np.array([[1.2, 1.6, 0]]))), [0.5, 0], atol=2e-3)
    assert np.allclose(np.ravel(_curvatures(v(x[..., 2] - 0.25 * x[..., 0] ** 2 + 0.1 * x[..., 1] ** 2), np.zeros((1, 3)))), [0.5, -0.2], atol=1e-6)


def test_espectro_rotacional():
    """Frequências e intensidades dos catálogos CDMS e JPL: CO, formaldeído e água."""
    from lqcviw.science import rotational as r
    co = r.spectrum((np.nan, 57.635968, 57.635968), (0.1098, 0, 0), 300, (1.835e-4, 0, 0), (0, 1000), True)
    assert co.labels[0] == (1, 0, 1, 0, 0, 0) and abs(co.freq[0] - 115.2712) < 1e-3 and abs(np.log10(co.intensity[0]) + 5.0105) < 0.01
    assert abs(co.freq[2] - 345.79599) < 1e-3
    q = r.spectrum((281.9706, 38.83604, 34.00224), (2.332, 0, 0), 300, window=(0, 1500))
    line = {n: (f, s) for n, f, s in zip(q.labels, q.freq, q.strength)}
    assert abs(q.partition * 2 - 2876) < 10 and q.complete                       # a soma do CDMS conta o spin nuclear: média de 2
    for n, f in (((1, 0, 1, 0, 0, 0), 72.838), ((2, 1, 2, 1, 1, 1), 140.840), ((3, 0, 3, 2, 0, 2), 218.222)):
        assert abs(line[n][0] - f) < 0.02
    assert abs(line[2, 1, 2, 1, 1, 1][1] / 2.332 ** 2 - 1.5) < 1e-6
    w = r.spectrum((835.840, 435.352, 278.139), (0, 1.8546, 0), 300, window=(0, 3000))
    k = w.labels.index((1, 1, 0, 1, 0, 1))
    assert abs(w.freq[k] - 556.936) < 1 and abs(np.log10(w.intensity[k] * 1.5) + 0.8189) < 0.02     # estado orto, peso 3 de 2
    # Regra da soma: as intensidades de todas as transições de um nível somam (2J+1)μ².
    e0, v0 = r.levels(3, (10, 6, 3))
    total = sum(r._strengths(3, 0, v0, v0, (1, 2, 3))) + sum(r._strengths(3, 1, v0, r.levels(4, (10, 6, 3))[1], (1, 2, 3)))
    down = r._strengths(2, 1, r.levels(2, (10, 6, 3))[1], v0, (1, 2, 3)).sum(1)
    assert np.allclose(total + down, 7 * 14)
    for abc, mu in (((10, 5, 4), (0, 0, 0)), ((3, 5, 4), (1, 0, 0))):
        with pytest.raises(ValueError):
            r.spectrum(abc, mu)


def test_vetor_dipolo_dos_programas():
    """O mesmo triptofano nos vários programas: antes, o DALTON saía com a componente x repetida."""
    from lqcviw.science.molecule import dipole
    data = ROOT / "vendor/cclib/data"
    files = ["DALTON/basicDALTON-2015/Trp_polar_abalnr.out", "QChem/basicQChem5.1/Trp_polar.out", "Molpro/basicMolpro2018/Trp_polar.out"]
    if not (data / files[0]).exists():
        pytest.skip("dados do cclib ausentes")
    for f in files:
        assert np.allclose(dipole(last(data / f)), [-1.208, 0.955, -2.232], atol=2e-3)
    c = last(ROOT / "exemplos/programas/nwchem/agua.out.gz")
    mu, f = dipole(c), c.frames[-1]
    v = f.coords[f.numbers == 1].mean(0) - f.coords[f.numbers == 8][0]
    assert mu @ v / np.linalg.norm(mu) / np.linalg.norm(v) > 0.999 and 1.9 < np.linalg.norm(mu) < 2.2
    c = last(ROOT / "exemplos/formaldeido_b3lyp/resultado.lqcres")
    assert abs(np.linalg.norm(dipole(c)) - c.value("Momento dipolar")) < 1e-4       # ua no arquivo, debye aqui


def test_zona_de_brillouin_e_caminhos():
    from lqcviw.science import reciprocal as r
    fcc = 2.0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    cells = {"cúbica simples": (np.eye(3) * 4, 6), "cúbica de faces centradas": (fcc, 14), "cúbica de corpo centrado": (2.0 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), 12),
             "hexagonal": (np.array([[2.46, 0, 0], [-1.23, 2.13042249, 0], [0, 0, 6.7]]), 8), "triclínica": (np.array([[5.4, 0, 0], [1, 6, 0], [0.5, 0.7, 7]]), 14)}
    for name, (cell, faces) in cells.items():
        for c in (cell, np.array([[1, 1, 0], [0, 1, 0], [0, -1, 1]]) @ cell):          # a mesma rede em outra base
            b = r.reciprocal(c)
            z, k = r.zone(b), r.standard_path(c)
            volume = sum(d * np.linalg.norm(sum(np.cross(f[i] - f[0], f[i + 1] - f[0]) for i in range(1, len(f) - 1))) / 6 for f, d in zip(z.faces, z.distances))
            assert k.lattice == name and len(z.faces) == faces and abs(volume / abs(np.linalg.det(b)) - 1) < 1e-9
            assert all(z.contains(p @ b, 1e-3) for p in k.points.values())
    k, b = r.standard_path(fcc), r.reciprocal(fcc)
    k.path = "GXW,KG"
    assert r.write(k, b, "vasp", 20).count("GAMMA") == 2 and r.write(k, b, "qe", 20).splitlines()[1] == "5"
    assert "%block BandLines" in r.write(k, b, "siesta") and "ndtset 2" in r.write(k, b, "abinit")
    ks, d, ticks = r.sample(k, b, 20)
    assert [t for _, t in ticks] == ["G", "X", "W|K", "G"] and len(ks) == len(d) and (np.diff(d) >= 0).all()
    for bad in ("GQ", "G", "gx!"):
        with pytest.raises(ValueError):
            r.parse(bad, k.points)


def test_superficie_de_fermi(tmp_path):
    """Modelo de ligação forte: os pontos da superfície têm a energia pedida e estão na zona. Arquivo do alumínio: ocupação de 1,5 banda."""
    from lqcviw.core.model import ReadError
    from lqcviw.science import reciprocal as r
    c = 2.0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    b, n = r.reciprocal(c), 24
    energy = lambda k: -2 * sum(np.cos(k @ v) for v in (*c, c[0] - c[1], c[0] - c[2], c[1] - c[2]))
    grid = r.BandGrid(b, energy(np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"), -1) @ b)[None], ["1"], 0.0, np.zeros(3))
    z = r.zone(b)
    for e in (-6, 0, 2.2):
        x, m, speed, f = r.fermi_surface(grid, 0, e, z)
        assert abs(energy(x) - e).max() < 0.03 and z.contains(x, 1e-6).all() and f.max() < len(x) and (speed > 0).all()
    assert r.fermi_surface(grid, 0, 50, z) is None
    p = ROOT / "exemplos/cristais/aluminio.bxsf"
    g = r.read_bxsf(p)
    assert g.labels == ["2", "3"] and abs(g.filling(g.fermi).sum() - 0.5) < 0.005 and len(g.crossing(g.fermi)) == 2
    t = p.read_text(encoding="utf-8")
    for bad in (t[:9000], "nada", t.replace("21 21 21", "1 1 1")):
        q = tmp_path / "x.bxsf"
        q.write_text(bad, encoding="utf-8")
        with pytest.raises(ReadError):
            r.read_bxsf(q)


def test_potencial_medio_e_stm():
    from lqcviw.core.model import Frame
    from lqcviw.science import slabs
    c = last(ROOT / "exemplos/grafeno/potencial.cube.gz")
    p = slabs.planar(c.volume)
    v = slabs.vacuum(p, slabs.electron_energy(p)[0], slabs.heights(c.frames[0], c.volume))
    assert abs(v.above + 1.7730 - 4.512) < 2e-3 and abs(v.above - v.below) < 1e-3 and v.slope < 0.01        # função trabalho do cálculo
    assert abs(slabs.planar(c.volume, window=p.length).macro - p.mean.mean()).max() < 1e-9
    # Densidade que decai como exp(−2κz) sobre um relevo conhecido: a corrente constante devolve o relevo.
    n, L, a = (40, 40, 160), 16.0, 4.0
    x, y, z = np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij")
    relief = 0.3 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    d = np.minimum((z * L - 3) % L, (3 - z * L) % L)
    vol = type(c.volume)(np.zeros(3), np.diag([a, a, L]) / np.array(n)[:, None], np.exp(-2.2 * (d - relief)), "densidade", "e/bohr³")
    f = Frame([6], [[0, 0, 3.0]])
    for top in (True, False):
        r = slabs.stm(vol, slabs.heights(f, vol), "current", np.exp(-2.2 * 3.0), top, (4, 4), 41)
        assert abs(np.nanmax(r.z) - 3.3) < 0.01 and abs(np.nanmin(r.z) - 2.7) < 0.01 and abs(r.z[0, 0] - 3.3) < 0.01
    r = slabs.stm(vol, slabs.heights(f, vol), "height", 4.0, True, (4, 4), 41)
    assert abs(np.log(r.z.max() / r.z.min()) / 2.2 - 0.6) < 0.01
    px, py, names = slabs.outer_atoms(f, vol, True, (4, 4))
    assert len(px) == 4 and set(names) == {"C1"}
    with pytest.raises(ValueError):
        slabs.stm(vol, [], "height", 3.0)
    with pytest.raises(ValueError):
        slabs.stm(vol, [3.0], "current", 1e9)
    rho = last(ROOT / "exemplos/programas/quantum_espresso/si.rho.xsf")
    assert abs(slabs.electrons_along(slabs.planar(rho.volume))[-1] - rho.volume.integral()) < 1e-6


# Elipsoides térmicos --------------------------------------------------------------------------------------------

def test_elipsoides_do_cif():
    from lqcviw.core.geometry import cell_from_parameters
    from lqcviw.science import crystal, displacements as D
    f = load(ROOT / "exemplos/cristais/cod_9004141.cif").frames[0]
    p = D.principal(D.values(f))
    assert p.good.all() and p.ueq[:2] == pytest.approx(0.00532, abs=2e-5)          # U_iso do próprio arquivo
    assert np.ptp(p.values[f.numbers == 8], axis=0).max() < 1e-9                    # átomos equivalentes: mesmos valores principais
    # Na célula hexagonal, U11 = U22 = 2·U12 = U33 é um deslocamento isotrópico.
    hexa = cell_from_parameters(5, 5, 7, 90, 90, 120)
    assert D.from_cif((0.02, 0.02, 0.02, 0.01, 0, 0), hexa) == pytest.approx(0.02 * np.eye(3), abs=1e-12)
    b = 8 * np.pi ** 2
    assert D.from_cif((0.02 * b, 0.02 * b, 0.02 * b, 0.01 * b, 0, 0), hexa, "B") == pytest.approx(0.02 * np.eye(3), abs=1e-12)
    for g in (crystal.supercell(f, 2, 1, 1), crystal.boundary(f)):                  # cópias mantêm os do original
        assert D.values(g) is not None and len(g.numbers) > len(f.numbers)
    assert D.probability_scale(0.5) == pytest.approx(1.5382, abs=1e-4)


def test_elipsoides_do_pdb(tmp_path):
    from lqcviw.science import displacements as D
    atom = "ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00%6.2f           C\n"
    an = "ANISOU    1  CA  ALA A   1      100    200    300     10     20    -30       C\n"
    body = atom % (1, 1, 0, 0, 0, 15.79) + an + atom % (2, 2, 3.8, 0, 0, 15.79)
    p = tmp_path / "a.pdb"
    p.write_text("EXPDTA    X-RAY DIFFRACTION\n" + body + "END\n")
    u = D.values(load(p).frames[0])
    assert u[0] == pytest.approx(np.array([[0.01, 0.001, 0.002], [0.001, 0.02, -0.003], [0.002, -0.003, 0.03]]))
    assert u[1] == pytest.approx(0.2 * np.eye(3), abs=1e-3)
    p.write_text(body + "END\n")                      # sem difração, a coluna B pode ser outra coisa
    u = D.values(load(p).frames[0])
    assert np.isfinite(u[0]).all() and np.isnan(u[1]).all()


def test_elipsoides_dos_modos():
    from lqcviw.core.model import Modes
    from lqcviw.core.elements import ISOTOPE_MASSES
    from lqcviw.science import displacements as D
    from lqcviw.science.diffraction import mean_amplitudes
    # Diatômica: os dois núcleos se movem em oposição, e a soma das amplitudes é a da ligação.
    from lqcviw.core.model import Frame
    f = Frame([7, 7], [[0, 0, 0], [0, 0, 1.0977]])
    m = Modes(np.array([2358.6]), np.array([[[0, 0, 1], [0, 0, -1]]]) / np.sqrt(2))
    u = D.from_modes(m, f.numbers)
    bond = np.sqrt(u[0, 2, 2]) + np.sqrt(u[1, 2, 2])
    assert bond == pytest.approx(mean_amplitudes(m, f)[0], rel=2e-3) and bond == pytest.approx(0.0319, abs=3e-4)
    # Limite clássico: k_BT / (m ω²).
    slow = Modes(np.array([20.0]), np.array([[[1.0, 0, 0], [0, 0, 0]]]))
    w = 2 * np.pi * 2.99792458e10 * 20
    ref = 1.380649e-23 * 2000 / (ISOTOPE_MASSES[7] * 1.66053907e-27 * w ** 2) * 1e20
    assert D.from_modes(slow, f.numbers, 2000)[0, 0, 0] == pytest.approx(ref, rel=1e-4)
    assert not D.from_modes(slow, f.numbers, 300, 30).any()


# Spin–órbita -----------------------------------------------------------------------------------------------------

def test_spin_orbita_rocis():
    c = last(cclib("ORCA/basicORCA5.0/dvb_rocis.out"))
    t, s = c.transitions, c.transitions.soc
    assert len(t.energies) == 4 and len(s.energies) == 28                   # sem o par degenerado do fundamental
    assert s.energies[0] == pytest.approx(2317164.2) and s.osc[1] == pytest.approx(0.015335682)
    assert s.mix[8:10] and s.mix[9][0] == pytest.approx((4, 0.5, -0.5, 0.960384)) and s.labels[2].startswith("quarteto")


SOC = """
          CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS
--------------------------------------------------------------------------------
     Root                          <T|HSO|S>  (Re, Im) cm-1
   T      S           MS= 0                  -1                    +1
 --------------------------------------------------------------------------------
   1      0    (   0.00 , -178.70 )    (   0.00 ,  -14.24 )    (  -0.00 ,  -17.11 )
   1      1    (   0.00 ,    2.90 )    (   0.00 ,  -12.51 )    (  -0.00 ,  -17.41 )

Eigenvectors of SOC calculation:
STATE  0:      0.00
                     0.99610      0.94204      0.32965 : 0     0     0
STATE  1:  20774.54
                     0.60000      0.10000      0.20000 : 1     1     0
                     0.39000      0.10000      0.20000 : 1     0     0

-------------------------------------------------------------------------------------------------
         SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
-------------------------------------------------------------------------------------------------
      States        Energy    Wavelength    fosc        T2         TX        TY        TZ
                    (cm-1)      (nm)
-------------------------------------------------------------------------------------------------
%s
"""
V5 = "   0   1   20774.5    481.4   0.000013163   0.00021   0.00153   0.00311   0.01402\n   1   2      61.7    162075.2   0.000033212   0.04792   0.16473   0.14418   0.00118"
V6 = "  0-1.0A  ->  1-1.0A    2.575731   20774.5   481.4   0.000013163   0.00021   0.00153   0.00311   0.01402"


@pytest.mark.parametrize("rows", [V5, V6])
def test_spin_orbita_tddft(tmp_path, rows):
    """Tabelas no formato publicado no tutorial do ORCA, dentro de uma saída real de TD-DFT."""
    from lqcviw.science import spinorbit
    text = cclib("ORCA/basicORCA5.0/dvb_td.out").read_text(errors="replace")
    k = text.index("CD SPECTRUM")
    k = text.rindex("\n---", 0, k)
    p = tmp_path / "soc.out"
    p.write_text(text[:k] + SOC % rows + text[k:])
    t = last(p).transitions
    assert t.couplings[0] == (1, 0, pytest.approx(np.sqrt(178.70 ** 2 + 14.24 ** 2 + 17.11 ** 2)))
    assert len(t.soc.energies) == 1 and t.soc.osc[0] == pytest.approx(1.3163e-5)
    assert t.soc.mix == [[(1, 1.0, 0.0, 0.6), (1, 0.0, 0.0, 0.39)]] and t.soc.labels == ["tripleto 60% + singleto 39%"]
    assert spinorbit.crossings(t, 0.3)[1].gap == pytest.approx((25241.0 - 43166.7) / 8065.544, abs=1e-5)     # T1 e S1 da própria saída
    # Barreira nula: k = 4π²V²/(h √(4πλkT)); do tripleto partem três subníveis em média.
    t.labels = ["-> 1-1A", "-> 1-3A"] + [""] * (len(t.energies) - 2)
    t.energies[:2] = 25000.0, 25000.0 - 0.3 * 8065.544
    t.couplings = [(1, 1, 1.0)]
    x = spinorbit.crossings(t, 0.3)[0]
    assert x.gap == pytest.approx(-0.3, abs=1e-6)
    h, kb, v = 6.62607015e-34, 1.380649e-23, 1.986445857e-23
    assert x.rate == pytest.approx(4 * np.pi ** 2 / h * v ** 2 / np.sqrt(4 * np.pi * 0.3 * 1.602176634e-19 * kb * 298.15), rel=1e-4)


# Proteínas --------------------------------------------------------------------------------------------------------

# Estrutura secundária das mesmas estruturas pelo MDTraj 1.11, que traduz o programa DSSP original.
DSSP = {"1ubi": "CEEEEEETTSCEEEEECCTTCBHHHHHHHHHHHHCCCGGGEEEEETTEECCTTSBGGGGTCCTTCEEEEEECCSCC",
        "1ejg": "CEECSSHHHHHHHHHHHTTTCCHHHHHHHHSCEECSSSCCCTTSCC"}


@pytest.mark.parametrize("name", list(DSSP))
def test_estrutura_secundaria(name):
    from lqcviw.science import protein
    f = load(ROOT / f"exemplos/proteinas/{name}.pdb.gz").frames[0]
    bb = protein.backbone(f)
    assert "".join(protein.secondary(f, bb)) == DSSP[name]
    phi, psi, omega = protein.angles(f, bb)
    assert np.isnan(phi[0]) and np.isnan(psi[-1]) and np.nanmin(np.abs(omega)) > 150
    if name == "1ubi":              # hélice α dos resíduos 23 a 34
        assert np.abs(phi[24:32] + 63).max() < 12 and np.abs(psi[24:32] + 42).max() < 12


def test_elipsoides_da_crambina():
    """Fator B isotrópico de cada linha ATOM igual ao calculado das seis componentes do ANISOU."""
    from lqcviw.science import displacements as D
    p = ROOT / "exemplos/proteinas/1ejg.pdb.gz"
    q = D.principal(D.values(load(p).frames[0]))
    with gzip.open(p, "rt") as rows:
        b = [float(s[60:66]) for s in rows if s[:6] in ("ATOM  ", "HETATM") and s[16] in " A1"]
    assert np.abs(8 * np.pi ** 2 * q.ueq - b).max() < 0.02 and int((~q.good).sum()) == 6


# Energia livre ----------------------------------------------------------------------------------------------------

def _well(x):
    return 12 * (x ** 2 - 1) ** 2 + 3 * x          # kJ/mol


def test_soma_de_gaussianas_igual_ao_plumed():
    """Referência: ``plumed sum_hills --mintozero --bin 20,20`` do PLUMED 2.9 no mesmo arquivo."""
    from lqcviw.science import freeenergy as fe
    p = ROOT / "exemplos/metadinamica/HILLS.gz"
    t, r = fe.read(p), fe.read(ROOT / "tests/dados/plumed_sum_hills.dat.gz")
    assert fe.is_hills(p) and t.variables == ["phi", "psi"] and t.period("phi") == (-np.pi, np.pi)
    s = fe.sum_hills(t, 20)
    assert np.abs(s.f.ravel() - r["file.free"]).max() < 1e-6
    m = fe.minima(fe.sum_hills(t), 1.0)
    assert len(m) == 2 and m[1][0] < 0.2 and 5 < m[1][2] < 9
    d = fe.basin_difference(t, m[0][1][0], m[1][1][0], "kJ/mol", 300, 5)
    assert len(d) == 5 and np.abs(d[-1, 1]) < 2


def test_histograma_e_wham_recuperam_o_potencial(tmp_path):
    from lqcviw.science import freeenergy as fe
    rng, x, kt = np.random.default_rng(0), np.linspace(-2, 2, 4001), 0.00831446261815324 * 300
    rows = []
    for i, c in enumerate(np.linspace(-1.6, 1.6, 17)):
        p = np.exp(-(_well(x) + 75 * (x - c) ** 2) / kt)
        np.savetxt(tmp_path / f"w{i}.dat", np.c_[np.arange(4000), rng.choice(x, 4000, p=p / p.sum())])
        rows.append(f"w{i}.dat {c} 150")
    (tmp_path / "meta.txt").write_text("# janela\n" + "\n".join(rows))
    s, err, over = fe.wham(fe.read_windows(tmp_path / "meta.txt"), 300, bins=80)
    k = np.isfinite(s.f) & (np.abs(s.axes[0]) < 1.4)
    d = (s.f - _well(s.axes[0]))[k]
    assert d.std() < 0.2 and len(over) == 16 and min(q[2] for q in over) > 0.2 and np.nanmedian(err) < 0.2
    with pytest.raises(ValueError, match="convergiu"):
        far = [fe.Window(np.full(20, 0.0) + rng.normal(size=20) * 0.01, 0, 100), fe.Window(np.full(20, 5.0) + rng.normal(size=20) * 0.01, 5, 100)]
        fe.wham(far, 300, steps=300, tol=0)
    # Potencial de viés conhecido, corrigido pelo peso exp(V/kT).
    v = 0.5 * _well(x)
    p = np.exp(-(_well(x) - v) / kt)
    q = rng.choice(x, 200_000, p=p / p.sum())
    t = fe.Table(["time", "s", "b.bias"], np.c_[np.arange(len(q)), q, -0.5 * _well(q)])
    h = fe.histogram(t, ["s"], 300, "kJ/mol", ["b.bias"], 60)
    k = h.f < 14
    assert (h.f - _well(h.axes[0]))[k].std() < 0.25


def test_plumed_incompleto(tmp_path):
    from lqcviw.science import freeenergy as fe
    p = tmp_path / "HILLS"
    p.write_text("#! FIELDS time d sigma_d height biasf\n#! SET multivariate false\n1 0.5 0.1 1.0 1\n#! FIELDS time d sigma_d height biasf\n2 0.6 0.1 1.0 1\n3 0.7 0.1")
    t = fe.read(p)                  # reinício no meio e última linha pela metade
    assert len(t.data) == 2 and fe.sum_hills(t).f.min() == 0
    p.write_text("#! FIELDS time d sigma_d height biasf\n")
    with pytest.raises(ValueError):
        fe.read(p)


def test_elipsoides_do_mmcif(tmp_path):
    from lqcviw.science import displacements as D
    p = tmp_path / "a.cif"
    p.write_text("""data_X
_exptl.method 'X-RAY DIFFRACTION'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 N N ALA A 1 0 0 0 15.79
ATOM 2 C CA ALA A 1 1.46 0 0 15.79
loop_
_atom_site_anisotrop.id
_atom_site_anisotrop.U[1][1]
_atom_site_anisotrop.U[2][2]
_atom_site_anisotrop.U[3][3]
_atom_site_anisotrop.U[1][2]
_atom_site_anisotrop.U[1][3]
_atom_site_anisotrop.U[2][3]
2 0.01 0.02 0.03 0.001 0.002 -0.003
""")
    u = D.values(load(p).frames[0])
    assert u[0] == pytest.approx(0.2 * np.eye(3), abs=1e-3)
    assert u[1] == pytest.approx(np.array([[0.01, 0.001, 0.002], [0.001, 0.02, -0.003], [0.002, -0.003, 0.03]]))
