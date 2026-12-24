"""Módulos científicos: identidades exatas, limites conhecidos e valores independentes."""
import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.elements import MASSES
from lqcviw.core.model import Calculation, Frame
from lqcviw.core.units import BOHR, HARTREE_KCAL
from lqcviw.science import conformers, crystal, dos, dynamics, fields, landscape, qtaim, reaction, spectra, thermo, vibrations


@pytest.fixture(scope="module")
def ch2o(abrir):
    d = abrir("formaldeido_b3lyp/orbitais.molden")
    return next(c.wavefunction for c in d.calculations if c.wavefunction is not None)


@pytest.fixture(scope="module")
def cation(abrir):
    return next(c.wavefunction for c in abrir("agua_cation_uhf/orbitais.molden").calculations if c.wavefunction is not None)


# Espectros ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", list(spectra.PROFILES))
def test_perfil_normalizado(shape):
    x = np.linspace(-4000, 4000, 400001)
    g = spectra.profile(x, 10.0, shape)
    assert np.isclose(np.trapezoid(g, x), 1, atol=2e-3)
    assert np.isclose(np.interp(5.0, x, g) / g.max(), 0.5, atol=1e-3)


def test_area_ir_e_uv(abrir):
    c = next(c for c in abrir("programas/orca/dvb_ir.out.gz").calculations if c.modes is not None)
    sp = spectra.ir(c.modes)
    x = np.linspace(-500, 5000, 200001)
    # A (km/mol) = ln10/100 ∫ε dν̃
    assert np.isclose(np.trapezoid(spectra.curve(sp, x), x) * np.log(10) / 100, sp.heights.sum(), rtol=1e-4)
    t = next(c for c in abrir("programas/orca/dvb_uvvis_td.out.gz").calculations if c.transitions is not None).transitions
    sp = spectra.uvvis(t)
    nu = np.linspace(1000, 120000, 200001)
    y = spectra.curve(sp, 1e7 / nu, 2700)
    assert np.isclose(np.trapezoid(y, nu) * 4.319e-9, sp.heights.sum(), rtol=1e-4)


def test_raman_rmn_e_similaridade(abrir):
    for n in ("programas/orca/dvb_raman.out.gz", "programas/gaussian/dvb_raman.log.gz"):
        c = next(c for c in abrir(n).calculations if c.modes is not None and c.modes.raman is not None)
        assert np.isclose(spectra.raman(c.modes).heights.max(), 100)
    c = next(c for c in abrir("programas/orca/dvb_rmn.out.gz").calculations if c.shieldings)
    f = c.frames[-1]
    sp = spectra.nmr(c.shieldings.value, f.numbers, 6, 190.0)
    assert len(sp.x) == 10
    a = sp.ids[:2]
    eq = spectra.nmr(c.shieldings.value, f.numbers, 6, 190.0, [a])
    assert np.isclose(eq.x[0], eq.x[1])
    x = np.linspace(0, 10, 101)
    assert np.isclose(spectra.similarity(x, np.sin(x) ** 2, 3 * np.sin(x) ** 2), 1)


def test_espectro_experimental(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("# cm-1;abs\n1700,5;0,8\n1600,0;0,2\n")
    assert np.allclose(spectra.read_experimental(p), [[1600, .2], [1700.5, .8]])
    p = tmp_path / "e.jdx"
    p.write_text("##TITLE=x\n##JCAMP-DX=4.24\n##FIRSTX=400\n##LASTX=403\n##XFACTOR=1\n##YFACTOR=0.1\n##NPOINTS=4\n##XYDATA=(X++(Y..Y))\n400 1 2\n402 3 4\n##END=\n")
    assert np.allclose(spectra.read_experimental(p), [[400, .1], [401, .2], [402, .3], [403, .4]])


# Termoquímica --------------------------------------------------------------------------------------

def test_argonio_sackur_tetrode():
    t = thermo.ideal_gas(Frame([18], np.zeros((1, 3))), [], temperature=298.15, pressure=1 / 1.01325)
    assert np.isclose(t.s, 154.84, atol=0.02)       # CODATA: 154,846 J/(mol K) a 1 bar


def test_agua_entropia_experimental():
    r, a = 0.9572, np.radians(104.52)
    f = Frame([8, 1, 1], [[0, 0, 0], [r, 0, 0], [r * np.cos(a), r * np.sin(a), 0]])
    t = thermo.ideal_gas(f, [1594.7, 3657.1, 3755.9], sigma=2, pressure=1 / 1.01325)
    assert np.isclose(t.s, 188.83, atol=0.3)        # NIST: 188,835 J/(mol K)


def test_termo_contra_programas(abrir):
    c = abrir("programas/gaussian/dvb_ir.log.gz").calculations
    c = next(q for q in c if q.modes is not None)
    g = [v for v in (c.value(k) for k in ("Correção térmica para G", "Correção de G", "Correção G")) if v is not None]
    t = thermo.ideal_gas(c.frames[-1], c.modes.freqs, temperature=c.value("Temperatura") or 298.15, sigma=int(c.value("Número de simetria") or 1))
    if g:
        assert abs(t.g_corr - g[0]) * HARTREE_KCAL < 0.05
    assert t.zpe > 0


def test_estado_padrao_boltzmann_eyring():
    assert np.isclose(thermo.standard_state_shift() * HARTREE_KCAL, 1.894, atol=0.002)
    p = thermo.boltzmann(np.array([0, 1.0]) / HARTREE_KCAL)
    assert np.isclose(p[1] / p[0], np.exp(-1 / 0.592484), rtol=1e-4) and np.isclose(p.sum(), 1)
    assert np.isclose(thermo.eyring(20 / HARTREE_KCAL), 1.36e-2, rtol=0.02)
    assert np.isclose(thermo.wigner(1000), 1.970, atol=0.005)


def test_nao_compara_niveis_diferentes(abrir):
    a = abrir("hcn_hnc/hcn/resultado.lqcres").calculations[-1]
    b = abrir("etilenoglicol_xtb/calc.out").calculations[-1]
    assert thermo.compatibility([a, b])
    assert not thermo.compatibility([a, abrir("hcn_hnc/hnc/resultado.lqcres").calculations[-1]])


# Reação --------------------------------------------------------------------------------------------

def test_mecanismo_hcn(abrir):
    cs = [abrir(f"hcn_hnc/{n}/resultado.lqcres").calculations[-1] for n in ("hcn", "ts", "hnc")]
    m, w = reaction.from_calculations("HCN → HNC", cs)
    assert not w and [s.kind for s in m.steps] == ["mínimo", "sela", "mínimo"]
    (_, d, r), = m.barriers()
    assert 48 < d < 53 and 31 < r < 36 and np.isclose(d - r, m.relative()[-1])     # B3LYP: sem ZPE, ≈ 50 e ≈ 34 kcal/mol
    assert np.isclose(m.span()[0], d)
    f, q = reaction.bond_changes(cs[0].frames[-1], cs[2].frames[-1], perceive(cs[0].frames[-1]), perceive(cs[2].frames[-1]))
    assert len(f) == len(q) == 1


# Vibrações -----------------------------------------------------------------------------------------

def test_hessiana_reproduz_xtb(abrir):
    c = abrir("etilenoglicol_xtb/calc.out").calculations[-1]
    m = c.modes
    assert np.isclose(vibrations.participation(m, 23).sum(), 1)
    f = m.frame or c.frames[-1]
    ch = vibrations.internal_changes(f, m.vectors[-1], perceive(f))
    assert ch
    x = vibrations.animate(f, m.vectors[-1], 0.3, np.pi / 2)
    assert np.isclose(np.linalg.norm(x - f.coords, axis=1).max(), 0.3)
    assert "mínimo" in vibrations.stationary_point(Calculation(modes=m)).title.lower()


def test_modos_projetam_translacao(abrir):
    c = abrir("formaldeido_b3lyp/resultado.lqcres").calculations[-1]
    v, w = c.modes.vectors, np.sqrt(MASSES[c.frames[-1].numbers])
    p = (v * w[None, :, None] ** 2).sum(1)
    assert np.abs(p).max() < 1e-3 * np.abs(v).max() * w.max() ** 2
    q = (v * w[None, :, None]).reshape(len(v), -1)
    q /= np.linalg.norm(q, axis=1)[:, None]
    assert np.abs(q @ q.T - np.eye(len(q))).max() < 2e-3


# Função de onda -----------------------------------------------------------------------------------

def test_populacoes(ch2o, cation):
    assert np.isclose(ch2o.electrons, 16, atol=1e-5) and ch2o.orthonormality() < 1e-4
    for q in (ch2o.mulliken(), ch2o.lowdin()):
        q = q[0] if isinstance(q, tuple) else q
        assert np.isclose(np.sum(q), 0, atol=1e-5)
    m = ch2o.mayer()
    assert 1.8 < m[0, 1] < 2.3 and 0.85 < m[1, 2] < 1.05
    assert np.isclose(np.linalg.norm(ch2o.dipole()) * 2.541746 if np.linalg.norm(ch2o.dipole()) < 1.5 else np.linalg.norm(ch2o.dipole()), 2.2, atol=0.35)
    assert cation.unrestricted and np.isclose(cation.electrons, 9, atol=1e-5)
    rho = fields.compute(cation, "spin", step=0.15, margin=4)
    assert np.isclose(rho.integral(), 1, atol=5e-3)


def test_orbital_normalizado_e_cubo(ch2o, abrir, tmp_path):
    from lqcviw.io.registry import load
    from lqcviw.io.volume import write_cube
    v = fields.compute(ch2o, "orbital", mo=(0, 7), step=0.15, margin=4)
    assert np.isclose((v.values ** 2).sum() * v.voxel, 1, atol=5e-3) and v.signed
    f = abrir("formaldeido_b3lyp/orbitais.molden").first_structure()[1]
    write_cube(tmp_path / "h.cube", v, f)
    c = load(tmp_path / "h.cube").calculations[0]
    assert c.volume.quantity == "orbital" and np.allclose(c.volume.values, v.values, atol=1e-5 * abs(v.values).max() + 1e-7)
    assert np.allclose(c.volume.origin, v.origin, atol=1e-5) and np.allclose(c.frames[0].coords, f.coords, atol=1e-5)
    for p in fields.isosurface(v, 0.05), fields.isosurface(v, -0.05):
        assert len(p[2]) > 100
    pts = np.random.default_rng(0).uniform(-1, 1, (50, 3))
    assert np.quantile(np.abs(v.sample(pts) - fields.evaluate(ch2o, "orbital", pts, (0, 7))), 0.9) < 0.005      # longe das cúspides


def test_isosuperficie_esfera():
    from lqcviw.io.volume import Volume
    o, a, n = fields.grid(np.zeros((1, 3)), 0.1, 2)
    v = Volume(np.asarray(o), a, np.zeros(n))
    v.values = 2 - np.linalg.norm(v.points(), axis=1).reshape(n)
    m = fields.isosurface(v, 0.7)
    area, vol = fields.surface_statistics(v, m, 0.7)
    assert np.isclose(area, 4 * np.pi * 1.3 ** 2, rtol=0.01) and np.isclose(vol, 4 / 3 * np.pi * 1.3 ** 3, rtol=0.01)


def test_elf_lol_limites(ch2o):
    p = np.random.default_rng(1).uniform(-2, 2, (400, 3))
    for k in ("elf", "lol"):
        q = fields.evaluate(ch2o, k, p)
        assert (q >= 0).all() and (q <= 1).all()
    nuc = ch2o.coords[1][None]
    assert fields.evaluate(ch2o, "elf", nuc)[0] > 0.95      # caroço 1s: elétrons totalmente localizados


def test_nci_dimero_agua(abrir):
    """A ligação de hidrogênio aparece como região de RDG baixo com sinal(λ₂)ρ negativo entre H e O."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import scf
    from pyscf.tools import molden
    import tempfile

    from lqcviw.io.registry import load
    mol = pyscf.M(atom="O 0 0 0; H 0.96 0 0; H -0.24 0.93 0; O 2.92 0 0; H 3.2 -0.45 0.78; H 3.2 -0.45 -0.78", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    with tempfile.TemporaryDirectory() as t:
        molden.from_scf(mf, t + "/a.molden")
        w = load(t + "/a.molden").calculations[-1].wavefunction
    s, sl = fields.nci(w, step=0.1)
    p = s.points()
    mid = np.linalg.norm(p - [1.75, 0, 0], axis=1).reshape(s.shape) < 0.5
    k = np.argmin(np.where(mid, s.values, 9))
    assert s.values.flat[k] < 0.25 and -0.05 < sl.values.flat[k] < -0.01
    t = qtaim.analyse(w)
    b = [q for q in t.of("BCP") if q.atoms == (1, 3)]
    assert len(b) == 1 and 0.01 < b[0].rho < 0.05 and b[0].laplacian > 0 and t.complete


def test_qtaim_formaldeido(ch2o):
    t = qtaim.analyse(ch2o)
    assert t.complete and len(t.of("BCP")) == 3
    co = next(p for p in t.of("BCP") if p.atoms == (0, 1))
    assert 0.38 < co.rho < 0.45


def test_potencial_contra_carga_pontual(cation):
    pytest.importorskip("pyscf")
    d = np.array([[0, 0, 40.0], [30, 30, 0]])
    v = fields.evaluate(cation, "potencial", d)
    assert np.allclose(v, BOHR / np.linalg.norm(d, axis=1), rtol=0.05)


def test_dos(ch2o, cation):
    for w in (ch2o, cation):
        for method in ("lowdin", "mulliken"):
            c = dos.ao_contributions(w, 0, method)
            assert np.allclose(c.sum(1), 1, atol=1e-4)
    occ = ch2o.occ[0] if isinstance(ch2o.occ, (list, tuple)) else ch2o.occ
    # Soma das contribuições ocupadas por átomo = população de Löwdin
    c = dos.ao_contributions(ch2o, 0)
    at = ch2o.atom_of_ao
    pop = np.array([(np.asarray(occ)[:, None] * c)[:, at == a].sum() for a in range(4)])
    q = ch2o.lowdin()
    q = q[0] if isinstance(q, tuple) else q
    if np.asarray(occ).max() > 1.5:
        assert np.allclose(ch2o.numbers - pop, q, atol=1e-4)
    assert np.isclose(sum(f for *_, f in dos.composition(ch2o, 0, 7, threshold=0)), 1, atol=1e-4)
    x = np.linspace(-600, 200, 100001)
    y = dos.curve([-0.5, 0.1], [1, 1], x)
    assert np.isclose(np.trapezoid(y, x), 2, atol=1e-4)
    a, b = at == 0, at == 1
    op = dos.overlap_population(ch2o, 0, a, b)
    assert op[:8].sum() > 0


# Mapas ---------------------------------------------------------------------------------------------

def test_mapa_2d(abrir):
    p = abrir("mapa_2d/etilenoglicol_mapa.xyz").calculations[-1].path
    x = dynamics.series(p.frames, (0, 1, 2, 3)) % 360
    y = dynamics.series(p.frames, (4, 0, 1, 2)) % 360
    x[x > 355] -= 360
    y[y > 355] -= 360
    r = landscape.regular(x, y, p.energies, tol=5)
    assert r is not None and r[2].shape == (12, 12) and np.isfinite(r[2]).all()
    a, b = landscape.detect(p.frames, perceive(p.frames[0]))
    assert {a, b} == {(4, 0, 1, 2), (0, 1, 2, 3)}
    X, Y = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(-2, 2, 41))
    mins, sad = landscape.extrema(X[0], Y[:, 0], (X ** 2 - 1) ** 2 + Y ** 2)
    assert len(mins) == 2 and len(sad) == 1


# Confôrmeros ---------------------------------------------------------------------------------------

def test_conformeros(abrir):
    d = abrir("propanodiol_crest/crest_conformers.xyz").calculations[-1]
    fr = d.path.frames if d.path is not None else d.frames
    b = perceive(fr[0])
    r = conformers.analyse(fr, b, threshold=0.3)
    assert np.isclose(sum(c.population for c in r), 1) and r[0].relative == 0 and r[0].rmsd < 1e-6
    assert conformers.duplicates([fr[0], fr[0].copy(coords=fr[0].coords[:, [1, 2, 0]] + 3), fr[1]], b) == [1]
    w = conformers.analyse(fr, b, window=1.0)
    assert all(c.relative <= 1 for c in w)


# Dinâmica e cristais ------------------------------------------------------------------------------

def test_rdf_argonio(abrir):
    fr = abrir("dinamica/argonio_liquido.xyz").calculations[-1].path.frames
    r, g, n = dynamics.rdf(fr, 18, 18, bins=100)
    k = g.argmax()
    assert 3.5 < r[k] < 3.95 and 2.3 < g[k] < 3.6 and g[r < 3].max() < 0.02        # Rahman (1964): máximo em 3,7 Å
    i = np.argmin(np.where((r > 4.5) & (r < 6), g, 9))
    assert 10.5 < n[i] < 14
    x = dynamics.unwrap(fr)
    assert np.linalg.norm(np.diff(x, axis=0), axis=2).max() < 2.5
    t, m = dynamics.msd(x)
    assert m[-1] > m[0] > 0


def test_rdf_gas_ideal():
    rng = np.random.default_rng(3)
    cell = np.array([[12, 0, 0], [3, 11, 0], [1, 2, 13.0]])
    fr = [Frame([18] * 300, rng.random((300, 3)) @ cell, cell, (True,) * 3) for _ in range(20)]
    r, g, _ = dynamics.rdf(fr, 18, 18, bins=20)
    assert np.abs(g[5:] - 1).max() < 0.08


def test_trajetoria_molecular(abrir):
    fr = abrir("dinamica/alanina_dipeptideo_300K.xyz").calculations[-1].path.frames
    x = dynamics.stack(fr)
    assert dynamics.rmsd(x)[0] < 1e-8 and dynamics.rmsd(x)[-1] > 0.05
    f = dynamics.rmsf(x)
    h = fr[0].numbers == 1
    assert f[h].mean() > f[~h].mean() > 0
    d = dynamics.series(fr, (0, 1))
    assert 1.4 < d.mean() < 1.6


def test_celula_completa_com_poliedros(abrir):
    f = crystal.wrap(abrir("cristais/cod_9004141.cif").first_structure()[1])
    g = crystal.boundary(f, bonds=perceive(f))
    src, cn = g.info["imagens"], g.info["coordenação"]
    assert (g.numbers == f.numbers[src]).all() and [cn[i] for i in np.flatnonzero(f.numbers == 22)] == [6, 6]
    d = np.linalg.norm(g.coords[g.numbers == 8] - g.coords[1], axis=1)      # Ti central: octaedro inteiro na exibição
    assert (d < 2.1).sum() == 6


def test_cristal(abrir):
    f = abrir("cristais/nacl.vasp").first_structure()[1]
    p = crystal.parameters(f)
    assert np.isclose(p["a"], 5.6402) and np.isclose(p["Densidade"], 2.163, atol=0.01)
    assert np.isclose(crystal.plane_normal(f.cell, (2, 0, 0))[1], 2.8201)
    assert np.isclose(crystal.bragg_angle(f.cell, (2, 0, 0)), 31.70, atol=0.03)      # JCPDS 5-628: 31,69°
    s = crystal.supercell(f, 2, 2, 2)
    assert len(s.numbers) == 64 and np.isclose(crystal.parameters(s)["Densidade"], p["Densidade"])
    assert len(crystal.boundary(f).numbers) == 27
    assert crystal.whole_molecules(f, [])


# Cargas de Bader ----------------------------------------------------------------------------------------

def test_bader_da_funcao_de_onda(ch2o):
    """Formaldeído: a soma dá os 16 elétrons, os hidrogênios são iguais e o oxigênio fica perto de −1,1."""
    from lqcviw.science import bader
    b = bader.from_wavefunction(ch2o)
    assert abs(b.total - 16) < 1e-3 and abs(b.unassigned) < 1e-3
    assert abs(b.charges[2] - b.charges[3]) < 1e-3 and -1.25 < b.charges[0] < -1.0 and abs(b.charges.sum()) < 1e-3


def test_bader_de_camada_aberta(cation):
    from lqcviw.science import bader
    b = bader.from_wavefunction(cation)
    assert abs(b.charges.sum() - 1) < 2e-3 and abs(b.spins.sum() - 1) < 2e-3 and abs(b.charges[1] - b.charges[2]) < 2e-3


def test_bader_da_grade_concorda_com_a_analitica(abrir, ch2o):
    from lqcviw.science import bader, fields
    d = abrir("formaldeido_b3lyp/orbitais.molden")
    w = ch2o
    v = fields.compute(w, "densidade", None, 0.06, 3.0)
    g, a = bader.from_grid(v, d.first_structure()[1]), bader.from_wavefunction(w)
    assert np.abs(g.electrons[2:] - a.electrons[2:]).max() < 0.01 and np.abs(g.electrons[:2] - a.electrons[:2]).max() < 0.06
    v.values *= 0.5
    assert bader.from_grid(v, d.first_structure()[1]).charges is None       # densidade parcial: só populações


def test_bader_de_grade_periodica():
    """Gaussianas de larguras iguais em NaCl fictício: cada bacia guarda a carga do seu centro, em qualquer posição da célula."""
    from lqcviw.core.model import Frame
    from lqcviw.io.volume import Volume
    from lqcviw.science import bader
    n, L = 40, 5.0
    f = Frame([1, 1], [[0, 0, 0], [2.5, 2.5, 2.5]], np.eye(3) * L, (True,) * 3)
    x = np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1)
    rho = np.zeros((n,) * 3)
    for c in f.coords:
        d = x - c
        d -= L * np.round(d / L)
        rho += np.exp(-(d ** 2).sum(-1) / 0.25)
    v = Volume(np.zeros(3), np.eye(3) * L / n, rho, "densidade", "e/bohr³")
    v.values *= 2 / v.integral()
    b = bader.from_grid(v, f)
    assert np.allclose(b.electrons, 1, atol=1e-6) and abs(b.unassigned) < 1e-9
