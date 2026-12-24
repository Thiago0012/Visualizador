"""Esquemas visuais, fórmula 2D, pontos de sela e propriedades da molécula: partes sem janela."""
import json

import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.model import Bond, Calculation, Frame, Modes
from lqcviw.render import formula, scene
from lqcviw.science import molecule, vibrations


def _smiles(s):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(s))
    AllChem.EmbedMolecule(m, randomSeed=7)
    Chem.Kekulize(m, clearAromaticFlags=True)
    f = Frame([a.GetAtomicNum() for a in m.GetAtoms()], m.GetConformer().GetPositions())
    return f, [Bond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()) for b in m.GetBonds()]


def _labels(s, h, c, groups):
    f, b = _smiles(s)
    out, gone = formula.labels(f.numbers, b, formula.shown_hydrogens(f.numbers, b, h), c, groups)
    return sorted("".join(t + (str(n) if n > 1 else "") for t, n in v) for i, v in out.items() if i not in gone)


# Esquemas -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(scene.PRESETS))
def test_esquema_monta_e_volta_do_json(name):
    s = scene.scheme(name)
    assert scene.scheme_name(s) == name                     # nenhum esquema é cópia de outro
    assert scene.Style.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    f, b = _smiles("CC(=O)Nc1ccc(O)cc1")
    sc = scene.build(f, b, s)
    assert np.isfinite(sc.sph_pos).all() and np.isfinite(sc.cyl).all()
    if s.representation == "formula":
        assert not len(sc.sph_pos) and not len(sc.cyl)      # o desenho é todo vetorial
        assert (sc.pick_radius > 0).any()                   # mas os átomos continuam clicáveis
    else:
        assert len(sc.sph_pos) and len(sc.cyl) or s.representation == "cpk"


def test_aparencia_gravada_invalida():
    with pytest.raises(ValueError):
        scene.Style.from_dict({"representation": "holograma"})
    s = scene.Style.from_dict({"atom_scale": 0.3, "show_hydrogens": False, "element_colors": {"6": [1, 0, 0]}})
    assert s.atom_scale == 0.3 and s.element_colors == {6: (1, 0, 0)}


def test_paletas():
    cpk = scene.element_palette("CPK clássica")
    assert np.allclose(cpk[8], (240 / 255, 0, 0)) and np.allclose(cpk[79], (218 / 255, 165 / 255, 32 / 255))
    g = scene.element_palette("Tons de cinza")
    assert np.allclose(g[:, 0], g[:, 1]) and np.allclose(g[:, 1], g[:, 2])


def test_contas_nas_ligacoes_fracas():
    f = Frame([8, 1, 1, 8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0], [2.9, 0, 0], [3.2, .5, .76], [3.2, .5, -.76]])
    b = [*perceive(f), Bond(1, 3, 0, "hbond")]
    dash, bead = scene.build(f, b, scene.Style()), scene.build(f, b, scene.Style(weak="bead"))
    assert len(bead.sph_pos) > len(dash.sph_pos) == 6 and len(bead.cyl) < len(dash.cyl)


# Fórmula 2D -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("smiles,h,c,groups,want", [
    ("C[N+](=O)[O-]", "none", "ch3", True, ["CH3", "NO2"]),
    ("CC(=O)O", "none", "none", True, ["CO2H"]),
    ("CC(=O)O", "none", "none", False, ["O", "OH"]),
    ("CC(=O)O", "polar", "none", False, ["H", "O", "O"]),
    ("CCN", "none", "ch2", False, ["CH2", "CH3", "NH2"]),
    ("Cc1ccccc1", "none", "all", False, ["C"] + ["CH"] * 5 + ["CH3"]),
    ("FC(F)(F)c1ccccc1", "none", "none", True, ["CF3"]),
    ("O", "none", "none", True, ["OH2"]),
    ("C", "none", "none", True, ["CH4"]),
    ("[H][H]", "none", "none", True, ["H", "H"]),
])
def test_rotulos_da_formula(smiles, h, c, groups, want):
    assert _labels(smiles, h, c, groups) == sorted(want)


def test_formula_conserva_a_composicao():
    """Somando vértices sem rótulo (C e seus H) aos rótulos, a composição é a da molécula."""
    f, b = _smiles("Cc1ccc([N+](=O)[O-])cc1CNCC(=O)O")
    out, _ = formula.labels(f.numbers, b, formula.shown_hydrogens(f.numbers, b, "none"), "all", True)
    total = {}
    for v in out.values():
        for t, n in v:
            total[t] = total.get(t, 0) + n
    assert total == {"C": 10, "H": 12, "N": 2, "O": 4}


@pytest.mark.parametrize("back", [(1, 1, 1), (0, 0, 0), (0.05, 0.06, 0.08)])
def test_letras_legiveis(back):
    def lum(c):
        c = np.asarray(c, float)
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return c @ (0.2126, 0.7152, 0.0722)
    for c in scene.element_palette("LQC"):
        a, b = sorted((lum(formula.ink(c, back)), lum(back)))
        assert (b + 0.05) / (a + 0.05) >= 4.49


# Pontos de sela -------------------------------------------------------------------------------------

def _calc(freqs, sought=None):
    f = Frame([1, 6, 7], [[1.0, 0.7, 0], [0, 0, 0], [1.18, 0, 0]])
    return Calculation(modes=Modes(np.array(freqs, float), np.ones((len(freqs), 3, 3)), frame=f), sought=sought)


@pytest.mark.parametrize("freqs,sought,kind,level", [
    ([100, 2000, 3000], None, "mínimo", "ok"),
    ([-1148, 2000, 3000], None, "sela", "ok"),
    ([-1148, -20, 3000], None, "sela", "info"),
    ([-900, -300, 3000], None, "sela de ordem 2", "warn"),
    ([-12, 200, 3000], None, "indefinido", "info"),
    ([-30, 200, 3000], "sela", "sela", "info"),
    ([100, 2000, 3000], "sela", "mínimo", "warn"),
])
def test_natureza_do_ponto(freqs, sought, kind, level):
    s = vibrations.stationary_point(_calc(freqs, sought))
    assert (s.kind, s.level) == (kind, level), s


def test_sela_procurada_sem_frequencias():
    s = vibrations.stationary_point(Calculation(sought="sela"))
    assert s.level == "warn" and "Calcule as frequências" in s.text
    assert vibrations.stationary_point(Calculation()) is None


def test_modo_de_reacao_do_hcn(abrir):
    c = abrir("hcn_hnc/ts/resultado.lqcres").calculations[-1]
    m = c.modes
    assert c.is_ts and c.reaction_mode == 0 and m.freqs[0] < -1100
    f, v = m.frame, m.vectors[0]
    text, pairs = vibrations.reaction_coordinate(f, v, perceive(f))
    h = int(np.flatnonzero(f.numbers == 1)[0])
    signs = {frozenset(p): np.sign(d) for p, d in pairs}
    assert all(h in p for p in signs) and sorted(signs.values()) == [-1, 1] and "aumenta" in text and "diminui" in text
    a, b = vibrations.displaced(f, v, 0.2)
    assert np.allclose((a.coords + b.coords) / 2, f.coords)
    assert np.isclose(np.linalg.norm(b.coords - f.coords, axis=1).max(), 0.2) and a.energy is None


# Propriedades da molécula ---------------------------------------------------------------------------

GROUPS = {"H2O": "C2v", "NH3": "C3v", "CH4": "Td", "C6H6": "D6h", "C2H6": "D3d", "C2H4": "D2h", "C3H4_D2d": "D2d", "H2O2": "C2", "BF3": "D3h", "trans-butane": "C2h", "CH3OH": "Cs", "CO2": "linear", "C60": "Ih"}


@pytest.mark.parametrize("name", GROUPS)
def test_grupo_pontual(name):
    build = pytest.importorskip("ase.build")
    a = build.molecule(name)
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    f = Frame(a.numbers, a.positions @ q + 1.7)
    assert molecule.point_group(molecule.operations(f, 0.01)) == GROUPS[name]


def test_simetrizacao():
    a = pytest.importorskip("ase.build").molecule("C6H6")
    x = a.positions + np.random.default_rng(1).normal(size=(12, 3)) * 0.01
    assert molecule.point_group(molecule.operations(Frame(a.numbers, x), 0.001)) == "C1"
    y, g, moved = molecule.symmetrize(Frame(a.numbers, x), 0.08)
    assert g == "D6h" and 0 < moved < 0.05
    assert molecule.point_group(molecule.operations(Frame(a.numbers, y), 1e-6)) == "D6h"
    with pytest.raises(ValueError):
        molecule.symmetrize(Frame([6, 1, 9, 17, 35], [[0, 0, 0], [.6, .6, .6], [.8, -.8, -.8], [-1, 1, -1], [-1.1, -1.1, 1.1]]))


def test_inercia_superficie_e_isotopos():
    # H₂O com a geometria usada por Hehre et al. nas tabelas do G2: A, B e C por conta direta com I = Σ m r².
    f = Frame([8, 1, 1], [[0, 0, 0.1173], [0, .7572, -.4692], [0, -.7572, -.4692]])
    i = molecule.inertia(f)
    mo, mh = 15.99491462, 1.00782503
    z = np.array([0.1173, -.4692, -.4692])
    m = np.array([mo, mh, mh])
    z = z - m @ z / m.sum()
    want = sorted([2 * mh * .7572 ** 2, m @ z ** 2, m @ z ** 2 + 2 * mh * .7572 ** 2])
    assert np.allclose(i.moments, want, rtol=1e-6) and np.allclose(i.rotational, 505379.0 / np.array(want) / 1000, rtol=1e-5)
    a, v = molecule.surface(Frame([6], [[0, 0, 0]]))
    assert np.isclose(a, 4 * np.pi * 1.7 ** 2) and np.isclose(v, 4 / 3 * np.pi * 1.7 ** 3)
    a2, v2 = molecule.surface(Frame([6, 6], [[0, 0, 0], [1.5, 0, 0]]), points=5000)
    cap = np.pi * (1.7 - 0.75) ** 2 * (3 * 1.7 - (1.7 - 0.75)) / 3          # calota perdida por esfera
    assert np.isclose(v2, 2 * (v - cap), rtol=2e-3) and np.isclose(a2, 2 * (a - 2 * np.pi * 1.7 * 0.95), rtol=2e-3)
    m, w = molecule.isotope_pattern({6: 1, 1: 2, 17: 2})
    assert np.isclose(m[0], 83.95336, atol=1e-4) and np.isclose(w[2], 63.9, atol=0.3) and np.isclose(w[4], 10.2, atol=0.2)
    m, _ = molecule.isotope_pattern({6: 8, 1: 10, 7: 4, 8: 2}, 1)
    assert np.isclose(m[0], 194.0798, atol=1e-4)
