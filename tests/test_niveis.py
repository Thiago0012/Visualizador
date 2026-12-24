"""Níveis em uma dimensão, estrutura vibracional e contas curtas, contra soluções analíticas."""
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.model import Frame, Modes
from lqcviw.core.units import BOHR, HARTREE_CM
from lqcviw.io.registry import load
from lqcviw.science import calculators as calc
from lqcviw.science import vibronic, wells

EX = Path(__file__).parents[1] / "exemplos"


def test_morse_contra_a_solucao_exata():
    """Parâmetros do H₂: De = 0,1744 Eh, a = 1,0285 bohr⁻¹; E(v) = ω(v + ½) − ωx(v + ½)²."""
    de, a, m = 0.1744, 1.0285 / BOHR, 0.503913
    x = np.linspace(0.3, 4.5, 90)
    e, e0, x0, *_ = wells.well(x, de * (1 - np.exp(-a * (x - 0.7414))) ** 2 - 1.17, m)
    w = np.sqrt(4 * de * HARTREE_CM * wells.B_CM * a * a / m)
    k = np.arange(6) + .5
    assert np.allclose(e[:6], w * k - (wells.B_CM * a * a / m) * k ** 2, atol=0.5) and np.isclose(x0, 0.7414, atol=1e-4) and np.isclose(e0, -1.17, atol=1e-7)
    we, wx = wells.constants(e)
    assert np.isclose(we, w, rtol=1e-3) and 100 < wx < 130


def test_rotor_nos_dois_limites():
    a = np.arange(0, 360, 15.0)
    free, *_ = wells.rotor(a, np.zeros(len(a)), 3.0)
    assert np.allclose(free[:5], wells.B_CM / 3.0 * np.array([0, 1, 1, 4, 4]), atol=1e-6)
    v3 = 4000.0                         # barreira alta: três poços quase harmônicos, ν = 3 √(V₃ B)
    e, c, _, rms = wells.rotor(a, v3 / 2 * (1 + np.cos(3 * np.radians(a))) / HARTREE_CM, 3.0)
    nu = 3 * np.sqrt(v3 * wells.B_CM / 3.0)
    assert np.ptp(e[:3]) < 0.1 and np.isclose(e[3] - e[0], nu, rtol=0.04) and rms < 1e-6
    s, h = wells.statistics(e, 298.15, 3), wells.harmonic(e[3] - e[0], 298.15)
    assert np.isclose(s["S"], h["S"], atol=0.4)


def test_rotor_do_butano():
    c = load(EX / "butano_diedro_xtb/calc.out").calculations[-1]
    f = c.path.frames[0]
    b = perceive(f)
    ids = next((q.a, q.b) for q in b if f.numbers[q.a] == f.numbers[q.b] == 6 and all(sum(f.numbers[j] == 6 for p in b for i, j in ((p.a, p.b), (p.b, p.a)) if i == k) == 2 for k in (q.a, q.b)))
    near = lambda i, no: next(j for p in b for k, j in ((p.a, p.b), (p.b, p.a)) if k == i and j != no and f.numbers[j] == 6)
    d = (near(ids[0], ids[1]), *ids, near(ids[1], ids[0]))
    assert 15 < wells.reduced_inertia(f, b, d) < 30
    with pytest.raises(ValueError, match="anel"):
        r = np.radians(np.arange(6) * 60)
        g = Frame([6] * 6, np.c_[1.4 * np.cos(r), 1.4 * np.sin(r), 0 * r])
        wells.reduced_inertia(g, perceive(g), (0, 1, 2, 3))


def two(nu, d):
    """Diatômica com a segunda geometria alongada de ``d`` Å."""
    f = Frame([6, 8], [[0, 0, 0], [0, 0, 1.13]])
    v = np.zeros((1, 2, 3))
    v[0, 0, 2], v[0, 1, 2] = -1 / 12.0, 1 / 15.99491462
    return Modes(np.array([nu]), v / np.linalg.norm(v), frame=f), Frame([6, 8], [[0, 0, 0], [0, 0, 1.13 + d]])


def test_huang_rhys_e_perfil():
    m, g = two(2170.0, 0.1)
    c = vibronic.coupling(m, g)
    mu = 12 * 15.99491462 / 27.99491462
    s = mu * 1.66053906892e-27 * 4 * np.pi ** 2 * 299792458 * 217000 * 1e-22 / (2 * 6.62607015e-34)
    assert np.isclose(c.huang_rhys[0], s, rtol=1e-6) and np.isclose(c.captured, 1, atol=1e-9)
    x, y = vibronic.lineshape(c, 100, 5)
    h = x[1] - x[0]
    assert np.isclose(y.sum() * h, 1, atol=1e-6) and np.isclose((x * y).sum() * h, c.reorganization, rtol=1e-4)       # centro da banda em λ
    a = [y[np.abs(x - 2170 * k) < 400].sum() * h for k in range(4)]
    assert np.allclose(np.array(a[1:]) / a[0], [s, s ** 2 / 2, s ** 3 / 6], rtol=1e-3)                                # distribuição de Poisson
    b = vibronic.bands(c, 65000, 100)
    assert b["absorção"][0].mean() > 65000 > b["emissão"][0].mean()


def _exact(d, temperature, x, fwhm, n=36):
    """Fatores de Franck–Condon de dois modos por diagonalização de H_f na base de osciladores do estado inicial."""
    a, one = np.diag(np.sqrt(np.arange(1, n)), 1), np.eye(n)
    put = lambda o, k: np.kron(o, one) if k == 0 else np.kron(one, o)
    Q = [put((a + a.T) / np.sqrt(2 * v), k) for k, v in enumerate(d.initial)]
    kin = sum(-0.25 * v * put((a.T - a) @ (a.T - a), k) for k, v in enumerate(d.initial))
    inv = np.linalg.inv(d.J)
    qf = [sum(inv[m, k] * (Q[k] - d.K[k] * np.eye(n * n)) for k in range(2)) for m in range(2)]
    e, u = np.linalg.eigh(kin + 0.5 * sum(v ** 2 * q @ q for v, q in zip(d.final, qf)))
    ei = np.add.outer(np.arange(n) * d.initial[0], np.arange(n) * d.initial[1]).ravel()
    p = np.exp(-1.438776877 / temperature * ei)
    p /= p.sum()
    s, y = fwhm / 2.3548200450309493, np.zeros(len(x))
    for i in np.flatnonzero(p > 1e-5):
        j = u[i] ** 2 > 1e-7
        at = e[j] - d.final.sum() / 2 - ei[i]
        y += p[i] * (u[i][j] ** 2 * np.exp(-0.5 * ((x[:, None] - at) / s) ** 2)).sum(1) / s / np.sqrt(2 * np.pi)
    return y


@pytest.mark.parametrize("temperature", [1.0, 500.0])
def test_duschinsky_contra_diagonalizacao(temperature):
    a = 0.5
    J = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    d = vibronic.Duschinsky(np.array([900.0, 1400.0]), np.array([700.0, 1600.0]), J, np.array([0.03, -0.02]), 1.0, 0)
    x, y = vibronic.duschinsky_lineshape(d, 150, temperature)
    k = (x > -3000) & (x < 7000)
    assert np.abs(y[k] - _exact(d, temperature, x[k], 150)).max() < 1e-4 * y.max()
    assert np.isclose(y.sum() * (x[1] - x[0]), 1, atol=1e-6)


def test_duschinsky_no_limite_de_osciladores_deslocados():
    m, g = two(2170.0, 0.1)
    n = Modes(m.freqs, m.vectors, frame=g)
    d, c = vibronic.duschinsky(m, n), vibronic.coupling(m, g)
    assert np.isclose(d.reorganization, c.reorganization, rtol=1e-6) and d.zero_point == 0
    x, y = vibronic.duschinsky_lineshape(d, 200)
    u, v = vibronic.lineshape(c, 200)
    assert np.abs(y - np.interp(x, u, v)).max() < 2e-3 * y.max()
    b = vibronic.bands(d, 65000, 200, 298.15, vibronic.duschinsky(n, m))
    assert b["absorção"][0].mean() > 65000 > b["emissão"][0].mean()


def test_contas_curtas():
    assert np.isclose(calc.reduction_potential(0, -4.28 / 27.211386245981, 1, 4.28), 0) and np.isclose(calc.reduction_potential(0, calc.PROTON - 4.28 / 27.211386245981, 1, 4.28, 1, 7), -0.41410, atol=2e-4)
    assert np.isclose(calc.pka(0, -calc.PROTON), 0) and np.isclose(calc.pka_relative(0, 1.3642 / 627.509474, 0, 0, 4.76), 5.76, atol=1e-3)
    k, b = calc.marcus(100, 1.0, -1.0)
    assert b == 0 and np.isclose(k, 2.582e12, rtol=5e-3) and calc.marcus(100, 1.0, -1.5)[0] < k > calc.marcus(100, 1.0, -.5)[0]
    assert np.isclose(calc.outer_reorganization(3, 3, 6, 1.8, 78.4), 14.3996 / 6 * (1 / 1.8 - 1 / 78.4), rtol=1e-4)
