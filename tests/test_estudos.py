"""Microcinética contra soluções exatas e material suplementar com energias compostas."""
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.units import ENERGY
from lqcviw.io.registry import load
from lqcviw.science import microkinetics as mk
from lqcviw.science import supporting
from lqcviw.science.thermo import eyring

EX = Path(__file__).parents[1] / "exemplos"
KCAL = ENERGY["kcal/mol"]


def test_primeira_ordem_e_sequencia_contra_a_solucao_exata():
    s = mk.parse("A = B ; 18 ; -30\nB = C ; 18,5 ; -30", KCAL)
    a, b = (float(eyring(q / KCAL, 298.15)) for q in (18, 18.5))
    r = mk.simulate(s, mk.concentrations("A = 0,2", mk.species(s)), 298.15, 5 / b)
    ca, cb = 0.2 * np.exp(-a * r.times), 0.2 * a / (b - a) * (np.exp(-a * r.times) - np.exp(-b * r.times))
    assert np.allclose(r.conc[:, 0], ca, atol=1e-6) and np.allclose(r.conc[:, 1], cb, atol=1e-6) and np.allclose(r.conc.sum(1), 0.2)
    assert np.isclose(mk.half_life(r, "A"), np.log(2) / a, rtol=2e-3)


def test_equilibrio_e_difusao():
    s = mk.parse("A + B = C ; 3 ; -3", KCAL)
    r = mk.simulate(s, mk.concentrations("A=0,1; B=0,1", mk.species(s)), 298.15, 1.0)
    a, b, c = r.conc[-1]
    assert np.isclose(c / (a * b), np.exp(3 / KCAL * 4.3597447222071e-18 * 6.02214076e23 / (8.31446261815324 * 298.15)), rtol=1e-4)
    assert np.isclose(r.k[0][0], mk.DIFFUSION) and r.notes
    assert np.allclose(mk.settle(s, mk.concentrations("A=0,1; B=0,1", mk.species(s)), 298.15).conc[-1], r.conc[-1], rtol=5e-3)
    q = mk.simulate(s, mk.concentrations("A=0,1; B=0,1", mk.species(s)), 298.15, 1.0, fixed=["B"])
    assert np.allclose(q.conc[:, 1], 0.1)


@pytest.mark.parametrize("text", ["A = B ; 5", "A = B ; 2 ; 9", "A = B ; x ; 1", "A ; 3 ; 1", "A = A ; 3 ; 0", "", "2 A + 2 B = C ; 3 ; 1"])
def test_etapas_invalidas(text):
    with pytest.raises(ValueError):
        mk.parse(text, KCAL)


def test_equacoes_e_texto_de_volta():
    s = mk.parse("2 A + H2O -> B ; 10 ; -1\nFe2+ + L = FeL ; 12,5 ; 3 # nota", KCAL)
    assert dict(s[0].left) == {"A": 2, "H2O": 1} and dict(s[1].left) == {"Fe2+": 1, "L": 1}
    q = mk.parse(mk.write(s, KCAL), KCAL)
    assert [x.left for x in q] == [x.left for x in s] and np.isclose(q[1].barrier, s[1].barrier)


def test_rede_adts_vira_etapas():
    net = load(EX / "rede_adts/synthetic.network.json").calculations[-1].network
    s, start = mk.from_network(net)
    assert mk.parse(mk.write(s, KCAL), KCAL) and set(start) <= set(mk.species(s))
    r = mk.settle(s, mk.concentrations(f"{start[0]} = 1", mk.species(s)), 500)
    assert np.allclose(r.conc.sum(1), 1, atol=1e-6)


def test_material_suplementar_com_energia_composta():
    a = load(EX / "hcn_hnc/hcn/resultado.lqcres").calculations[-1]
    ts = load(EX / "hcn_hnc/ts/resultado.lqcres").calculations[-1]
    high = load(EX / "hcn_hnc/hcn/resultado.lqcres").calculations[-1]
    high.modes, high.basis = None, "def2-QZVP"
    high.props["Energia eletrônica"].value = a.energy - 0.5
    high.frames[-1].coords = high.frames[-1].coords[:, [1, 2, 0]] + 3          # rodada e deslocada: ainda é a mesma geometria
    e = supporting.pair([("HCN", "PySCF", a), ("sp", "PySCF", high), ("TS", "PySCF", ts)])
    assert [q.name for q in e] == ["HCN", "TS"] and e[0].single is high and e[1].single is None
    r = supporting.energies(e[0])
    assert np.isclose(r["G_comp"] - r["G"], -0.5) and np.isclose(r["H"] - r["E"] - (r["H_comp"] - r["E_high"]), 0)
    t = supporting.html(e, "en")
    assert "transition state" in t and "Imaginary frequency" in t and "def2-QZVP" in t and "," not in t.split("<pre>")[1].split("</pre>")[0]
    assert "Material suplementar" in supporting.html(e, "pt") and supporting.xyz(e).count("\n") == 2 * 5
