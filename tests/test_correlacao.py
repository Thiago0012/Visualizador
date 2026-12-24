"""Métodos pós-HF, multirreferência e acoplamento magnético: identidades exatas e regras de uso."""
import numpy as np
import pytest

from lqcviw.core.model import Frame
from lqcviw.engines import inputs, programs
from lqcviw.engines.base import Job
from lqcviw.engines.correlated import combine
from lqcviw.engines.correlation import ALPHA_BETA
from lqcviw.io.registry import load
from lqcviw.science import magnetism

W = Frame([8, 1, 1], [[0, 0, .1173], [0, .7572, -.4692], [0, -.7572, -.4692]])


def h2(d):
    return Frame([1, 1], [[0, 0, 0], [0, 0, d]])


def run(tmp_path, frame, task, method, basis, mult=1, **o):
    pytest.importorskip("pyscf")
    s = programs.prepare(Job("pyscf", task, method, basis, multiplicity=mult, cores=2, options=o), frame, tmp_path).start().wait(200)
    assert s.state == "concluído", s.message
    return load(s.outputs[0]).calculations[-1]


def test_dois_eletrons_sao_exatos(tmp_path):
    """Com dois elétrons, CCSD é a interação de configurações completa, igual ao CASSCF com todos os orbitais; aí o NEVPT2 não tem o que corrigir."""
    a = run(tmp_path, h2(1.4), "sp", "CCSD", "6-31g")
    b = run(tmp_path, h2(1.4), "sp", "CASSCF", "6-31g", electrons=2, orbitals=4, nevpt2=False)
    assert abs(a.energy - b.energy) < 1e-7 and a.energy < a.value("Energia Hartree–Fock")
    n = b.correlation["cas"]["occupations"]
    assert abs(sum(n) - 2) < 1e-8 and b.orbitals.gap() is None and b.orbitals.homo() == 0
    assert abs(b.wavefunction.electrons - 2) < 1e-4
    assert np.allclose(sorted(a.correlation["post"]["noon"]), sorted(n), atol=1e-5)


def test_agua_ccsd_t_com_base_extrapolada(tmp_path):
    c = run(tmp_path, W, "sp", "CCSD(T)", "cc-pvdz", cbs="delta")
    q = c.correlation["post"]
    assert q["core"] == 1 and q["t1"] < 0.01 and -76.39 < c.energy < -76.36            # limite de base com caroço congelado: cerca de −76,376 Eh
    assert q["cbs"]["hf"] < q["cbs"]["hf_big"] < q["hf"] and any("referência" in w for w in c.warnings)


def test_mp2_otimiza_e_interage(tmp_path):
    c = run(tmp_path, W, "opt", "MP2", "6-31g(d)")
    d = np.linalg.norm(c.frames[-1].coords[0] - c.frames[-1].coords[1])
    assert abs(d - 0.969) < 0.002                   # MP2/6-31G(d): 0,969 Å
    f = Frame([8, 1, 1, 2], np.vstack([W.coords, [[0, 0, 3.4]]]))
    e = run(tmp_path, f, "inter", "MP2", "cc-pvdz", fragments=[[0, 1, 2], [3]], fragment_charges=[0, 0], fragment_multiplicities=[1, 1])
    assert e.value("ΔE interação") < e.value("ΔE interação (CP)") and e.value("BSSE") > 0


def test_estabilidade_abre_a_camada(tmp_path):
    a = run(tmp_path, h2(2.5), "sp", "HF", "6-31g", stable=True)
    q = run(tmp_path, h2(0.74), "sp", "HF", "6-31g", stable=True)
    assert a.value("⟨S²⟩") > 0.9 and a.value("Ganho ao seguir a instabilidade") < -50 and any("dirradicalar" in w for w in a.warnings)
    assert q.value("⟨S²⟩") is None and q.value("Estabilidade do SCF") == "solução estável"


def test_acoplamento_contra_o_valor_exato(tmp_path):
    """No H₂ distendido, E(T) − E(S) = −2J; a interação de configurações completa dá o valor exato na base."""
    c = run(tmp_path, h2(2.2), "j", "HF", "6-31g", mult=3, fragments=[[0], [1]])
    s = run(tmp_path, h2(2.2), "sp", "CCSD", "6-31g", core=False)
    t = run(tmp_path, h2(2.2), "sp", "CCSD", "6-31g", mult=3, core=False)
    exact = -(t.energy - s.energy) / 2 * 219474.63
    assert c.value("J") < 0 and abs(c.value("J") / exact - 1) < 0.25
    m = c.correlation["j"]["spins"]
    assert m[0] < -0.8 and m[1] > 0.8


def test_extrapolacao_recupera_a_formula():
    n, a, b = ALPHA_BETA["cc-pvdz"]
    r = [{"hf": -76.0 + 0.5 * np.exp(-a * np.sqrt(x)), "mp2": -0.3 + 0.4 * x ** -b, "ccsd": -0.31 + 0.4 * x ** -b, "triples": -0.01} for x in (n, n + 1)]
    q = combine(*r, "cc-pVDZ", "same")
    assert np.isclose(q["hf"], -76) and np.isclose(q["corr"], -0.32)
    q = combine(*r, "cc-pVDZ", "delta")
    assert np.isclose(q["corr"], -0.3) and np.isclose(q["delta"], -0.02) and np.isclose(q["total"], -76.32)


def test_par_de_heisenberg():
    assert np.isclose(magnetism.chi_t(300, 0, .5, .5)[0], 0.75, atol=1e-3)                    # dois spins ½ independentes: 2 × 0,375
    assert np.isclose(magnetism.chi_t(2, 200, .5, .5)[0], 1.0, atol=1e-3)                     # só o tripleto: 1,00
    assert magnetism.chi_t(2, -200, .5, .5)[0] < 1e-6
    assert magnetism.ladder(-10, 1, 1) == [(0, 0), (1, 20), (2, 60)]                          # E(S) = −J S(S + 1)


@pytest.mark.parametrize("task,method,mult,o,text", [
    ("freq", "CCSD(T)", 1, {}, "está disponível para"), ("opt", "CCSD(T)", 1, {}, "MP2 e CCSD"), ("sp", "MP2", 1, {"cbs": "delta"}, "exige CCSD"),
    ("sp", "MP2", 1, {"disp": "d4"}, "dispersão"), ("sp", "CASSCF", 1, {"electrons": 3, "orbitals": 4}, "não formam"), ("sp", "CASSCF", 1, {"avas": ""}, "informe os orbitais"),
    ("sp", "CASSCF", 1, {"avas": "Fe 3d"}, "não há Fe"), ("sp", "CASSCF", 1, {"electrons": 4, "orbitals": 4, "active": [4, 5]}, "4 números"), ("j", "B3LYP", 1, {}, "pelo menos 3"),
    ("opt", "B3LYP", 1, {"stable": True}, "solução SCF estável")])
def test_pedidos_impossiveis_sao_recusados(task, method, mult, o, text):
    with pytest.raises(ValueError, match=text):
        inputs.pyscf_job(Job("pyscf", task, method, "cc-pvdz", multiplicity=mult, options=o), W)
