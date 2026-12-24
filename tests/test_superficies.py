"""Estado excitado, cruzamento entre estados de spin, e distorção e interação: identidades e casos conhecidos."""
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.model import Frame
from lqcviw.core.units import HARTREE_EV
from lqcviw.engines import base, inputs, programs
from lqcviw.engines.base import Job
from lqcviw.io.registry import load

CH2 = Frame([6, 1, 1], [[0, 0, 0], [0, .9, .6], [0, -.9, .6]])
CH2O = Frame([8, 6, 1, 1], [[0, 0, 1.21], [0.05, 0, 0], [0, .94, -.58], [0, -.94, -.58]])


def run(tmp_path, job, frame):
    if job.engine == "pyscf":
        pytest.importorskip("pyscf")
    elif base.locate(job.engine) is None:
        pytest.skip(f"{job.engine} não instalado")
    s = programs.prepare(job, frame, tmp_path).start().wait(200)
    assert s.state == "concluído", s.message
    return load(s.outputs[0])


@pytest.mark.parametrize("charge", [0, 1])
@pytest.mark.parametrize("way", ["TDDFT", "TDA"])
def test_matriz_completa_igual_ao_davidson(charge, way):
    """Energias, forças do oscilador e gradiente iguais aos do método iterativo do PySCF."""
    pytest.importorskip("pyscf")
    from pyscf import dft, gto

    from lqcviw.engines.response import solve
    mf = dft.KS(gto.M(atom="O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692", basis="6-31g", charge=charge, spin=charge, verbose=0), xc="b3lyp").run()
    r = []
    for f in (solve, lambda t: t.kernel()):
        td = getattr(mf, way)()
        td.nstates, td.conv_tol = 4, 1e-8
        f(td)
        g = td.nuc_grad_method()
        g.verbose = 0
        r.append((td.e, td.oscillator_strength(), g.kernel(state=1)))
    for a, b in zip(*r):
        assert np.allclose(a, b, atol=1e-5)


def test_estado_excitado_otimizado(tmp_path):
    """S₁ do formaldeído (n→π*): a ligação C–O alonga e a emissão fica abaixo da absorção."""
    c = run(tmp_path, Job("pyscf", "optx", "HF", "sto-3g", cores=2, options={"root": 1, "tda": True}), CH2O).calculations[-1]
    f = c.frames[-1].coords
    assert np.linalg.norm(f[0] - f[1]) > 1.28
    up, down, adia = (c.value(k) for k in ("Absorção vertical, geometria inicial", "Emissão vertical, geometria final", "ΔE adiabática"))
    assert down < adia < up
    assert abs(up - adia - c.value("Reorganização no estado excitado")) < 1e-9 and abs(adia - down - c.value("Reorganização no estado fundamental")) < 1e-9
    assert abs(c.transitions.energies[0] / 8065.544 - down) < 1e-4
    assert c.convergence[-1]["RMS do gradiente"][2]


def test_cruzamento_do_metileno(tmp_path):
    """Singleto e tripleto têm a mesma energia no ponto, que fica acima dos dois mínimos."""
    d = run(tmp_path, Job("pyscf", "mecp", "B3LYP", "sto-3g", cores=2, options={"second_multiplicity": 3}), CH2)
    c = d.calculations[-1]
    assert abs(c.value("Diferença entre os estados no cruzamento")) < 0.02
    low = {q.multiplicity: q.energy for q in d.calculations[:2]}
    assert set(low) == {1, 3} and c.energy >= max(low.values()) - 1e-6
    # Os multiplicadores conferem: na costura, os dois gradientes são paralelos ao da diferença.
    import json

    from lqcviw.engines.paths_worker import PySCF
    j = json.loads(next(tmp_path.rglob("calc.json")).read_text())
    g1, g2 = (PySCF({**j, "multiplicity": m}).grad(c.frames[-1].coords)[1].ravel() for m in (1, 3))
    a = (g1 - g2) / np.linalg.norm(g1 - g2)
    assert np.abs(g1 - (g1 @ a) * a).max() < 1e-3


def test_distorcao_e_interacao_somam_o_total(tmp_path):
    p = load(Path(__file__).parents[1] / "exemplos/diels_alder/resultado.lqcres").calculations[-1].path
    k = [p.ts, len(p.frames) - 1]
    frag = [[0, 1, 2, 5, 6, 7, 8, 9, 14, 15], [3, 4, 10, 11, 12, 13]]
    o = {"fragments": frag, "fragment_charges": [0, 0], "fragment_multiplicities": [1, 1], "relax": True,
         "path": {"kind": "irc", "label": "s", "x": [0.0, 1.0], "ts": 0, "frames": [p.frames[i].coords.tolist() for i in k]}}
    c = run(tmp_path, Job("xtb", "strain", "GFN2-xTB", cores=2, options=o), p.frames[p.ts]).calculations[-1]
    t, b, i = c.strain.terms()
    assert np.allclose(t, b.sum(0) + i) and np.allclose(c.strain.complex, p.energies[k], atol=2e-5)
    assert (b > -1e-6).all() and b.sum(0)[0] > 8 > 1 > b.sum(0)[1] and i[0] < 0
    assert 4 < t[0] < 7         # barreira do Diels–Alder com GFN2-xTB a partir dos reagentes isolados


def test_recusas_e_entradas():
    with pytest.raises(ValueError, match="polarização de spin"):
        inputs.input_for(Job("xtb", "mecp", "GFN2-xTB", options={"second_multiplicity": 3}), CH2)
    with pytest.raises(ValueError, match="incompatível"):
        inputs.input_for(Job("pyscf", "mecp", "B3LYP", "sto-3g", options={"second_multiplicity": 2}), CH2)
    with pytest.raises(ValueError, match="IRC, NEB ou varredura"):
        inputs.input_for(Job("xtb", "strain", "GFN2-xTB", options={}), CH2)
    with pytest.raises(ValueError, match="fase gasosa"):
        inputs.input_for(Job("pyscf", "optx", "B3LYP", "sto-3g", solvent="water", options={"root": 1}), CH2O)
    t = inputs.input_for(Job("orca", "mecp", "B3LYP", "def2-SVP", options={"second_multiplicity": 3}), CH2)[1]
    assert "SurfCrossOpt" in t and "Mult 3" in t
    t = inputs.input_for(Job("orca", "optx", "B3LYP", "def2-SVP", options={"root": 2}), CH2O)[1]
    assert "iroot 2" in t and "! B3LYP def2-SVP Opt" in t
    assert "opt td=(nstates=3,root=1)" in inputs.input_for(Job("gaussian", "optx", "B3LYP", "6-31G(d)", options={"root": 1}), CH2O)[1]


def test_exemplos_gravados(arq):
    c = load(arq("formaldeido_s1/resultado.lqcres")).calculations[-1]
    assert abs(c.value("ΔE adiabática") - 2.9786) < 1e-3 and c.transitions.nto[0] is not None
    assert abs((c.energy - c.value("Energia do estado fundamental nesta geometria")) * HARTREE_EV - c.value("Emissão vertical, geometria final")) < 1e-6
