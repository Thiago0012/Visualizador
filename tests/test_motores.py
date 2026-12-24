"""Execução real: falha limpa quando o programa não existe, cancelamento e resultado lido de volta."""
import os
import time
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.geometry import measure
from lqcviw.core.model import Frame
from lqcviw.engines import base, forcefield, programs
from lqcviw.engines.base import EngineMissing, Job
from lqcviw.io.registry import load
from lqcviw.science import pathmap

W = Frame([8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]])


def need(name):
    if base.locate(name) is None:
        pytest.skip(f"{name} não instalado")


def test_motor_ausente(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("LQCVIW_PROGRAMAS", raising=False)
    base.configure({})
    for e in ("orca", "gaussian", "xtb", "crest"):
        with pytest.raises(EngineMissing, match="não foi encontrado"):
            programs.prepare(Job(e, "sp", "GFN2-xTB" if e in ("xtb", "crest") else "HF", "sto-3g"), W, tmp_path / "w")


def test_orca_do_gnome_nao_e_aceito(monkeypatch, tmp_path):
    (tmp_path / "orca").write_text("#!/bin/sh\n")
    (tmp_path / "orca").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    base.configure({})
    assert base.locate("orca") is None


def test_mmff_uff():
    pytest.importorskip("rdkit")
    f, b, *_ = forcefield.from_smiles("CCO")
    x, e, ok, used = forcefield.optimize(f, b)
    assert ok and e[-1] <= e[0] + 1e-9 and "MMFF" in used.upper()
    x, e, ok, used = forcefield.optimize(f, b, constraints=(((0, 1), 1.70),))
    assert abs(measure(x[-1].coords, (0, 1)) - 1.70) < 0.02
    x, *_ = forcefield.optimize(f, b, frozen=(0, 1, 2))
    assert np.allclose(x[-1].coords[:3], f.coords[:3], atol=1e-6)
    z = Frame([30, 8, 8], [[0, 0, 0], [1.9, 0, 0], [-1.9, 0, 0]])
    from lqcviw.core.bonding import perceive
    try:
        assert "UFF" in forcefield.optimize(z, perceive(z))[3].upper()
    except ValueError as exc:
        assert str(exc)


def test_xtb_otimiza_e_restringe(tmp_path):
    need("xtb")
    s = programs.prepare(Job("xtb", "opt", "GFN2-xTB", constraints=(((0, 1), 1.10),), title="água"), W, tmp_path).start().wait(60)
    assert s.state == "concluído", s.message
    c = load(s.outputs[0]).calculations[-1]
    assert abs(measure(c.frames[-1].coords, (0, 1)) - 1.10) < 0.03 and s.energies


def test_geometria_impossivel_e_recusada(tmp_path):
    """O xTB devolve código 0 e uma energia absurda para átomos coincidentes; a entrada é barrada antes."""
    need("xtb")
    with pytest.raises(ValueError, match="Å um do outro"):
        programs.prepare(Job("xtb", "sp", "GFN2-xTB"), Frame([1, 1], [[0, 0, 0], [0, 0, 0.0001]]), tmp_path)


def test_falha_do_programa_e_relatada(tmp_path):
    """SCF que não converge no xTB: o estado precisa ser falha, com mensagem."""
    need("xtb")
    r = programs.prepare(Job("xtb", "sp", "GFN2-xTB", title="corrompido"), W, tmp_path)
    (r.workdir / "mol.xyz").write_text("3\n\nO 0 0\n")
    s = r.start().wait(60)
    assert s.state == "falhou" and s.message


def test_energia_simples_abre_com_geometria(tmp_path):
    need("xtb")
    s = programs.prepare(Job("xtb", "sp", "GFN2-xTB"), W, tmp_path).start().wait(60)
    c = load(s.outputs[0]).calculations[-1]
    assert s.state == "concluído" and np.allclose(c.frames[-1].coords, W.coords, atol=1e-6) and c.energy < -5


def test_cancelamento(tmp_path):
    need("crest")
    f, *_ = forcefield.from_smiles("CCCCCO")
    r = programs.prepare(Job("crest", "conf", "GFN-FF", cores=1, title="cancelar"), f, tmp_path).start()
    time.sleep(2)
    r.cancel()
    s = r.wait(15)
    assert s.state == "cancelado" and r.process.poll() is not None and r.workdir.is_dir()


def test_tempo_limite(tmp_path):
    need("crest")
    f, *_ = forcefield.from_smiles("CCCCCO")
    s = programs.prepare(Job("crest", "conf", "GFN-FF", cores=1, timeout=1.0), f, tmp_path).start().wait(20)
    assert s.state == "falhou" and "tempo" in s.message.lower()


def test_pyscf(tmp_path):
    pytest.importorskip("pyscf")
    s = programs.prepare(Job("pyscf", "optfreq", "HF", "sto-3g", cores=2), W, tmp_path).start().wait(100)
    assert s.state == "concluído", s.message
    c = load(s.outputs[0]).calculations[-1]
    assert np.isclose(c.energy, -74.965901, atol=1e-5) and len(c.modes.freqs) == 3     # RHF/STO-3G no mínimo: −74,965901 Eh


def test_intensidades_ir_contra_qchem(arq, tmp_path):
    """Água, B3LYP/STO-3G: mesma geometria do Q-Chem 5.4, frequências em 5 cm⁻¹ e intensidades em 0,05 km/mol."""
    pytest.importorskip("pyscf")
    q = load(arq("QChem/basicQChem5.4/water_ir.out")).calculations[0]
    s = programs.prepare(Job("pyscf", "freq", "B3LYP", "sto-3g", cores=1, options={"ri": False}), q.frames[-1], tmp_path).start().wait(120)
    assert s.state == "concluído", s.message
    m = load(s.outputs[0]).calculations[-1].modes
    assert np.allclose(m.freqs, q.modes.freqs, atol=5) and np.allclose(m.ir, q.modes.ir, atol=0.05)


def reaction(abrir):
    """HCN, sela e HNC com os átomos na mesma ordem (H, C, N)."""
    return [abrir(f"hcn_hnc/{k}/resultado.lqcres").first_structure()[1] for k in ("hcn", "ts", "hnc")]


def barriers(c):
    e = c.path.energies
    return (e.max() - e[0]) * 627.5095, (e.max() - e[-1]) * 627.5095


def test_caminhos_com_xtb(abrir, tmp_path):
    """Sela, IRC e NEB independentes concordam nas duas barreiras e nas frequências."""
    need("xtb")
    a, t, b = reaction(abrir)
    s = programs.prepare(Job("xtb", "ts", "GFN2-xTB", cores=2), t, tmp_path).start().wait(60)
    assert s.state == "concluído", s.message
    ts = load(s.outputs[0]).calculations[0]
    assert ts.is_ts and len(ts.modes.ir) == 3
    r1 = programs.prepare(Job("xtb", "irc", "GFN2-xTB", cores=2), ts.frames[-1], tmp_path).start()
    r2 = programs.prepare(Job("xtb", "neb", "GFN2-xTB", cores=2, product=b.coords), a, tmp_path).start()
    assert r1.wait(100).state == "concluído", r1.status.message
    assert r2.wait(100).state == "concluído", r2.status.message
    *ends, irc = load(r1.status.outputs[0]).calculations
    neb = load(r2.status.outputs[0]).calculations[0]
    assert np.allclose(sorted(barriers(irc)), sorted(barriers(neb)), atol=0.15)
    # No mapa 3D, as imagens do NEB caem sobre o caminho do IRC, que não foi usado para calculá-las.
    (u, v), share = pathmap.lay([irc.path.frames, neb.path.frames])
    a, b = u[:-1], u[1:]
    t = np.clip(((v[:, None] - a) * (b - a)).sum(-1) / np.maximum(((b - a) ** 2).sum(-1), 1e-12), 0, 1)
    off = np.linalg.norm(v[:, None] - a - t[..., None] * (b - a), axis=-1).min(1)
    assert sum(share) > 0.98 and off[1:-1].max() < 0.03 * np.ptp(u, axis=0).max()
    assert irc.path.kind == "irc" and irc.path.x[irc.path.ts] == 0 and (np.diff(irc.path.x) > 0).all()
    k = irc.path.ts
    assert (np.diff(irc.path.energies[:k + 1]) > 0).all() and (np.diff(irc.path.energies[k:]) < 0).all()      # descida monotônica
    d = sorted((measure(e.frames[-1].coords, (0, 1)), measure(e.frames[-1].coords, (0, 2))) for e in ends)
    assert d[0][0] < 1.1 and d[1][1] < 1.05                                                                     # HCN de um lado, HNC do outro
    assert neb.is_ts and np.allclose(neb.modes.freqs, ts.modes.freqs, atol=2)


def test_irc_atravessa_sela_plana(tmp_path):
    """Diels–Alder: junto à sela o gradiente é menor que o limiar de parada, e o caminho não pode terminar ali."""
    need("xtb")
    c = load(Path(__file__).parents[1] / "exemplos/diels_alder/resultado.lqcres").calculations[-1]
    s = programs.prepare(Job("xtb", "irc", "GFN2-xTB", cores=2, options={"points": 8, "step": 0.15, "ends": False}), c.path.frames[c.path.ts], tmp_path).start().wait(100)
    assert s.state == "concluído", s.message
    p = load(s.outputs[0]).calculations[-1].path
    assert p.ts == 8 and len(p.frames) == 17


def test_irc_recusa_estrutura_que_nao_e_sela(tmp_path):
    need("xtb")
    s = programs.prepare(Job("xtb", "irc", "GFN2-xTB"), W, tmp_path).start().wait(60)
    assert s.state == "falhou" and "estado de transição" in s.message


def test_td_dft_contra_gaussian(arq, tmp_path):
    """Divinilbenzeno, B3LYP/STO-3G, contra o Gaussian 16. Com ajuste de densidade, energias dentro de 60 cm⁻¹ (0,007 eV)."""
    pytest.importorskip("pyscf")
    g = load(arq("Gaussian/basicGaussian16/dvb_td.out")).calculations[-1]
    s = programs.prepare(Job("pyscf", "td", "B3LYP", "sto-3g", cores=4, options={"ri": True, "nstates": 5}), g.frames[-1], tmp_path).start().wait(200)
    assert s.state == "concluído", s.message
    t = load(s.outputs[0]).calculations[0].transitions
    assert np.allclose(t.energies, g.transitions.energies, atol=60) and np.allclose(t.osc, g.transitions.osc, atol=5e-3)
    assert np.abs(t.rot).max() < 0.05 and "→" in t.labels[0]       # molécula centrossimétrica: sem dicroísmo


@pytest.mark.parametrize("tail,zero", [("YES", "-"), ("YES     YES", "-       -")])
def test_intensidades_do_xtb_em_duas_versoes(tail, zero):
    """O xTB 6.6 (pacote do Ubuntu) escreve uma coluna a mais que o 6.8 no vibspectrum."""
    from types import SimpleNamespace

    from lqcviw.engines.paths_worker import _ir
    t = f"$vibrational spectrum\n#  mode\n     1                      -0.00         0.00000        {zero} \n     7        a           1565.15       131.84230       {tail}\n     8        a           3635.05        12.79893       {tail}\n$end\n"
    assert _ir(SimpleNamespace(spectrum=t), [1565.0, 3635.0]) == [131.8423, 12.79893]
    assert _ir(SimpleNamespace(spectrum=t), [1500.0, 3635.0]) is None


def test_rmn_com_solvente_e_recusada_antes_de_rodar(tmp_path):
    f = Frame([8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]])
    with pytest.raises(ValueError, match="fase gasosa"):
        programs.prepare(Job("pyscf", "nmr", "HF", "sto-3g", solvent="water"), f, tmp_path)


@pytest.mark.parametrize("method", ["HF", "B3LYP"])
@pytest.mark.parametrize("charge,mult", [(0, 1), (1, 2)])
@pytest.mark.parametrize("options,solvent", [({}, ""), ({"ri": True, "tda": True}, ""), ({"ri": True, "triplets": True}, "water")])
def test_td_em_todas_as_combinacoes(tmp_path, method, charge, mult, options, solvent):
    """HF e DFT, camada fechada e aberta, com e sem ajuste de densidade, TDA, tripletos e solvente."""
    pytest.importorskip("pyscf")
    f = Frame([8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]])
    s = programs.prepare(Job("pyscf", "td", method, "sto-3g", solvent=solvent, charge=charge, multiplicity=mult, options={"nstates": 2, **options}), f, tmp_path).start().wait(120)
    assert s.state == "concluído", s.message
    t = load(s.outputs[0]).calculations[-1].transitions
    assert len(t.energies) >= 2 and (np.asarray(t.energies) > 0).all() and np.isfinite(t.osc).all()
    assert all(0.9 < sum(q[3] for q in p) < 1.05 for p in t.parts)       # pesos somam 1, fora os menores que 1%
    assert all(t.nto)
    for f in t.nto:
        w = load(f).calculations[0].wavefunction
        assert w.unrestricted == (mult == 2) and 0.9 < sum(o[::2].sum() for o in w.occ) < 1.01


@pytest.mark.skipif(not os.environ.get("LQCVIW_CORPUS"), reason="leva alguns minutos; roda com LQCVIW_CORPUS")
def test_forca_rotatoria_tem_sinal_do_enantiomero(tmp_path, monkeypatch):
    """(R)-metiloxirana: a primeira banda é negativa (−17·10⁻⁴⁰ cgs em CAM-B3LYP/SNST e −18 em EOM-CCSD,
    "Simulation of vacuum UV absorption and electronic circular dichroism spectra of methyl oxirane"); a imagem tem sinal oposto."""
    monkeypatch.chdir(tmp_path)
    pytest.importorskip("pyscf")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from lqcviw.engines import pyscf_worker
    m = Chem.AddHs(Chem.MolFromSmiles("C[C@@H]1CO1"))
    AllChem.EmbedMolecule(m, randomSeed=3)
    AllChem.MMFFOptimizeMolecule(m)
    assert Chem.FindMolChiralCenters(m)[0][1] == "R"
    x = m.GetConformer().GetPositions()
    r = []
    for q in (x, x * [1, 1, -1]):
        d = dict(numbers=[a.GetAtomicNum() for a in m.GetAtoms()], coords=q.tolist(), basis="6-31+g(d)", method="B3LYP", charge=0, multiplicity=1, memory_mb=2000, solvent="", engine="pyscf",
                 options={"nstates": 1})
        mf = pyscf_worker.build(d, q)
        mf.kernel()
        out = {}
        pyscf_worker.excited(d, mf, out)
        r.append(out["transitions"][0]["rot"])
    assert -30 < r[0] < -5 and np.isclose(r[0], -r[1], rtol=1e-3)


def test_rmn_contra_orca(arq, tmp_path):
    """Divinilbenzeno, B3LYP/STO-3G (ORCA 4.2, sem COSX): blindagens dentro de 0,1 ppm. O B3LYP do ORCA usa VWN5."""
    pytest.importorskip("pyscf")
    o = load(arq("ORCA/basicORCA4.2/dvb_nmr.out")).calculations[-1]
    s = programs.prepare(Job("pyscf", "nmr", "B3LYP5", "sto-3g", cores=4), o.frames[-1], tmp_path).start().wait(200)
    assert s.state == "concluído", s.message
    a, b = (np.array([r[1:3] for r in c.shieldings.value]) for c in (load(s.outputs[0]).calculations[0], o))
    assert np.abs(a[:, 0] - b[:, 0]).max() < 0.1 and np.abs(a[:, 1] - b[:, 1]).max() < 0.4


def test_entradas_das_tarefas_novas(abrir):
    from lqcviw.engines import inputs
    a, t, b = reaction(abrir)
    o = inputs.orca(Job("orca", "neb", "r2SCAN-3c", product=b.coords), a)
    assert "NEB-TS" in o and 'NEB_End_XYZFile "produto.xyz"' in o and "NImages 7" in o
    p = inputs.companions(Job("orca", "neb", "r2SCAN-3c", product=b.coords), a)["produto.xyz"].splitlines()
    assert p[0] == "3" and p[2].split()[0] == "H" and np.allclose([float(v) for v in p[2].split()[1:]], b.coords[0], atol=1e-6)
    assert "! B3LYP D3BJ def2-SVP IRC" in inputs.orca(Job("orca", "irc", "B3LYP D3BJ", "def2-SVP"), t)
    assert "nroots 5\n  tda false\n  triplets true" in inputs.orca(Job("orca", "td", "HF", "def2-SVP", options={"nstates": 5, "triplets": True}), a)
    assert "NMR" in inputs.orca(Job("orca", "nmr", "HF", "def2-SVP"), a)
    g = inputs.gaussian(Job("gaussian", "qst", "HF", "6-31G(d)", product=b.coords), a)
    assert "opt=(qst2) freq" in g and g.count("\n0 1\n") == 2 and g.endswith("\n\n")
    assert "irc=(calcfc,maxpoints=60,stepsize=10)" in inputs.gaussian(Job("gaussian", "irc", "HF", "6-31G(d)"), t)
    assert "td=(50-50,nstates=10)" in inputs.gaussian(Job("gaussian", "td", "HF", "6-31G(d)", options={"triplets": True}), a)
    assert "nmr=giao" in inputs.gaussian(Job("gaussian", "nmr", "HF", "6-31G(d)"), a)
    for j in (Job("orca", "neb", "HF", "def2-SVP"), Job("orca", "neb", "HF", "def2-SVP", product=a.coords), Job("pyscf", "nmr", "TPSS", "def2-svp"), Job("xtb", "neb", "GFN-FF", product=b.coords),
              Job("xtb", "irc", "GFN2-xTB", frozen=(1,))):
        with pytest.raises(ValueError):
            inputs.input_for(j, a)


def _run(tmp_path, frame, task, method="HF", basis="sto-3g", **k):
    pytest.importorskip("pyscf")
    s = programs.prepare(Job("pyscf", task, method, basis, **k), frame, tmp_path).start().wait(150)
    assert s.state == "concluído", s.message + "\n" + "\n".join(s.tail)
    return load(s.outputs[0]).calculations[-1]


@pytest.mark.parametrize("charge,mult,options,solvent,method", [(0, 1, {}, "", "HF"), (1, 2, {"ri": True, "disp": "d3bj"}, "", "B3LYP"), (0, 1, {"ri": True}, "water", "PBE0"), (0, 3, {}, "", "HF")])
def test_reatividade_em_varios_sistemas(tmp_path, charge, mult, options, solvent, method):
    c = _run(tmp_path, W, "react", method, charge=charge, multiplicity=mult, options=options, solvent=solvent)
    r = c.reactivity
    assert r.ionization > r.affinity and r.fukui.sum(0) == pytest.approx([1, 1], abs=5e-3) and len(c.wavefunction.ions) == 2


def test_hiperpolarizabilidade(tmp_path):
    c = _run(tmp_path, W, "optfreq", "HF", options={"nlo": True, "ir": False})
    mu, v = c.value("Vetor dipolo"), c.value("Vetor de hiperpolarizabilidade")
    assert c.value("Polarizabilidade isotrópica") > 1 and c.value("Hiperpolarizabilidade β total") == pytest.approx(np.linalg.norm(v))
    assert abs(np.cross(mu, v)).max() < 1e-2 * np.linalg.norm(mu) * np.linalg.norm(v) + 1e-4       # em C₂ᵥ, β acompanha o dipolo


def test_dispersao(tmp_path):
    """D3(BJ) entra na energia, no gradiente e na hessiana; o valor vem da biblioteca dos autores."""
    f = Frame([10, 10], [[0, 0, 0], [0, 0, 3.1]])
    e = {k: _run(tmp_path, f, "sp", "PBE", "def2-svp", options={"disp": k} if k else {}).energy for k in ("", "d3bj", "d4")}
    assert e["d3bj"] < e[""] and e["d4"] < e[""]
    c = _run(tmp_path, W, "optfreq", "PBE", options={"disp": "d4", "ir": False})
    assert c.method == "PBE-D4" and len(c.modes.freqs) == 3 and min(c.modes.freqs) > 1000
    with pytest.raises(ValueError, match="M06-2X"):
        programs.prepare(Job("pyscf", "sp", "M06-2X", "sto-3g", options={"disp": "d3bj"}), W, tmp_path)


def test_interacao_entre_ions_e_radicais(tmp_path):
    f = Frame([3, 8, 1, 1], [[0, 0, 1.85], [0, 0, 0], [0.76, 0, -0.59], [-0.76, 0, -0.59]])
    o = {"fragments": [[0], [1, 2, 3]], "fragment_charges": [1, 0], "fragment_multiplicities": [1, 1]}
    c = _run(tmp_path, f, "inter", "HF", "6-31g(d)", charge=1, options=o)
    assert -42 < c.value("ΔE interação (CP)") < -32       # Li⁺···OH₂: cerca de −35 kcal/mol
    for bad, why in (({**o, "fragments": [[0], [1, 2]]}, "fragmento"), ({**o, "fragment_charges": [0, 0]}, "somam"), ({**o, "fragment_multiplicities": [2, 1]}, "incompatíveis")):
        with pytest.raises(ValueError, match=why):
            programs.prepare(Job("pyscf", "inter", "HF", "sto-3g", charge=1, options=bad), f, tmp_path)


@pytest.mark.parametrize("method", ["HF", "PBE"])
def test_nics_de_anel_saturado_e_aromatico(tmp_path, method):
    a = np.arange(3) * 2 * np.pi / 3
    ring = np.c_[0.87 * np.cos(a), 0.87 * np.sin(a), 0 * a]
    h = np.array([[1.45 * np.cos(t), 1.45 * np.sin(t), z] for t in a for z in (0.91, -0.91)])
    c = _run(tmp_path, Frame([6] * 3 + [1] * 6, np.vstack([ring, h])), "nics", method)
    (atoms, v), = c.nics
    assert atoms == (0, 1, 2) and v[0] < -25       # ciclopropano: aromaticidade σ, cerca de −40 ppm no centro
    with pytest.raises(AssertionError, match="anéis"):
        _run(tmp_path, W, "nics", method)


def test_tms_no_mesmo_nivel(tmp_path):
    c = _run(tmp_path, W, "nmr", "HF", options={"tms": True})
    assert 28 < c.references[1] < 36 and 200 < c.references[6] < 270


@pytest.mark.parametrize("charge, mult, method, basis", [(0, 1, "B3LYP", "6-31G(d)"), (1, 2, "PBE", "6-31G(d)")])
def test_polarizabilidade_contra_campo_finito(charge, mult, method, basis):
    pytest.importorskip("pyscf")
    from pyscf import dft, gto
    from lqcviw.engines.polar import polarizability
    mol = gto.M(atom="O 0 0 0; H .96 0 0; H -.24 .93 0", basis="6-31g*", charge=charge, spin=mult - 1, verbose=0)
    make = lambda: (dft.RKS if mult == 1 else dft.UKS)(mol, xc=method.lower())
    mf = make()
    mf.conv_tol = 1e-12
    mf.kernel()
    a, h, r = polarizability(mf), mf.get_hcore(), mol.intor("int1e_r")
    for k in range(3):
        mu = []
        for s in (1e-3, -1e-3):
            q = make()
            q.conv_tol, q.get_hcore = 1e-12, lambda *_, s=s: h + s * r[k]
            q.kernel(mf.make_rdm1())
            mu.append(q.dip_moment(unit="AU", verbose=0))
        assert np.allclose(a[k], (mu[0] - mu[1]) / 2e-3, atol=5e-4)


def test_raman_da_agua(tmp_path):
    """HF/6-31G(d): modo simétrico intenso e polarizado; o antissimétrico (B₂) despolarizado, ρ = 0,75."""
    pytest.importorskip("pyscf")
    c = _run(tmp_path, W, "optfreq", "HF", basis="6-31G(d)", options={"ri": False, "raman": True})
    m = c.modes
    assert np.allclose(m.raman, [5.6, 73.8, 38.9], atol=0.5) and np.isclose(m.depolarization[2], 0.75, atol=1e-4) and m.depolarization[1] < 0.2
    assert 4.5 < c.value("Polarizabilidade isotrópica") < 4.9 and m.ir is not None


def _staggered(a, b, d, ha, hb):
    t = np.arange(3) * 2 * np.pi / 3
    return Frame([a, b] + [1] * 6, np.vstack([[[0, 0, 0], [0, 0, d]], np.c_[ha[0] * np.cos(t), ha[0] * np.sin(t), 0 * t - ha[1]], np.c_[hb[0] * np.cos(t + np.pi / 3), hb[0] * np.sin(t + np.pi / 3), 0 * t + d + hb[1]]]))


@pytest.mark.parametrize("method, options", [("HF", {}), ("PBE", {"ri": True, "disp": "d3bj"})])
def test_canais_da_ligacao_dativa(tmp_path, method, options):
    """H₃B–NH₃: um par domina, do nitrogênio para o boro; em HF a energia de transição é exata, porque E[P] é quadrática."""
    f = _staggered(5, 7, 1.657, (1.17, 0.31), (0.95, 0.363))
    o = {"fragments": [[0, 2, 3, 4], [1, 5, 6, 7]], "fragment_charges": [0, 0], "fragment_multiplicities": [1, 1], **options}
    c = _run(tmp_path, f, "inter", method, "6-31g(d)", options=o)
    n = c.nocv
    assert (n.orbital + n.frozen) * 627.5095 == pytest.approx(c.value("ΔE interação"), abs=0.02)
    assert sum(q[1] for q in n.pairs) == pytest.approx(n.orbital, rel=0.01)
    v, e, spin, flow = n.pairs[0]
    assert spin is None and e / n.orbital > 0.7 and flow > 0.2           # o BH₃, primeiro fragmento, recebe
    from lqcviw.science import fields
    d = fields.compute(n.deformation(0), "densidade", None, 0.25, 4.0)
    dv = abs(np.linalg.det(np.asarray(d.axes))) / 0.529177210544 ** 3
    assert abs(d.values.sum() * dv) < 0.02 and np.abs(d.values).sum() * dv / 2 < v      # desloca carga sem criar nem destruir


def test_canais_entre_radicais(tmp_path):
    f = _staggered(6, 6, 1.53, (1.02, 0.39), (1.02, 0.39))
    o = {"fragments": [[0, 2, 3, 4], [1, 5, 6, 7]], "fragment_charges": [0, 0], "fragment_multiplicities": [2, 2]}
    n = _run(tmp_path, f, "inter", "HF", "6-31g(d)", options=o).nocv
    a, b = n.pairs[:2]
    assert {a[2], b[2]} == {0, 1} and a[1] == pytest.approx(b[1], rel=1e-3) and (a[1] + b[1]) / n.orbital > 0.8       # a ligação σ, um elétron de cada spin
    q = n.deformation(1)
    assert q.occ[0].tolist() == pytest.approx([-b[0], b[0]], abs=1e-4) and n.place(1) == (b[2], 0)
    assert a[3] == pytest.approx(-b[3], abs=1e-3)                        # cada CH₃ cede um dos spins: a carga líquida é nula
