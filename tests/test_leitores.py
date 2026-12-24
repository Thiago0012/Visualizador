"""Leitores de programas: valores comparados com os impressos nos arquivos e com o cclib."""
import re

import numpy as np
import pytest

from lqcviw.core.model import OK, ReadError
from lqcviw.io.registry import load
from lqcviw.io.trajectory import NeedsTopology
from lqcviw.io.writers import export


@pytest.mark.parametrize("name,modes,first_ir", [("programas/orca/dvb_ir.out.gz", 54, None), ("programas/gaussian/dvb_ir.log.gz", 54, None)])
def test_frequencias(abrir, name, modes, first_ir):
    c = next(c for c in abrir(name).calculations if c.modes is not None)
    assert len(c.modes.freqs) == modes and c.modes.vectors.shape == (modes, 20, 3)
    assert c.modes.ir is not None and c.status == OK
    assert not len(c.modes.imaginary)


@pytest.mark.parametrize("name", ["programas/orca/dvb_uvvis_td.out.gz", "programas/gaussian/dvb_uvvis_td.log.gz"])
def test_estados_excitados(abrir, name):
    c = next(c for c in abrir(name).calculations if c.transitions is not None)
    t = c.transitions
    assert len(t.energies) == len(t.osc) > 3 and (np.asarray(t.energies) > 0).all()


@pytest.mark.parametrize("name", ["Gaussian/basicGaussian16/dvb_ir.out", "Gaussian/basicGaussian09/dvb_gopt.out", "ORCA/basicORCA5.0/dvb_ir.out", "ORCA/basicORCA5.0/dvb_gopt.out",
                                  "ORCA/basicORCA4.2/dvb_ir.out", "Gaussian/basicGaussian16/dvb_un_sp.log", "ORCA/basicORCA5.0/dvb_sp_un.out"])
def test_contra_cclib(arq, abrir, name):
    cclib = pytest.importorskip("cclib")
    import logging
    ref = cclib.io.ccread(str(arq(name)), loglevel=logging.CRITICAL)
    d = abrir(name)
    c = [c for c in d.calculations if c.frames][-1]
    assert np.allclose(c.frames[-1].coords, ref.atomcoords[-1], atol=1e-4)
    from lqcviw.core.units import HARTREE_EV
    e = [q.energy for q in d.calculations if q.energy is not None]
    assert min(abs(x - ref.scfenergies[-1] / HARTREE_EV if abs(ref.scfenergies[-1]) > 2 * abs(x) else x - ref.scfenergies[-1]) for x in e) < 2e-2
    if hasattr(ref, "vibfreqs"):
        m = next(q.modes for q in d.calculations if q.modes is not None)
        assert np.allclose(m.freqs, ref.vibfreqs, atol=0.011)
        if hasattr(ref, "vibirs"):
            assert np.allclose(m.ir, ref.vibirs, atol=0.011)


def test_xtb_real(abrir, arq):
    d = abrir("etilenoglicol_xtb/calc.out")
    c = d.calculations[-1]
    text = arq("etilenoglicol_xtb/calc.out").read_text()
    e = float(re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", text)[-1])
    assert np.isclose(c.energy, e, atol=1e-9) and c.status == OK
    assert len(c.modes.freqs) == 24 and (c.modes.freqs > 0).all()
    assert np.isclose(sum(next(iter(c.charges.values())).value), 0, atol=1e-3)
    assert c.level and "GFN2" in c.level


def test_varredura_xtb(abrir):
    p = abrir("butano_diedro_xtb/calc.out").calculations[-1].path or abrir("butano_diedro_xtb/xtbscan.log").calculations[-1].path
    e = (np.asarray(p.energies) - min(p.energies)) * 627.5094740631
    assert len(e) == 37
    assert e[0] < 0.1 and 4 < e.max() < 7      # anti é o mínimo; a barreira syn do butano fica perto de 5 a 6 kcal/mol


def test_ensemble_crest(abrir):
    d = abrir("propanodiol_crest/crest_conformers.xyz")
    fr = d.calculations[-1].path.frames if d.calculations[-1].path is not None else d.calculations[-1].frames
    e = [f.energy for f in fr]
    assert len(fr) > 3 and e == sorted(e)


def test_pyscf_resultado(abrir):
    c = abrir("formaldeido_b3lyp/resultado.lqcres").calculations[-1]
    assert c.status == OK and len(c.modes.freqs) == 6
    co = c.modes.freqs[(c.modes.freqs > 1700) & (c.modes.freqs < 1950)]
    assert len(co) == 1         # estiramento C=O em B3LYP/6-31G(d): 1850 cm⁻¹


def test_estado_de_transicao_hcn(abrir):
    ts = abrir("hcn_hnc/ts/resultado.lqcres").calculations[-1]
    assert ts.is_ts and len(ts.modes.imaginary) == 1
    assert not abrir("hcn_hnc/hcn/resultado.lqcres").calculations[-1].is_ts


def test_arquivos_interrompidos(tmp_path, arq):
    """Uma saída cortada em qualquer ponto não pode virar 'concluído' nem quebrar o leitor."""
    import gzip

    from lqcviw.core.model import ReadError
    from lqcviw.io.registry import load
    for name in ("programas/orca/dvb_ir.out.gz", "programas/gaussian/dvb_ir.log.gz", "etilenoglicol_xtb/calc.out"):
        raw = arq(name).read_bytes()
        raw = gzip.decompress(raw) if name.endswith("gz") else raw
        for k in (0.15, 0.4, 0.7, 0.9):
            p = tmp_path / "corte.out"
            p.write_bytes(raw[:int(len(raw) * k)])
            try:
                d = load(p)
            except ReadError:
                continue
            assert d.calculations[-1].status != OK or d.report and any(m.severity != "info" for m in d.report.messages), (name, k)


def test_neb_e_irc(abrir):
    p = next(c.path for c in abrir("neb.out").calculations if c.path is not None)
    assert p.kind == "neb" and len(p.energies) > 4
    q = next(c.path for c in abrir("g_irc1.out").calculations if c.path is not None)
    assert q.kind == "irc" and len(q.frames) == len(q.energies) > 4


@pytest.mark.parametrize("name,check", [
    ("per/vasprun.xml", lambda c: c.bands is not None or c.dos is not None), ("per/OUTCAR", lambda c: c.energy is not None), ("per/cp2k.out", lambda c: c.energy is not None),
    ("per/qe_relax_success.out", lambda c: len(c.frames) >= 1 and c.energy is not None), ("per/CHGCAR.nospin", lambda c: c.volume is not None)])
def test_periodicos(abrir, name, check):
    assert check(abrir(name).calculations[-1])


@pytest.mark.parametrize("name,sev", [("reg/ORCA_ORCA3.0_dvb_gopt_unconverged.out", "erro"), ("reg/Gaussian_Gaussian09_dvb_gopt_unconverged.log", "erro")])
def test_diagnostico_de_falhas(abrir, name, sev):
    r = abrir(name).report
    assert r is not None and any(m.severity == sev for m in r.messages)


# Trajetórias binárias ---------------------------------------------------------------------------------

@pytest.mark.parametrize("ext", ["dcd", "xtc", "trr", "nc"])
def test_trajetoria_binaria(abrir, tmp_path, ext):
    """Grava uma dinâmica conhecida em cada formato e a lê de volta, com os elementos vindos da mesma pasta."""
    chemfiles = pytest.importorskip("chemfiles")
    ref = abrir("dinamica/argonio_liquido.xyz").calculations[0].frames[:5]
    p = tmp_path / f"md.{ext}"
    with chemfiles.Trajectory(str(p), "w") as t:
        for k, f in enumerate(ref):
            q = chemfiles.Frame()
            q.resize(len(f.numbers))
            q.positions[:] = f.coords
            q.cell = chemfiles.UnitCell(f.cell.T)
            q.step = k
            q["time"] = 0.5 * k
            t.write(q)
    with pytest.raises(NeedsTopology) as e:
        load(p)
    assert e.value.atoms == len(ref[0].numbers)
    export(tmp_path / "sistema.xyz", [ref[0]], [[]])
    d = load(p)
    c = d.calculations[0]
    assert len(c.frames) == 5 and (c.frames[0].numbers == ref[0].numbers).all() and d.topology.endswith("sistema.xyz")
    for a, b in zip(c.frames, ref):
        assert np.abs(a.coords - b.coords).max() < (0.006 if ext == "xtc" else 1e-4) and np.abs(a.cell - b.cell).max() < 1e-3
    if ext in ("xtc", "trr"):
        assert c.path.x_label == "Tempo (ps)" and np.allclose(c.path.x, 0.5 * np.arange(5))
    # Duas estruturas do mesmo tamanho e elementos diferentes: pergunta em vez de escolher.
    other = ref[0].copy(numbers=np.full(len(ref[0].numbers), 10))
    export(tmp_path / "outro.xyz", [other], [[]])
    with pytest.raises(NeedsTopology):
        load(p)
    assert (load(p, topology=tmp_path / "outro.xyz").calculations[0].frames[0].numbers == 10).all()
    # Arquivo interrompido no meio de um quadro.
    raw = p.read_bytes()
    if ext in ("xtc", "trr"):
        (tmp_path / f"corte.{ext}").write_bytes(raw[:int(len(raw) * 0.7)])
        try:
            n = len(load(tmp_path / f"corte.{ext}", topology=tmp_path / "sistema.xyz").calculations[0].frames)
            assert 0 < n < 5
        except ReadError:
            pass


def test_sitios_virtuais_e_ions(tmp_path):
    """Água TIP4P com MW e íons nomeados como no GROMACS e no CHARMM."""
    rows = [("SOL", "OW", 0.1), ("SOL", "HW1", 0.2), ("SOL", "HW2", 0.3), ("SOL", "MW", 0.15), ("NA", "NA", 0.6), ("CL", "CL", 0.9), ("CA", "CA", 1.2)]
    g = tmp_path / "a.gro"
    g.write_text("caixa\n%5d\n" % len(rows) + "".join(f"{k + 1:5d}{r:<5s}{a:>5s}{k + 1:5d}{x:8.3f}{0.1:8.3f}{0.1:8.3f}\n" for k, (r, a, x) in enumerate(rows)) + "   2.0   2.0   2.0\n")
    d = load(g)
    assert list(d.frames[0].numbers) == [8, 1, 1, 11, 17, 20] and "sítios virtuais" in d.warnings[0]
    q = tmp_path / "a.pdb"
    q.write_text("".join(f"ATOM  {k + 1:5d} {a:<4s} {r:<3s}  {k + 1:4d}    {10 * x:8.3f}{1:8.3f}{1:8.3f}  1.00  0.00\n" for k, (r, a, x) in enumerate([*rows, ("SOD", "SOD", 1.5), ("CLA", "CLA", 1.8)])))
    assert list(load(q).frames[0].numbers) == [8, 1, 1, 11, 17, 20, 11, 17]


def test_caminho_do_orca_recebe_as_geometrias_da_pasta(arq, tmp_path):
    import shutil
    shutil.copy(arq("neb.out"), tmp_path / "calc.out")
    c = next(c for c in load(tmp_path / "calc.out").calculations if c.path is not None and c.path.kind == "neb")
    e, f = c.path.energies, c.frames[-1] if c.frames else None
    n = 2 if f is None else len(f.numbers)
    rows = [f"{n}\nCoordinates from ORCA-job calc E {v:.8f}\n" + "".join(f"H {i + 0.1 * k:.4f} 0 0\n" for i in range(n)) for k, v in enumerate(e)]
    (tmp_path / "calc_MEP_trj.xyz").write_text("".join(rows))
    c = next(c for c in load(tmp_path / "calc.out").calculations if c.path is not None and c.path.kind == "neb")
    assert len(c.path.frames) == len(e) and "calc_MEP_trj.xyz" in c.path.note
