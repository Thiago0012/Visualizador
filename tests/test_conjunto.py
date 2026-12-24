"""Conjunto: vários arquivos e pastas de um cálculo lidos como um só. Os números vêm de cálculos reais de exemplos/ e do cclib."""
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from lqcviw.core.elements import SYMBOLS
from lqcviw.core.model import ReadError
from lqcviw.io import bundle
from lqcviw.io.registry import load


def xyz(frames, note=lambda f: f"Coordinates from ORCA-job calc E {f.energy:.12f}"):
    return "".join(f"{len(f.numbers)}\n{note(f)}\n" + "".join(f"{SYMBOLS[z]:<3}{a:18.12f}{b:18.12f}{c:18.12f}\n" for z, (a, b, c) in zip(f.numbers, f.coords)) for f in frames)


def states(doc):
    return {p.path.name: p.state for p in doc.bundle.parts}


@pytest.fixture(scope="module")
def irc(abrir):
    return next(c.path for c in abrir("hcn_hnc/irc/resultado.lqcres").calculations if c.path is not None)


def orca(folder, frames, kind="neb", table=True):
    """Saída do ORCA com o resumo do caminho, no formato impresso pelo programa, e as geometrias no arquivo à parte."""
    e = [f.energy for f in frames]
    top = int(np.argmax(e))
    f = frames[-1]
    out = ["                                 * O   R   C   A *", " Program Version 5.0.4 -  RELEASE  -", "", "INPUT FILE", "|  1> ! NEB-CI B3LYP 6-31G(d)" if kind == "neb" else "|  1> ! IRC B3LYP 6-31G(d)", "****END OF INPUT****", "",
           " Total Charge           Charge          ....    0", " Multiplicity           Mult            ....    1", "CARTESIAN COORDINATES (ANGSTROEM)", "---------------------------------",
           *(f"  {SYMBOLS[z]:<3}{a:12.6f}{b:12.6f}{c:12.6f}" for z, (a, b, c) in zip(f.numbers, f.coords)), "", f"FINAL SINGLE POINT ENERGY     {e[-1]:.12f}", ""]
    if kind == "neb":
        out += ["PATH SUMMARY", "---------------------------------------------------------------", "All forces in Eh/Bohr.", "", "Image Dist.(Ang.)    E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)",
                *(f" {k:2d}   {0.1 * k:7.3f}  {v:12.5f}  {(v - e[0]) * 627.509:9.2f}   0.00010   0.00005" + (" <= CI" if k == top else "") for k, v in enumerate(e))]
    else:
        out += ["IRC PATH SUMMARY", "---------------------------------------------------------------", "All gradients are in Eh/Bohr.", "", "Step        E(Eh)      dE(kcal/mol)  max(|G|)   RMS(G)",
                *(f" {k + 1:3d}   {v:12.6f}  {(v - e[0]) * 627.509:9.3f}   0.00010   0.00005" + (" <= TS" if k == top else "") for k, v in enumerate(e))]
    out += ["", "                             ****ORCA TERMINATED NORMALLY****"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "calc.out").write_text("\n".join(out) + "\n")
    return folder / "calc.out"


# NEB ----------------------------------------------------------------------------------------------------

def test_neb_em_pastas_separadas(tmp_path, irc, arq):
    """Energias na saída, geometrias em outra pasta e com outro nome, sela e extremos em outros cálculos: um caminho só."""
    images = irc.frames[::4]
    out = orca(tmp_path / "neb", images)
    (tmp_path / "geometrias").mkdir()
    (tmp_path / "geometrias" / "reacao_MEP_trj.xyz").write_text(xyz(images))
    alone = load(out).calculations[0]
    assert not alone.path.frames                    # sozinha, a saída não tem as imagens
    d = bundle.read([out, tmp_path / "geometrias", arq("hcn_hnc/ts"), arq("hcn_hnc/hcn"), arq("hcn_hnc/hnc")])
    c = d.main
    assert d.first_structure()[0] is c and d.calculations[0] is c and c.path.kind == "neb"
    assert len(c.path.frames) == len(images) and np.allclose(c.path.energies, [f.energy for f in images], atol=6e-6)
    assert max(np.abs(a.coords - b.coords).max() for a, b in zip(c.path.frames, images)) < 1e-9
    assert (c.charge, c.multiplicity, c.level) == (0, 1, "B3LYP/6-31G(d)")
    titles = [q.title.split(" (")[0] for q in d.calculations[1:]]
    assert titles == ["Início do caminho", "Estado de transição do caminho", "Fim do caminho"]
    ts = d.calculations[2]
    assert ts.is_ts and ts.modes.vectors is not None and ts.wavefunction is not None
    assert d.origin(ts).path.parent.name == "ts" and d.origin(c).path == out
    assert not d.warnings and set(states(d).values()) <= {bundle.USED, bundle.SAME, bundle.UNREAD}


def test_originais_e_documentos_lidos_nao_mudam(tmp_path, irc):
    out = orca(tmp_path / "a", irc.frames[::4])
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x_MEP_trj.xyz").write_text(xyz(irc.frames[::4]))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    cache = {}
    first = bundle.read([tmp_path], cache=cache)
    second = bundle.read([tmp_path], cache=cache)       # a segunda montagem parte dos mesmos documentos lidos
    assert [c.title for c in first.calculations] == [c.title for c in second.calculations]
    kept = next(p.doc for k, p in cache.items() if k[0] == str(out))
    assert not kept.calculations[0].path.frames and len(second.main.path.frames) == len(irc.frames[::4])
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_geometrias_de_outro_neb_nao_entram(tmp_path, irc):
    """Mesma molécula e mesmo número de imagens, mas energias diferentes: não é o mesmo caminho."""
    images = irc.frames[::4]
    out = orca(tmp_path, images)
    wrong = [f.copy(energy=f.energy + 0.003 * k) for k, f in enumerate(images)]
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "outro_MEP_trj.xyz").write_text(xyz(wrong))
    d = bundle.read([out, tmp_path / "sub"])
    neb = [c for c in d.calculations if c.path is not None and c.path.kind == "neb"]
    assert len(neb) == 2 and sum(bool(c.path.frames) for c in neb) == 1
    assert not next(c for c in neb if d.origin(c).path == out).path.frames


def test_todas_as_iteracoes_do_neb_ficam_a_parte_do_caminho(tmp_path, irc):
    images = irc.frames[::8]
    out = orca(tmp_path, images)
    (tmp_path / "calc_MEP_trj.xyz").write_text(xyz(images))
    old = [f.copy(energy=f.energy + 1e-3) for f in images]
    (tmp_path / "calc_MEP_ALL_trj.xyz").write_text(xyz(old + images))
    d = bundle.read([tmp_path])
    assert d.origin(d.main).path == out and len(d.main.path.frames) == len(images)
    assert states(d)["calc_MEP_trj.xyz"] == bundle.SAME and any(len(c.frames) == 2 * len(images) for c in d.calculations[1:])


def series(folder, frames, name, pattern):
    """Um ponto único por pasta, na saída do ORCA."""
    for k, f in enumerate(frames):
        p = orca(folder / pattern.format(k), [f], "ponto")
        t = p.read_text()
        p.write_text(t[:t.index("IRC PATH SUMMARY")].replace("! IRC", "! SP") + "                             ****ORCA TERMINATED NORMALLY****\n")
        p.rename(p.with_name(name))


def test_imagens_em_pastas_numeradas(tmp_path, irc):
    images = irc.frames[::7]
    series(tmp_path / "neb", images, "calc.out", "{:02d}")
    d = bundle.read([tmp_path / "neb"])
    c, = d.calculations
    assert c.path.kind == "neb" and [f.label for f in c.path.frames[:2]] == ["Imagem 0", "Imagem 1"]
    np.testing.assert_allclose(c.path.energies, [f.energy for f in images], atol=1e-11)
    assert [p.text for p in d.bundle.parts][:2] == ["imagem 0", "imagem 1"]
    shutil.rmtree(tmp_path / "neb" / "03")          # imagem que falta: avisa e não inventa
    d = bundle.read([tmp_path / "neb"])
    assert len(d.main.path.frames) == len(images) - 1 and "imagem 3" in d.main.warnings[0] and 3.0 not in d.main.path.x


def test_extremos_do_vasp_sem_energia(tmp_path, irc):
    """No VASP, 00 e a última pasta costumam ter só o POSCAR: entram como geometria, sem energia inventada."""
    images = irc.frames[::11]
    series(tmp_path / "neb", images, "calc.out", "{:02d}")
    end = tmp_path / "neb" / "00"
    (end / "calc.out").unlink()
    (end / "inicio.xyz").write_text(xyz(images[:1], lambda f: "extremo"))
    c = bundle.read([tmp_path / "neb"]).main
    assert len(c.path.frames) == len(images) and c.path.frames[0].energy is None and c.path.energies is None
    assert c.path.frames[1].energy == pytest.approx(images[1].energy) and any("Sem energia" in w and "imagem 0" in w for w in c.warnings)


def test_numeros_sem_sentido_de_serie_nao_viram_caminho(tmp_path, irc):
    series(tmp_path / "calculos", irc.frames[::20], "calc.out", "mol{}")
    d = bundle.read([tmp_path / "calculos"])
    assert len(d.calculations) == len(irc.frames[::20]) and all(c.path is None for c in d.calculations)


# IRC ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shared", [True, False])
def test_dois_sentidos_do_irc(tmp_path, irc, arq, shared):
    """Com a sela nos dois arquivos, ou só no cálculo dela, o caminho é o inteiro e a sela fica no lugar."""
    t = irc.ts
    k = 0 if shared else 1
    (tmp_path / "f_IRC_F_trj.xyz").write_text(xyz(irc.frames[t + k:]))
    (tmp_path / "f_IRC_B_trj.xyz").write_text(xyz(irc.frames[t - k::-1]))
    d = bundle.read([tmp_path] if shared else [tmp_path, arq("hcn_hnc/ts")])
    p = d.main.path
    assert p.kind == "irc" and len(p.frames) == len(irc.frames) and p.frames[p.ts].label == "Estado de transição"
    want = irc.energies if np.isclose(p.energies[0], irc.energies[0], atol=1e-6) else irc.energies[::-1]
    np.testing.assert_allclose(p.energies, want, atol=2e-5)
    assert p.x[p.ts] == 0 and (np.diff(p.x) > 0).all() and int(np.argmax(p.energies)) == p.ts


def test_um_sentido_so_nao_e_dobrado(tmp_path, irc):
    t = irc.ts
    (tmp_path / "f_IRC_F_trj.xyz").write_text(xyz(irc.frames[t:]))
    (tmp_path / "g_IRC_F_trj.xyz").write_text(xyz(irc.frames[t::2]))
    d = bundle.read([tmp_path])
    assert len(d.calculations) == 1 and len(d.main.path.frames) == len(irc.frames) - t


def test_sela_marcada_no_caminho_com_o_modo_imaginario(tmp_path, irc, abrir, arq):
    """As setas saem do modo do outro arquivo, giradas para a orientação do caminho."""
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    frames = [f.copy(coords=f.coords @ q.T + 1.5) for f in irc.frames]
    (tmp_path / "calc_IRC_Full_trj.xyz").write_text(xyz(frames))
    d = bundle.read([tmp_path, arq("hcn_hnc/ts")])
    p = d.main.path
    ts = next(c for c in d.calculations if c.is_ts)
    assert p.ts is not None and abs(p.energies[p.ts] - ts.energy) < 5e-4
    v = p.frames[p.ts].info["modo imaginário"]
    raw = ts.modes.vectors[ts.reaction_mode]
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), np.linalg.norm(raw, axis=1), atol=1e-9)
    from lqcviw.core.geometry import distance
    step = lambda x, u: np.array([distance(*(x + 0.01 * u)[[a, b]]) - distance(*x[[a, b]]) for a, b in ((0, 1), (0, 2), (1, 2))])
    base = ts.modes.frame.coords if ts.modes.frame is not None else ts.frames[-1].coords
    np.testing.assert_allclose(step(p.frames[p.ts].coords, v), step(base, raw), atol=1e-4)


# Otimização, frequências e propriedades ------------------------------------------------------------------

def test_otimizacao_frequencias_e_estados_do_gaussian(arq):
    """Três saídas reais do Gaussian 16 na mesma geometria: um cálculo só, com os números de cada arquivo."""
    names = ["dvb_gopt.out", "dvb_ir.out", "dvb_td.out"]
    files = [arq("Gaussian/basicGaussian16/" + n) for n in names]
    opt, ir, td = (load(f).calculations[-1] for f in files)
    d = bundle.read(files)
    c, = d.calculations
    assert c.path.kind == "opt" and len(c.path.frames) == len(opt.path.frames) and c.energy == opt.energy
    np.testing.assert_array_equal(c.modes.freqs, ir.modes.freqs)
    np.testing.assert_array_equal(c.transitions.energies, td.transitions.energies)
    g = c.props["Energia livre G"]
    assert g.value == ir.value("Energia livre G") and g.file == files[1] and "dvb_ir.out" in g.note
    assert c.modes.file == files[1] and c.transitions.file == files[2] and set(states(d).values()) == {bundle.USED}


def test_nivel_diferente_nao_se_mistura(arq):
    files = [arq("Gaussian/basicGaussian16/dvb_gopt.out"), arq("Gaussian/basicGaussian16/dvb_eomccsd.log")]
    d = bundle.read(files)
    assert len(d.calculations) == 2 and d.calculations[0].transitions is None
    assert any("Nível de teoria diferente" in w for w in d.calculations[1].warnings)


def test_outra_molecula_e_outra_carga_ficam_a_parte(arq):
    g = "Gaussian/basicGaussian16/"
    d = bundle.read([arq(g + "dvb_gopt.out"), arq(g + "dvb_ir.out"), arq(g + "water_mp2.log"), arq(g + "dvb_un_sp.log")])
    by = {p.path.name: p for p in d.bundle.parts}
    assert by["water_mp2.log"].state == by["dvb_un_sp.log"].state == bundle.APART
    assert "outra molécula: H2O" in by["water_mp2.log"].text and "carga" in by["dvb_un_sp.log"].text
    assert {c.frames[-1].formula for c in d.calculations} == {"C10H10"} and "à parte" in d.warnings[0]


def test_funcao_de_onda_em_outra_pasta(tmp_path, abrir, arq):
    shutil.copy(arq("formaldeido_b3lyp/orbitais.molden"), tmp_path / "x.molden")
    d = bundle.read([arq("Gaussian/basicGaussian16/water_mp2.log"), tmp_path / "x.molden"])
    assert len(d.calculations) == 1                 # outra molécula: nada é ligado
    d = bundle.read([arq("formaldeido_b3lyp/resultado.lqcres"), tmp_path / "x.molden"])
    assert len(d.calculations) == 1 and d.main.wavefunction is not None


def test_xtb_pasta_inteira(arq):
    d = bundle.read([arq("etilenoglicol_xtb")])
    c, = d.calculations
    ref = load(arq("etilenoglicol_xtb/calc.out")).calculations[0]
    np.testing.assert_array_equal(c.modes.freqs, ref.modes.freqs)
    assert c.energy == ref.energy and not c.warnings
    s = states(d)
    assert s["calc.out"] == bundle.USED and s["xtbopt.log"] == s["g98.out"] == bundle.SAME and s["charges"] == bundle.UNREAD


def test_fonons_nao_entram_no_calculo_do_cristal(arq):
    d = bundle.read([arq("programas/quantum_espresso")])
    assert d.main.modes is None and any(c.modes is not None for c in d.calculations) and d.main.bands is not None and d.main.dos is not None


def test_xtb_de_verdade(tmp_path, irc):
    """Sela e imagens calculadas agora pelo xTB, uma por pasta."""
    if shutil.which("xtb") is None:
        pytest.skip("xtb ausente")
    images = irc.frames[::9]
    for k, f in enumerate(images):
        p = tmp_path / "neb" / f"{k:02d}"
        p.mkdir(parents=True)
        (p / "mol.xyz").write_text(xyz([f], lambda f: "imagem"))
        with open(p / "calc.out", "w") as st:
            subprocess.run(["xtb", "mol.xyz", "--gfn", "2"], cwd=p, stdout=st, stderr=subprocess.DEVNULL, check=True, timeout=120)
    d = bundle.read([tmp_path / "neb"])
    c = d.main
    assert c.path.kind == "neb" and len(c.path.frames) == len(images) and np.isfinite(c.path.energies).all()
    for k, f in enumerate(c.path.frames):
        text = (tmp_path / "neb" / f"{k:02d}" / "calc.out").read_text()
        assert f.energy == float(re.search(r"TOTAL ENERGY\s+(-\d+\.\d+)", text)[1])
    assert 0 < int(np.argmax(c.path.energies)) < len(images) - 1


# ADTS ---------------------------------------------------------------------------------------------------

def test_busca_do_adts(tmp_path, abrir):
    """O .adts é o principal e os outros arquivos da mesma busca aparecem como repetidos ou como complemento."""
    import adts_sintetico as s
    r = s.reaction(abrir("hcn_hnc/irc/resultado.lqcres"))
    s.adts(tmp_path / "busca.adts", r, modes=True)
    s.page(tmp_path / "busca_caminhos.html", r)
    s.out(tmp_path / "busca.out", r)
    s.trajectory(tmp_path / "busca_rota1_trj.xyz", r)
    d = bundle.read([tmp_path])
    ref = load(next(tmp_path.glob("*.adts")))
    assert d.main.network is not None and len(d.main.network.routes) == len(ref.calculations[0].network.routes)
    assert sum(c.network is not None for c in d.calculations) == 1 and len(d.calculations) == len(ref.calculations)
    assert bundle.APART not in states(d).values()


# Gravar e reabrir ---------------------------------------------------------------------------------------

def test_gravar_mover_e_reabrir(tmp_path, irc):
    a = tmp_path / "a"
    images = irc.frames[::4]
    orca(a / "neb", images)
    (a / "geo").mkdir()
    (a / "geo" / "x_MEP_trj.xyz").write_text(xyz(images))
    (a / "geo" / "nota.xyz").write_text(xyz(images[:1], lambda f: "solta"))
    roots, out = [a / "neb", a / "geo"], [a / "geo" / "nota.xyz"]
    bundle.save(a / "c.lqcconj", "Minha reação", roots, out)
    a.rename(tmp_path / "b")
    d = load(tmp_path / "b" / "c.lqcconj")
    assert d.name == "Minha reação" and d.path == tmp_path / "b" / "c.lqcconj" and len(d.main.path.frames) == len(images)
    assert set(states(d)) == {"calc.out", "x_MEP_trj.xyz"} and tmp_path / "b" / "neb" / "calc.out" in d.sources()
    shutil.rmtree(tmp_path / "b" / "geo")
    d = load(tmp_path / "b" / "c.lqcconj")
    assert any("Não encontrado" in w and "geo" in w for w in d.warnings) and not d.main.path.frames
    shutil.rmtree(tmp_path / "b" / "neb")
    with pytest.raises(ReadError, match="nenhum dos arquivos"):
        load(tmp_path / "b" / "c.lqcconj")
    (tmp_path / "ruim.lqcconj").write_text(json.dumps({"schema": bundle.SCHEMA}))
    with pytest.raises(ReadError, match="corrompido"):
        load(tmp_path / "ruim.lqcconj")


def test_arquivo_ruim_nao_impede_os_outros(tmp_path, arq):
    (tmp_path / "vazio.out").write_text("")
    (tmp_path / "ruim.xyz").write_text("3\ncortado\nH 0 0 0\n")
    (tmp_path / "x.gbw").write_bytes(b"\1\0" * 50)
    d = bundle.read([tmp_path, arq("etilenoglicol_xtb/calc.out")])
    by = {p.path.name: p for p in d.bundle.parts}
    assert all(by[n].state == bundle.UNREAD and by[n].why for n in ("vazio.out", "ruim.xyz", "x.gbw")) and "ORCA" in by["x.gbw"].why
    with pytest.raises(ReadError):
        bundle.read([tmp_path])


def test_cancelar(arq):
    from lqcviw.core.model import Cancelled
    with pytest.raises(Cancelled):
        bundle.read([arq("etilenoglicol_xtb")], cancelled=lambda: True)


def test_nomes_sugeridos(tmp_path):
    assert bundle.suggest([tmp_path / "HONO_a.out", tmp_path / "HONO_b.xyz"]) == "HONO"
    assert bundle.suggest([tmp_path / "x.out", tmp_path / "y.xyz"]) == tmp_path.name


def test_info_juntos(arq, capsys):
    from lqcviw.cli import main
    assert main(["info", "--juntos", str(arq("hcn_hnc/ts")), str(arq("formaldeido_b3lyp/resultado.lqcres"))]) == 0
    out = capsys.readouterr().out
    assert "calc.out: usado" in out and "resultado.lqcres: à parte; outra molécula: CH2O" in out and "1 imaginária(s)" in out
