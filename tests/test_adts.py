"""Busca do ADTS integrado ao PySCF: cada formato que ele grava, com valores conhecidos, e os arquivos reais quando estão em LQCVIW_CORPUS."""
import json
import os
import re
import zipfile
from pathlib import Path

import adts_sintetico as sintese
import numpy as np
import pytest

from lqcviw.core.geometry import kabsch
from lqcviw.core.model import INCOMPLETE, ReadError
from lqcviw.core.units import HARTREE_KCAL
from lqcviw.io.registry import adts_result, load
from lqcviw.science import pathmap, routes

REAL = [f for p in os.environ.get("LQCVIW_CORPUS", "").split(os.pathsep) if p for f in sorted(Path(p).glob("*/*.adts")) + sorted(Path(p).glob("*.adts"))]
PAGES = [f for p in os.environ.get("LQCVIW_CORPUS", "").split(os.pathsep) if p for f in sorted(Path(p).glob("*_caminhos.html")) + sorted(Path(p).glob("*/*_caminhos.html"))]


@pytest.fixture(scope="module")
def r(abrir):
    return sintese.reaction(abrir("hcn_hnc/irc/resultado.lqcres"))


def net_of(path):
    d = load(path)
    return d, d.calculations[0].network


def same_shape(frames, coords, tolerance):
    return max(kabsch(f.coords, x)[2] for f, x in zip(frames, coords)) < tolerance


# .adts ----------------------------------------------------------------------------------------------

def test_adts_rota_com_intermediario(tmp_path, r):
    d, n = net_of(sintese.adts(tmp_path / "busca.adts", r))
    x, e, marks = sintese.chain(r)
    assert d.program == "ADTS (PySCF)" and d.format.startswith("Busca do ADTS")
    assert [(q.label, q.role) for q in n.nodes] == [("R", "reagente"), ("I1", "intermediário"), ("P", "produto")]
    assert [(q.id, q.status) for q in [*n.edges, *n.candidates]] == [("TS0", "certificado"), ("TS1", "certificado"), ("L0", "candidato")]
    t = n.routes[0]["track"]
    assert [list(m) for m in t.marks] == marks and len(t.frames) == len(e) and t.complete
    np.testing.assert_allclose(t.energies, e, atol=1e-10)
    np.testing.assert_allclose(t.relative, (e - e[0]) * HARTREE_KCAL, atol=1e-6)
    assert same_shape(t.frames, x, 1e-6)
    np.testing.assert_allclose(t.s, np.r_[r.s, r.s[-1] + (r.s[-1] - r.s[::-1])[1:]], atol=1e-6)
    assert [(q["de"], q["ts"], q["para"]) for q in t.steps] == [("R", "TS0", "I1"), ("I1", "TS1", "P")]
    np.testing.assert_allclose([v for q in t.steps for v in (q["ida"], q["volta"])], [r.barrier, r.reverse, r.reverse, r.barrier], atol=1e-6)


def test_adts_quadros_seguem_sem_saltos(tmp_path, r):
    """Cada ramo do IRC está gravado em outra orientação; na rota montada, vizinhos ficam sobrepostos."""
    t = net_of(sintese.adts(tmp_path / "busca.adts", r))[1].routes[0]["track"]
    jump = [np.abs(a.coords - b.coords).max() for a, b in zip(t.frames, t.frames[1:])]
    direct = [np.sqrt(((a.coords - b.coords) ** 2).sum(1).mean()) - kabsch(a.coords, b.coords)[2] for a, b in zip(t.frames, t.frames[1:])]
    assert max(jump) < 0.35 and max(direct) < 0.02


def test_adts_resultados_de_cada_ponto(tmp_path, r):
    d, n = net_of(sintese.adts(tmp_path / "busca.adts", r))
    ts = n.edges[0].calc
    assert ts in d.calculations and ts.title == "TS0, sela entre R e I1" and "IRC do ADTS" in ts.connects
    assert ts.value("Energia livre G") == pytest.approx(r.e[r.top] + 0.003) and "298.15 K" in ts.props["Energia livre G"].note.replace(",", ".")
    loose = n.candidates[0].calc
    assert loose.connects is None and "sem conexão certificada" in loose.title and loose.value("Liga") is None
    assert ts.modes is None and ts.orbitals is None             # sem Hessiana nem orbitais no arquivo, nada é inventado


def test_adts_modo_imaginario_acompanha_a_rota(tmp_path, r):
    """O modo está gravado na orientação da Hessiana; na rota, aponta ao longo do caminho."""
    n = net_of(sintese.adts(tmp_path / "busca.adts", r, modes=True))[1]
    t = n.routes[0]["track"]
    assert n.edges[0].calc.modes.freqs.tolist() == [-1100.0]
    for i, _, saddle in t.marks:
        mode = t.frames[i].info.get("modo imaginário")
        assert (mode is not None) == saddle
        if saddle:
            step = t.frames[i + 1].coords - t.frames[i - 1].coords
            assert abs((mode * step).sum()) / np.linalg.norm(mode) / np.linalg.norm(step) > 0.99


def test_adts_sem_irc_nao_inventa_caminho(tmp_path, r):
    d, n = net_of(sintese.adts(tmp_path / "busca.adts", r, without=("irc_states.json",)))
    assert n.routes[0]["track"] is None and "não traz os pontos do IRC" in d.warnings[0]
    w = routes.ways(n)[0]
    assert [(a, s) for a, _, s in w.levels()] == [("R", False), ("TS0", True), ("I1", False), ("TS1", True), ("P", False)]
    assert w.barrier == pytest.approx(r.barrier) and w.frames == [] and w.steps()[0]["volta"] == pytest.approx(r.reverse)


def test_adts_situacao_declarada_nao_e_promovida(tmp_path, r):
    def change(net):
        net["edges"][1]["cert"], net["relevant_certified_edges"] = "UNRESOLVED", [0]
    n = net_of(sintese.adts(tmp_path / "busca.adts", r, change=change))[1]
    assert [e.status for e in n.edges] == ["certificado", "inconclusivo"]
    assert routes.ways(n)[0].state == "1 de 2 selas certificadas" and n.edges[1].calc.connects is None


def test_adts_incompleto_ou_corrompido(tmp_path, r):
    with pytest.raises(ReadError, match="não chegou ao fim"):
        load(sintese.adts(tmp_path / "meio.adts", r, without=("network.json",)))
    p = tmp_path / "ruim.adts"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("network.json", '{"minima": [')
        z.writestr("run.json", "{}")
    with pytest.raises(ReadError, match="corrompido"):
        load(p)
    q = tmp_path / "cortado.adts"
    q.write_bytes(sintese.adts(tmp_path / "inteiro.adts", r).read_bytes()[:3000])
    with pytest.raises(ReadError, match="incompleto ou corrompido"):
        load(q)


def test_zip_e_pasta_da_busca(tmp_path, r):
    d = tmp_path / "busca"
    d.mkdir()
    sintese.adts(d / "busca.adts", r)
    with zipfile.ZipFile(tmp_path / "enviado.zip", "w") as z:
        z.write(d / "busca.adts", "busca/busca.adts")
    assert len(net_of(tmp_path / "enviado.zip")[1].routes) == 1
    assert adts_result(d).name == "busca.adts" and len(net_of(d)[1].routes) == 1
    with zipfile.ZipFile(tmp_path / "outro.zip", "w") as z:
        z.writestr("leia.txt", "nada")
    with pytest.raises(ReadError, match="não contém um resultado do ADTS"):
        load(tmp_path / "outro.zip")


# Página, relatório e rotas soltas --------------------------------------------------------------------

def test_pagina_de_caminhos(tmp_path, r):
    d, n = net_of(sintese.page(tmp_path / "busca_caminhos.html", r))
    x, e, marks = sintese.chain(r)
    t = n.routes[0]["track"]
    assert [list(m) for m in t.marks] == marks and t.energies is None and all(q.energy is None for q in n.nodes)
    np.testing.assert_allclose(t.relative, (e - e[0]) * HARTREE_KCAL, atol=1e-9)
    assert same_shape(t.frames, x, 1e-9) and n.shown == 88
    pos, share = pathmap.place([t])
    np.testing.assert_allclose(pos[0], t.uv)                    # o mapa da página é usado como está
    assert share is None and d.calculations[0].method == "B3LYP" and d.calculations[0].basis == "6-31g(d)"


def test_relatorio_sozinho(tmp_path, r):
    d, n = net_of(sintese.out(tmp_path / "busca.out", r))
    assert d.calculations[0].status == "concluído" and d.calculations[0].method == "B3LYP"
    t = n.routes[0]["track"]
    assert len(t.s) == len(r.e) and not t.complete and [f is not None for f in t.frames].count(True) >= 1
    np.testing.assert_allclose(t.energies, r.e, atol=1e-9)
    np.testing.assert_allclose(t.s, r.s, atol=2e-5)
    assert n.routes[0]["barrier"] == pytest.approx(r.barrier, abs=1e-6)      # das energias com dez casas, não do texto arredondado
    assert any("mas não as geometrias" in w for w in d.warnings)
    ts = n.edges[0].calc
    assert ts.modes.freqs[0] == -1100 and ts.is_ts and n.candidates[0].status == "candidato"
    assert d.lines[ts.modes.lines[0] - 1].split()[1] == "-1100.00" if hasattr(d, "lines") else (tmp_path / "busca.out").read_text().splitlines()[ts.modes.lines[0] - 1].split()[1] == "-1100.00"


def test_relatorio_com_as_rotas_ao_lado(tmp_path, r):
    sintese.trajectory(tmp_path / "busca_rota1_trj.xyz", r)
    n = net_of(sintese.out(tmp_path / "busca.out", r))[1]
    t = n.routes[0]["track"]
    assert t.complete and same_shape(t.frames, r.x, 1e-6) and [m[1] for m in t.marks] == ["R", "TS0", "P"]


def test_relatorio_nao_usa_arquivo_de_outra_busca(tmp_path, r):
    other = sintese.Reaction(r.z, r.x, r.e + 0.5, r.top)
    sintese.trajectory(tmp_path / "busca_rota1_trj.xyz", other)
    assert not net_of(sintese.out(tmp_path / "busca.out", r))[1].routes[0]["track"].complete
    sintese.adts(tmp_path / "busca.adts", other)
    d, n = net_of(tmp_path / "busca.out")
    assert not n.routes[0]["track"].complete and any("não corresponde" in w for w in d.warnings)


def test_relatorio_interrompido(tmp_path, r):
    d = load(sintese.out(tmp_path / "busca.out", r, stop="PONTOS ESTACIONARIOS"))
    c = d.calculations[0]
    assert c.status == INCOMPLETE and c.network is None and len(c.frames) == 1 and "não terminou" in d.warnings[0]
    d, n = net_of(sintese.out(tmp_path / "meio.out", r, stop="CAMINHOS DE REACAO"))
    assert d.calculations[0].status == INCOMPLETE and n.edges[0].status == "inconclusivo" and n.routes[0]["track"] is None


def test_rota_em_xyz_nao_afirma_certificacao(tmp_path, r):
    n = net_of(sintese.trajectory(tmp_path / "busca_rota1_trj.xyz", r))[1]
    t = n.routes[0]["track"]
    assert n.edges[0].status == "não informado" and [m[0] for m in t.marks if m[2]] == [r.top]
    np.testing.assert_allclose(t.energies, r.e, atol=1e-11)
    assert t.barrier == pytest.approx(r.barrier) and routes.ways(n)[0].state == "não informado"


# Rotas e mapa ----------------------------------------------------------------------------------------

def test_grandezas_dos_passos(tmp_path, r):
    n = net_of(sintese.adts(tmp_path / "busca.adts", r))[1]
    w = routes.ways(n)[0]
    assert n.temperature == 298.15
    extra = 0.002 * HARTREE_KCAL                                # na síntese, G − E é 0,003 Eh nas selas e 0,001 nos mínimos
    assert w.steps("G")[0]["ida"] == pytest.approx(r.barrier + extra, abs=1e-6) and w.steps("G")[1]["volta"] == pytest.approx(r.barrier + extra, abs=1e-6)
    assert w.steps("H")[0]["ida"] == pytest.approx(r.barrier, abs=1e-6)
    assert routes.imaginary(n.edges[0]) == -1100 and routes.ends(n, n.edges[0]) == ["R", "I1"]
    del n.edges[0].thermo["G"]
    assert w.steps("G")[0]["ida"] is None                       # sem o dado, sem barreira


def test_rede_com_energia_livre_vira_cinetica(tmp_path, r):
    from lqcviw.science import microkinetics as mk
    n = net_of(sintese.adts(tmp_path / "busca.adts", r))[1]
    s, start = mk.from_network(n)
    assert mk.has_free_energies(n) and start == ["R"] and s[0].barrier == pytest.approx((r.barrier + 0.002 * HARTREE_KCAL) / HARTREE_KCAL, abs=1e-8)


def test_mapa_invariante_e_reversivel(r):
    """A posição no piso não depende da orientação, e o plano de dois eixos reproduz uma nuvem que de fato só tem dois."""
    a, _ = pathmap.embed([r.x])
    b, share = pathmap.embed([np.array([x @ sintese.turn(k).T + k for k, x in enumerate(r.x)])])
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    assert share[0] >= share[1] >= 0 and sum(share) <= 1 + 1e-12
    # três átomos em linha: as três distâncias só têm dois graus de liberdade
    rng = np.random.default_rng(0)
    d = rng.uniform(0.8, 2.0, (40, 2))
    x = np.zeros((40, 3, 3))
    x[:, 1, 0], x[:, 2, 0] = d[:, 0], d.sum(1)
    p, share = pathmap.embed([x[:15], x[15:]])
    p = np.concatenate(p)
    full = np.stack([d[:, 0], d.sum(1), d[:, 1]], 1)
    np.testing.assert_allclose(np.linalg.norm(p[:, None] - p[None], axis=-1), np.linalg.norm(full[:, None] - full[None], axis=-1), atol=1e-9)
    assert sum(share) == pytest.approx(1)


def test_exportar_rotas(tmp_path, r):
    import csv

    from lqcviw.io.adts import export_routes
    n = net_of(sintese.adts(tmp_path / "busca.adts", r))[1]
    export_routes(tmp_path / "rotas.csv", [(w.name, w.table()) for w in routes.ways(n)])
    rows = list(csv.DictReader(open(tmp_path / "rotas.csv", encoding="utf-8")))
    assert len(rows) == 2 * len(r.e) - 1 and [q["nome"] for q in rows if q["nome"]] == ["R", "TS0", "I1", "TS1", "P"]
    top = next(q for q in rows if q["nome"] == "TS0")
    assert top["tipo"] == "sela" and float(top["relativa_a_R_kcal_mol"]) == pytest.approx(r.barrier) and float(top["energia_Eh"]) == pytest.approx(r.e[r.top])


# Arquivos reais ---------------------------------------------------------------------------------------

@pytest.mark.skipif(not REAL, reason="sem buscas reais do ADTS em LQCVIW_CORPUS")
@pytest.mark.parametrize("path", REAL, ids=lambda p: p.name)
def test_busca_real_confere_com_ela_mesma(path):
    """O que o LQCViw mostra é comparado com o que o próprio ADTS escreveu nos outros arquivos da mesma busca."""
    n = load(path).calculations[0].network
    with zipfile.ZipFile(path) as z:
        given = json.loads(z.read("network.json"))
    assert len(n.nodes) == len(given["minima"]) and len(n.edges) == len(given["edges"]) and len(n.candidates) == len(given["local_saddles"])
    for e, g in zip(n.edges, given["edges"]):
        assert e.relative == pytest.approx(g["dE_kcal"], abs=1e-6)
        c = e.calc
        assert c.is_ts and c.modes.freqs[0] == pytest.approx(g["imag_cm1"], abs=0.05) and c.orbitals is not None
    for q, g in zip(n.routes, given["independent_routes"]):
        t = q["track"]
        assert t.barrier == pytest.approx(g["barreira_kcal"], abs=1e-6)
        for s, p in zip(t.steps, g["passos"]):
            e = next(e for e in given["edges"] if e["id"] == p["ts"])
            ids = {m["label"]: m["id"] for m in given["minima"]}
            assert s["ida"] == pytest.approx(e["barrier_from_kcal"][e["ends"].index(ids[p["de"]])], abs=1e-6)
            assert s["volta"] == pytest.approx(e["barrier_from_kcal"][e["ends"].index(ids[p["para"]])], abs=1e-6)
    out = path.with_suffix(".out")
    if out.is_file():                   # o relatório tabela s e E de cada ponto do IRC
        m = load(out).calculations[0].network
        assert [e.status for e in m.edges] == [e.status for e in n.edges]
        for a, b in zip(m.routes, n.routes):
            assert a["barrier"] == pytest.approx(b["barrier"], abs=1e-5)
            np.testing.assert_allclose(a["track"].relative, b["track"].relative, atol=1e-5)
        text = out.read_text(encoding="utf-8", errors="replace")
        table = [float(v) for v in re.findall(r"^\s+0\s+0\.00000\s+(-?\d+\.\d+)", text, re.M)]
        assert {round(e.energy, 8) for e in n.edges} == {round(v, 8) for v in table}
    for f in sorted(path.parent.glob(f"{path.stem}_rota*.log")) + sorted(path.parent.glob(f"{path.stem}_rota*_trj.xyz")):
        q = load(f).calculations[0].network.routes[0]
        mine = next(v for v in n.routes if v["id"] == q["id"])
        assert q["barrier"] == pytest.approx(mine["barrier"], abs=1e-4)


@pytest.mark.skipif(not PAGES, reason="sem páginas reais do ADTS em LQCVIW_CORPUS")
@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_pagina_real(path):
    n = load(path).calculations[0].network
    given = json.loads(re.search(r'id="dados" type="application/json">(.*?)</script>', path.read_text(encoding="utf-8"), re.S)[1])
    for q, g in zip(n.routes, given["rotas"]):
        t = q["track"]
        assert [list(m) for m in t.marks] == [[a, b, bool(c)] for a, b, c in g["marcas"]]
        np.testing.assert_allclose(t.relative, g["e"])
        for f, x in zip(t.frames, g["x"]):
            assert kabsch(f.coords, np.reshape(x, (-1, 3)))[2] < 1e-6
        step = np.array([(t.frames[i].coords - t.frames[i + 1].coords) for i in range(len(t.s) - 1)])
        assert np.abs(step).max() < 0.8         # nenhum salto entre quadros vizinhos
