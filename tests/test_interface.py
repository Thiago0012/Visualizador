"""Cada painel, menu e diálogo acionado com arquivos reais. Requer tela com OpenGL (ex.: xvfb-run)."""
import os
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("requer uma tela; use tests/ui_partes.sh", allow_module_level=True)
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "wayland" if os.environ.get("WAYLAND_DISPLAY") else "xcb"
pytest.importorskip("PySide6")
from PySide6.QtGui import QImage  # noqa: E402


@pytest.fixture(scope="module")
def j(tmp_path_factory, arq):
    from janela import Conductor
    tmp = tmp_path_factory.mktemp("janela")
    (tmp / "exp.csv").write_text("1000,0.1\n1700,0.9\n3000,0.2\n")
    (tmp / "dados.csv").write_text("tempo,a,b\n0,1,2\n1,2,3\n2,4,5\n")

    def sample(filters):
        if "cube" in filters.lower() and ("Todos os" not in filters or "PARCHG" in filters):
            p = tmp / "x.cube"
            if not p.exists():
                import numpy as np

                from lqcviw.core.model import Frame
                from lqcviw.io.volume import Volume, write_cube
                v = Volume(np.full(3, -2.0), np.eye(3) * .5, np.random.default_rng(0).random((9, 9, 9)), "densidade")
                write_cube(p, v, Frame([8, 6, 1, 1], [[0, 0, 1.2], [0, 0, 0], [0, .94, -.58], [0, -.94, -.58]]))
            return p
        if "jdx" in filters:
            return tmp / "exp.csv"
        if "xvg" in filters:
            return tmp / "dados.csv"
        return arq("moleculas/cafeina.xyz")
    c = Conductor(tmp, sample)
    yield c
    c.close_all()
    c.w.close()


FILES = ["programas/orca/dvb_ir.out.gz", "programas/orca/dvb_uvvis_td.out.gz", "programas/orca/dvb_rmn.out.gz", "programas/orca/dvb_raman.out.gz", "programas/gaussian/dvb_ir.log.gz", "programas/gaussian/dvb_uvvis_td.log.gz",
         "formaldeido_b3lyp/resultado.lqcres", "formaldeido_b3lyp/orbitais.molden", "agua_cation_uhf/orbitais.molden", "etilenoglicol_xtb/calc.out", "butano_diedro_xtb/calc.out", "ferroceno_xtb/calc.out",
         "propanodiol_crest/crest_conformers.xyz", "mapa_2d/etilenoglicol_mapa.xyz", "dinamica/argonio_liquido.xyz", "dinamica/alanina_dipeptideo_300K.xyz", "cristais/cod_1011097.cif", "cristais/nacl.vasp",
         "rede_adts/synthetic.network.json", "formaldeido_fukui/resultado.lqcres", "formaldeido_nto/resultado.lqcres", "benzeno_nics/resultado.lqcres", "dimero_agua/resultado.lqcres", "complexos/aucl_pph3.xyz",
         "diels_alder_distorcao/resultado.lqcres", "metileno_mecp/resultado.lqcres", "formaldeido_s1/resultado.lqcres", "neb.out", "g_irc1.out", "per/vasprun.xml", "per/CHGCAR.nospin", "NBO/basicNBO7.0/basicORCA5.0/Trp_nbo.out"]


@pytest.mark.parametrize("name", FILES)
def test_paineis(j, arq, name):
    p = arq(name)
    j.errors.clear()
    j.open(p)
    assert j.w.views(), j.notes[-3:]
    j.panels()
    j.close_all()
    assert not j.errors, j.report()


def test_edicao(j, arq):
    j.errors.clear()
    j.open(arq("moleculas/aspirina.xyz"))
    j.where = "edição"
    j.do("editar", j.w.edit_structure)
    v = j.w.active
    assert v.session is not None
    for k, n in ((0, "Dados"), (1, "Seleção"), (2, "Exibição"), (3, "Construir")):
        for sel in ([], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
            j.do("selecionar", v.viewer.set_selection, sel)
            j.do(n, j.w.bar.setCurrentIndex, k)
            if k:
                j.exercise(j.w.pages.currentWidget(), n)
    j.close_all()
    assert not j.errors, j.report()


# Pontos de sela, setas e esquemas visuais -----------------------------------------------------------

def _so(j, *paths):
    """Fecha o resto, volta à aparência original e devolve as vistas dos arquivos pedidos."""
    from lqcviw.render.scene import Style
    j.close_all()
    j.errors.clear()
    j.w.default_style = Style()
    j.w.set_arrows("mode")
    j.open(*paths)
    out = [next(v for v in j.w.views() if v.doc.path == p) for p in paths]
    j.w.activate(out[0])
    return out


def test_medidas_com_o_mouse(j, arq):
    """Cliques reais: distância, ângulo com centro de anel, diedro, etiqueta arrastada, menu de aparência, Esc e Delete."""
    import numpy as np
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    from lqcviw.core.geometry import measure
    from lqcviw.ui.dialogs import MeasureDialog
    from lqcviw.ui.viewer import LOOK
    v = _so(j, arq("moleculas/aspirina.xyz"))[0].viewer
    v.fit(True)
    j.settle(100)

    def at(p):
        q = v.camera.project(np.asarray(p), v.width(), v.height())[0]
        return QPoint(round(q[0]), round(q[1]))

    def click(p):
        QTest.mouseMove(v, at(p))
        QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, at(p))
        j.settle(20)
    x = v.frame.coords
    top = lambda i: v.atom_at(QPointF(at(x[i]))) == i
    free = [i for i in range(len(x)) if top(i)]
    j.w.modes.actions()[1].trigger()
    click(x[free[0]])
    assert v._picks == [free[0]] and not v.measures
    click(x[free[1]])
    assert v.measures == [(free[0], free[1])] and v.measure_chosen == 0
    atoms, c = v.ring_centers()[0]
    j.w.modes.actions()[2].trigger()
    for p in (x[free[0]], x[free[1]]):
        click(p)
    QTest.keyClick(v, Qt.Key_Escape)
    assert not v._picks and v.mode == "angle"
    for p in (x[free[0]], c, x[free[1]]):
        click(p)
    assert v.measures[1] == (free[0], atoms, free[1])
    assert measure(x, v.measures[1]) > 0
    j.w.modes.actions()[3].trigger()
    for i in free[:4]:
        click(x[i])
    assert len(v.measures) == 3
    QTest.keyClick(v, Qt.Key_Escape)
    QTest.keyClick(v, Qt.Key_Escape)
    assert v.mode == "select" and j.w.modes.actions()[0].isChecked()
    j.settle(50)
    k, r = v._boxes[-1]
    a = r.center().toPoint()
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(v, a + QPoint(30, 20))
    QTest.mouseMove(v, a + QPoint(60, 40))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, a + QPoint(60, 40))
    j.settle(50)
    moved = v._boxes[-1][1].center() - r.center()
    assert abs(moved.x() - 60) < 2 and abs(moved.y() - 40) < 2
    j.w.show_panel("summary")
    j.w.bar.setCurrentIndex(1)
    s = j.w.selection
    assert s.measures.rowCount() == 3
    d = MeasureDialog(j.w)
    d.unit.setCurrentText("pm")
    assert LOOK.unit == "pm" and "pm" in s.measures.item(0, 2).text()
    d.unit.setCurrentText("Å")
    d.close()
    b = v._boxes[-1][1].center().toPoint()
    v.choose_measure(None)
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, b)
    assert v.measure_chosen == k
    QTest.keyClick(v, Qt.Key_Delete)
    assert len(v.measures) == 2 and s.measures.rowCount() == 2
    s._clear()
    assert not v.measures
    j.close_all()
    assert not j.errors, j.report()


def test_matriz_z_em_tabela(j, arq):
    import numpy as np

    from lqcviw.core.geometry import measure
    j.errors.clear()
    j.open(arq("moleculas/aspirina.xyz"))
    j.w.edit_structure()
    j.settle(100)
    v = j.w.active
    v.pages.setCurrentWidget(v.coords)
    t = v.coords
    t.kind.setCurrentIndex(t.kind.findData("z"))
    j.settle(50)
    n = len(v.frame.numbers)
    assert t.table.rowCount() == n and t.table.columnCount() == 8
    r = 6
    refs = [int(t.table.item(r, c).text()) - 1 for c in (2, 4, 6)]
    before = v.frame.coords.copy()
    for c, k, value in ((3, 2, 1.6), (5, 3, 115.0), (7, 4, -65.0)):
        t.table.item(r, c).setText(str(value).replace(".", ","))
        j.settle(20)
        assert measure(v.frame.coords, [r, *refs[:k - 1]]) == pytest.approx(value, abs=1e-3)
        assert np.abs(v.frame.coords[:r] - before[:r]).max() < 1e-3         # os anteriores não saem do lugar
    # Trocar uma referência não muda a geometria; valores inválidos são recusados.
    now = v.frame.coords.copy()
    other = next(q for q in range(r) if q not in refs)
    t.table.item(r, 6).setText(str(other + 1))
    t.table.item(r, 3).setText("0")
    t.table.item(r, 5).setText("abc")
    j.settle(20)
    assert int(t.table.item(r, 6).text()) - 1 == other and np.abs(v.frame.coords - now).max() < 1e-9
    v.session.undo()
    v.session.undo()
    v.session.undo()
    assert np.abs(v.session.frame.coords - before).max() < 1e-6
    v.session.saved = True
    j.close_all()
    assert not j.errors, j.report()


def test_teoria_na_janela(j, arq):
    """Hirshfeld, Fukui por átomo, orbitais localizados e naturais acionados pelos painéis."""
    j.errors.clear()
    j.open(arq("formaldeido_b3lyp/orbitais.molden"))
    c, p = j.w.active.calc, j.w.panels
    j.w.show_panel("charges")
    p["charges"].hirsh.click()
    j.settle(300)
    assert abs(c.charges["Hirshfeld"].value.sum()) < 5e-3 and p["charges"].scheme.currentText() == "Hirshfeld"
    j.w.show_panel("reactivity")
    p["reactivity"].go.click()
    j.settle(300)
    assert p["reactivity"].fukui.rowCount() == 4
    j.w.show_panel("orbitals")
    for k, kind in ((1, "ibo"), (2, "local")):
        p["orbitals"].basis.setCurrentIndex(k)
        j.settle(500)
        assert p["orbitals"].basis.currentData() == kind
    assert any("Ligação C2–H3" in p["orbitals"].table.item(r, 0).text() for r in range(p["orbitals"].table.rowCount()))
    # Outro documento, sem localização feita: volta aos canônicos.
    j.open(arq("agua_cation_uhf/orbitais.molden"))
    j.w.show_panel("orbitals")
    assert p["orbitals"].basis.currentData() == "canon" and "HOMO" in "".join(p["orbitals"].table.item(r, 0).text() for r in range(p["orbitals"].table.rowCount()))
    j.open(arq("formaldeido_nto/resultado.lqcres"))
    j.w.show_panel("excited")
    p["excited"].picked(3)
    assert p["excited"].nto.rowCount() == 2 and p["excited"].parts.rowCount() == 2
    p["excited"]._nto(0)
    j.settle(400)
    assert any(s.group == "nto" for s in j.w.active.viewer.surfaces)
    p["excited"]._density("diferença")
    j.settle(600)
    assert {s.name for s in j.w.active.viewer.surfaces if s.group == "nto"} == {"Elétron menos buraco +", "Elétron menos buraco −"}
    j.w.active.viewer.set_selection([1])
    p["excited"]._transfer()
    assert p["excited"].atoms.rowCount() == 4 and "Carga transferida" in p["excited"].moved.text()
    j.close_all()
    assert not j.errors, j.report()


def test_estados_com_spin_orbita(j):
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "vendor/cclib/data/ORCA/basicORCA5.0/dvb_rocis.out"
    if not f.is_file():
        pytest.skip("dados de teste do cclib ausentes")
    j.errors.clear()
    j.open(f)
    j.w.show_panel("excited")
    p = j.w.panels["excited"]
    assert p.table.rowCount() == 4 and not p.level_box.isHidden() and p.mix_box.isHidden() and p.cross_box.isHidden()
    p.level.setCurrentIndex(1)
    p._state(9)
    assert p.table.rowCount() == 28 and p.mix.rowCount() == 2 and p.plot() is not None
    j.w.active.calc.transitions.couplings = [(1, 0, 59.0), (1, 1, 5.0)]
    p.fill()
    assert p.cross.rowCount() == 2 and not p.cross_box.isHidden()
    p.level.setCurrentIndex(0)
    assert p.table.rowCount() == 4 and not j.errors


def test_energia_livre_na_janela(j, arq, tmp_path):
    from lqcviw.ui.freeenergy import FreeEnergyDialog
    j.errors.clear()
    j.w.open_paths([arq("metadinamica/HILLS.gz")])
    d = next(x for x in j.app.topLevelWidgets() if isinstance(x, FreeEnergyDialog) and x.isVisible())
    j.until(lambda: d.minima.rowCount() == 2)
    assert d.plot.plot.heat is not None and d.hills_box.isVisible()
    d.tabs.setCurrentIndex(1)
    j.until(lambda: d.conv.plot is not None and len(d.conv.plot.series) == 1 and len(d.conv.plot.series[0].x) == 25)
    (tmp_path / "COLVAR").write_text("#! FIELDS time s m.rbias\n" + "\n".join(f"{i} {(i * 37 % 100) / 50 - 1} 0.0" for i in range(500)))
    d.tabs.setCurrentIndex(0)
    d.load(tmp_path / "COLVAR")
    j.until(lambda: d.plot.plot is not None and d.plot.plot.heat is None and "500 pontos" in d.warn.text())
    assert d.bias.currentData() == "m.rbias"
    d.load(tmp_path / "nada")
    j.until(lambda: bool(d.plot.plot.note))
    j.dialog(d)
    assert not j.errors, j.report()


def test_solidos_cohp_e_equacao_de_estado(j, arq):
    import numpy as np

    from lqcviw.ui.solids import EquationDialog
    j.errors.clear()
    j.open(arq("lobster_gaas/COHPCAR.lobster.gz"))
    j.w.show_panel("cohp")
    p = j.w.panels["cohp"]
    assert p.table.rowCount() == 1 and set(j.w.active.viewer.selection) <= {0, 1}
    for k in range(p.by.count()):
        p.by.setCurrentIndex(k)
        p.integral.setChecked(bool(k % 2))
        q = p.plot()
        assert q.series and np.ptp(np.concatenate([x.y for x in q.series])) > 0, p.by.currentText()
    j.open(arq("programas/quantum_espresso/si.bands.out"))
    j.w.show_panel("bands")
    assert j.w.panels["bands"].mass.rowCount() == 7
    j.open(arq("solidos/silicio_volumes.xyz"))
    d = EquationDialog(j.w)
    d.show()
    j.until(lambda: len(d.fits) == 1)
    f = d.fits[0][2]
    assert 85 < f.bulk < 105 and 5.3 < float(d.table.item(0, 2).text().replace(",", ".")) < 5.5
    for k in range(3):
        d.what.setCurrentIndex(k)
        j.settle()
    d.text.setPlainText(d.text.toPlainText() + "\noutra ; 1\n" + "\n".join(f"{v} ; {f.e0 + 0.3 + 0.02 * (v - 14.5) ** 2:.6f}" for v in range(12, 19)))
    j.until(lambda: len(d.fits) == 2 and "outra" in d.head.text())
    d.what.setCurrentIndex(2)
    j.settle()
    j.dialog(d)
    assert not j.errors, j.report()


def test_dos_com_poucos_coeficientes(j, arq):
    """Q-Chem e outros imprimem só os coeficientes dos ocupados: a projeção vai até onde há dados."""
    from pathlib import Path

    from lqcviw.ui.main import States
    f = Path(__file__).parents[1] / "vendor/cclib/data/QChem/basicQChem5.1/dvb_sp_un.out"
    if not f.is_file():
        pytest.skip("dados do cclib ausentes")
    j.errors.clear()
    j.open(arq("programas/orca/dvb_ir.out.gz"))                    # sem função de onda: só a DOS total
    j.w.show_panel("dos")
    p = j.w.panels["dos"]
    assert isinstance(p, States) and p.by.currentData() == "total"
    j.open(f)
    j.w.show_panel("dos")
    assert p.by.currentData() == "element" and "39 dos 60" in p.info.text()         # a projeção volta sozinha
    w = p.calc.wavefunction
    assert [len(c) for c in w.coefs] == [40, 39] and len(p.calc.orbitals.alpha) == 60
    j.w.active.viewer.set_selection([0])
    for k in range(p.by.count()):
        p.by.setCurrentIndex(k)
        assert p.plot().series
    p.picked((1, 45))
    assert "não traz os coeficientes" in p.orb.text() and p.table.rowCount() == 0
    p.picked((1, 3))
    assert p.table.rowCount() > 0
    assert not j.errors, j.report()


def test_canais_nocv_na_janela(j, arq):
    import numpy as np
    j.errors.clear()
    j.open(arq("amonia_borano/resultado.lqcres"))
    j.w.show_panel("nocv")
    p, v = j.w.panels["nocv"], j.w.active.viewer
    assert "BH3" in p.who.text() and "fragmento 2 para o 1" in p.sum.text() and float(p.table.item(0, 2).text().replace(",", ".")) > 80
    for go in (p._density, lambda: p._orbital(0), lambda: p._orbital(1)):
        v.surfaces = []
        j.do("canal", go)
        j.until(lambda: {np.sign(q.level) for q in v.surfaces if q.group == "nto"} == {-1, 1})          # azul e vermelho
    for u in range(3):
        p.unit.setCurrentIndex(u)
    p.picked(2)
    assert p.table.selected() == [2] and p.plot().series
    j.close_all()
    assert not j.errors, j.report()


def test_sterimol_na_janela(j, arq):
    from lqcviw.ui.dialogs import SterimolDialog
    j.errors.clear()
    j.open(arq("propanodiol_crest/crest_conformers.xyz"))
    v = j.w.active
    d = SterimolDialog(j.w, v)
    d.show()
    assert "Nenhuma" in d.head.text()
    z = v.frame.numbers
    b = next(b for b in v.viewer.bonds if z[b.a] == z[b.b] == 6)
    v.viewer.set_selection([b.a, b.b])
    d._take()
    assert d.table.rowCount() == len(v.frames) == 21 and all(s.narrow <= s.wide for s in d.result) and "21 geometrias" in d.note.text()
    d.hydrogen.setCurrentIndex(1)
    d._swap()
    assert len(d.result) == 21
    d.table.selectRow(5)
    assert v.index == d.table.ident(5)
    j.dialog(d)
    assert not j.errors, j.report()


def test_painel_de_proteina(j, arq, tmp_path):
    j.errors.clear()
    j.open(arq("proteinas/1ubi.pdb.gz"))
    j.w.show_panel("protein")
    p, v = j.w.panels["protein"], j.w.active.viewer
    assert p.table.rowCount() == 76 and "76 resíduos" in p.head.text()
    assert sum(len(s.x) for s in p.plot().series) == 74                 # as pontas não têm φ ou ψ
    p.picked(4)
    assert {v.frame.info["resíduos"][i][3] for i in v.selection} == {"5"}
    n = len(v.build_scene().meshes)
    p.ribbon.setChecked(True)
    assert len(v.build_scene().meshes) > n
    f = v.frame.copy()
    f.info.pop("secundária", None)                                      # sem HELIX e SHEET, a fita usa a estrutura calculada
    from lqcviw.render.scene import ribbon
    assert len({tuple(c) for c in ribbon(f)[0].colors.tolist()}) == 3
    j.w.save_name = lambda *_: str(tmp_path / "p.csv")
    p._export()
    del j.w.save_name
    assert len((tmp_path / "p.csv").read_text().splitlines()) == 77
    fr = [j.w.active.frame.copy() for _ in range(3)]
    j.w.new_ensemble(fr, "trajetória", None, "md")
    j.w.show_panel("protein")
    p.what.setCurrentIndex(1)
    j.settle(100)
    assert len(p.plot().series) == 3 and len(p.plot().series[0].x) == 3
    p.what.setCurrentIndex(0)
    j.close_all()
    assert not j.errors, j.report()


def test_elipsoides_termicos(j, arq, tmp_path):
    j.errors.clear()
    j.open(arq("cristais/cod_9004141.cif"))
    j.w.show_panel("thermal")
    p, v = j.w.panels["thermal"], j.w.active.viewer
    assert p.source.currentData() == "U" and p.table.rowCount() == 6
    before = v.build_scene()
    assert len(before.sph_r) == 0 and before.meshes and len(v.frame.numbers) > 6         # também as cópias da borda
    p.on.setChecked(False)
    assert len(v.build_scene().sph_r) == len(v.frame.numbers)
    p.on.setChecked(True)
    for k in range(p.look.count()):
        p.look.setCurrentIndex(k)
        assert v.build_scene().meshes[0].faces.max() < len(v.build_scene().meshes[0].vertices)
    j.open(arq("programas/orca/dvb_ir.out.gz"))
    j.w.show_panel("thermal")
    v = j.w.active.viewer
    assert p.source.currentData() == "U_calc" and p.table.rowCount() == 20
    a = p.table.item(6, 1).text()
    p.T.setValue(0)
    assert p.table.item(6, 1).text() < a
    j.w.save_name = lambda *_: str(tmp_path / "u.csv")
    p._export()
    assert len((tmp_path / "u.csv").read_text().splitlines()) == 22
    del j.w.save_name
    assert not j.errors


def test_superficie_de_hirshfeld(j, arq, tmp_path):
    """Superfície no 3D, só com a molécula à vista; filtro por contato, impressão digital, tabela e aglomerado."""
    import numpy as np
    j.errors.clear()
    j.open(arq("cristais/metoxiacetanilida.cif"))
    j.w.show_panel("hirshfeld")
    p, v = j.w.panels["hirshfeld"], j.w.active.viewer
    assert p.mol.count() == 8 and not p.table.isVisible()
    v.set_selection([p.mols[2][0]])
    p._pick()
    assert p.mol.currentData() == 2
    p.step.setCurrentIndex(1)
    p._compute()
    j.until(lambda: p._result()[0] is not None and v.hidden is not None)
    s, r = p._result()
    assert (~v.hidden).sum() == 23 and p.table.rowCount() == len(r.contacts) and j.w.plot.plot.heat is not None
    p.pair.setCurrentIndex(p.pair.findData("O···H"))
    assert "O···H" in j.w.plot.plot.title and 0 < (s.color == np.float64(0.82)).all(1).sum() < len(s.color)
    for k in range(p.color.count()):
        p.color.setCurrentIndex(k)
        assert np.isfinite(s.color).all()
    p.alone.setChecked(False)
    assert v.hidden is None
    j.w.save_name = lambda *a: str(tmp_path / "h.csv")
    try:
        p._export()
    finally:
        del j.w.save_name
    assert "H···H" in (tmp_path / "h.csv").read_text(encoding="utf-8")
    p._cluster()
    j.wait(300)
    assert "aglomerado de 15" in j.w.active.doc.name
    assert not j.errors


def test_espectro_rotacional(j, arq, tmp_path):
    from lqcviw.ui.rotational import RotationalDialog
    j.errors.clear()
    j.open(arq("formaldeido_b3lyp/resultado.lqcres"))
    d = RotationalDialog(j.w)
    d.show()
    j.until(lambda: d.lines is not None)
    a = d.abc[0].value()
    assert "Pião assimétrico" in d.warn.text() and d.table.rowCount() == len(d.lines.freq) and len(d.plot.plot.series) == 2
    d.iso.setText("3=2; H4=2")
    j.until(lambda: d.lines is not None and abs(d.abc[0].value() / a - 0.5) < 0.01)       # D₂CO: A cai à metade
    for text, word in (("C9=13", "9"), ("N1=15", "é O"), ("x", "não entendi")):
        d.iso.setText(text)
        assert word in d.plot.plot.note.lower() or word in d.plot.plot.note
    d.iso.setText("")
    d.lo.setValue(900)
    d.hi.setValue(800)
    j.until(lambda: "vazia" in d.plot.plot.note)
    d.close()
    j.open(arq("moleculas/cafeina.mol"))
    d = RotationalDialog(j.w)
    d.show()
    j.until(lambda: "digite o dipolo" in d.plot.plot.note.lower())
    d.mu[0].setValue(3)
    j.until(lambda: d.lines is not None, 90)
    j.w.save_name = lambda *a: str(tmp_path / "r.csv")
    try:
        d._export()
    finally:
        del j.w.save_name
    assert (tmp_path / "r.csv").read_text().count("\n") == len(d.lines.freq) + 1
    d.close()
    assert not j.errors


def test_espaco_reciproco(j, arq, tmp_path):
    from PySide6.QtWidgets import QApplication

    from lqcviw.ui.reciprocal import ReciprocalDialog
    j.errors.clear()
    j.open(arq("cristais/nacl.vasp"))
    d = ReciprocalDialog(j.w)
    d.show()
    assert "faces centradas" in d.head.text() and "2" in d.info.text() and d.points.rowCount() == 6
    for k in range(d.kind.count()):
        d.kind.setCurrentIndex(k)
        assert len(d.text.toPlainText()) > 100
    d.path.setText("ΓX")
    assert d.kp.path == "GX" and len(d.view.tubes) == 1
    d.path.setText("GQ")
    assert "não existe" in d.warn.text()
    d._default()
    assert not d.warn.isVisible() and d.kp.path == d.kp.default
    d.primitive.setChecked(False)
    assert "cúbica simples" in d.head.text()
    d.primitive.setChecked(True)
    d._make()
    assert len(j.w.active.frame.numbers) == 2
    d.close()
    j.w.open_paths([arq("cristais/aluminio.bxsf")])
    find = lambda: next((x for x in QApplication.topLevelWidgets() if isinstance(x, ReciprocalDialog) and x.grid is not None), None)
    j.until(lambda: find() is not None and len(find()._sheets) == 2)
    d = find()
    d.speed.setChecked(True)
    assert d.view.colorbar is not None and d.view.image(200, 160).width() == 200
    d.energy.setValue(500)
    j.until(lambda: "Nenhuma banda" in d.warn.text() and not d._sheets)
    d._drop()
    d.close()
    assert not j.errors


def test_potencial_medio_e_stm(j, arq):
    from lqcviw.ui.slabs import SlabDialog
    j.errors.clear()
    j.open(arq("grafeno/potencial.cube.gz"))
    d = SlabDialog(j.w)
    d.show()
    d.has_fermi.setChecked(True)
    d.fermi.setValue(-1.773)
    j.until(lambda: "4,512" in d.head.text())
    d.window_.setValue(3)
    j.until(lambda: len(d.plot.plot.series) == 5)
    d.kind.setCurrentIndex(1)
    j.until(lambda: "negativos" in d.plot.plot.note)
    d.close()
    j.open(arq("grafeno/ldos_fermi.cube.gz"))
    d = SlabDialog(j.w)
    d.show()
    for k, word in ((1, "Relevo"), (2, "Ponta")):
        d.kind.setCurrentIndex(k)
        j.until(lambda: word in d.head.text())
        assert d.plot.plot.heat is not None and len(d.plot.plot.series[0].x) > 20
        d.plot.grab()
    d.close()
    assert not j.errors


def test_selecao_de_copias_do_cristal(j, arq):
    """Átomos repetidos na exibição do cristal voltam ao original; antes, as janelas de cálculo falhavam com um índice inexistente."""
    from lqcviw.ui.calculation import CalculationDialog
    j.errors.clear()
    j.open(arq("cristais/nacl.vasp"))
    v = j.w.active
    v.periodic = {"mode": "cell", "n": (1, 1, 1)}
    v.show_frame(0)
    n, m = len(v.frame.numbers), len(v.viewer.frame.numbers)
    assert m > n
    v.viewer.set_selection([0, m - 1])
    assert v.chosen() == [0, v.viewer.frame.info["imagens"][m - 1]] and v.chosen(True) == []
    for engine, task in (("pyscf", "nics"), ("xtb", "scan"), ("xtb", "opt")):
        d = CalculationDialog(j.w, v, engine, task)
        assert d.scan_ids == ()
        d.close()
    v.viewer.set_selection([0, 1])
    assert v.chosen(True) == [0, 1]
    assert not j.errors


def test_difracao_e_grupo_espacial(j, arq):
    """Grupo espacial e célula primitiva no painel; difratograma, comparação com o medido e moléculas na janela."""
    import numpy as np

    from lqcviw.ui.solids import DiffractionDialog
    j.errors.clear()
    j.open(arq("cristais/nacl.vasp"))
    j.w.show_panel("crystal")
    p = j.w.panels["crystal"]
    p._group()
    assert "Fm-3m, nº 225, cúbico" in p.group.text() and p.sites.rowCount() == 2 and p.sites.isVisible()
    p._site(0)
    assert len(j.w.active.viewer.selection) >= 4
    d = DiffractionDialog(j.w)
    d.show()
    j.until(lambda: "(200)" in d.head.text())
    assert d.table.rowCount() == 9
    s = d.plot.plot.series[1]
    d.set_experiment(np.column_stack([s.x, s.y + 7]))
    j.until(lambda: "1,000" in d.like.text())
    assert len(d.plot.plot.series) == 3
    d.lo.setValue(80)
    d.hi.setValue(60)
    j.until(lambda: d.table.rowCount() == 0)
    assert "vazio" in d.plot.plot.note
    d.close()
    p._standard(True)
    assert len(j.w.active.frame.numbers) == 2
    assert not p.sites.isVisible()               # o resultado era da outra estrutura
    j.open(arq("programas/nwchem/agua.out.gz"))
    d = DiffractionDialog(j.w)
    d.show()
    j.until(lambda: "modos normais" in d.head.text())
    assert d.kind.count() == 3
    for k in range(3):
        d.kind.setCurrentIndex(k)
        j.settle(400)
        assert d.plot.plot.series
    d.close()
    assert not j.errors


def test_interacao_entre_fragmentos_e_eixo_de_energia(j, arq):
    j.errors.clear()
    j.open(arq("programas/psi4/sapt_agua.out"))
    j.w.show_panel("surfaces")
    p = j.w.panels["surfaces"]
    assert not p.new_group.isVisible() and p.dens.currentData() == "pro"
    p._igm()
    j.settle(300)
    assert any(s.group == "igm" for s in j.w.active.viewer.surfaces)
    assert "δg" in j.w.plot.plot.title and len(j.w.plot.plot.series[0].x) > 50
    p.parts.setCurrentIndex(1)
    j.w.active.viewer.set_selection([0, 1, 2])
    p.dg_iso.setValue(0.02)
    p._igm()
    j.settle(300)
    assert [s.level for s in j.w.active.viewer.surfaces] == [0.02]
    j.open(arq("programas/orca/dvb_uvvis_td.out.gz"))
    j.w.show_panel("excited")
    p = j.w.panels["excited"]
    top = []
    for k in range(3):
        p.axis.setCurrentIndex(k)
        j.settle(100)
        q = p.plot()
        top.append((q.series[1].x[q.series[1].y.argmax()], q.series[1].y.max()))
    assert abs(1239.84 / top[0][0] - top[1][0]) < 0.02 and abs(top[1][0] * 8065.54 - top[2][0]) < 160
    assert max(t[1] for t in top) / min(t[1] for t in top) < 1.01
    p.axis.setCurrentIndex(0)
    assert not j.errors


def test_rpe_e_elasticidade_na_janela(j, arq):
    """Acoplamentos calculados e copiados, troca entre solução e pó, ajuste ao medido; matriz elástica e entradas inválidas."""
    import numpy as np

    from lqcviw.ui.epr import EprDialog
    from lqcviw.ui.solids import ElasticDialog
    j.errors.clear()
    j.open(arq("metila_rpe/orbitais.molden"))
    d = EprDialog(j.w)
    d.show()
    j.until(lambda: "4 linhas" in d.head.text())
    assert d.table.rowCount() == 4 and d.nuclei.toPlainText().startswith("3 1H ; −60,7")
    x, y = d.shown
    d.set_experiment(np.column_stack([x * 10 + 0.5, y]))        # em gauss, deslocado
    assert abs(d.data[0, 0] - x[0]) < 0.1 and d.fit_.isEnabled()
    d._fit()
    j.until(lambda: "0,99" in d.head.text() or "1,000" in d.head.text())
    d.set_experiment(None)
    d._use()
    d.state.setCurrentIndex(1)
    j.until(lambda: "8 linhas" in d.head.text())
    assert len(d.nuclei.toPlainText().splitlines()) == 3
    d.spin.setCurrentIndex(1)
    d.d.setValue(0.05)
    j.settle(900)
    assert d.shown is not None
    d.nuclei.setPlainText("isso não é um núcleo")
    j.until(lambda: d.shown is None)
    d.close()
    j.open(arq("cristais/cod_9004141.cif"))
    d = ElasticDialog(j.w)
    d.show()
    d.text.setPlainText("273 176 149 0 0 0\n273 149 0 0 0\n484 0 0 0\n125 0 0\n125 0\n194")
    j.until(lambda: "estável" in d.head.text())
    assert "Debye" in d.table.item(d.table.rowCount() - 1, 0).text()
    for k in range(4):
        d.what.setCurrentIndex(k)
        j.settle(300)
        assert len(d.plot.plot.series) == (6 if k in (1, 2) else 3)
    d.text.setPlainText("1 2 x")
    j.settle(300)
    assert not d.head.text()
    d.close()
    j.close_all()
    assert not j.errors, j.report()


def test_sela_identificada_na_janela(j, arq):
    """Aviso, marca na árvore, resumo e modo imaginário já selecionado."""
    v, = _so(j, arq("hcn_hnc/ts/resultado.lqcres"))
    assert any("Estado de transição: 1148,3i" in n[2] for n in j.notes if n[1] == "aviso")
    assert "‡" in " ".join(j.w.tree.topLevelItem(k).text(0) for k in range(j.w.tree.topLevelItemCount()))
    j.w.show_panel("vibrations")
    j.settle(50)
    assert v.mode_index == 0
    n = len(j.w.views())
    p = j.w.panels["vibrations"]
    j.do("deslocadas", next(b for b in p.findChildren(type(j.w.pin)) if b.text() == "Abrir geometrias deslocadas").click)
    assert len(j.w.views()) == n + 1 and len(j.w.active.frames) == 2
    j.close_all()
    assert not j.errors, j.report()


def test_setas_acompanham_os_atomos(j, arq):
    import numpy as np
    v, = _so(j, arq("programas/orca/dvb_ir.out.gz"))
    j.w.show_panel("vibrations")
    j.w.panels["vibrations"].picked(41)
    v.vibration.stop()
    seen = []
    for phase in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
        v.pose(phase)
        (start, vec, _, _), = v.viewer.arrows
        near = np.linalg.norm(start[:, None] - v.viewer.frame.coords, axis=2).min(1)
        assert (near < 0.6).all()                           # cada seta nasce na superfície de um átomo
        seen.append((start.copy(), v.viewer.frame.coords.copy()))
    assert np.abs(seen[1][0] - seen[3][0]).max() > 0.1      # e se desloca com ele
    d = seen[1][0] - seen[3][0]
    x = seen[1][1] - seen[3][1]
    assert np.allclose(np.sort(np.linalg.norm(d, axis=1))[-1], np.linalg.norm(x, axis=1).max(), atol=1e-6)
    j.close_all()
    assert not j.errors, j.report()


def test_desligar_as_setas(j, arq, busca):
    """Um só ajuste esconde as setas de vibrações e selas em todos os documentos, sem parar a animação, e fica guardado."""
    from PySide6.QtWidgets import QToolBar

    from lqcviw.ui.main import MainWindow
    w = j.w
    vib = _so(j, arq("programas/orca/dvb_ir.out.gz"))[0]
    p = w.panels["vibrations"]
    w.show_panel("vibrations")
    p.picked(41)
    assert len(vib.viewer.arrows) == 1 and vib.vibration.isActive() and w.a_arrows.isChecked() and p.arrows.currentData() == "mode"

    def green():
        """Pontos da cor das setas na imagem exportada."""
        img = vib.viewer.image(600, 450, annotations=False)      # sem os eixos, que têm um verde
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), -1, 4)[..., :3].astype(int)
        return int(((a[..., 1] > a[..., 0] + 40) & (a[..., 1] > a[..., 2] + 25)).sum())

    assert green() > 100
    try:
        w.a_arrows.trigger()
        assert not vib.viewer.arrows and vib.vibration.isActive() and vib.mode_index == 41 and p.arrows.currentData() == "off"
        j.settle(120)
        assert not vib.viewer.arrows and green() == 0       # a animação segue sem elas, e a imagem exportada também
        p.picked(40)
        assert not vib.viewer.arrows and vib.mode_index == 40
        j.open(busca["adts"])
        sela = w.active
        n = w.panels["network"]
        n._point("TS0")
        assert sela.index == busca["r"].top and not sela.viewer.arrows and not n.arrows.isChecked()
        n.arrows.click()                                    # religar por outro caminho vale para todos
        assert len(sela.viewer.arrows) == 1 and w.a_arrows.isChecked() and p.arrows.currentData() == "mode"
        w.activate(vib)
        w.show_panel("vibrations")
        p.picked(41)
        p.arrows.setCurrentIndex(p.arrows.findData("speed"))
        button = w.findChild(QToolBar, "principal").widgetForAction(w.a_arrows)
        p.arrows.setCurrentIndex(p.arrows.findData("off"))
        assert not button.isChecked() and not vib.viewer.arrows
        p.arrows.setCurrentIndex(p.arrows.findData("speed"))
        assert button.isChecked() and len(vib.viewer.arrows) == 1
        vib.vibration.stop()
        vib.pose(np.pi)
        back = vib.viewer.arrows[0][1].copy()
        vib.pose(0.0)
        assert np.allclose(back, -vib.viewer.arrows[0][1])  # acompanha o vaivém
        w.a_arrows.trigger()
        w.a_arrows.trigger()
        assert p.arrows.currentData() == "speed"            # religar volta ao último tipo escolhido
        w.a_arrows.trigger()
        other = MainWindow(settings=w.settings)
        assert not other.a_arrows.isChecked() and other.panels["vibrations"].arrows.currentData() == "off"
        other.deleteLater()
    finally:
        w.set_arrows("mode")
    j.close_all()
    assert not j.errors, j.report()


@pytest.mark.parametrize("nome", ["programas/gaussian/dvb_ir.log.gz", "programas/orca/dvb_ir.out.gz", "etilenoglicol_xtb/calc.out", "hcn_hnc/ts/resultado.lqcres",
                                  *(f"{p}" for p in ("ADF/basicADF2013.01/dvb_ir.adfout", "DALTON/basicDALTON-2015/dvb_ir.out", "FChk/basicQChem5.4/water_ir.fchk", "GAMESS/basicGAMESS-US2018/nh3_ts_ir.out",
                                                     "Jaguar/basicJaguar8.3/dvb_ir.out", "Molcas/basicOpenMolcas18.0/dvb_ir.out", "Molpro/basicMolpro2018/dvb_ir.out", "NWChem/basicNWChem7.0/dvb_ir.out",
                                                     "Psi4/basicPsi4-1.7/dvb_ir_rhf.out", "QChem/basicQChem5.4/dvb_ir.out"))])
def test_setas_de_qualquer_programa(j, arq, nome):
    """O botão da barra e a aba Exibição desligam as setas em arquivos de qualquer programa, não só nos do ADTS."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolBar
    w = j.w
    v = _so(j, arq(nome))[0]
    w.show_panel("vibrations")
    if v.mode_index is None:
        w.panels["vibrations"].picked(len(v.calc.modes.vectors) - 1)
    b, shown = w.findChild(QToolBar, "principal").widgetForAction(w.a_arrows), w.display.arrows
    assert b.isVisible() and b.text() == "Setas" and len(v.viewer.arrows) == 1
    try:
        QTest.mouseClick(b, Qt.LeftButton)
        assert not v.viewer.arrows and shown.currentData() == "off" and v.vibration.isActive()
        w.panels["vibrations"].picked(0)
        w.show_panel("summary")
        w.show_panel("vibrations")
        assert not v.viewer.arrows                          # outro modo ou outro painel não as traz de volta
        shown.setCurrentIndex(shown.findData("mode"))
        w.panels["vibrations"].picked(0)
        assert len(v.viewer.arrows) == 1 and b.isChecked()
    finally:
        w.set_arrows("mode")
    j.close_all()
    assert not j.errors, j.report()


def test_esquemas_na_janela(j, arq, tmp_path):
    import numpy as np

    from lqcviw.render.scene import PRESETS, scheme
    from lqcviw.ui import dialogs
    w, v = j.w, _so(j, arq("moleculas/aspirina.xyz"))[0].viewer

    def pixels(img):
        img = img.convertToFormat(img.Format.Format_RGBA8888)
        return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)[..., :3].astype(int)
    thumbs = [pixels(t) for t in v.thumbnails([scheme(n) for n in PRESETS], 160, 120)]
    assert len(thumbs) == len(PRESETS) and v.style_.representation == "ballstick"
    for n, t in zip(PRESETS, thumbs):
        assert np.abs(t - t[0, 0]).max() > 60, n            # algo foi desenhado
    v.style_.show_axes = False
    w.bar.setCurrentIndex(2)
    for n in PRESETS:
        w.apply_scheme(n)
        assert not v.style_.show_axes and w.side["display"].preset.currentData() == n
    w.save_scheme("Do laboratório")
    assert "Do laboratório" in w.user_schemes() and any(a.menu() and a.text() == "Meus esquemas" for a in w.schemes.actions())
    w.apply_scheme("LQC padrão")
    w.apply_scheme("Do laboratório")
    assert v.style_.representation == scheme(list(PRESETS)[-1]).representation
    w.delete_scheme("Do laboratório")
    assert not w.user_schemes()
    # Fórmula em SVG e PDF vetoriais; recusa quando há parte 3D.
    w.apply_scheme("2D 3 (esquelética)")
    for ext in ("svg", "pdf"):
        v.vector(tmp_path / f"f.{ext}", 1200, 900, 300)
        assert (tmp_path / f"f.{ext}").stat().st_size > 1500
    assert b"<path" in (tmp_path / "f.svg").read_bytes() and b"<image" not in (tmp_path / "f.svg").read_bytes()
    w.apply_scheme("LQC padrão")
    with pytest.raises(ValueError):
        v.vector(tmp_path / "x.svg", 100, 100, 300)
    d = dialogs.SchemeDialog(w, w.active)
    d.cards["Bastões"].click()
    assert v.style_.representation == "stick" and d.cards["Bastões"].isChecked() and not d.cards["LQC padrão"].isChecked()
    d.close()
    j.close_all()
    assert not j.errors, j.report()


def test_camera_copiada_e_propriedades(j, arq):
    import numpy as np

    from lqcviw.ui import dialogs
    a, b = _so(j, arq("moleculas/cafeina.xyz"), arq("moleculas/aspirina.xyz"))
    a.viewer.camera.rotate([1, 2, 0], 0.7)
    j.w.copy_camera()
    j.w.activate(b)
    j.w.paste_camera()
    assert np.allclose(a.viewer.camera.matrix, b.viewer.camera.matrix) and a.viewer.camera.scale == b.viewer.camera.scale
    before = b.viewer.camera.project(b.frame.coords[[0]], 800, 600)
    b.viewer.camera.ortho = True
    before = b.viewer.camera.project(b.frame.coords, 800, 600)
    b.viewer.pivot([0, 1])
    assert np.allclose(before[:, :2], b.viewer.camera.project(b.frame.coords, 800, 600)[:, :2], atol=1e-6)      # a imagem não salta
    b.viewer.bond_lengths = True
    assert len(b.viewer._lengths()) == len([q for q in b.viewer.bonds if q.kind != "contact"])
    d = dialogs.MoleculeDialog(j.w, b)
    rows = {d.table.item(r, 0).text(): d.table.item(r, 1).text() for r in range(d.table.rowCount())}
    assert rows["Grupo pontual"] == "C1" and rows["Tipo de rotor"] == "pião assimétrico"
    d._isotopes()
    assert j.w.plot.plot.title == "Padrão isotópico"
    j.close_all()
    assert not j.errors, j.report()


def test_abrir_pasta_tabela_e_binario(j, arq, tmp_path, monkeypatch):
    """Pasta solta na janela, tabela de números, binário do ORCA convertido com confirmação, grade importada e função de onda gravada."""
    import shutil
    import sys

    from PySide6.QtWidgets import QMessageBox

    from lqcviw.io import convert
    from lqcviw.ui import dialogs, opening
    shutil.copy(arq("moleculas/cafeina.xyz"), tmp_path / "a.xyz")
    (tmp_path / "sub").mkdir()
    shutil.copy(arq("formaldeido_b3lyp/resultado.lqcres"), tmp_path / "sub" / "b.lqcres")
    (tmp_path / "notas.txt").write_text("nada de química aqui")
    find = lambda kind: [q for q in j.app.topLevelWidgets() if isinstance(q, kind) and q.isVisible()]
    j.w.open_paths([tmp_path])
    j.settle(120)
    d, = find(opening.FolderDialog)
    assert sorted(p.name for p, *_ in d.files) == ["a.xyz", "b.lqcres"] and d.table.rowCount() == 2
    d.find.setText("sub")
    assert d.table.rowCount() == 1
    d._results()
    j.settle(120)
    r, = find(dialogs.ResultsDialog)
    assert len(r.rows) == 1
    r.close()
    j.w.open_folder(tmp_path)
    j.settle(120)
    d, = find(opening.FolderDialog)
    d._open([0, 1])
    j.settle(120)
    assert len(j.w.views()) == 2
    (tmp_path / "rmsd.dat").write_text("".join(f"{i} {i * i}\n" for i in range(20)))
    j.w.open_paths([tmp_path / "rmsd.dat"])
    j.settle(120)
    d, = find(dialogs.DataPlotDialog)
    d.kind.setCurrentIndex(1)
    d.sy.setValue(2)
    assert d.plot.plot.series[0].y[3] == 18
    (tmp_path / "log.lammps").write_text("LAMMPS (2 Aug 2023)\nStep Temp PotEng\n0 300 -5\n10 310 -6\n20 305 -7\nLoop time of 1\n")
    d.load(tmp_path / "log.lammps")
    assert d.sheet.count() == 2 and [q.name for q in d.plot.plot.series] == ["Temp", "PotEng"]
    d.fit.setCurrentIndex(1)
    assert "R²" in d.out.text()
    d.load(tmp_path / "nada.dat")
    assert d.sheet.count() == 2          # arquivo inexistente: mensagem, sem falha
    d.close()
    mol = arq("formaldeido_b3lyp/orbitais.molden")
    nt = sys.platform == "win32"
    tool = tmp_path / ("orca_2mkl.bat" if nt else "orca_2mkl")
    tool.write_text(f'@copy /y "{mol}" "%~1.molden.input" > nul\r\n' if nt else f'#!/bin/sh\ncp "{mol}" "$1.molden.input"\n')
    tool.chmod(0o755)
    (tmp_path / "mol.gbw").write_bytes(b"\1\0" * 50)
    monkeypatch.setattr(convert, "tool_for", lambda s: str(tool))
    answers = []

    def answer(m):
        answers.append(m.text())
        b = next(b for b in m.buttons() if (m.buttonRole(b) == QMessageBox.AcceptRole) == (len(answers) > 1))
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _: b)
    monkeypatch.setattr(QMessageBox, "exec", answer)
    n = len(j.w.views())
    j.w.open_paths([tmp_path / "mol.gbw"])
    j.settle(120)
    assert len(j.w.views()) == n        # recusado: nada roda
    j.w.open_paths([tmp_path / "mol.gbw"])
    j.settle(120)
    v = j.w.active
    assert len(answers) == 2 and v.doc.name.endswith("mol.gbw") and v.calc.wavefunction is not None
    for name in ("f.wfx", "f.molden"):
        monkeypatch.setattr(j.w, "save_name", lambda *a, name=name: str(tmp_path / name))
        j.w.export_wavefunction()
        j.settle(120)
        assert (tmp_path / name).stat().st_size > 1000
    monkeypatch.undo()
    j.close_all()
    assert not j.errors, j.report()


def test_erro_ao_desenhar_nao_derruba(j, monkeypatch):
    """Uma exceção durante o desenho é registrada e a janela continua viva."""
    from lqcviw.ui.plot import Plot, PlotWidget, Series
    j.errors.clear()
    p = PlotWidget()
    p.set_plot(Plot("t", ["não é texto"], "y", [Series([0, 1], [0, 1])]))
    p.show()
    j.wait(200)
    assert p.isVisible()
    p.set_plot(Plot("t", "x", "y", [Series([0, 1], [0, 1])]))
    j.wait(100)
    assert p._area is not None
    p.close()
    j.errors.clear()


def test_trajetoria_pede_a_estrutura(j, tmp_path):
    ase = pytest.importorskip("ase.io")
    chemfiles = pytest.importorskip("chemfiles")
    from ase.build import molecule
    m = molecule("CH3CH2OH")
    ase.write(tmp_path / "sistema.xyz", m)
    with chemfiles.Trajectory(str(tmp_path / "corrida.xtc"), "w") as t:
        for k in range(3):
            f = chemfiles.Frame()
            f.resize(len(m))
            f.positions[:] = m.positions + 0.1 * k
            t.write(f)
    v, = _so(j, tmp_path / "corrida.xtc")
    assert len(v.frames) == 3 and v.frame.numbers.tolist() == m.numbers.tolist()
    j.close_all()
    assert not j.errors, j.report()


def test_trajetoria_do_lammps_pergunta_os_elementos(j, tmp_path, monkeypatch):
    """O dump padrão só traz o número do tipo. A escolha vale também para a próxima abertura do mesmo arquivo."""
    from PySide6.QtWidgets import QDialog

    from lqcviw.ui import opening
    p, x = tmp_path / "corrida.lammpstrj", [(0, 0, 0), (1.4, 1.4, 1.4)]
    p.write_text("".join(f"ITEM: TIMESTEP\n{k}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n" + "0 5.65\n" * 3 + "ITEM: ATOMS id type x y z\n"
                         + "".join(f"{i + 1} {i + 1} {a} {b} {c}\n" for i, (a, b, c) in enumerate(x)) for k in range(3)))
    asked = []

    def fill(d):
        asked.append(d.ok.isEnabled())
        for e, s in zip(d.fields.values(), ("ga", "As")):
            e.setText(s)
        asked.append(d.ok.isEnabled())
        return QDialog.Accepted
    monkeypatch.setattr(QDialog, "exec", fill)
    v, = _so(j, p)
    assert asked == [False, True] and v.frame.symbols == ["Ga", "As"] and len(v.frames) == 3
    j.close_all()
    monkeypatch.setattr(opening, "ask_elements", lambda *a: pytest.fail("perguntou de novo"))
    v, = _so(j, p)
    assert v.frame.symbols == ["Ga", "As"]
    j.close_all()
    assert not j.errors, j.report()


def test_todos_os_menus(j, arq):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QDialog
    j.errors.clear()
    j.open(arq("etilenoglicol_xtb/calc.out"), arq("butano_diedro_xtb/calc.out"))
    j.do("editar", j.w.edit_structure)
    j.w.active.viewer.set_selection([0, 1, 2])
    j.settle()
    seen = 0
    for top in [a.text() for a in j.w.menuBar().actions()]:
        m = next(a.menu() for a in j.w.menuBar().actions() if a.text() == top)
        for path in [q for q, _ in _all(m)]:
            a = dict(_all(m)).get(path)         # reencontrado a cada passo: 'Abrir recente' é refeito durante o uso
            if a is None or not a.isEnabled() or a.isSeparator() or path[-1] in ("Sair", "Fechar documento", "Recarregar"):
                continue
            seen += 1
            assert isinstance(a, QAction)
            back = a.isCheckable() and a.actionGroup() is None
            j.do(f"{top} > {' > '.join(path)}", a.trigger)
            if back:
                j.do(f"{top} > {path[-1]} (volta)", a.trigger)
            if j.w.active is not None and len(j.w.active.viewer.selection) == 0:
                j.w.active.viewer.set_selection([0, 1, 2])
            for d in [q for q in j.app.topLevelWidgets() if q is not j.w and q.isVisible() and isinstance(q, QDialog)]:
                j.dialog(d)
    assert seen > 70
    assert not j.errors, j.report()
    assert {"ImageDialog", "AnimationDialog", "CompareDialog", "ReactionDialog", "KineticsDialog", "DiagnosticsDialog", "CalculationDialog"} <= set(j.dialogs), set(j.dialogs)
    made = {p.suffix for p in j.saved if p.exists() and p.stat().st_size}
    assert {".png", ".mp4", ".xyz", ".lqcproj"} <= made, sorted(p.name for p in j.saved)
    j.close_all()


def _all(m, path=()):
    for a in m.actions():
        if a.menu():
            yield from _all(a.menu(), (*path, a.text()))
        elif not a.isSeparator():
            yield (*path, a.text()), a


def test_menus_cabem_na_tela(j):
    """Todo painel está no menu Análise, e nenhum menu passa de 30 itens."""
    from lqcviw.ui import main
    assert sorted(k for _, q in main.PANEL_SETS for k in q) == sorted(k.key for k in main.CONTEXT)

    def walk(m):
        assert len(m.actions()) <= 30, m.title()
        for a in m.actions():
            if a.menu():
                walk(a.menu())
    for a in j.w.menuBar().actions():
        if "Visualizador" not in a.text():
            walk(a.menu())


def test_paineis_cabem_na_largura(j):
    """Nenhum painel exige mais largura que a mínima da lateral (não há barra horizontal)."""
    w = j.w
    room = w.dock_side.widget().minimumWidth() - 14
    wide = {k: p.minimumSizeHint().width() for k, p in {**w.panels, **w.side}.items() if p.minimumSizeHint().width() > room}
    assert not wide, wide


def test_catalogo_de_idioma(j, monkeypatch):
    """Textos dos menus, botões e rótulos passam pelo catálogo; sem tradução, fica o português."""
    from lqcviw.ui import i18n
    from lqcviw.ui import widgets as W
    monkeypatch.setitem(i18n._CATALOG, "Calcular", "Compute")
    assert W.button("Calcular").text() == "Compute" and W.label("Outro").text() == "Outro"
    assert j.w._act(None, "Calcular", lambda: None).text() == "Compute"


def test_recuperacao_apos_queda(tmp_path):
    """Processo morto com SIGKILL: na volta, o arquivo e a edição não salva reaparecem."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = {**os.environ, "XDG_DATA_HOME": str(tmp_path / "d"), "XDG_CONFIG_HOME": str(tmp_path / "c")}
    run = lambda m: subprocess.run([sys.executable, str(Path(__file__).with_name("queda.py")), m], env=env, capture_output=True, text=True, timeout=60)  # noqa: E731
    assert run("cair").returncode == (15 if os.name == "nt" else -9)
    p = run("voltar")
    assert "reaberto 1" in p.stdout and "('cafeina (editado)', 23)" in p.stdout and "('cafeina.mol', 24)" in p.stdout, p.stdout + p.stderr[-800:]


def test_varios_modelos_ao_mesmo_tempo(j, arq):
    """Cada aba tem o próprio contexto OpenGL. No Wayland, só o primeiro funcionava até a 1.0.0b3."""
    import numpy as np
    j.errors.clear()
    j.open(arq("moleculas/cafeina.xyz"))
    j.open(arq("moleculas/aspirina.xyz"))
    j.w.new_structure()
    j.w.activate(j.w.views()[0])
    j.w.edit_structure()
    j.settle(100)
    for v in j.w.views():
        j.w.activate(v)
        j.settle(60)
        assert v.viewer.renderer is not None and v.viewer.context().isValid()
        if len(v.frame.numbers):
            q = v.viewer.image(200, 150).convertToFormat(QImage.Format_RGB888)
            assert len(np.unique(np.frombuffer(q.constBits(), "u1"))) > 20      # desenhou algo
    # Fechar o primeiro não derruba os demais.
    first, second = j.w.views()[0], j.w.views()[1]
    j.w.close_view(first)
    j.settle(60)
    j.w.activate(second)
    assert second.viewer.image(200, 150).width() == 200
    j.close_all()
    assert not j.errors, j.report()


def test_correlacao_na_janela(j, tmp_path):
    """CASSCF e estabilidade executados de fato; o painel mostra naturais e a sequência de energias."""
    pytest.importorskip("pyscf")
    from lqcviw.core.model import Frame
    from lqcviw.engines import programs
    from lqcviw.engines.base import Job
    r = programs.prepare(Job("pyscf", "sp", "CASSCF", "sto-3g", cores=1, options={"electrons": 2, "orbitals": 2, "nevpt2": True}), Frame([1, 1], [[0, 0, 0], [0, 0, 1.6]]), tmp_path).start().wait(200)
    assert r.state == "concluído", r.message
    j.errors.clear()
    j.open(r.outputs[0])
    j.w.show_panel("correlation")
    p = j.w.panels["correlation"]
    assert p.isVisible() and j.w.active.calc.correlation
    j.exercise(p, "correlação")
    j.close_all()
    assert not j.errors, j.report()


def test_potencial_e_diferenca_na_janela(j, arq):
    """Cargas ajustadas ao potencial, extremos na superfície e diferença de densidade entre dois arquivos."""
    from PySide6.QtCore import Qt
    j.errors.clear()
    j.open(arq("formaldeido_cation/vertical/resultado.lqcres"))
    j.open(arq("formaldeido_b3lyp/resultado.lqcres"))
    v, p = j.w.active, j.w.panels
    j.w.show_panel("charges")
    p["charges"].esp_go.click()
    j.settle(300)
    q = next(c.value for n, c in v.calc.charges.items() if "CHELPG" in n)
    assert abs(q.sum()) < 1e-3 and q[0] < -0.2 < 0.2 < q[1]          # O negativo, C positivo
    j.w.show_panel("surfaces")
    p["surfaces"]._extrema()
    j.settle(300)
    assert "PotentialDialog" in {type(d).__name__ for d in j.app.topLevelWidgets()} | set(j.dialogs)
    p["surfaces"]._difference()
    from lqcviw.ui.theory import DifferenceDialog
    d = DifferenceDialog(j.w, v)
    assert d.list.count() == 1
    d.list.item(0).setCheckState(Qt.Checked)
    d._go()
    j.settle(500)
    assert sum("Diferença" in s.name for s in v.viewer.surfaces) == 2
    j.close_all()
    assert not j.errors, j.report()


def test_niveis_e_bandas_na_janela(j, arq):
    """Bandas vibrônicas, níveis de varreduras e calculadora com os números conferidos."""
    from lqcviw.ui import theory
    j.errors.clear()
    j.open(arq("formaldeido_cation/relaxado/resultado.lqcres"), arq("formaldeido_b3lyp/resultado.lqcres"), arq("butano_diedro_xtb/calc.out"), arq("hf_varredura/resultado.lqcres"))
    d = theory.VibronicDialog(j.w)
    d.show()
    j.until(lambda: "ponto zero" in d.head.text())             # frequências dos dois estados
    d.both.setChecked(False)
    assert "ponto zero" not in d.head.text() and "λ" in d.head.text()
    d.both.setChecked(True)
    j.until(lambda: "ponto zero" in d.head.text())
    j.dialog(d)
    d = theory.LevelsDialog(j.w)
    d.show()
    assert len(d.items) == 2
    heads = []
    for k in (0, 1):
        d.pick.setCurrentIndex(k)
        j.settle(20)
        heads.append(d.head.text())
    assert sum("Barreira" in h for h in heads) == 1 and sum("0→1" in h for h in heads) == 1, heads
    j.dialog(d)
    j.dialog(theory.CalculatorDialog(j.w))
    j.close_all()
    assert not j.errors, j.report()


def test_material_suplementar_e_microcinetica(j, arq, tmp_path):
    from lqcviw.ui.studies import MicrokineticsDialog, SupportingDialog
    j.errors.clear()
    j.open(arq("formaldeido_b3lyp/resultado.lqcres"), arq("etilenoglicol_xtb/calc.out"))
    d = SupportingDialog(j.w)
    d.show()
    for ext, head in (("odt", b"PK"), ("pdf", b"%PDF"), ("html", b"<")):
        d.write(tmp_path / f"si.{ext}")
        assert (tmp_path / f"si.{ext}").read_bytes().lstrip().startswith(head)
    j.dialog(d)
    j.dialog(MicrokineticsDialog(j.w))
    j.close_all()
    assert not j.errors, j.report()


def test_arte_abre_o_exemplo(j):
    j.errors.clear()
    j.close_all()
    assert j.w.banner.isVisible() and not j.w.banner.grab().isNull()
    j.w.banner.clicked.emit()
    j.settle(200)
    assert j.w.active.doc.path.parent.name == "diels_alder"
    j.close_all()
    assert not j.errors, j.report()


def test_espectro_comparado_com_o_experimento(j, arq):
    """Curva feita do próprio cálculo, com sinal trocado e deslocada: o ajuste recupera o deslocamento e aponta o enantiômero."""
    import numpy as np

    from lqcviw.core.units import EV_CM
    from lqcviw.science import spectra
    from lqcviw.ui.dialogs import SpectraDialog
    j.errors.clear()
    j.open(arq("programas/orca/dvb_uvvis_td.out.gz"), arq("programas/orca/dvb_ir.out.gz"))
    d = SpectraDialog(j.w)
    d.show()
    x = np.linspace(180, 420, 600)
    t = next(c.transitions for v in j.w.views() for c in v.doc.calculations if c.transitions is not None)
    t.rot = np.linspace(20, -30, len(t.energies))           # a molécula é centrossimétrica: forças rotatórias só para o teste
    d.kind.setCurrentIndex(d.kind.findData("ecd"))
    d._list()
    s = spectra.ecd(t)
    s.x = s.x - 0.2 * EV_CM
    d.set_experiment(np.column_stack([x, -7 * spectra.curve(s, x, 0.33 * EV_CM)]))
    d._fit()
    assert abs(d.move.value() + 0.2) < 0.01 and "enantiômero da estrutura" in d.enant.text()
    d.kind.setCurrentIndex(d.kind.findData("ir"))
    assert d.data is None
    s = spectra.ir(next(c.modes for v in j.w.views() for c in v.doc.calculations if c.modes is not None), 0.965)
    x = np.linspace(500, 3500, 2000)
    y = spectra.curve(s, x, 12)
    d.set_experiment(np.column_stack([x, 100 * 10 ** (-y / y.max())]))          # transmitância em %
    d._fit()
    assert abs(d.scale.value() - 0.965) < 0.0015 and float(d.table.item(0, 2).text().replace(",", ".")) > 0.98
    j.dialog(d)
    j.close_all()
    assert not j.errors, j.report()


def test_simetria_na_janela(j, arq):
    from lqcviw.ui.dialogs import SymmetryDialog
    j.errors.clear()
    j.open(arq("formaldeido_b3lyp/resultado.lqcres"))
    j.w.show_panel("vibrations")
    assert set(j.w.active.calc.modes.symmetry) == {"A1", "B1", "B2"}
    j.w.show_panel("orbitals")
    o = j.w.active.calc.orbitals
    assert o.sym_alpha[o.homo()] == "B2" and o.sym_alpha[o.homo() + 1] == "B1"          # n → π*
    d = SymmetryDialog(j.w, j.w.active)
    assert "C2v" in d.head.text() and "3A1 + B1 + 2B2" in d.note.text()
    j.dialog(d)
    j.close_all()
    assert not j.errors, j.report()


def test_rmn_contra_o_experimento(j, arq):
    from lqcviw.ui.nmr import ShiftDialog
    j.errors.clear()
    j.open(arq("programas/orca/dvb_rmn.out.gz"))
    d = ShiftDialog(j.w)
    d.show()
    d.fill_.click()
    assert not d.result                 # a lista traz só os átomos: nenhum valor calculado passa por medido
    t = d.exp.toPlainText()
    d.exp.setPlainText(t.replace(";      # calculado:", ";"))
    assert d.result and d.result[0][1][6][2].mae < 0.01
    d.exp.setPlainText("C1 ; 1\nC1 ; 2")
    assert not d.result
    j.dialog(d)
    j.close_all()
    assert not j.errors, j.report()


def test_lote_de_calculos(j, arq, tmp_path):
    """Todas as geometrias de um documento em fila, uma de cada vez, com tabela ao final e cancelamento do que falta."""
    import csv
    from lqcviw.ui.calculation import CalculationDialog
    j.errors.clear()
    (tmp_path / "h2o.xyz").write_text("".join(f"3\n\nO 0 0 0\nH {x} 0 0\nH -0.24 0.93 0\n" for x in (0.90, 0.96, 1.05)))
    j.open(tmp_path / "h2o.xyz")
    d = CalculationDialog(j.w, j.w.active, "xtb", "sp")
    d.folder.setText(str(tmp_path / "calc"))
    d.scope.setCurrentIndex(d.scope.findData("frames"))
    tasks = d.batch()
    assert [t[0].title[-2:] for t in tasks] == ["_1", "_2", "_3"]
    d._run()
    p = j.w.jobs
    own = p.items[-3:]
    seen = 0
    for _ in range(600):
        seen = max(seen, sum(i.runner.status.state == "executando" for i in own))
        if all(i.runner.status.finished for i in own):
            break
        j.wait(50)
    j.wait(600)
    assert seen == 1 and [i.runner.status.state for i in own] == ["concluído"] * 3
    rows = [r for r in csv.DictReader(p.csv().splitlines()) if r["lote"] == str(own[0].batch)]
    e = [float(r["energia_eh"]) for r in rows]
    assert len(e) == 3 and min(e) == e[1]
    before = len(j.w.views())
    p.table.choose(len(p.items) - 1)
    p.all.click()
    j.wait(1500)
    assert len(j.w.views()) == before + 3
    assert p.launch_batch(tasks, str(tmp_path / "outro"))
    for i in p.items[-3:]:
        p._drop(i)
    j.wait(1500)
    assert not p.running() and {i.runner.status.state for i in p.items[-3:]} <= {"cancelado", "concluído"}
    j.close_all()
    assert not j.errors, j.report()


def test_cena_volta_com_o_projeto(j, arq, tmp_path):
    """Medidas, câmera, aparência, cálculo, geometria e correções de ligação voltam, mesmo com a pasta movida."""
    import shutil
    j.errors.clear()
    a = tmp_path / "a"
    a.mkdir()
    shutil.copy(arq("formaldeido_b3lyp/resultado.lqcres"), a / "r.lqcres")
    j.open(a / "r.lqcres")
    w, v = j.w, j.w.active
    v.viewer.add_measure((0, 1))
    v.viewer.add_measure((2, 0, 1))
    v.viewer.measure_options[(0, 1)] = {"color": "#ff0000"}
    v.viewer.style_.representation = "stick"
    v.viewer.overrides.colors[1] = (1.0, 0.0, 0.0)
    v.viewer.camera.scale = 3.21
    v.correct_bond(0, 1, 1)
    old = v.scene()
    w.project.add(v.doc)
    w.project.path = a / "p.lqcproj"
    assert w.project_save()
    state = w.state()
    j.close_all()
    a.rename(tmp_path / "b")
    w._project_load(tmp_path / "b" / "p.lqcproj")
    j.wait(1500)
    assert w.active.doc.path == tmp_path / "b" / "r.lqcres"
    assert w.active.scene() == old
    j.close_all()
    w.project.view = {}
    state["files"] = [str(tmp_path / "b" / "r.lqcres")]
    state["scenes"] = {state["files"][0]: next(iter(state["scenes"].values()))}
    w.restore(state)
    j.wait(1500)
    assert w.active.scene() == old
    from lqcviw.project.store import Project
    w.project = Project()
    w._pdirty = False
    j.close_all()
    assert not j.errors, j.report()


def test_fechar_documentos_devolve_a_memoria(j, arq):
    """Os contextos do Qt compartilham objetos: sem liberação explícita, cada visor fechado deixava as suas texturas na placa."""
    from pathlib import Path
    f = Path("/proc/self/statm")
    if not f.exists():
        pytest.skip("exige /proc")
    rss = lambda: int(f.read_text().split()[1]) * 4096 / 1e6

    def cycle():
        j.open(arq("formaldeido_b3lyp/resultado.lqcres"))
        v = j.w.active.viewer
        assert v.renderer.targets
        j.close_all()
        assert v.renderer is None
    for _ in range(4):
        cycle()
    a = rss()
    for _ in range(8):
        cycle()
    assert rss() - a < 60
    j.open(arq("formaldeido_b3lyp/resultado.lqcres"))
    first = j.w.active.viewer
    j.open(arq("moleculas/cafeina.xyz") if arq("moleculas/cafeina.xyz").exists() else arq("hcn_hnc/hcn/resultado.lqcres"))
    assert not first.renderer.targets           # a aba de trás não ocupa a placa
    j.w.activate(j.w.views()[0])
    j.wait(200)
    assert first.renderer.targets
    j.close_all()


# Caminhos do ADTS ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def busca(abrir, tmp_path_factory):
    """Uma busca do ADTS escrita a partir do IRC HCN → HNC dos exemplos: rota de dois passos e uma sela sem conexão."""
    import adts_sintetico as s
    d = tmp_path_factory.mktemp("adts")
    r = s.reaction(abrir("hcn_hnc/irc/resultado.lqcres"))
    return {"adts": s.adts(d / "busca.adts", r, modes=True), "pagina": s.page(d / "busca_caminhos.html", r), "out": s.out(d / "relatorio.out", r), "xyz": s.trajectory(d / "outra_rota1_trj.xyz", r), "r": r}


@pytest.mark.parametrize("kind", ["adts", "pagina", "out", "xyz"])
def test_paineis_da_busca_do_adts(j, busca, kind):
    j.close_all()
    j.errors.clear()
    j.open(busca[kind])
    assert j.w.views(), j.notes[-3:]
    for b in j.w.chart.title.modes.buttons():
        b.click()
        j.settle(30)
    j.panels()
    j.close_all()
    assert not j.errors, j.report()


def test_molecula_grafico_e_mapa_no_mesmo_ponto(j, busca):
    v = _so(j, busca["adts"])[0]
    w, p, r = j.w, j.w.panels["network"], busca["r"]
    n = len(r.e)
    assert v.panel == "network" and len(v.frames) == 2 * n - 1 and w.dock_plot.isVisible()
    assert [s.name for s in w.plot.plot.series] == ["Rota 1"] and w.plot.plot.series[0].marks[r.top].startswith("TS0 ")
    v.go(r.top)                                     # navegador → gráfico, mapa, tabelas
    assert w.plot.selected == w.map.selected == (0, r.top)
    assert p.table.selected() == ["TS0"] and p.steps.selected() == [(0, r.top)] and "sela que liga R e I1" in p.info.text()
    w._picked((0, 2 * n - 2))                       # clique no gráfico ou no mapa → molécula
    assert v.index == 2 * n - 2 and p.table.selected() == ["M2"]
    p._point("L0")                                  # sela fora de qualquer caminho: só a geometria dela
    assert v.frame is v.calc.network.candidates[0].frame and w.plot.selected is None and "sem conexão certificada (candidato)" in p.info.text()
    p._point("TS1")
    assert v.index == 2 * n - 2 - r.top and w.map.selected == (0, v.index)
    p.quantity.setCurrentIndex(p.quantity.findData("G"))
    assert w.plot.plot.title == "Energia livre de Gibbs a 298,15 K" and w.plot.plot.series[0].kind == "levels"
    p.quantity.setCurrentIndex(0)
    p.open.click()                                  # resultados da sela, e de volta pela árvore
    assert v.calc.title.startswith("TS1") and not w.chart.has_map
    w.tree.setCurrentItem(next(i for i in w._items() if i.data(0, 256)[2] == "network"))
    assert v.calc.network is not None and v.index == 2 * n - 2 - r.top
    p.routes.item(0, 0).setCheckState(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.Unchecked)
    assert not w.plot.plot.series
    p._go(0, 3)
    assert w.plot.plot.series and v.network_state["on"] == [0] and v.index == 3
    assert not j.errors, j.report()


def test_ampliar_grafico_e_voltar(j, busca):
    """O quadradinho faz o gráfico ocupar a janela; Esc, o mesmo botão, outro documento ou um painel sem gráfico desfazem."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    v = _so(j, busca["adts"])[0]
    w = j.w
    c = w.chart
    c.set_mode("2D")
    j.settle(100)
    small, icon = w.plot.height(), c.title.full.toolTip()
    c.title.full.click()
    j.settle(100)
    assert not w.center.isVisible() and not w.dock_side.isVisible() and w.plot.height() > 1.8 * small and w.plot.width() > 0.9 * w.width()
    assert c.title.full.toolTip() != icon and c.nav.isVisible() and c.nav.n == len(v.frames)
    c.nav.go(5)                                     # o navegador do gráfico ampliado conduz a mesma rota
    assert v.index == 5 and w.plot.selected == (0, 5)
    v.go(7)
    assert c.nav.slider.value() == 7
    c.nav.play.click()
    j.settle(400)
    assert v.nav.timer.isActive() and v.index != 7 and c.nav.slider.value() == v.index
    c.nav.play.click()
    assert not v.nav.timer.isActive()
    QTest.keyClick(c, Qt.Key_Escape)
    j.settle(100)
    assert w.center.isVisible() and w.dock_side.isVisible() and not c.nav.isVisible() and abs(w.plot.height() - small) < 60
    QTest.mouseDClick(c.title, Qt.LeftButton)
    assert not w.center.isVisible()
    w.show_panel("summary")                         # o resumo não tem gráfico: a janela volta sozinha
    j.settle(50)
    assert w.center.isVisible() and not w.dock_plot.isVisible() and not w.a_chart.isEnabled()
    w.show_panel("network")
    w.a_chart.trigger()
    w.a_focus.trigger()
    assert w.center.isVisible() and not w.dock_plot.isVisible()
    w.a_focus.trigger()
    assert w.dock_plot.isVisible() and w.dock_side.isVisible()
    assert not j.errors, j.report()


def test_mapa_gira_aproxima_e_desloca(j, busca):
    """Mouse de verdade: arrastar gira, a roda aproxima no cursor, o botão direito desloca, duplo clique volta, clique escolhe o ponto."""
    import numpy as np
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from lqcviw.ui.pathmap import HOME
    v = _so(j, busca["adts"])[0]
    w = j.w
    w.chart.set_mode("3D")
    j.settle(300)
    m, r = w.map, busca["r"]
    assert m.isVisible() and not w.plot.isVisible()
    k = m.curves[0]

    def at(i):
        x, y, _ = m._cam(k.xy[i], k.z[i])
        return QPoint(round(float(x)), round(float(y)))

    def drag(button, a, b):
        QTest.mousePress(m, button, Qt.NoModifier, a)
        for t in (0.3, 0.7, 1.0):
            from PySide6.QtGui import QMouseEvent
            p = QPointF(a) + (QPointF(b) - QPointF(a)) * t
            QApplication.sendEvent(m, QMouseEvent(QMouseEvent.MouseMove, p, m.mapToGlobal(p), Qt.NoButton, button, Qt.NoModifier))
        QTest.mouseRelease(m, button, Qt.NoModifier, b)
        m.grab()
    m.grab()
    c = m.rect().center()
    drag(Qt.LeftButton, c, c + QPoint(80, 30))
    assert m.yaw == pytest.approx(HOME[0] + 40, abs=0.6) and m.pitch == pytest.approx(HOME[1] + 15, abs=0.6)
    before, yaw = at(r.top), m.yaw
    drag(Qt.RightButton, c, c + QPoint(35, -20))
    assert m.yaw == yaw and abs((at(r.top) - before).x() - 35) <= 2 and abs((at(r.top) - before).y() + 20) <= 2
    p = at(r.top)
    QApplication.sendEvent(m, QWheelEvent(QPointF(p), m.mapToGlobal(QPointF(p)), QPoint(), QPoint(0, 240), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    m.grab()
    assert m.zoom == pytest.approx(1.15 ** 2) and (at(r.top) - p).manhattanLength() <= 2
    QTest.mouseClick(m, Qt.LeftButton, Qt.NoModifier, at(r.top))
    assert v.index == r.top and m.selected == (0, r.top)
    m.spin(True)
    yaw = m.yaw
    j.settle(400)
    assert m.yaw != yaw
    w.chart.set_mode("2D")
    assert not m.turning.isActive()                 # escondido, não gasta processamento
    m.spin(False)
    m.home()
    assert (m.yaw, m.pitch) == HOME and m.zoom == 1 and np.all(m.shift == 0)
    assert not j.errors, j.report()


def test_exportar_mapa_e_rotas(j, busca, tmp_path):
    import csv

    from PySide6.QtGui import QColor
    _so(j, busca["adts"])
    w, r = j.w, busca["r"]
    w.panels["network"]._go(0, r.top)
    for ext in ("svg", "pdf", "png", "csv"):
        w.map.export(tmp_path / f"mapa.{ext}")
        assert (tmp_path / f"mapa.{ext}").stat().st_size > 500
    rows = list(csv.DictReader(open(tmp_path / "mapa.csv", encoding="utf-8"), delimiter=";"))
    assert len(rows) == 2 * len(r.e) - 1 and float(rows[r.top]["ΔE (kcal/mol)"]) == pytest.approx(r.barrier, abs=1e-5)
    img = QImage(str(tmp_path / "mapa.png"))
    assert img.width() == pytest.approx(160 / 25.4 * 300, abs=3) and img.pixelColor(2, 2) == QColor("white")
    blue = sum(img.pixelColor(x, y).blue() > 200 and img.pixelColor(x, y).red() < 90 for x in range(0, img.width(), 4) for y in range(0, img.height(), 4))
    assert blue > 100                               # a curva da rota 1 está na figura


def test_projeto_guarda_rota_e_ponto(j, busca):
    v = _so(j, busca["adts"])[0]
    j.w.panels["network"]._go(0, 9)
    saved = v.scene()
    __import__("json").dumps(saved)
    j.w.panels["network"]._go(0, 2)
    v.set_scene(saved)
    assert v.index == 9 and j.w.plot.selected == (0, 9)


# Mapa 3D para qualquer programa ------------------------------------------------------------------------

@pytest.mark.parametrize("name, title, marks", [
    ("diels_alder/resultado.lqcres", "Mapa do IRC em três dimensões", ["início", "TS", "fim"]),
    ("butano_diedro_xtb/calc.out", "Mapa da varredura em três dimensões", ["início", "máx.", "fim"]),
    ("butano_diedro_xtb/xtbopt.log", "Mapa da otimização em três dimensões", ["início", "fim"]),
    ("ORCA/basicORCA5.0/dvb_scan.out", "Mapa da varredura em três dimensões", ["início", "máx.", "fim"]),
    ("Gaussian/basicGaussian16/dvb_scan_relaxed.log", "Mapa da varredura em três dimensões", ["início", "máx.", "fim"]),
    ("QChem/basicQChem5.4/dvb_gopt.out", "Mapa da otimização em três dimensões", ["início", "fim"]),
    ("QChem/QChem5.3/ts_30_irc.out", "Mapa do IRC em três dimensões", ["início", "TS", "fim"])])
def test_mapa_para_outros_programas(j, arq, name, title, marks):
    v = _so(j, arq(name))[0]
    w = j.w
    w.show_panel("geometries")
    j.settle(50)
    assert w.chart.has_map and w.map.title == title and [m[1] for m in w.map.curves[0].marks] == marks
    assert np.isfinite(w.map.curves[0].xy).all() and len(w.map.curves[0].z) == len(v.frames) == len(w.plot.plot.series[0].x)
    w.chart.set_mode("2D+3D")
    w.chart.title.full.click()                      # ampliado, com o painel escondido, tudo continua no mesmo ponto
    j.settle(50)
    w.chart.nav.go(2)
    assert v.index == 2 and w.plot.selected == 2 and w.map.selected == (0, 2)
    w.chart.title.full.click()
    w._picked((0, 1))
    assert v.index == 1 and w.panels["geometries"].table.selected() == [1]
    w.chart.set_mode("2D")
    assert not j.errors, j.report()


def test_comparar_caminhos_no_mapa(j, arq):
    """Um caminho fixado continua no mapa ao abrir outro com os mesmos átomos, com a cor da curva dele, e some quando os átomos são outros."""
    _so(j, arq("diels_alder/resultado.lqcres"))
    w = j.w
    w.show_panel("geometries")
    w._pin()
    unit = w.panels["geometries"].unit
    j.open(arq("diels_alder_distorcao/resultado.lqcres"))
    w.show_panel("geometries")
    a, b = w.map.curves
    assert (a.slot, b.slot) == (0, w.plot.pins[0][2].slot) and len(b.z) == 73
    top, near = np.nanmax(b.z), np.argmin(np.linalg.norm(b.xy - a.xy[w.active.calc.path.ts], axis=1))
    assert abs(b.z[near] - a.z[w.active.calc.path.ts]) < 1 and "mesmo zero" in w.map.caption       # mesma sela, mesmo nível de teoria: mesmo ponto do mapa
    unit.setCurrentText("kJ/mol")
    assert np.isclose(np.nanmax(w.map.curves[1].z), 4.184 * top) and w.map.unit == "ΔE (kJ/mol)"
    unit.setCurrentText("kcal/mol")
    k = w.active.index
    w._picked((1, 3))                               # ponto do outro documento: avisa, não troca a geometria
    assert w.active.index == k
    j.open(arq("butano_diedro_xtb/calc.out"))
    w.show_panel("geometries")
    assert len(w.map.curves) == 1
    w._unpin()
    assert not w.pinned and not w.plot.pins and not j.errors, j.report()


def test_superficie_de_energia(j, arq, tmp_path):
    v = _so(j, arq("mapa_2d/etilenoglicol_mapa.xyz"))[0]
    w = j.w
    w.show_panel("landscape")
    j.settle(50)
    p, m = w.panels["landscape"], w.map
    assert w.chart.has_map and m.sheet is not None and m.sheet.z.shape == p.mesh[2].shape and m.axes == p.mesh[4]
    w.chart.set_mode("3D")
    j.settle(100)
    k = int(np.nanargmin(m.curves[0].z))
    m.look(20, 75)                                  # quase de cima, o mínimo não fica atrás de nada
    j.settle(50)
    x, y, _ = m._cam(m.curves[0].xy[k], m.curves[0].z[k])
    from PySide6.QtCore import QPointF
    assert m._nearest(QPointF(float(x), float(y))) == (0, k)
    m.picked.emit((0, k))
    assert v.index == k and m.selected == (0, k) and p.table.selected() == [k] and w.plot.selected == k
    p.saddle.setChecked(True)
    assert any(s for *_, s in m.curves[0].marks)
    p.saddle.setChecked(False)
    rows = m.table().splitlines()
    assert len(rows) == 145 and rows[0].startswith("ponto;φ(") and "ΔE (kcal/mol)" in rows[0]
    m.export(str(tmp_path / "s.svg"))
    assert (tmp_path / "s.svg").stat().st_size > 20000
    w.chart.set_mode("2D")
    assert not j.errors, j.report()


def test_setas_na_sela_do_caminho(j, busca):
    """Parado na sela aparecem as setas do modo imaginário; nos outros pontos e durante a animação, não."""
    v = _so(j, busca["adts"])[0]
    p, t = j.w.panels["network"], busca["r"].top
    p._point("TS0")
    assert v.index == t and len(v.viewer.arrows) == 1
    start, vec, *_ = v.viewer.arrows[0]
    mode = v.frame.info["modo imaginário"]
    big = np.argmax(np.linalg.norm(mode, axis=1))
    assert np.isclose(np.linalg.norm(vec, axis=1).max(), 1.1) and np.linalg.norm(start - v.frame.coords[big], axis=1).min() < 0.6
    v.go(t + 1)
    assert not v.viewer.arrows
    v.nav.toggle()
    v.go(t)
    assert v.nav.timer.isActive() and not v.viewer.arrows
    v.nav.toggle()
    assert len(v.viewer.arrows) == (1 if v.index == t else 0)
    p.open.click() if p.open.isEnabled() else None
    assert not j.errors, j.report()


# Conjunto de arquivos ----------------------------------------------------------------------------------

@pytest.fixture
def reacao(irc_frames, tmp_path):
    """Um NEB espalhado: energias em uma pasta, geometrias em outra."""
    from test_conjunto import orca, xyz
    images = irc_frames[::4]
    out = orca(tmp_path / "neb", images)
    (tmp_path / "geometrias").mkdir()
    (tmp_path / "geometrias" / "calc_MEP_trj.xyz").write_text(xyz(images))
    return tmp_path, out, images


@pytest.fixture(scope="module")
def irc_frames(abrir):
    return next(c.path.frames for c in abrir("hcn_hnc/irc/resultado.lqcres").calculations if c.path is not None)


def _conjunto(j):
    from lqcviw.ui.bundles import BundleDialog
    return next(q for q in j.app.topLevelWidgets() if isinstance(q, BundleDialog) and q.isVisible())


def test_conjunto_na_janela(j, arq, reacao, monkeypatch):
    """Da escolha das pastas ao gráfico: o NEB com as geometrias, a sela com as vibrações, o texto de cada arquivo, salvar e reabrir."""
    from lqcviw.ui import bundles
    folder, out, images = reacao
    j.close_all()
    j.errors.clear()
    w = j.w
    w.open_bundle()
    d = _conjunto(j)
    assert not d.ok.isEnabled()
    monkeypatch.setattr(bundles, "pick_folders", lambda *a: [folder / "neb", folder / "geometrias"])
    d._folders()
    j.settle(50)
    assert d.table.rowCount() == 2 and d.ok.isEnabled() and "Principal: Caminho NEB" in d.info.text()
    d.add([arq("hcn_hnc/ts"), arq("formaldeido_b3lyp/resultado.lqcres")])
    j.settle(50)
    assert d.apart.isEnabled() and "à parte" in d.info.text()
    d.name.setText("HCN para HNC")
    d.name.textEdited.emit("HCN para HNC")
    d.ok.click()
    j.settle(150)
    v = w.active
    assert v.doc.name == "HCN para HNC" and v.doc.path.is_file() and len(v.frames) == len(images)
    assert w.data.currentWidget() is w.data_wrap["geometries"] and w.plot.plot is not None and len(w.plot.plot.series[0].x) == len(images)
    ts = next(c for c in v.doc.calculations if c.is_ts)
    v.set_calc(ts)
    w.show_panel("vibrations")
    assert w.data.currentWidget() is w.data_wrap["vibrations"]
    w.show_panel("report")                          # o diagnóstico é o do arquivo da sela
    assert w.panels["report"].view.origin.path.parent.name == "ts"
    v.set_calc(v.doc.main)
    w.show_panel("sources")
    p = w.panels["sources"]
    assert p.table.rowCount() == len(v.doc.bundle.parts)
    k = next(i for i, q in enumerate(p.parts) if q.path == out)
    p.table.choose(k)
    p.read.setEnabled(True)
    p.read.click()
    assert v.pages.currentWidget() is v.source and "PATH SUMMARY" in v.source.edit.toPlainText()
    assert v.source.which.count() >= 2 and not v.source.which.isHidden()
    for i in range(v.source.which.count()):
        v.source.which.setCurrentIndex(i)
    v.show_model()
    scene = v.scene()
    monkeypatch.setattr(w, "save_name", lambda *a: str(folder / "reacao.lqcconj"))
    p.keep.click()
    assert (folder / "reacao.lqcconj").is_file() and v.doc.path == folder / "reacao.lqcconj"
    monkeypatch.setattr(w, "save_name", lambda *a: str(out))            # um original do conjunto nunca é sobrescrito
    before = out.read_bytes()
    p.keep.click()
    w.export_structure(False)
    assert out.read_bytes() == before
    w.reload()
    j.settle(150)
    assert len(w.views()) == 1 and len(w.active.frames) == len(images) and w.active.doc.bundle is not None
    j.close_all()
    w._scenes[str(folder / "reacao.lqcconj")] = scene
    j.open(folder / "reacao.lqcconj")
    j.wait(100)
    assert w.active.doc.name == "HCN para HNC" and w.active.scene()["calc"] == scene["calc"]
    j.panels()
    j.close_all()
    d = _conjunto(j)                                # "Mudar arquivos…" ficou aberto e a aba dele foi fechada: abre em uma aba nova
    j.settle(50)
    d._open()
    j.settle(100)
    assert len(w.views()) == 1 and w.active.doc.bundle is not None
    j.close_all()
    assert not j.errors, j.report()


def test_conjunto_acrescentar_e_retirar(j, arq, reacao):
    folder, out, images = reacao
    j.close_all()
    j.errors.clear()
    d = j.w.open_bundle([out])
    j.settle(50)
    assert d.doc is not None and not d.doc.main.path.frames
    d._open()
    j.settle(100)
    old = j.w.active
    j.w.show_panel("sources")
    j.w.panels["sources"].change.click()
    d = _conjunto(j)
    j.settle(50)
    d.add([folder / "geometrias"])
    j.settle(50)
    d._open()
    j.settle(100)
    assert len(j.w.views()) == 1 and j.w.active is not old and len(j.w.active.frames) == len(images)         # substitui a aba
    d = j.w.open_bundle([folder])
    j.settle(50)
    k = next(i for i, p in enumerate(d.parts) if p.path.name == "calc_MEP_trj.xyz")
    d.table.choose(k)
    d._drop()
    j.settle(50)
    assert [p.path.name for p in d.parts] == ["calc.out"] and d.excluded
    d.add([folder / "geometrias"])                  # pedido de novo, volta
    j.settle(50)
    d.table.selectAll()
    d._drop()
    j.settle(50)
    assert d.doc is None and not d.ok.isEnabled()
    d.close()
    j.close_all()
    assert not j.errors, j.report()


def test_soltar_varios_arquivos(j, arq, reacao, monkeypatch):
    """Um arquivo abre direto; com vários, quem soltou escolhe entre um cálculo só e abas separadas."""
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QMenu

    from lqcviw.ui import main
    folder, out, _ = reacao
    j.close_all()
    j.errors.clear()
    seen = []

    def drop(paths, choice):
        class Menu(QMenu):
            def exec(self, *_):
                seen.append([a.text() for a in self.actions() if a.text()])
                self.actions()[choice].trigger()
        monkeypatch.setattr(main, "QMenu", Menu)
        m = QMimeData()
        m.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        j.w.dropEvent(QDropEvent(QPointF(50, 50), Qt.CopyAction, m, Qt.LeftButton, Qt.NoModifier))
        j.settle(150)
    two = [out, folder / "geometrias" / "calc_MEP_trj.xyz"]
    drop(two[:1], 0)
    assert not seen and len(j.w.views()) == 1
    j.close_all()
    drop(two, 1)
    assert len(seen) == 1 and len(j.w.views()) == 2
    j.close_all()
    drop(two, 0)
    d = _conjunto(j)
    assert len(d.parts) == 2 and d.doc is not None and d.doc.main.path.frames
    d.close()
    assert not j.errors, j.report()


def test_pasta_como_conjunto_e_busca_do_adts(j, busca, arq):
    from lqcviw.ui import opening
    j.close_all()
    j.errors.clear()
    d = opening.FolderDialog(j.w, busca["adts"].parent)
    d.show()
    j.settle(80)
    d._together()
    j.settle(150)
    b = _conjunto(j)
    assert "Caminhos de reação" in b.info.text() and not b.apart.isEnabled()
    b._open()
    j.settle(150)
    assert j.w.data.currentWidget() is j.w.data_wrap["network"] and len(j.w.views()) == 1
    j.panels()
    j.close_all()
    assert not j.errors, j.report()
