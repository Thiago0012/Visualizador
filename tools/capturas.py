"""Capturas reais da janela com os arquivos de exemplo. Uso: xvfb-run -a -s "-screen 0 1700x1050x24" python tools/capturas.py pasta [nome …]"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from janela import Conductor  # noqa: E402

EX = ROOT / "exemplos"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def shot(c, name, w=None):
    c.settle(250)
    (w or c.w).grab().save(str(OUT / f"{name}.png"))


def panel(c, file, key):
    c.open(EX / file)
    c.w.show_panel(key)
    c.settle(200)
    return c.w.panels[key]


def vibracoes(c):
    p = panel(c, "programas/orca/dvb_ir.out.gz", "vibrations")
    p.picked(41)
    c.w.peaks.setChecked(True)


def orbitais(c):
    p = panel(c, "formaldeido_b3lyp/orbitais.molden", "orbitals")
    p.picked((0, 7))
    p._show()
    c.settle(300)


def densidade_estados(c):
    panel(c, "formaldeido_b3lyp/orbitais.molden", "dos")


def mapa(c):
    panel(c, "mapa_2d/etilenoglicol_mapa.xyz", "landscape")


def diagnostico(c):
    panel(c, "programas/gaussian/dvb_ir.log.gz", "report")


def varredura(c):
    panel(c, "butano_diedro_xtb/calc.out", "geometries")


def cristal(c):
    panel(c, "cristais/cod_9004141.cif", "crystal")
    c.w.panels["crystal"].poly.setChecked(True)


def rede(c):
    panel(c, "rede_adts/synthetic.network.json", "network")


def conformeros(c):
    p = panel(c, "propanodiol_crest/crest_conformers.xyz", "ensemble")
    p.run()


def edicao(c):
    c.open(EX / "ferroceno_xtb/calc.out")
    c.w.edit_structure()
    c.w.bar.setCurrentIndex(3)


def excitados(c):
    panel(c, "programas/orca/dvb_uvvis_td.out.gz", "excited")


def escuro(c):
    c.w.a_dark.setChecked(True)
    vibracoes(c)


def dividido(c):
    c.open(EX / "hcn_hnc/hcn/resultado.lqcres")
    c.open(EX / "hcn_hnc/ts/resultado.lqcres")
    c.w.a_split.setChecked(True)
    c.w.show_panel("vibrations")


def mecanismo(c):
    from lqcviw.ui.dialogs import MechanismDialog
    for n in ("hcn", "ts", "hnc"):
        c.open(EX / f"hcn_hnc/{n}/resultado.lqcres")
    d = MechanismDialog(c.w)
    d.show()
    d.sources.selectAll()
    d._add()
    c.settle(100)
    return d


def ajuda(c):
    c.w.help("manual")
    c.settle(100)
    from lqcviw.ui.dialogs import HelpDialog
    return next(q for q in c.app.topLevelWidgets() if isinstance(q, HelpDialog))


def calculo(c):
    from lqcviw.ui.calculation import CalculationDialog
    c.open(EX / "etilenoglicol_xtb/calc.out")
    d = CalculationDialog(c.w, c.w.active, "xtb", "optfreq")
    d.show()
    return d


def irc(c):
    panel(c, "hcn_hnc/irc/resultado.lqcres", "geometries")


def sela(c):
    panel(c, "hcn_hnc/ts/resultado.lqcres", "vibrations")
    c.w.active.vibration.stop()
    c.w.active.pose(0.9)
    return None


def sela_resumo(c):
    panel(c, "hcn_hnc/ts/resultado.lqcres", "summary")


def bader(c):
    p = panel(c, "formaldeido_b3lyp/orbitais.molden", "charges")
    p.bader.click()
    c.settle(300)
    p.color.setChecked(True)


def neb(c):
    from lqcviw.ui.calculation import CalculationDialog
    c.open(EX / "hcn_hnc/hnc/resultado.lqcres")
    c.open(EX / "hcn_hnc/hcn/resultado.lqcres")
    d = CalculationDialog(c.w, c.w.active, "orca", "neb")
    d.show()
    return d



def _molecula():
    """Molécula com nitro, ácido, metila e metileno: mostra a diferença entre os esquemas."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("Cc1ccc([N+](=O)[O-])cc1CNCC(=O)O"))
    AllChem.EmbedMolecule(m, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(m)
    p = OUT / "nitro_acido.mol"
    p.write_text(Chem.MolToMolBlock(m))
    return p


def galeria(c):
    from lqcviw.ui.dialogs import SchemeDialog
    c.open(_molecula())
    d = SchemeDialog(c.w, c.w.active)
    d.resize(1010, 1900)
    d.show()
    return d


def formula2d(c):
    c.open(_molecula())
    c.w.apply_scheme("2D 4 (grupos como NO₂ e CF₃)")
    c.w.bar.setCurrentIndex(2)


def propriedades(c):
    from lqcviw.ui.dialogs import MoleculeDialog
    c.open(EX / "ferroceno_xtb/calc.out")
    d = MoleculeDialog(c.w, c.w.active)
    d.show()
    return d


def cinetica(c):
    from lqcviw.ui.studies import KineticsDialog
    for n in ("hcn", "ts", "hnc"):
        c.open(EX / f"hcn_hnc/{n}/resultado.lqcres")
    d = KineticsDialog(c.w)
    d.show()
    d.atoms["r0"].setText("1")
    d.atoms["ts"].setText("1")
    d.atoms["p0"].setText("1")
    return d


def exibicao(c):
    c.open(EX / "ferroceno_xtb/calc.out")
    c.w.apply_scheme("Básico escuro")
    c.w.bar.setCurrentIndex(2)


def reatividade(c):
    p = panel(c, "formaldeido_fukui/resultado.lqcres", "reactivity")
    p.color.setCurrentIndex(4)
    p.surface.setCurrentIndex(2)
    p._surface()
    c.settle(400)


def coordenacao(c):
    panel(c, "complexos/aucl_pph3.xyz", "coordination")


def aromaticidade(c):
    p = panel(c, "benzeno_nics/resultado.lqcres", "aromaticity")
    p._pick(tuple(range(6)))


def localizados(c):
    p = panel(c, "formaldeido_b3lyp/orbitais.molden", "orbitals")
    p.basis.setCurrentIndex(1)
    c.settle(600)
    p.picked((0, 5))
    p._show()
    c.settle(400)


def transicao(c):
    p = panel(c, "formaldeido_nto/resultado.lqcres", "excited")
    p.picked(3)
    p._nto(1)
    c.settle(400)


def interacao(c):
    from lqcviw.ui.calculation import CalculationDialog
    c.open(EX / "dimero_agua/resultado.lqcres")
    d = CalculationDialog(c.w, c.w.active, "pyscf", "inter")
    d.show()
    return d


def medidas(c):
    c.open(EX / "moleculas/aspirina.xyz")
    v = c.w.active.viewer
    v.camera.rotate([1, 0.4, 0], 0.5)
    for ids in MEASURES:
        v.add_measure(ids)
    c.w.modes.actions()[2].setChecked(True)
    return None


MEASURES = [(0, 1), (1, 3, 4), (8, 9, 10, 12), (2, 7), ((4, 5, 6, 7, 8, 9), 11)]
SCENES = [medidas, vibracoes, orbitais, densidade_estados, mapa, diagnostico, varredura, cristal, rede, conformeros, edicao, excitados, dividido, mecanismo, calculo, ajuda, escuro, irc, bader, neb, sela, sela_resumo, galeria, formula2d, propriedades, exibicao, cinetica, reatividade, coordenacao, aromaticidade, localizados, transicao, interacao]
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        c = Conductor(t, lambda f: EX / "moleculas/cafeina.xyz")
        c.w.resize(1600, 980)
        for f in SCENES:
            if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]:
                continue
            c.where = f.__name__
            shot(c, f.__name__, f(c))
            c.close_all()
        print(c.report() or "sem erros")
        c.w.close()
