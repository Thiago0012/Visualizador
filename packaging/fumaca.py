"""Usa a janela instalada, no Ubuntu e no Windows: abre exemplos, desenha um orbital, executa xTB e PySCF e grava imagem e animação."""
import os
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("LQCVIW_BASE", "/opt/lqcviw"))
# Mesmo ambiente do programa instalado: o iniciador sem a última parte, que abre a janela.
code = (BASE / ("lqcviw.py" if os.name == "nt" else "lqcviw")).read_text(encoding="utf-8").split("from lqcviw.cli")[0]
exec(compile(code, "iniciador", "exec"), {"__file__": str(BASE / "lqcviw")})
from lqcviw.ui.app import prepare

app = prepare(["lqcviw"])
from lqcviw.core.model import Frame
from lqcviw.engines import programs
from lqcviw.engines.base import Job, locate
from lqcviw.io.registry import load
from lqcviw.render import scene
from lqcviw.science import hirshfeld
from lqcviw.ui import dialogs, main

EX = BASE / "exemplos"
CALC = Path.home() / "Cálculos da reação"
errors = []
sys.excepthook = lambda *a: (errors.append(a), sys.__excepthook__(*a))
w = main.MainWindow()
w.error = lambda t, x: errors.append((t, x))
w.resize(1400, 860)
w.show()


def wait(cond, limit=60):
    t = time.time()
    while not cond() and time.time() - t < limit:
        app.processEvents()
        time.sleep(0.01)
    assert cond(), "tempo esgotado"


for _, files in main.EXAMPLES:
    w.open_paths([EX / f for f in files])
    if files[0].endswith(".bxsf"):          # abre a própria janela, sem documento
        wait(lambda: any(getattr(q, "grid", None) is not None and q._sheets for q in app.topLevelWidgets()))
        continue
    if "HILLS" in files[0]:
        wait(lambda: any(getattr(q, "minima", None) is not None and q.minima.rowCount() for q in app.topLevelWidgets()))
        continue
    wait(lambda: {EX / f for f in files} <= {v.doc.path for v in w.views()})         # um arquivo já aberto não abre de novo
for q in w.views():             # cada documento precisa do próprio modelo 3D funcionando
    w.activate(q)
    for _ in range(3):
        app.processEvents()
    assert q.viewer.renderer is not None and q.viewer.image(160, 120).width() == 160, q.doc.name
print(app.platformName(), len(w.views()), "modelos 3D ativos")
if "modelos" in sys.argv[1:]:
    assert not errors, errors
    sys.stdout.flush()
    os._exit(0)
v = next(v for v in w.views() if "formaldeido" in str(v.doc.path))
w.activate(v)
w.show_panel("orbitals")
w.orbitals._show()
wait(lambda: v.viewer.surfaces)
for _ in range(20):
    app.processEvents()
assert w.grab().save("janela.png")
dialogs.export_animation(v, "giro.mp4", "spin", 320, 240, 10, 1)
assert Path("giro.mp4").stat().st_size > 1000
water = Frame([8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]])
thumbs = v.viewer.thumbnails([scene.scheme(n) for n in scene.PRESETS], 160, 120)
assert len(thumbs) == len(scene.PRESETS)
w.apply_scheme("2D 1 (todos os H)")
for g in v.viewer.surfaces:
    g.visible = False
v.viewer.vector("formula.svg", 800, 600, 300)
assert Path("formula.svg").stat().st_size > 1000
import chemfiles  # noqa: E402,F401  (trajetórias binárias)
from lqcviw.science import diffraction, igm, localize  # noqa: E402

rock = load(EX / "cristais/nacl.vasp").calculations[-1].frames[-1]
assert diffraction.space_group(rock).number == 225 and len(diffraction.powder(rock).d) > 5
wave = load(EX / "formaldeido_b3lyp/orbitais.molden").calculations[-1].wavefunction
assert abs(localize.iao_charges(wave)[0].sum()) < 1e-3 and "ligação C2–H3" in localize.ibo(wave)[2][0]
pair = load(EX / "programas/psi4/sapt_agua.out").calculations[-1].frames[-1]
assert igm.interaction(pair, [[0, 1, 2], [3, 4, 5]], step=0.3)[0].values.max() > 0.02

assert Path(locate("xtb")).is_relative_to(BASE), locate("xtb")          # o que vem no pacote, mesmo com outro no sistema
for j in (Job("xtb", "optfreq", "GFN2-xTB"), Job("pyscf", "optfreq", "HF", "sto-3g", options={"ir": True}), Job("pyscf", "nmr", "HF", "sto-3g"), Job("pyscf", "td", "HF", "sto-3g")):
    s = programs.prepare(j, water, CALC).start().wait(180)
    assert s.state == "concluído", (j.engine, s.message)
    c = load(s.outputs[0]).calculations[-1]
    if j.task == "optfreq":
        assert len(c.modes.freqs) == 3 and (c.modes.freqs > 1000).all(), j.engine
    else:
        assert c.shieldings is not None if j.task == "nmr" else c.transitions is not None, j.task
    print(j.engine, j.task, "concluído")
ts = load(EX / "hcn_hnc/ts/resultado.lqcres").calculations[-1].frames[-1]
s = programs.prepare(Job("xtb", "ts", "GFN2-xTB"), ts, CALC).start().wait(180)
assert s.state == "concluído" and load(s.outputs[0]).calculations[-1].is_ts, s.message
print("xtb ts concluído")
s = programs.prepare(Job("pyscf", "sp", "B3LYP", "sto-3g", options={"disp": "d3bj"}), water, CALC).start().wait(180)
assert s.state == "concluído" and "D3" in load(s.outputs[0]).calculations[-1].method, s.message
q = hirshfeld.charges(v.calc.wavefunction)[0]
assert abs(q.sum()) < 0.01 and q[v.frame.numbers == 8].max() < -0.05, q
print("pyscf com D3(BJ) e cargas de Hirshfeld concluídos")
assert not errors, errors
print(len(w.views()), "exemplos abertos na janela instalada, sem erros")
sys.stdout.flush()
os._exit(0)
