"""Uso ao acaso da janela: abre, edita, troca de painel, clica no 3D e nos controles em ordem sorteada. Uso: python tests/acaso.py semente [segundos]"""
import random
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from janela import Conductor  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractItemView, QAbstractButton, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox  # noqa: E402

EX = ROOT / "exemplos"
FILES = [p for p in EX.rglob("*") if p.is_file() and p.suffix not in (".md", ".png", ".json", ".txt") and p.stat().st_size < 2e6 or p.name.endswith("network.json")]
CCLIB = ROOT / "vendor/cclib/data"
FILES += [p for q in ("GAMESS/basicGAMESS-US2018/dvb_td.out", "GAMESS/basicGAMESS-US2018/dvb_gopt_a.dat", "Turbomole/basicTurbomole7.4/CO_TD_un/control", "Turbomole/basicTurbomole5.9/dvb_ir/control", "QChem/basicQChem5.4/dvb_sp_un.out",
                      "NWChem/basicNWChem7.0/dvb_un_sp_ks.out", "Psi4/basicPsi4-1.7/dvb_sp_uks.out", "Molpro/basicMolpro2018/dvb_gopt.xml", "ADF/basicADF2013.01/dvb_td.adfout", "Gaussian/basicGaussian16/dvb_td.out",
                      "ORCA/basicORCA5.0/dvb_td.out", "GAMESS/basicGAMESS-US2018/water_cis_saps.out", "Jaguar/basicJaguar8.3/dvb_td.out") if (p := CCLIB / q).is_file()] * 4
AVOID = re.compile("Sair|Fechar tudo|Manual|Sobre|Executar|Calcular Fukui|Bader|Exportar vídeo|Tela cheia|Diagnóstico", re.I)
KEYS = [Qt.Key_Delete, Qt.Key_Escape, Qt.Key_Space, Qt.Key_Home, Qt.Key_End, Qt.Key_PageDown, Qt.Key_PageUp, Qt.Key_Left, Qt.Key_Up, Qt.Key_Tab, Qt.Key_C, Qt.Key_N, Qt.Key_O, Qt.Key_1, Qt.Key_2]


def visible(root, *kinds):
    return [w for k in kinds for w in root.findChildren(k) if w.isVisible() and w.isEnabled()]


def mouse(v, a, b, button, mods):
    g = v.mapToGlobal(QPoint(0, 0))
    ev = lambda t, p, held: QApplication.sendEvent(v, QMouseEvent(t, QPointF(p), QPointF(g + p), button if t != QEvent.MouseMove else Qt.NoButton, held, mods))
    ev(QEvent.MouseButtonPress, a, button)
    if b != a:
        for k in range(1, 4):
            ev(QEvent.MouseMove, a + (b - a) * k / 3, button)
    ev(QEvent.MouseButtonRelease, b, Qt.NoButton)


def step(c, r):
    """Uma ação sorteada; devolve o nome e a função."""
    w, v = c.w, c.w.active
    kind = r.choices(("abrir", "novo", "editar", "painel", "aba", "menu", "controle", "mouse", "roda", "tecla", "documento", "fechar", "pagina", "desfazer"), (6, 2, 5, 14, 5, 12, 25, 22, 2, 8, 6, 2, 3, 5))[0]
    if v is None or kind == "abrir":
        if len(w.views()) > 6:
            return "fechar", lambda: w.close_view(r.choice(w.views()), True)
        f = r.choice(FILES)
        return f"abrir {f.relative_to(ROOT)}", lambda: w.open_paths([f])
    if kind == "novo":
        return "nova estrutura", w.new_structure
    if kind == "editar":
        return "editar", w.edit_structure
    if kind in ("painel", "menu"):
        a = [x for x, need in w._needs if x.isEnabled() and not AVOID.search(x.text()) and str(need).startswith("panel:") == (kind == "painel")]
        if a:
            x = r.choice(a)
            return f"{kind} {x.text()}", x.trigger
    if kind == "aba":
        k = r.randrange(w.bar.count())
        return f"aba {k}", lambda: w.bar.setCurrentIndex(k)
    if kind == "documento":
        d = r.choice(w.views())
        return f"ativar {d.doc.name}", lambda: w.activate(d)
    if kind == "fechar":
        return "fechar", lambda: w.close_view(v, True)
    if kind == "pagina":
        k = r.randrange(v.pages.count())
        return f"página {k}", lambda: v.pages.setCurrentIndex(k)
    if kind == "desfazer" and v.session is not None:
        return r.choice((("desfazer", v.session.undo), ("refazer", v.session.redo)))
    if kind == "controle":
        q = visible(w.dock_side, QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox, QAbstractButton, QAbstractItemView) + visible(w.dock_plot, QAbstractButton)
        q = [x for x in q if not (isinstance(x, QAbstractButton) and AVOID.search(x.text() or ""))]
        if q:
            x = r.choice(q)
            if isinstance(x, QComboBox) and x.count():
                k = r.randrange(x.count())
                return f"opção {x.itemText(k)}", lambda: x.setCurrentIndex(k)
            if isinstance(x, (QSpinBox, QDoubleSpinBox)):
                t = r.choice((x.minimum(), x.maximum(), x.value() + x.singleStep()))
                return f"valor {t}", lambda: x.setValue(t)
            if isinstance(x, QAbstractButton):
                return f"botão {x.text() or x.toolTip()}", x.click
            if isinstance(x, QAbstractItemView) and x.model().rowCount():
                k = r.randrange(x.model().rowCount())
                return f"linha {k}", lambda: x.setCurrentIndex(x.model().index(k, 0))
    g = v.viewer
    if kind == "roda":
        p = QPointF(g.width() / 2, g.height() / 2)
        return "roda", lambda: QApplication.sendEvent(g, QWheelEvent(p, g.mapToGlobal(p), QPoint(), QPoint(0, r.choice((-120, 120))), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    if kind == "tecla":
        k = r.choice(KEYS)
        return f"tecla {Qt.Key(k).name}", lambda: QTest.keyClick(g, k)
    at = lambda: QPoint(r.randrange(max(1, g.width())), r.randrange(max(1, g.height())))
    a = at()
    if g.frame is not None and len(g.frame.numbers) and r.random() < 0.7:       # mira em um átomo
        q = g.camera.project(g.frame.coords, g.width(), g.height())
        a = QPoint(*(int(t) for t in q[r.randrange(len(q))][:2]))
    b = a if r.random() < 0.6 else at()
    button, mods = r.choices((Qt.LeftButton, Qt.RightButton, Qt.MiddleButton), (8, 1, 1))[0], r.choices((Qt.NoModifier, Qt.ShiftModifier, Qt.ControlModifier, Qt.AltModifier), (8, 2, 2, 1))[0]
    return f"mouse {a.x()},{a.y()} → {b.x()},{b.y()} {button.name} {mods.name}", lambda: mouse(g, a, b, button, mods)


def run(seed, seconds):
    r = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        c = Conductor(tmp, lambda f: EX / "moleculas/cafeina.xyz")
        log, seen, t = [], set(), time.time()
        while time.time() - t < seconds:
            try:
                name, fn = step(c, r)
            except Exception as exc:
                name, fn = f"sorteio: {exc!r}", lambda: None
                print("SORTEIO", repr(exc))
            log.append(name)
            c.where = name
            n = len(c.errors)
            c.do("", fn)
            c.settle(5, 20)
            for q in [x for x in c.notes if "Falha interna" in str(x)]:
                c.errors.append((name, str(q)))
                c.notes.remove(q)
            for where, text in c.errors[n:]:
                key = text.strip().splitlines()[-1][:120]
                if key not in seen:
                    seen.add(key)
                    print(f"--- semente {seed}, passo {len(log)}\n    " + "\n    ".join(log[-8:]) + "\n" + text)
        print(f"semente {seed}: {len(log)} ações, {len(seen)} erros diferentes")
        for q in sorted({f"{x[1]}: {x[2]}"[:170] for x in c.notes if x[1] != "aviso"}):
            print("  mensagem:", q)
        c.close_all()
        c.w.close()
    return seen


if __name__ == "__main__":
    sys.exit(bool(run(int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 60)))
