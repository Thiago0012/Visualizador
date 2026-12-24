"""Processo auxiliar de test_recuperacao: abre, edita e morre sem aviso (modo 'cair'), ou reabre e relata (modo 'voltar')."""
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from lqcviw.ui.app import prepare  # noqa: E402

asked = []
QMessageBox.question = staticmethod(lambda p, t, x, *a: (asked.append(t), QMessageBox.Yes)[1])
app = prepare(["x"])
from lqcviw.ui.main import MainWindow  # noqa: E402

w = MainWindow()
w.show()


def spin(cond, limit=30):
    t = time.time()
    while not cond() and time.time() - t < limit:
        app.processEvents()
        time.sleep(0.01)
    assert cond()


if sys.argv[1] == "cair":
    w.open_paths([ROOT / "exemplos/moleculas/cafeina.mol"])
    spin(lambda: w.views())
    w.edit_structure()
    w.active.session.delete([0])
    w.save_session()
    os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))          # no Windows, os.kill encerra na hora com qualquer sinal
w.offer_restore()
spin(lambda: len(w.views()) == 2)
print("reaberto", len(asked), sorted((v.doc.name, len(v.frame.numbers)) for v in w.views()), flush=True)
os._exit(0)
