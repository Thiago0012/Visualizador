"""Condutor da janela real: abre arquivos e aciona cada controle, registrando qualquer erro.

Diálogos modais são percorridos em vez de esperar pelo usuário; seletores de arquivo devolvem caminhos temporários.
"""
import os
import re
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSpinBox, QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QInputDialog, QMenu, QMessageBox,
                               QSlider, QSpinBox, QTabBar)


class Conductor:
    def __init__(self, tmp, sample):
        self.tmp, self.sample = Path(tmp), sample
        os.environ["XDG_DATA_HOME"] = str(self.tmp / "dados")
        os.environ["XDG_CONFIG_HOME"] = str(self.tmp / "config")
        self.errors, self.saved, self.dialogs, self.notes, self.where, self.depth = [], [], [], [], "", 0
        self._patch()
        from lqcviw.ui.app import prepare
        self.app = prepare(["lqcviw"])
        from lqcviw.ui.main import MainWindow
        from lqcviw.ui.widgets import Section
        self.section = Section
        sys.excepthook = lambda *a: self.errors.append((self.where, "".join(traceback.format_exception(*a)[-3:])))
        self.w = w = MainWindow()
        w.settings.setValue("ui/folder", str(self.tmp))
        w.settings.setValue("ui/out", str(self.tmp))
        w.settings.setValue("calc/folder", str(self.tmp / "calculos"))
        w.resize(1400, 880)
        w.error = lambda t, x: self.notes.append((self.where, t, x))
        old = w.notify
        w.notify = lambda t: (self.notes.append((self.where, "aviso", t)), old(t))[1]
        w.show()
        self.settle(100)

    def _patch(self):
        n = iter(range(10 ** 6))

        def save(parent=None, title="", name="", filters="", *a, **k):
            f = filters.split(";;")[0]
            ext = re.search(r"\*(\.\w+)", f)
            p = Path(name)
            path = self.tmp / f"saida{next(n)}{ext.group(1) if ext and not p.suffix else p.suffix or '.dat'}"
            self.saved.append(path)
            return str(path), f

        QFileDialog.getSaveFileName = staticmethod(save)
        QFileDialog.getOpenFileName = staticmethod(lambda p=None, t="", d="", f="", *a, **k: (str(self.sample(f)), ""))
        QFileDialog.getOpenFileNames = staticmethod(lambda p=None, t="", d="", f="", *a, **k: ([str(self.sample(f))], ""))
        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(self._dir(next(n))))
        QInputDialog.getInt = staticmethod(lambda p, t, l, v=0, *a, **k: (min(v, 20), True))
        QInputDialog.getItem = staticmethod(lambda p, t, l, items, *a, **k: (items[0], True))
        QInputDialog.getText = staticmethod(lambda *a, **k: ("Texto de teste", True))
        QInputDialog.getMultiLineText = staticmethod(lambda *a, **k: ("Nota\nde teste", True))
        QMessageBox.question = staticmethod(lambda p, t, x, b=None, *a: (self.notes.append((self.where, t, x)), QMessageBox.Discard if b and b & QMessageBox.Discard else QMessageBox.Yes)[1])
        QMessageBox.information = staticmethod(lambda p, t, x, *a: self.notes.append((self.where, t, x)))
        QMessageBox.about = staticmethod(lambda p, t, x, *a: self.notes.append((self.where, t, x)))
        QMessageBox.exec = lambda b: self.notes.append((self.where, b.windowTitle(), b.text())) or QMessageBox.Ok
        QColorDialog.getColor = staticmethod(lambda c=None, *a, **k: QColor("#8040c0"))
        QDesktopServices.openUrl = staticmethod(lambda u: True)
        QDialog.exec = lambda d: self.dialog(d)
        QMenu.exec = lambda m, *a: self.menu(m)

    def _dir(self, k):
        d = self.tmp / f"pasta{k}"
        d.mkdir(exist_ok=True)
        return d

    @staticmethod
    def wait(ms):
        """Laço de eventos normal: ao contrário de QTest.qWait, solta o GIL e não atrasa as tarefas em segundo plano."""
        k = QEventLoop()
        QTimer.singleShot(ms, k.quit)
        k.exec()

    def settle(self, ms=20, limit=60):
        self.wait(ms)
        t = time.time()
        while self.w._running and time.time() - t < limit:
            self.wait(10)
        self.wait(5)

    def until(self, condition, limit=30):
        """Espera uma condição: em máquina carregada, um intervalo fixo não basta."""
        t = time.time()
        while not condition() and time.time() - t < limit:
            self.wait(30)
        assert condition()

    def open(self, *paths):
        self.where = "abrir " + ", ".join(Path(p).name for p in paths)
        self.w.open_paths([Path(p) for p in paths])
        self.settle(120)

    def menu(self, m):
        for a in m.actions():
            if a.menu():
                self.menu(a.menu())
            elif a.isEnabled() and not a.isSeparator() and not re.search("Fechar|Sair|Remover do projeto|Recarregar", a.text()):
                self.do(f"menu: {a.text()}", a.trigger)
        return None

    def dialog(self, d):
        name = type(d).__name__
        if isinstance(d, QFileDialog):          # seletor do próprio Qt: ninguém escolhe
            return QDialog.Rejected
        if self.depth > 1:
            return QDialog.Rejected
        self.dialogs.append(name)
        self.depth += 1
        try:
            d.show()
            self.settle(20)
            self.exercise(d, name)
            try:
                d.close()
            except RuntimeError:        # aceito e já destruído
                pass
        finally:
            self.depth -= 1
            for job in self.w.jobs.running():       # cálculos disparados pelos botões não se acumulam entre os testes
                job.runner.cancel()
        return QDialog.Rejected

    def do(self, where, fn, *a):
        old, self.where = self.where, f"{self.where} > {where}"[-260:]
        try:
            fn(*a)
            self.settle(1)
        except Exception:
            self.errors.append((self.where, traceback.format_exc()[-900:]))
        self.where = old

    SKIP = re.compile("Sair|Fechar|Cancelar|Recarregar|Restaurar padr", re.I)

    def exercise(self, root, name, skip=None):
        """Aciona todos os controles visíveis e habilitados de ``root``; cada um volta ao estado inicial."""
        def alive(w):
            try:
                return w.isVisible() and w.isEnabled()
            except RuntimeError:
                return False
        for w in root.findChildren(self.section):
            w.open()
        for w in root.findChildren(QTabBar):
            if alive(w):
                for k in range(w.count()):
                    self.do(f"{name}: aba {w.tabText(k)}", w.setCurrentIndex, k)
                w.setCurrentIndex(0)
        for w in root.findChildren(QComboBox):
            if alive(w) and w.count() < 60:
                c = w.currentIndex()
                for k in range(min(w.count(), 8)):
                    if alive(w) and w.model().flags(w.model().index(k, w.modelColumn())) & Qt.ItemIsEnabled:
                        self.do(f"{name}: opção {w.itemText(k)}", w.setCurrentIndex, k)
                if alive(w) and c < w.count():
                    self.do(f"{name}: opção {w.itemText(c)}", w.setCurrentIndex, c)
        for w in root.findChildren(QCheckBox):
            if alive(w):
                self.do(f"{name}: marcar {w.text()}", w.click)
                if alive(w):
                    self.do(f"{name}: desmarcar {w.text()}", w.click)
        for w in root.findChildren(QAbstractSpinBox):
            if alive(w) and isinstance(w, (QSpinBox, QDoubleSpinBox)) and not w.isReadOnly():
                c = w.value()
                self.do(f"{name}: valor", w.stepUp)
                self.do(f"{name}: valor", w.setValue, c)
        for w in root.findChildren(QSlider):
            if alive(w):
                c = w.value()
                self.do(f"{name}: controle deslizante", w.setValue, (w.minimum() + 2 * w.maximum()) // 3)
                self.do(f"{name}: controle deslizante", w.setValue, c)
        for w in root.findChildren(QAbstractItemView):
            if alive(w) and w.model() is not None and w.model().rowCount():
                n = w.model().rowCount()
                for k in {0, n // 2, n - 1}:
                    self.do(f"{name}: linha {k}", w.setCurrentIndex, w.model().index(k, 0))
        for w in root.findChildren(QAbstractButton):
            if not isinstance(w, QCheckBox) and alive(w) and w.focusPolicy() != Qt.NoFocus | Qt.NoFocus and w.text() and not self.SKIP.search(w.text()) and not (skip and re.search(skip, w.text())):
                self.do(f"{name}: botão {w.text()}", w.click)
                self.settle(1)

    def panels(self, skip=None):
        """Percorre cada item da árvore e cada painel disponível do documento ativo."""
        from lqcviw.ui.main import CONTEXT
        for a, need in list(self.w._needs):
            if str(need).startswith("panel:") and a.isEnabled():
                key = need[6:]
                self.do(f"painel {key}", self.w.show_panel, key)
                self.settle(5)
                self.exercise(self.w.panels[key], key, skip)
        assert CONTEXT

    def close_all(self):
        for v in list(self.w.views()):
            self.w.close_view(v, True)
        self.settle(5)

    def report(self):
        return "\n\n".join(f"[{a}]\n{b}" for a, b in self.errors)
