"""Trabalho em segundo plano com progresso e cancelamento; a interface nunca espera por leitura ou cálculo."""
import logging
import threading

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from ..core.model import Cancelled, ReadError

log = logging.getLogger("lqcviw")


class Task(QObject):
    progress = Signal(float)
    partial = Signal(object)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    finished = Signal()

    def __init__(self, title, fn, *args, **kw):
        """``fn(task, *args)``; use ``task.report(x)`` e ``task.is_cancelled``."""
        super().__init__()
        self.title, self.fn, self.args, self.kw = title, fn, args, kw
        self._stop = threading.Event()
        self._last = -1.0

    @Slot()
    def cancel(self):
        self._stop.set()

    def is_cancelled(self):
        return self._stop.is_set()

    def report(self, x):
        if x - self._last >= 0.01 or x >= 1:
            self._last = x
            self.progress.emit(float(x))


class _Run(QRunnable):
    def __init__(self, task):
        super().__init__()
        self.task = task

    def run(self):
        k = self.task
        try:
            r = k.fn(k, *k.args, **k.kw)
        except Cancelled:
            k.cancelled.emit()
        except ReadError as exc:        # arquivo que não abre: a mensagem basta
            log.warning("%s: %s", k.title, exc)
            k.failed.emit(str(exc))
        except Exception as exc:
            log.exception("Falha em segundo plano: %s", k.title)
            k.failed.emit(str(exc) or type(exc).__name__)
        else:
            if k.is_cancelled():
                k.cancelled.emit()
            else:
                k.done.emit(r)
        finally:
            k.finished.emit()


_live = set()


def start(task):
    _live.add(task)
    task.finished.connect(lambda: _live.discard(task))
    QThreadPool.globalInstance().start(_Run(task))
    return task
