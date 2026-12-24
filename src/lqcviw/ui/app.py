"""Inicialização da aplicação gráfica."""
import faulthandler
import logging
import logging.handlers
import os
import sys
from pathlib import Path

from ..project.store import data_dir


def prepare(argv):
    """QApplication configurada (OpenGL 3.3 core, fontes, tema)."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QSettings, Qt, QTranslator
    from PySide6.QtGui import QFont, QFontDatabase, QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from . import i18n, theme
    if os.name == "nt":             # janelas agrupadas com o ícone do LQCViw na barra de tarefas, e não com o do Python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LQC.LQCViw")
    i18n.set_language(QSettings("LQC", "LQCViw").value("ui/idioma", "", str))
    if QSettings("LQC", "LQCViw").value("ui/software", False, bool):
        os.environ.update(LIBGL_ALWAYS_SOFTWARE="1", __GLX_VENDOR_LIBRARY_NAME="mesa", QT_OPENGL="software")
        egl = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
        if os.path.exists(egl):
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = egl
    f = QSurfaceFormat()
    f.setVersion(3, 3)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setDepthBufferSize(24)
    f.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(f)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("LQCViw")
    app.setOrganizationName("LQC")
    app.setDesktopFileName("lqcviw")
    app.setStyle("Fusion")
    QLocale.setDefault(QLocale("pt_BR"))
    tr = QTranslator(app)
    if tr.load("qtbase_pt_BR", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
        app.installTranslator(tr)
    for p in sorted(Path(os.environ.get("LQCVIW_FONTES") or os.devnull).glob("*.[ot]tf")):          # o Windows não traz as fontes do programa
        QFontDatabase.addApplicationFont(str(p))
    fam = "Inter" if "Inter" in QFontDatabase.families() else app.font().family()
    app.setFont(QFont(fam, 10))
    theme.apply(app, theme.DARK if QSettings("LQC", "LQCViw").value("ui/dark", False, bool) else theme.LIGHT)
    return app


def _logging():
    h = logging.handlers.RotatingFileHandler(data_dir() / "lqcviw.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log = logging.getLogger("lqcviw")
    log.addHandler(h)
    log.setLevel(logging.INFO)
    return log


def main(files=()):
    log = _logging()
    try:
        faulthandler.enable(open(data_dir() / "falha.log", "a", encoding="utf-8"))
    except OSError:
        pass
    app = prepare(sys.argv)
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from .main import MainWindow

    def hook(kind, exc, tb):
        log.error("Erro não tratado", exc_info=(kind, exc, tb))
        if not issubclass(kind, KeyboardInterrupt):
            QMessageBox.critical(None, "Erro interno", f"{kind.__name__}: {exc}\n\nSeu trabalho continua aberto. Detalhes em {data_dir() / 'lqcviw.log'}")
    sys.excepthook = hook
    w = MainWindow()
    w.show()
    if files:
        w.open_paths(files)
    elif not os.environ.get("LQCVIW_SEM_RECUPERACAO"):
        QTimer.singleShot(200, w.offer_restore)
    return app.exec()
