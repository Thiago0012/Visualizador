"""Janela principal: coordena documentos, painéis, menus, projeto e recuperação de sessão."""
import json
import logging
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (QApplication, QColorDialog, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QScrollArea, QSplitter, QStackedWidget, QTabBar,
                               QTabWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import __version__
from ..core.geometry import measure, measured_atoms
from ..core.model import Calculation, Document, Frame, Path_
from ..core.units import fmt, many
from ..editor.session import EditSession
from ..engines import base
from ..io import bundle, convert, registry
from ..io.lammps import NeedsElements, is_choice, unpack
from ..io.trajectory import TOPOLOGIES, NeedsTopology
from ..project.store import Project, Session, data_dir, pack_edit, unpack_edit
from ..render.scene import CONTENT, PRESETS, REPRESENTATIONS, SCHEMES, AtomOverrides, Style, scheme
from . import dialogs, epr, freeenergy, nmr, opening, reciprocal, rotational, slabs, solids, studies, tasks, theme, theory, widgets as W
from .i18n import t as tr
from ..science.protein import backbone
from ..science.reactivity import koopmans
from ..science.vibrations import stationary_point
from .bundles import BundleDialog, Sources, stored_path
from .calculation import CalculationDialog, JobsPanel
from .docview import MOTION, DocView
from .measures import value_text
from .panels_theory import Aromaticity, Coordination, Correlation, Fragments, Nocv, Protein, Reactivity, centers, rings_of
from .panels import Excited, Geometries, Nmr, Orbitals, Populations, Summary, Surfaces, Thermo, Vibrations
from .panels_data import Bands, Cohp, Diagnosis, FileTables, Landscape, States
from .panels_network import NetworkPanel
from .panels_structure import Build, Crystal, Displacements, Display, Dynamics, Ensemble, Hirshfeld, Selection
from .charts import ChartArea, Tools
from .plot import PlotWidget
from .start import Banner
from .viewer import LOOK

log = logging.getLogger("lqcviw")
CONTEXT = [Summary, Sources, Diagnosis, Geometries, Landscape, Vibrations, Orbitals, States, Bands, Cohp, Surfaces, Populations, Reactivity, Excited, Correlation, Fragments, Nocv, Nmr, Coordination, Aromaticity, Thermo, Ensemble, Dynamics, Protein, Crystal, Displacements, Hirshfeld, NetworkPanel, FileTables]
ICON = {"summary": "file", "sources": "open", "geometries": "frames", "vibrations": "wave", "orbitals": "levels", "surfaces": "surface", "charges": "molecule", "excited": "plot", "nmr": "plot", "thermo": "table", "ensemble": "frames",
        "dynamics": "frames", "protein": "molecule", "cohp": "dos", "nocv": "levels", "crystal": "molecule", "thermal": "molecule", "hirshfeld": "surface", "network": "network", "report": "report", "landscape": "map", "dos": "dos", "tables": "table", "bands": "levels", "reactivity": "surface", "coordination": "molecule", "aromaticity": "molecule", "correlation": "levels", "strain": "plot"}

PANEL_SETS = [("", ("summary", "sources", "report", "tables")),
              ("Geometrias e energia", ("geometries", "landscape", "ensemble", "dynamics", "strain", "network")),
              ("Estrutura eletrônica", ("orbitals", "surfaces", "dos", "bands", "cohp", "charges", "reactivity", "nocv", "correlation", "coordination", "aromaticity")),
              ("Vibrações, estados e RMN", ("vibrations", "thermo", "excited", "nmr")),
              ("Cristais e proteínas", ("crystal", "thermal", "hirshfeld", "protein"))]


def available(doc, c):
    """Painéis com conteúdo real neste cálculo, na ordem da árvore."""
    fr = c.path.frames if c.path is not None and c.path.frames else c.frames
    out = ["summary"]
    if doc.bundle is not None:
        if c is doc.main:
            out.append("sources")
        doc = doc.origin(c)             # cada cálculo tem os painéis do arquivo de onde veio
    output = doc.path is not None and doc.format.startswith(("Saída", "Resultado"))
    if output or c.convergence or c.scf_cycles:
        out.append("report")
    if c.network is not None:
        out.append("network")
    if len(fr) > 1 and c.network is None:
        out.append("geometries")
        if c.path is not None and c.path.kind == "ensemble":
            out.append("ensemble")
        if (c.path is None or c.path.kind not in ("opt", "ensemble", "irc", "neb")) and len(fr) >= 9 and (sum(f.energy is not None for f in fr) > 2 or c.path is not None and c.path.energies is not None):
            out.append("landscape")
        out.append("dynamics")
    if c.modes is not None and len(c.modes.freqs):
        out += ["vibrations"] if c.kind == "fônons" else ["vibrations", "thermo"]        # num cristal, a termoquímica de gás ideal não vale
    if c.orbitals is not None:
        out += ["orbitals", "dos"]
    elif c.dos is not None:
        out.append("dos")
    if c.bands is not None:
        out.append("bands")
    if c.cohp is not None:
        out.append("cohp")
    if c.wavefunction is not None or c.volume is not None or fr and fr[0].cell is None and 2 <= len(fr[0].numbers) <= 500 and c.network is None and fr[0].numbers.min() > 0:
        out.append("surfaces")
    if c.charges or c.spins or c.bond_orders or c.wavefunction is not None or c.value("Vetor dipolo") is not None:
        out.append("charges")
    if c.reactivity is not None or c.wavefunction is not None or c.orbitals is not None and koopmans(c.orbitals) and doc.program != "xTB":
        out.append("reactivity")
    if c.transitions is not None:
        out.append("excited")
    if c.correlation is not None:
        out.append("correlation")
    if c.strain is not None:
        out.append("strain")
    if c.nocv is not None:
        out.append("nocv")
    if c.shieldings is not None:
        out.append("nmr")
    f = fr[-1] if fr else None
    if f is not None and 3 <= len(f.numbers) <= 500 and c.network is None:
        if centers(f):
            out.append("coordination")
        if c.nics or rings_of(c, f):
            out.append("aromaticity")
    if fr and fr[0].info.get("resíduos") and sum(q[0] == "CA" for q in fr[0].info["resíduos"]) >= 3 and backbone(fr[0]) is not None:
        out.append("protein")
    if any(f.cell is not None for f in fr[:1]):
        out.append("crystal")
        if len(fr) == 1 and all(fr[0].pbc) and 2 <= len(fr[0].numbers) <= 3000 and fr[0].numbers.min() > 0:
            out.append("hirshfeld")
    if f is not None and (any("U" in q.info for q in fr[:1]) or c.modes is not None and c.modes.vectors is not None and np.shape(c.modes.vectors)[1] == len(f.numbers)):
        out.append("thermal")
    if doc.report.tables if doc.report is not None else output and (doc.program in ("ORCA", "Gaussian", "xTB") or doc.program.startswith(("Psi", "ADF", "AMS"))):
        out.append("tables")
    return out


EXAMPLE_SETS = [
    ("Moléculas e orbitais", [
        ("Molécula: cafeína", ["moleculas/cafeina.mol"]),
        ("Orbitais e superfícies: formaldeído (PySCF)", ["formaldeido_b3lyp/resultado.lqcres"]),
        ("Densidade de spin: cátion da água (PySCF)", ["agua_cation_uhf/resultado.lqcres"]),
        ("Complexo metálico: ferroceno (xTB)", ["ferroceno_xtb/calc.out"]),
        ("Orbitais semiempíricos: formaldeído (MOPAC)", ["programas/mopac/formal.aux"]),
        ("Doação na ligação da amônia-borano: canais NOCV (PySCF)", ["amonia_borano/resultado.lqcres"]),
        ("Decomposição da interação: dímero da água, SAPT (Psi4)", ["programas/psi4/sapt_agua.out"]),
    ]),
    ("Vibrações e espectros", [
        ("Vibrações e IR: divinilbenzeno (ORCA)", ["programas/orca/dvb_ir.out.gz"]),
        ("UV-Vis: divinilbenzeno (ORCA)", ["programas/orca/dvb_uvvis_td.out.gz"]),
        ("RMN: divinilbenzeno (ORCA)", ["programas/orca/dvb_rmn.out.gz"]),
        ("RMN de dois isômeros para DP4: crotonaldeído E e Z (PySCF)", ["crotonaldeido_rmn/E/resultado.lqcres", "crotonaldeido_rmn/Z/resultado.lqcres"]),
        ("Bandas vibrônicas: formaldeído e cátion (PySCF)", ["formaldeido_cation/relaxado/resultado.lqcres", "formaldeido_b3lyp/resultado.lqcres"]),
        ("Estado excitado otimizado: formaldeído S₁ (PySCF)", ["formaldeido_s1/resultado.lqcres"]),
        ("Acoplamentos hiperfinos: radical metila (PySCF)", ["metila_rpe/orbitais.molden"]),
    ]),
    ("Reações", [
        ("Reação HCN → HNC: três cálculos (PySCF)", ["hcn_hnc/hcn/resultado.lqcres", "hcn_hnc/ts/resultado.lqcres", "hcn_hnc/hnc/resultado.lqcres"]),
        ("Caminho de reação HCN → HNC: IRC (PySCF)", ["hcn_hnc/irc/resultado.lqcres"]),
        ("Caminho de reação de Diels–Alder: IRC (xTB)", ["diels_alder/resultado.lqcres"]),
        ("Distorção e interação no Diels–Alder (xTB)", ["diels_alder_distorcao/resultado.lqcres"]),
        ("Cruzamento singleto–tripleto: metileno (PySCF)", ["metileno_mecp/resultado.lqcres"]),
        ("Rede reacional sintética (ADTS)", ["rede_adts/synthetic.network.json"]),
    ]),
    ("Conformações, varreduras e dinâmica", [
        ("Varredura de diedro: butano (xTB)", ["butano_diedro_xtb/calc.out"]),
        ("Níveis anarmônicos: varredura da distância do HF (PySCF)", ["hf_varredura/resultado.lqcres"]),
        ("Mapa de energia em duas coordenadas", ["mapa_2d/etilenoglicol_mapa.xyz"]),
        ("Confôrmeros: propanodiol (CREST)", ["propanodiol_crest/crest_conformers.xyz"]),
        ("Dinâmica: dipeptídeo de alanina", ["dinamica/alanina_dipeptideo_300K.xyz"]),
        ("Energia livre por metadinâmica (PLUMED)", ["metadinamica/HILLS.gz"]),
    ]),
    ("Cristais, sólidos e proteínas", [
        ("Cristal: rutilo (COD)", ["cristais/cod_9004141.cif"]),
        ("Cristal molecular: metoxiacetanilida", ["cristais/metoxiacetanilida.cif"]),
        ("Bandas do silício (Quantum ESPRESSO)", ["programas/quantum_espresso/si.bands.out"]),
        ("Densidade de estados do ferro, com spin (Quantum ESPRESSO)", ["programas/quantum_espresso_ferro/fe.pdos_tot"]),
        ("Ligação química no GaAs: COHP (LOBSTER)", ["lobster_gaas/COHPCAR.lobster.gz"]),
    ("Silício em nove volumes, para a equação de estado (PySCF)", ["solidos/silicio_volumes.xyz"]),
    ("Dispersão de fônons do CuAu (phonopy)", ["programas/phonopy/band.yaml.gz"]),
        ("Superfície de Fermi: alumínio (PySCF)", ["cristais/aluminio.bxsf"]),
        ("Grafeno: potencial e densidade para STM (PySCF)", ["grafeno/potencial.cube.gz", "grafeno/ldos_fermi.cube.gz"]),
        ("Proteína: ubiquitina (PDB 1UBI)", ["proteinas/1ubi.pdb.gz"]),
        ("Proteína com elipsoides térmicos: crambina (PDB 1EJG)", ["proteinas/1ejg.pdb.gz"]),
    ]),
]
EXAMPLES = [q for _, group in EXAMPLE_SETS for q in group]


def examples():
    """Pasta de exemplos do pacote ou do repositório, ou None."""
    for p in (os.environ.get("LQCVIW_EXEMPLOS"), Path(__file__).resolve().parents[3] / "exemplos"):
        if p and (Path(p) / "moleculas").is_dir():
            return Path(p)
    return None


class MainWindow(QMainWindow):
    def __init__(self, session=None, settings=None):
        super().__init__()
        self._gl_warned, self._camera_copy = False, "{}"
        self.settings = settings or QSettings("LQC", "LQCViw")
        self.session = session or Session()
        self._load_look()
        MOTION.arrows, MOTION.sense = self.settings.value("ui/arrows", True, bool), self.settings.value("ui/arrows_speed", False, bool)
        base.configure({k: self.settings.value(f"engines/{k}", "") for k in base.PROGRAMS})
        self.setWindowTitle("LQCViw")
        self.setWindowIcon(theme.icon("app"))
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.setDockNestingEnabled(True)
        self.project = Project()
        self.default_style = Style()
        self._allowed_tools = set()     # conversores já autorizados nesta sessão
        self._scenes = {}           # cenas a repor quando o arquivo abrir: {caminho: cena}
        self._load_style()
        self.active = None
        self._sync = False
        self._syncing = False
        self._plot_owner = None
        self._custom_pick = None
        self._running = []
        self._build_center()
        self._build_docks()
        self._build_status()
        self._build_actions()
        self._arrows_state()
        self._default_state = self.saveState(3)
        g, s = self.settings.value("ui/geometry"), self.settings.value("ui/state3")
        if g is not None:
            self.restoreGeometry(g)
        if s is not None:
            self.restoreState(s, 3)
        self.autosave = QTimer(self)
        self.autosave.setInterval(20000)
        self.autosave.timeout.connect(self.save_session)
        self.autosave.start()
        self._refresh()

    # Montagem -------------------------------------------------------------------------------------

    def _tabs(self):
        t = QTabWidget()
        t.setTabsClosable(True)
        t.setMovable(True)
        t.setDocumentMode(True)
        t.tabBar().setElideMode(Qt.ElideMiddle)
        t.tabCloseRequested.connect(lambda k: self.close_view(t.widget(k)))
        t.currentChanged.connect(lambda _: self._tab_changed(t))
        t.tabBar().setContextMenuPolicy(Qt.CustomContextMenu)
        t.tabBar().customContextMenuRequested.connect(lambda p: self._tab_menu(t, p))
        return t

    def _examples(self, parent):
        m = QMenu(parent)
        for name, group in EXAMPLE_SETS:
            sub = m.addMenu(tr(name))
            for t, f in group:
                sub.addAction(t, lambda f=f: self.open_paths([examples() / q for q in f]))
        return m

    def _build_center(self):
        self.areas = [self._tabs(), self._tabs()]
        self.split = QSplitter()
        for a in self.areas:
            self.split.addWidget(a)
        self.areas[1].hide()
        start = QWidget()
        v = QVBoxLayout(start)
        v.setContentsMargins(24, 12, 24, 20)
        v.setSpacing(10)
        self.banner = Banner()
        if examples() is not None:
            self.banner.setCursor(Qt.PointingHandCursor)
            self.banner.setToolTip(tr("Reação de Diels–Alder: clique para abrir o caminho de reação"))
            self.banner.clicked.connect(lambda: self.open_paths([examples() / "diels_alder/resultado.lqcres"]))
        logo = QLabel()
        logo.setPixmap(theme.icon("app").pixmap(QSize(52, 52), 2))
        t = QLabel("LQCViw")
        t.setStyleSheet("font-size: 24pt; font-weight: 600;")
        sub = QLabel("Laboratório de Química Computacional")
        sub.setProperty("role", "muted")
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(t)
        names.addWidget(sub)
        head = QHBoxLayout()
        head.setSpacing(14)
        head.addStretch()
        head.addWidget(logo)
        head.addLayout(names)
        head.addStretch()
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(2)
        v.addStretch(1)
        v.addWidget(self.banner, 12)
        v.addLayout(head)
        hint = QLabel("Abra um arquivo de cálculo ou estrutura, ou arraste-o para esta janela. Um cálculo dividido em vários arquivos pode abrir como um só.")
        hint.setProperty("role", "muted")
        hint.setAlignment(Qt.AlignCenter)
        hint.setWordWrap(True)
        v.addWidget(hint)
        example = W.button("Exemplos")
        example.setMenu(self._examples(example))
        example.setVisible(examples() is not None)
        v.addWidget(W.row(None, W.button("Abrir arquivo…", self.open_dialog, "open", True), W.button("Abrir cálculo completo…", self.open_bundle, "network", tip="Junta vários arquivos e pastas de um mesmo cálculo"), W.button("Nova estrutura", self.new_structure, "new"), example, None))
        v.addLayout(self.recent_box)
        v.addStretch(1)
        self.center = QStackedWidget()
        self.center.addWidget(start)
        self.center.addWidget(self.split)
        self.setCentralWidget(self.center)

    def _dock(self, title, name, widget, area):
        d = QDockWidget(tr(title), self)
        d.setObjectName(name)
        d.setWidget(widget)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self):
        # Arquivos e projeto
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.setIndentation(16)
        self.tree.currentItemChanged.connect(self._tree_changed)
        self.tree.itemDoubleClicked.connect(self._tree_open)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.filter = QLineEdit(placeholderText="Filtrar")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._filter)
        a = QWidget()
        v = QVBoxLayout(a)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        f = W.row(self.filter)
        f.layout().setContentsMargins(8, 8, 8, 6)
        v.addWidget(f)
        v.addWidget(self.tree)
        self.ptree = W.Table(["Arquivo", "Grupo", "Programa", "Tipo", "Nível", "Fórmula", "Energia (Eh)", "Notas"], multi=True)
        self.ptree.opened.connect(lambda p: self.open_paths([p]))
        self.ptree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ptree.customContextMenuRequested.connect(self._project_menu)
        self.pfind = QLineEdit(placeholderText="Buscar no projeto: nome, grupo, método, nota…")
        self.pfind.setClearButtonEnabled(True)
        self.pfind.textChanged.connect(lambda _: self._fill_project())
        self.pname = W.label("", "title", True)
        p = W.column(self.pname, self.pfind, self.ptree, W.row(W.button("Adicionar abertos", self.project_add), W.button("Verificar arquivos", self.project_check), None), margins=(8, 8, 8, 8))
        self.files = QTabWidget()
        self.files.setDocumentMode(True)
        self.files.addTab(a, "Abertos")
        self.files.addTab(p, "Projeto")
        self.dock_files = self._dock("Arquivos", "arquivos", self.files, Qt.LeftDockWidgetArea)
        # Inspetor
        self.panels = {c.key: c(self) for c in CONTEXT}
        self.orbitals, self.surfaces = self.panels["orbitals"], self.panels["surfaces"]
        self.data = QStackedWidget()
        self.data_wrap = {}
        for k, w in self.panels.items():
            self.data_wrap[k] = self._scroll(w)
            self.data.addWidget(self.data_wrap[k])
        self.selection, self.display, self.build = Selection(self), Display(self), Build(self)
        self.side = {"selection": self.selection, "display": self.display, "build": self.build}
        self.pages = QStackedWidget()
        self.pages.addWidget(self.data)
        for w in self.side.values():
            self.pages.addWidget(self._scroll(w))
        self.bar = QTabBar()
        self.bar.setExpanding(True)
        self.bar.setDrawBase(False)
        for text in ("Dados", "Seleção", "Exibição", "Construir"):
            self.bar.addTab(tr(text))
        self.bar.currentChanged.connect(self._side_changed)
        i = QWidget()
        v = QVBoxLayout(i)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.bar)
        v.addWidget(self.pages, 1)
        v.addStretch(0)
        i.setMinimumWidth(380)
        self.dock_side = self._dock("Painel", "painel", i, Qt.RightDockWidgetArea)
        # Gráfico e cálculos
        self.peaks = W.check("Rotular picos", False, self._peaks)
        self.pin = W.button("Fixar curva", self._pin, "pin", tip="Mantém esta curva no gráfico ao abrir outro arquivo, para comparar")
        self.unpin = W.button("Soltar curvas", self._unpin)
        adjust, table, out = (W.button("Ajustes…", lambda: dialogs.PlotDialog(self, self.plot).exec()), W.button("Tabela", lambda: self._chart_table(self.plot.plot.table())),
                              W.button("Exportar…", lambda: self.export_plot(self.plot)))
        self.tools = r = Tools([self.peaks, self.pin, self.unpin], [adjust, table, out], [self.peaks, table, self.pin, adjust, self.unpin])
        r.setToolTip("Arraste para ampliar; a roda do mouse aproxima; duplo clique restaura")
        self.chart = ChartArea(r)
        self.plot, self.map, self.pinned = self.chart.plot, self.chart.map, []       # pinned: [(série fixada, Geometries.route())]
        self.plot.picked.connect(self._picked)
        self.map.picked.connect(self._picked)
        self.map.save = lambda: self.export_plot(self.map, "Exportar mapa", "mapa.svg")
        self.chart.export3d.clicked.connect(self.map.save)
        self.chart.table3d.clicked.connect(lambda: self._chart_table(self.map.table()))
        self.chart.title.modes.buttonClicked.connect(self._chart_mode)
        self.dock_plot = self._dock("Gráfico", "grafico", self.chart, Qt.BottomDockWidgetArea)
        self.dock_plot.setTitleBarWidget(self.chart.title)
        self.chart.title.zoom.connect(lambda: self.a_chart.trigger())
        self.chart.title.out.clicked.connect(lambda: self.dock_plot.setFloating(not self.dock_plot.isFloating()))
        self._unzoomed = None
        self.chart.set_mode(self.settings.value("ui/chart", "2D"))
        self.jobs = JobsPanel(self)
        self.dock_jobs = self._dock("Cálculos", "calculos", self.jobs, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.dock_plot, self.dock_jobs)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.dock_jobs.hide()
        self.dock_plot.hide()
        self.resizeDocks([self.dock_files, self.dock_side], [240, 420], Qt.Horizontal)
        self.resizeDocks([self.dock_plot], [250], Qt.Vertical)

    @staticmethod
    def _scroll(w):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.setWidget(w)
        return s

    def _build_status(self):
        b = self.statusBar()
        self.msg = QLabel("Pronto")
        self.msg.setSizePolicy(self.msg.sizePolicy().horizontalPolicy().Ignored, self.msg.sizePolicy().verticalPolicy())
        self.atom = QLabel()
        self.busy = QLabel()
        self.prog = QProgressBar()
        self.prog.setFixedWidth(140)
        self.prog.setTextVisible(False)
        self.stop = QToolButton()
        self.stop.setIcon(theme.icon("stop"))
        self.stop.setToolTip("Cancelar")
        self.stop.clicked.connect(lambda: [k.cancel() for k in self._running])
        b.addWidget(self.msg, 1)
        for w in (self.atom, self.busy, self.prog, self.stop):
            b.addPermanentWidget(w)
        for w in (self.busy, self.prog, self.stop):
            w.hide()

    def _act(self, menu, text, slot, key=None, icon=None, need=None, check=False):
        text = tr(text)
        a = QAction(text, self)
        if icon:
            a.setIcon(theme.icon(icon))
        if key:
            a.setShortcuts([QKeySequence(k) for k in key] if isinstance(key, list) else [QKeySequence(key)])
        a.setCheckable(check)
        (a.toggled if check else a.triggered).connect(slot if check else lambda *_: slot())
        if need:
            self._needs.append((a, need))
        if menu is not None:
            menu.addAction(a)
        k = a.shortcut().toString(QKeySequence.NativeText)
        a.setToolTip(text.replace("…", "").replace("&", "") + (f" ({k})" if k else ""))
        return a

    def _build_actions(self):
        self._needs = []
        m = self.menuBar()
        ed, ar, vi, an, fe, aj = (m.addMenu(tr(t)) for t in ("&Editor", "&Arquivos", "&Visualizador", "A&nálise", "&Ferramentas", "A&juda"))
        A = self._act
        V, E, S = "view", "edit", "select"

        def cur(fn):
            return lambda *a: fn(self.active, *a)
        # Editor
        self.a_new = A(ed, "Nova estrutura", self.new_structure, "Ctrl+N", "new")
        self.a_edit = A(ed, "Editar estrutura", self.edit_structure, "Ctrl+E", "edit", V)
        ed.addSeparator()
        self.a_undo = A(ed, "Desfazer", lambda: self._undo(False), "Ctrl+Z", "undo", "undo")
        self.a_redo = A(ed, "Refazer", lambda: self._undo(True), ["Ctrl+Shift+Z", "Ctrl+Y"], "redo", "redo")
        ed.addSeparator()
        A(ed, "Copiar coordenadas", self.copy_xyz, "Ctrl+C", None, V)
        A(ed, "Colar coordenadas", self.paste_xyz, "Ctrl+V")
        A(ed, "Duplicar seleção", lambda: self.build._do(lambda s: s.duplicate(self.build._ids())), "Ctrl+D", None, E)
        A(ed, "Apagar seleção", self._erase, "Delete", "delete", E)
        ed.addSeparator()
        A(ed, "Selecionar tudo", lambda: self.selection.all(), "Ctrl+A", None, V)
        A(ed, "Inverter seleção", lambda: self.selection.invert(), "Ctrl+I", None, V)
        A(ed, "Selecionar fragmento", lambda: self.selection.fragment(), "Ctrl+Shift+F", None, S)
        ed.addSeparator()
        A(ed, "Completar hidrogênios", lambda: self.build.add_h(), "Ctrl+H", "hydrogen", E)
        A(ed, "Otimizar com campo de força", self.quick_optimize, "Ctrl+L", "optimize", E)
        A(ed, "Combinar com outro documento…", self.combine, None, None, E)
        # Arquivos
        self.a_open = A(ar, "Abrir…", self.open_dialog, "Ctrl+O", "open")
        A(ar, "Abrir cálculo completo (vários arquivos)…", self.open_bundle, "Ctrl+Shift+A")
        A(ar, "Abrir pasta de resultados…", self.open_folder, "Ctrl+Alt+O")
        A(ar, "Abrir tabela de números…", self.open_table)
        A(ar, "Abrir pasta do ADTS…", self.open_adts)
        self.recent = ar.addMenu(tr("Abrir recente"))
        if examples() is not None:
            ar.addMenu(self._examples(ar)).setText("Abrir exemplo")
        A(ar, "Recarregar", self.reload, "F5", None, "file")
        ar.addSeparator()
        self.a_save = A(ar, "Salvar estrutura como…", lambda: self.export_structure(False), ["Ctrl+S", "Ctrl+Shift+S"], "save", V)
        A(ar, "Exportar função de onda…", self.export_wavefunction, None, None, "wavefunction")
        A(ar, "Exportar todas as geometrias…", lambda: self.export_structure(True), None, None, "frames")
        self.a_image = A(ar, "Exportar imagem…", lambda: dialogs.ImageDialog(self, self.active).exec(), "Ctrl+P", "camera", V)
        A(ar, "Exportar animação…", lambda: self.export_animation("frames"), None, None, V)
        A(ar, "Copiar imagem", self.copy_image, "Ctrl+Shift+C", None, V)
        ar.addSeparator()
        A(ar, "Novo projeto…", self.project_new)
        A(ar, "Abrir projeto…", self.project_open, "Ctrl+Shift+O")
        A(ar, "Salvar projeto", self.project_save, "Ctrl+Alt+S")
        A(ar, "Salvar projeto como…", lambda: self.project_save(True))
        ar.addSeparator()
        A(ar, "Fechar documento", lambda: self.close_view(self.active), "Ctrl+W", None, V)
        A(ar, "Sair", self.close, "Ctrl+Q")
        # Visualizador
        self.a_fit = A(vi, "Enquadrar", cur(lambda v: v.viewer.fit()), "F", "fit", V)
        A(vi, "Reorientar", cur(lambda v: v.viewer.fit(True)), "Shift+F", None, V)
        look = vi.addMenu(tr("Olhar ao longo de"))
        for t, d, u in (("+x", (1, 0, 0), (0, 0, 1)), ("−x", (-1, 0, 0), (0, 0, 1)), ("+y", (0, 1, 0), (0, 0, 1)), ("−y", (0, -1, 0), (0, 0, 1)), ("+z", (0, 0, 1), (0, 1, 0)), ("−z", (0, 0, -1), (0, 1, 0))):
            A(look, t, lambda d=d, u=u: self.active.viewer.look(d, u), None, None, V)
        A(look, "Perpendicular ao plano dos 3 átomos selecionados", self._look_plane, None, None, S)
        A(look, "Pela ligação dos 2 átomos selecionados", self._look_bond, None, None, S)
        A(vi, "Enquadrar seleção", lambda: self.active.viewer.fit_atoms(self.active.viewer.selection), "Ctrl+Shift+E", None, S)
        A(vi, "Girar em torno da seleção", lambda: self.active.viewer.pivot(self.active.viewer.selection), None, None, S)
        A(vi, "Copiar posição da câmera", self.copy_camera, None, None, V)
        A(vi, "Colar posição da câmera", self.paste_camera, None, None, V)
        vi.addSeparator()
        self.schemes, self._scheme_acts = vi.addMenu(tr("Esquema visual")), []
        self.schemes.setIcon(theme.icon("style"))
        self._scheme_menu()
        rep = vi.addMenu(tr("Modelo"))
        for n, (k, t) in enumerate((("ballstick", "Bolas e bastões"), ("stick", "Bastões"), ("wire", "Arame"), ("cpk", "Preenchimento (CPK)"), ("spheres", "Esferas"), ("formula", "Fórmula 2D")), 1):
            A(rep, t, lambda k=k: self._style("representation", k), f"Ctrl+{n}", None, V)
        one = vi.addMenu(tr("Modelo só da seleção"))
        for k, t in [*[(k, t) for k, t in REPRESENTATIONS.items() if k != "formula"], ("", "Voltar ao modelo global")]:
            A(one, t, lambda k=k: self._atoms_style(k), None, None, S)
        lab = vi.addMenu(tr("Rótulos"))
        lab.setIcon(theme.icon("labels"))
        for t, k in (("Nenhum", ""), ("Elemento", "elemento"), ("Número", "número"), ("Elemento e número", "elemento e número"), ("Resíduo", "resíduo")):
            A(lab, t, lambda k=k: self._labels(k), None, None, V)
        A(lab, "Comprimento das ligações", self._lengths, "Shift+L", None, V)
        self.labels_menu = lab
        vi.addSeparator()
        A(vi, "Perspectiva ou ortográfica", cur(lambda v: (setattr(v.viewer.camera, "ortho", not v.viewer.camera.ortho), v.viewer.update_view(), self._bind_side())), "O", None, V)
        A(vi, "Ligações de hidrogênio", lambda: self._flip("show_hbonds"), "Shift+H", None, V)
        A(vi, "Contatos intermoleculares", lambda: self._flip("show_contacts"), "Shift+C", None, V)
        A(vi, "Esferas de van der Waals", lambda: self._flip("vdw_shell"), "Shift+V", None, V)
        A(vi, "Poliedros de coordenação", lambda: self._flip("polyhedra"), "Shift+P", None, V)
        self.a_arrows = A(vi, "Setas do movimento dos átomos", lambda on: self.set_arrows("on" if on else "off"), "Shift+S", "arrows", None, True)
        self.a_arrows.setIconText(tr("Setas"))
        self.a_arrows.setToolTip(tr("Mostrar ou esconder as setas do movimento dos átomos, em vibrações e pontos de sela de qualquer arquivo") + " (Shift+S)")
        A(vi, "Reproduzir geometrias", self._play, "Space", "play", "frames")
        A(vi, "Geometria anterior", cur(lambda v: v.go(v.index - 1)), "PgUp", None, "frames")
        A(vi, "Próxima geometria", cur(lambda v: v.go(v.index + 1)), "PgDown", None, "frames")
        vi.addSeparator()
        self.a_split = A(vi, "Dividir vista", self.toggle_split, "Ctrl+T", "split", None, True)
        self.a_sync = A(vi, "Sincronizar câmeras", self._set_sync, "Ctrl+Shift+Y", None, None, True)
        A(vi, "Mover documento para o outro lado", self.move_other, "Ctrl+Shift+T", None, V)
        vi.addSeparator()
        pan = vi.addMenu(tr("Painéis"))
        for d in (self.dock_files, self.dock_side, self.dock_plot, self.dock_jobs):
            pan.addAction(d.toggleViewAction())
        self.a_focus = A(vi, "Só o modelo", self._focus, "F11", None, None, True)
        self.a_chart = A(vi, "Só o gráfico", self._zoom_chart, "Shift+F11", "maximize", None, True)
        self.a_chart.setEnabled(False)
        A(vi, "Restaurar disposição", lambda: (self.a_chart.setChecked(False), self.restoreState(self._default_state, 3)))
        self.a_dark = A(vi, "Tema escuro", self._dark, None, None, None, True)
        # Análise: o que descreve o cálculo aberto, agrupado, e depois as janelas de estudo
        panel, self._panel_menus = {k.key: k for k in CONTEXT}, []
        for name, keys in PANEL_SETS:
            sub = an.addMenu(tr(name)) if name else an
            if name:
                self._panel_menus.append(sub)
            for k in keys:
                A(sub, panel[k].title, lambda k=k: self.show_panel(k), None, ICON[k], "panel:" + k)
        an.addSeparator()
        A(an, "Propriedades da molécula…", lambda: dialogs.MoleculeDialog(self, self.active).exec(), "Ctrl+Shift+M", "molecule", V)
        A(an, "Simetria e tabela de caracteres…", lambda: dialogs.SymmetryDialog(self, self.active).show(), None, None, V)
        A(an, "Comparar estruturas (RMSD)…", lambda: dialogs.CompareDialog(self, self.active).exec(), "Ctrl+M", None, V)
        A(an, "Tamanho de um substituinte (Sterimol)…", lambda: dialogs.SterimolDialog(self, self.active).show(), None, None, V)
        A(an, "Tabela de resultados…", lambda: dialogs.ResultsDialog(self).show(), "Ctrl+Shift+R", "table")
        an.addSeparator()
        q = an.addMenu(tr("Espectros"))
        A(q, "Comparar espectros…", lambda: dialogs.SpectraDialog(self).show(), None, "wave", V)
        A(q, "RMN: comparação com o experimento…", lambda: nmr.ShiftDialog(self).show(), None, None, V)
        A(q, "RPE: acoplamentos hiperfinos e espectro…", lambda: epr.EprDialog(self).show())
        A(q, "Espectro rotacional (micro-ondas)…", lambda: rotational.RotationalDialog(self).show())
        A(q, "Bandas com estrutura vibracional…", lambda: theory.VibronicDialog(self).show(), None, None, V)
        q = an.addMenu(tr("Reações e cinética"))
        A(q, "Diagramas de reação e mecanismos…", lambda: dialogs.MechanismDialog(self).show(), "Ctrl+R", None, V)
        A(q, "Energia de reação…", lambda: dialogs.ReactionDialog(self).exec(), None, None, V)
        A(q, "Cinética: túnel, Arrhenius e efeito isotópico…", lambda: studies.KineticsDialog(self).show(), "Ctrl+Shift+K")
        A(q, "Microcinética: concentrações no tempo…", self.microkinetics)
        A(q, "Ligações formadas e rompidas", self.bond_changes, None, None, "frames")
        q = an.addMenu(tr("Dinâmica e energia livre"))
        A(q, "Energia livre: metadinâmica, histograma e WHAM…", lambda: freeenergy.FreeEnergyDialog(self).show())
        A(q, "Níveis a partir de uma varredura…", lambda: theory.LevelsDialog(self).show(), None, None, V)
        q = an.addMenu(tr("Sólidos"))
        A(q, "Zona de Brillouin, pontos k e superfície de Fermi…", lambda: reciprocal.ReciprocalDialog(self).show(), None, None, V)
        A(q, "Superfícies de sólidos: potencial médio e STM…", lambda: slabs.SlabDialog(self).show(), None, None, V)
        A(q, "Equação de estado: volume, compressão e fases…", lambda: solids.EquationDialog(self).show())
        A(q, "Constantes elásticas de sólidos…", lambda: solids.ElasticDialog(self).show())
        A(q, "Difração de raios X e de elétrons…", lambda: solids.DiffractionDialog(self).show(), None, None, V)
        q = an.addMenu(tr("Dados e relatório"))
        A(q, "Gráfico de dados…", lambda: dialogs.DataPlotDialog(self).show(), None, "plot")
        A(q, "Material suplementar…", lambda: studies.SupportingDialog(self).show(), None, None, V)
        A(an, "Calculadora: energia, redução, pKa e Marcus…", lambda: theory.CalculatorDialog(self).show())
        # Ferramentas
        self.modes = QActionGroup(self)
        for k, t, key, ic in (("select", "Selecionar", "S", "select"), ("distance", "Medir distância", "D", "distance"), ("angle", "Medir ângulo", "A", "angle"), ("dihedral", "Medir diedro", "T", "dihedral"), ("build", "Construir", "B", "edit")):
            a = A(fe, t, lambda on, k=k: on and self.set_mode(k), key, ic, E if k == "build" else V, True)
            a.setData(k)
            self.modes.addAction(a)
        self.modes.actions()[0].setChecked(True)
        A(fe, "Aparência das medidas…", lambda: dialogs.MeasureDialog(self).show())
        A(fe, "Apagar medidas", cur(lambda v: (v.viewer.clear_measures(), self._bind_side())), "Shift+D", None, V)
        fe.addSeparator()
        self.a_calc = A(fe, "Preparar cálculo…", lambda: self.prepare("xtb", "opt"), "Ctrl+J", "calc", V)
        for name, items in (("", (("Otimizar com xTB…", "xtb", "opt"), ("Frequências com xTB…", "xtb", "optfreq"), ("HF/DFT com PySCF…", "pyscf", "sp"))),
                            ("Reações e caminhos", (("Estado de transição…", "pyscf", "ts"), ("Caminho a partir da sela (IRC)…", "xtb", "irc"), ("Caminho entre duas estruturas (NEB)…", "xtb", "neb"), ("Varredura relaxada da seleção…", "xtb", "scan"),
                                                    ("Distorção e interação ao longo do caminho…", "xtb", "strain"), ("Cruzamento entre estados de spin (MECP)…", "pyscf", "mecp"))),
                            ("Estados excitados e espectros", (("UV-Vis e estados excitados (TD-DFT)…", "pyscf", "td"), ("Otimização de estado excitado…", "pyscf", "optx"), ("RMN (GIAO)…", "pyscf", "nmr"))),
                            ("Energia e propriedades", (("Energia CCSD(T)…", "pyscf", "sp:CCSD(T)"), ("CASSCF e NEVPT2…", "pyscf", "sp:CASSCF"), ("Energia de interação com BSSE…", "pyscf", "inter"), ("Reatividade: N, N + 1 e N − 1…", "pyscf", "react"),
                                                        ("Aromaticidade (NICS)…", "pyscf", "nics"), ("Acoplamento magnético J…", "pyscf", "j"))),
                            ("Entradas para outros programas", (("Entrada do ORCA…", "orca", "opt"), ("Entrada do Gaussian…", "gaussian", "opt")))):
            m = fe.addMenu(name) if name else fe
            for t, e, k in items:
                A(m, t, lambda e=e, k=k: self.prepare(e, k), None, None, V)
        A(fe, "Buscar confôrmeros com CREST…", lambda: self.prepare("crest", "conf"), None, None, V)
        A(fe, "Gerar confôrmeros (RDKit)…", self.generate_conformers, None, None, V)
        A(fe, "Cálculos em andamento", self.show_jobs)
        # Ajuda
        A(aj, "Manual", lambda: self.help("manual"), "F1")
        A(aj, "Atalhos de teclado", self.shortcuts)
        A(aj, "Formatos de arquivo", lambda: self.help("formatos"))
        A(aj, "Recursos e validação", lambda: self.help("recursos"))
        A(aj, "Limitações conhecidas", lambda: self.help("limitacoes"))
        A(aj, "Métodos e referências", lambda: self.help("ciencia"))
        A(aj, "Diagnóstico e programas externos…", lambda: dialogs.DiagnosticsDialog(self).exec())
        A(aj, "Sobre o LQCViw", self.about)
        # Barra
        t = self.addToolBar("Principal")
        t.setObjectName("principal")
        t.setMovable(False)
        t.setIconSize(QSize(22, 22))
        t.addActions([self.a_open, self.a_save])
        t.addSeparator()
        t.addActions([self.a_undo, self.a_redo])
        t.addSeparator()
        t.addActions(self.modes.actions())
        t.addSeparator()
        t.addAction(self.a_fit)
        b = QToolButton()
        b.setIcon(theme.icon("labels"))
        b.setToolTip("Rótulos")
        b.setMenu(lab)
        b.setPopupMode(QToolButton.InstantPopup)
        t.addWidget(b)
        b = QToolButton()
        b.setIcon(theme.icon("style"))
        b.setToolTip("Esquema visual")
        b.setMenu(self.schemes)
        b.setPopupMode(QToolButton.InstantPopup)
        t.addWidget(b)
        t.addActions([self.a_arrows, self.a_split, self.a_image])
        t.addSeparator()
        t.addActions([self.a_edit, self.a_calc])
        for a in t.actions():
            w = t.widgetForAction(a)
            if w is not None and not a.isSeparator():
                w.setAccessibleName(a.text() or "Rótulos")
        # A edição e a construção usam o mesmo desenho; na barra o rótulo distingue.
        t.widgetForAction(self.a_edit).setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        t.widgetForAction(self.a_arrows).setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        t.widgetForAction(self.a_calc).setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.modes.actions()[4].setIcon(theme.icon("bond"))
        self._recent()

    # Documentos -----------------------------------------------------------------------------------

    def views(self):
        return [a.widget(k) for a in self.areas for k in range(a.count())]

    def _area(self, view):
        return next((a for a in self.areas if a.indexOf(view) >= 0), None)

    def activate(self, view):
        a = self._area(view)
        if a is not None:
            a.setCurrentWidget(view)
            self._set_active(view)

    def add_view(self, view, area=None):
        a = area or (self._area(self.active) if self.active else None) or self.areas[0]
        k = a.addTab(view, view.doc.name)
        a.setTabToolTip(k, str(view.doc.path or view.doc.name))
        v = view.viewer
        v.selection_changed.connect(lambda: self._selected(view))
        v.measured.connect(lambda: self._selected(view, True))
        v.mode_left.connect(lambda: self.modes.actions()[0].setChecked(True))
        v.hovered.connect(self.atom.setText)
        v.camera_changed.connect(lambda: self._camera(view))
        v.gl_failed.connect(self.gl_failed)
        v.empty_clicked.connect(self.build.clicked_empty)
        v.atom_clicked.connect(self.build.clicked_atom)
        v.bond_drawn.connect(self.build.drew_bond)
        v.atoms_dragged.connect(lambda ids, d: view.session and view.session.move(ids, d, True))
        v.atoms_rotated.connect(lambda ids, ax, g: view.session and view.session.rotate(ids, ax, g, merge=True))
        v.drag_started.connect(lambda: view.session and view.session.break_merge())
        v.setContextMenuPolicy(Qt.CustomContextMenu)
        v.customContextMenuRequested.connect(lambda p: self._view_menu(view, p))
        view.message.connect(self.notify)
        view.edited.connect(lambda: self._edited(view))
        view.calc_changed.connect(lambda: self._calc_changed(view))
        self.center.setCurrentIndex(1)
        a.setCurrentWidget(view)
        self._add_tree(view)
        self._set_active(view)
        QTimer.singleShot(0, lambda: v.fit(True) if v.frame is not None and view.session is None else None)
        self._refresh()

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileNames(self, "Abrir", self.settings.value("ui/folder", str(Path.home())), registry.file_filter())
        if p:
            self.settings.setValue("ui/folder", str(Path(p[0]).parent))
            self.open_paths(p)

    def open_folder(self, folder=None):
        folder = folder or QFileDialog.getExistingDirectory(self, "Pasta de resultados", self.settings.value("ui/folder", str(Path.home())))
        if folder:
            self.settings.setValue("ui/folder", str(folder))
            opening.FolderDialog(self, folder).show()

    def open_bundle(self, paths=()):
        """Janela que reúne vários arquivos e pastas em um cálculo só."""
        d = BundleDialog(self, paths or ())
        d.show()
        return d

    def show_bundle(self, doc, replaces=None):
        """Abre um conjunto já montado. A lista de arquivos fica guardada, para os recentes e a recuperação da sessão."""
        b = doc.bundle
        old = replaces if replaces in self.views() else None
        p = old.doc.path if old is not None and old.doc.path is not None and data_dir() not in old.doc.path.parents else stored_path(doc.name, b.roots, b.excluded)
        try:
            bundle.save(p, doc.name, b.roots, b.excluded)
            doc.path = p
        except OSError as exc:
            log.warning("Conjunto não guardado: %s", exc)
            self.notify("A lista do conjunto não pôde ser guardada; use Salvar conjunto.")
        for v in [v for v in self.views() if v is old or doc.path is not None and v.doc.path == doc.path]:
            self.close_view(v, True)
        self._opened(doc, p)

    def save_bundle(self, view):
        b = view.doc.bundle
        p = self.save_name("Salvar conjunto", re.sub(r'[\\/:*?"<>|]', "_", view.doc.name) + bundle.SUFFIX, f"Conjunto do LQCViw (*{bundle.SUFFIX})")
        if not p:
            return
        if self._protected(p) and Path(p).resolve() != view.doc.path:
            self.error("Destino protegido", "Os arquivos originais abertos não são sobrescritos. Escolha outro nome.")
            return
        try:
            bundle.save(p, view.doc.name, b.roots, b.excluded)
        except OSError as exc:
            self.error("Conjunto não salvo", str(exc))
            return
        view.doc.path = Path(p)
        a = self._area(view)
        a.setTabToolTip(a.indexOf(view), p)
        self._remember(p)
        self.notify(f"Conjunto gravado em {p}. Abra esse arquivo para ter tudo de volta.")

    def _protected(self, p):
        """Se gravar em ``p`` apagaria um original aberto, inclusive os que formam um conjunto."""
        return any(Path(p).resolve() == q.resolve() for v in self.views() for q in v.doc.sources())

    def open_table(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir tabela de números", self.settings.value("ui/folder", str(Path.home())), "Texto com colunas (*.csv *.dat *.txt *.xvg *.gnu *.tsv);;Todos os arquivos (*)")
        if p:
            from ..io import columns
            self.run(f"Lendo {Path(p).name}", lambda k: columns.read(p), lambda t: dialogs.DataPlotDialog(self, p, t).show())

    def export_wavefunction(self):
        """WFX (orbitais ocupados) ou Molden (base e todos os orbitais), para Multiwfn, AIMAll, Critic2 e outros."""
        from ..io import aim
        from ..io.writers import atomic_write
        v = self.active
        c, w = v.calc, v.calc.wavefunction
        p = self.save_name("Exportar função de onda", v.doc.stem + ".molden", "Molden (*.molden);;WFX (*.wfx)")
        if not p:
            return
        if self._protected(p):
            self.error("Destino protegido", "Os arquivos originais abertos não são sobrescritos. Escolha outro nome.")
            return
        make = (lambda k: atomic_write(p, aim.wfx(w, v.doc.stem, c.energy, c.charge))) if p.lower().endswith(".wfx") else (lambda k: atomic_write(p, aim.molden(w, v.doc.stem)))
        self.run("Gravando função de onda", make, lambda _: self.notify(f"Função de onda gravada em {p}"), lambda e: self.error("Função de onda não exportada", e))

    def open_adts(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta de resultados do ADTS", self.settings.value("ui/folder", str(Path.home())))
        if d:
            self.open_paths([d])

    def open_paths(self, paths, then=None):
        for p in paths:
            p = Path(p)
            if p.suffix.lower() == ".bxsf":
                reciprocal.ReciprocalDialog(self, p).show()
                continue
            if p.is_file() and freeenergy.freeenergy.is_hills(p):
                freeenergy.FreeEnergyDialog(self, p).show()
                continue
            if p.suffix == ".lqcproj":
                self._project_load(p)
                continue
            if p.is_dir() and not any((p / n).is_file() for n in ("network/network.json", "results/network/network.json")) and registry.adts_result(p) is None:
                self.open_folder(p)
                continue
            have = next((v for v in self.views() if v.doc.path is not None and v.session is None and v.doc.path == p), None)
            if have is not None:
                self.activate(have)
                continue

            self._load(p, lambda doc, p=p: self._opened(doc, p, then))

    def _opened(self, doc, p, then=None):
        """Mostra em uma aba um documento já lido."""
        v = DocView(doc, self.default_style)
        self.add_view(v)
        self._remember(p)
        look = self._scenes.pop(str(p), None) or self.project.view.get("cenas", {}).get(str(p))
        if look:
            QTimer.singleShot(0, lambda: (v.set_scene(look), self._bind_side() if self.active is v else None))      # depois do enquadramento inicial
        extra = f" Aviso: {doc.warnings[0]}" if doc.warnings else ""
        p = next((q for c in reversed(doc.calculations) for q in [stationary_point(c)] if q is not None and (q.kind != "mínimo" or q.level == "warn")), None)
        net = next((c.network for c in doc.calculations if c.network is not None), None)
        sure = 0 if net is None else sum(e.status == "certificado" for e in net.edges)
        found = f" {many(len(net.routes), 'rota')}" + (f" e {many(sure, 'sela certificada')}" if sure else "") + "." if net is not None else f" {p.title}." if p is not None else ""
        self.notify(f"{doc.name}: {doc.format}." + found + extra)
        if then:
            then(self.active)

    def _load(self, p, done, title="Abrindo", topology=None, tool=None, ask=False):
        """Lê um arquivo em segundo plano. Uma trajetória sem elementos pede a estrutura e tenta de novo; com ``ask``, os elementos
        escolhidos antes para os tipos do LAMMPS voltam à pergunta, para poderem ser corrigidos."""
        known = self.settings.value("ui/topologies", {}) or {}
        top = topology or known.get(str(p))
        top = top if top and (is_choice(top) or Path(top).is_file()) else None
        before = unpack(top) if ask and not topology and is_choice(top) else {}
        top = None if before else top

        def work(k):
            try:
                return convert.load(p, tool, k.report, k.is_cancelled) if tool else registry.load(p, k.report, k.is_cancelled, top)
            except (NeedsTopology, NeedsElements, convert.NeedsConversion) as exc:
                return exc

        def got(r):
            if isinstance(r, NeedsTopology):
                self._ask_topology(p, str(r), lambda t: self._load(p, done, title, t))
                return
            if isinstance(r, NeedsElements):
                r.found.update({t: s for t, s in before.items() if t in r.types})
                said = opening.ask_elements(self, p, r)
                if said:
                    self._load(p, done, title, said)
                return
            if isinstance(r, convert.NeedsConversion):
                if self._converts(r):
                    self._load(p, done, title, None, r.tool)
                return
            if topology:
                self.settings.setValue("ui/topologies", dict(list({**known, str(p): str(topology)}.items())[-50:]))
            done(r)
        self.run(f"{title} {p.name}", work, got, lambda e: "não reconhecido" in e and opening.ask_table(self, p, e) or self.error(f"Não foi possível abrir {p.name}", e))

    def _converts(self, r):
        """Pede o sim antes de rodar o utilitário do ORCA ou do Gaussian; vale para a sessão inteira, por utilitário."""
        if r.tool in self._allowed_tools:
            return True
        m = QMessageBox(QMessageBox.Question, f"Converter binário do {r.program}", f"{r.path.name} é um binário do {r.program}. Rodar {Path(r.tool).name} para abri-lo?", QMessageBox.Cancel, self)
        m.setInformativeText(f"Programa: {r.tool}\nA conversão usa uma cópia em pasta temporária; o original não é alterado. A resposta vale até fechar o LQCViw.")
        b = m.addButton("Converter e abrir", QMessageBox.AcceptRole)
        m.setDefaultButton(b)
        m.exec()
        if m.clickedButton() is b:
            self._allowed_tools.add(r.tool)
            return True
        return False

    def _ask_topology(self, p, why, then):
        m = QMessageBox(QMessageBox.Question, "Estrutura da trajetória", f"{p.name}: {why}", QMessageBox.Cancel, self)
        b = m.addButton("Escolher estrutura…", QMessageBox.AcceptRole)
        m.setDefaultButton(b)
        m.exec()
        if m.clickedButton() is b:
            f, _ = QFileDialog.getOpenFileName(self, "Estrutura do mesmo sistema", str(p.parent), "Estruturas (" + " ".join("*" + e for e in TOPOLOGIES) + ");;Todos os arquivos (*)")
            if f:
                then(f)

    def reload(self, v=None):
        v = v or self.active
        if v is None or v.doc.path is None or v.session is not None:
            return
        cam, st, k = v.viewer.camera.copy(), v.viewer.style_, v.doc.calculations.index(v.calc)
        path, a = v.doc.path, self._area(v)

        def done(doc):
            n = DocView(doc, st)
            i = a.indexOf(v)
            front, key = self.active, getattr(v, "panel", None)
            n.panel = key
            self.close_view(v, True)
            self.add_view(n, a)
            a.tabBar().moveTab(a.indexOf(n), i)
            if k < len(doc.calculations) and doc.calculations[k].frames:
                n.set_calc(doc.calculations[k])
            if front is not v:
                self.activate(front)
            QTimer.singleShot(0, lambda: (setattr(n.viewer, "camera", cam), n.viewer.update_view()))
            self.notify(f"{doc.name} recarregado.")
        self._load(path, done, "Recarregando", ask=True)

    def close_view(self, view, force=False):
        if view is None:
            return True
        if view.session is not None and view.unsaved and not force:
            r = QMessageBox.question(self, "Estrutura não salva", f"Salvar as alterações de {view.doc.name}?", QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel or r == QMessageBox.Save and not self.export_structure(False, view):
                return False
        view.vibration.stop()
        view.nav.stop()
        a = self._area(view)
        for p in [*self.panels.values(), *self.side.values()]:
            if p.view is view:
                p.view = None
        if self._plot_owner is not None and self._plot_owner.view is None:
            self._plot_owner = None
        a.removeTab(a.indexOf(view))
        for i in range(self.tree.topLevelItemCount()):
            if self.tree.topLevelItem(i).data(0, Qt.UserRole)[0] is view:
                self.tree.takeTopLevelItem(i)
                break
        view.viewer.dispose()
        view.deleteLater()
        if self.active is view:
            self.active = None
            nxt = a.currentWidget() or next(iter(self.views()), None)
            if nxt is not None:
                self._set_active(nxt)
        if self.areas[1].count() == 0:
            self.areas[1].hide()
            self.a_split.blockSignals(True)
            self.a_split.setChecked(False)
            self.a_split.blockSignals(False)
        if not self.views():
            self.center.setCurrentIndex(0)
            self._hide_chart()
        self._refresh()
        return True

    def _tab_changed(self, a):
        if a.currentWidget() is not None:
            self._set_active(a.currentWidget())

    def _set_active(self, view):
        if view is self.active or view is None:
            return
        self.a_chart.setChecked(False)          # outro documento: o modelo volta a aparecer
        old = self.active
        if old is not None:
            old.nav.stop()
        for p in self.panels.values():
            if p.isVisible() and p.view is old and old is not None:
                p.leave()
        self.active = view
        if view.session is None and self.modes.checkedAction() and self.modes.checkedAction().data() == "build":
            self.modes.actions()[0].setChecked(True)
        view.viewer.set_mode(self.modes.checkedAction().data() if self.modes.checkedAction() else "select")
        self._select_tree(view)
        key = getattr(view, "panel", None) or self._first(view)
        self.show_panel(key, raise_=False)
        self._bind_side()
        self._refresh()

    @staticmethod
    def _first(view):
        av = available(view.doc, view.calc)
        return next((k for k in ("network", "ensemble", "vibrations", "geometries") if k in av), "summary")

    def new_document(self, frame, bonds, name, charge=None, mult=None):
        s = EditSession(frame, bonds, charge, mult)
        c = Calculation("Estrutura em edição", "estrutura", [s.frame], charge=s.state.charge, multiplicity=s.state.multiplicity)
        d = Document(None, "LQCViw", __version__, "Estrutura editada", [c], name=name, text=False)
        v = DocView(d, self.default_style, s)
        self.add_view(v)
        self.modes.actions()[4].setChecked(True)
        self.bar.setCurrentIndex(3)
        self._bind_side()
        return v

    def new_structure(self):
        n = 1 + sum(v.doc.name.startswith("Nova estrutura") for v in self.views())
        return self.new_document(Frame([], np.zeros((0, 3))), [], f"Nova estrutura {n}")

    def edit_structure(self):
        v = self.active
        if v is None or v.session is not None:
            self.bar.setCurrentIndex(3)
            return
        f = v.viewer.frame if v.periodic != {"mode": "file", "n": (1, 1, 1)} else v.frame
        cam = v.viewer.camera.copy()
        b = [q for q in v.viewer.bonds if q.kind not in ("hbond", "contact")]
        n = self.new_document(f.copy(bonds=None), b, f"{v.doc.stem} (editado)", v.calc.charge, v.calc.multiplicity)
        if v.periodic["n"] == (1, 1, 1):
            QTimer.singleShot(0, lambda: (setattr(n.viewer, "camera", cam), n.viewer.update_view()))
        self.notify("Cópia aberta para edição; o arquivo original não é alterado.")

    def new_ensemble(self, frames, name, calc=None, kind="ensemble", note=""):
        """Documento derivado com várias geometrias."""
        if kind == "ensemble":
            for k, f in enumerate(frames):
                f.label = f"Confôrmero {k + 1}"
        e = [f.energy for f in frames]
        p = Path_(kind, frames, np.arange(1, len(frames) + 1.0), "Confôrmero" if kind == "ensemble" else "Ponto", np.array(e) if None not in e else None, note=note) if len(frames) > 1 and kind else None
        c = Calculation(name, {"ensemble": "ensemble", "md": "trajetória", "irc": "caminho"}.get(kind, "estrutura"), frames, path=p)
        if calc is not None:
            c.charge, c.multiplicity, c.method, c.basis, c.solvation = calc.charge, calc.multiplicity, calc.method, calc.basis, calc.solvation
        self.add_view(DocView(Document(None, "LQCViw", __version__, "Derivado de " + (self.active.doc.name if self.active else "cálculo"), [c], name=name, text=False), self.default_style))

    def open_overlay(self, a, b, g, coords):
        """Sobreposição: a primeira estrutura mantém as cores; a segunda aparece em cor única."""
        f = a.frame
        n = len(f.numbers)
        ba = [q for q in a.bonds_for(f) if q.kind not in ("hbond", "contact")]
        from ..core.bonding import perceive
        from ..core.model import Bond
        gb = perceive(g.copy(coords=coords))
        fr = Frame(np.concatenate([f.numbers, g.numbers]), np.vstack([f.coords, coords]), label="Sobreposição", bonds=[Bond(**vars(q)) for q in ba] + [Bond(q.a + n, q.b + n, q.order, q.kind, q.source) for q in gb])
        c = Calculation("Sobreposição", "sobreposição", [fr])
        v = DocView(Document(None, "LQCViw", __version__, "Sobreposição", [c], name=f"{a.doc.stem} × {b.doc.stem}", text=False), self.default_style)
        v._bond_cache[id(fr)] = fr.bonds
        v.viewer.style_.show_hbonds = False
        v.viewer.overrides = AtomOverrides(colors={i: (0.93, 0.55, 0.16) for i in range(n, 2 * n)})
        v.viewer.style_.representation = "stick"
        v.show_frame(0)
        self.add_view(v)

    # Árvore ---------------------------------------------------------------------------------------

    def _add_tree(self, view):
        d = view.doc
        top = QTreeWidgetItem(self.tree, [d.name])
        top.setIcon(0, theme.icon("edit" if view.session is not None else "file"))
        top.setToolTip(0, str(d.path or d.format))
        top.setData(0, Qt.UserRole, (view, None, None))
        many = len(d.calculations) > 1
        if view.session is None and any(c.is_ts for c in d.calculations):
            top.setText(0, d.name + " ‡")
            top.setToolTip(0, f"{d.path or d.format}\nEstado de transição: uma frequência imaginária")
        for c in d.calculations:
            p = top
            if many:
                p = QTreeWidgetItem(top, [c.title + (" ‡" if c.is_ts else "") + ("" if c.status in ("concluído", "não informado") else f" ({c.status})")])
                p.setIcon(0, theme.icon("warning" if c.status in ("falhou", "incompleto") else "step"))
                p.setData(0, Qt.UserRole, (view, c, None))
            elif c.status in ("falhou", "incompleto"):
                top.setIcon(0, theme.icon("warning"))
                top.setToolTip(0, f"{d.path or ''}\nCálculo {c.status}")
            if view.session is None:
                for k in available(d, c):
                    t = self.panels[k].title
                    n = len(c.path.frames if c.path is not None and c.path.frames else c.frames) if k in ("geometries", "ensemble") else len(c.modes.freqs) if k == "vibrations" else None
                    i = QTreeWidgetItem(p, [t + (f" ({n}" + (f", {len(c.modes.imaginary)} imag." if k == "vibrations" and c.modes.imaginary else "") + ")" if n else "")])
                    i.setIcon(0, theme.icon(ICON[k]))
                    i.setData(0, Qt.UserRole, (view, c, k))
            p.setExpanded(c is view.calc)
        top.setExpanded(True)

    def stationary_changed(self, view):
        """O limite de ruído mudou: a árvore refaz a marca de sela deste documento."""
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top.data(0, Qt.UserRole)[0] is view:
                top.setText(0, view.doc.name + (" ‡" if any(c.is_ts for c in view.doc.calculations) else ""))
                for q in self._items(top):
                    v, c, k = q.data(0, Qt.UserRole)
                    if c is not None and k is None:
                        q.setText(0, c.title + (" ‡" if c.is_ts else ""))

    def _items(self, item=None):
        r = item or self.tree.invisibleRootItem()
        for i in range(r.childCount()):
            yield r.child(i)
            yield from self._items(r.child(i))

    def _select_tree(self, view):
        cur = self.tree.currentItem()
        if cur is not None and cur.data(0, Qt.UserRole)[0] is view:
            return
        for i in range(self.tree.topLevelItemCount()):
            t = self.tree.topLevelItem(i)
            if t.data(0, Qt.UserRole)[0] is view:
                self.tree.blockSignals(True)
                self.tree.setCurrentItem(t)
                self.tree.blockSignals(False)

    def _tree_changed(self, item, _=None):
        if item is None:
            return
        view, c, key = item.data(0, Qt.UserRole)
        if view.isHidden() and self._area(view) is None:
            return
        self.activate(view)
        if c is not None and view.calc is not c:
            view.set_calc(c)
        if key:
            self.show_panel(key)
        elif c is not None:
            self.show_panel("summary")

    def _tree_open(self, item, _):
        view, c, key = item.data(0, Qt.UserRole)
        if key in (None, "summary") and c is not None and c.line:
            view.show_source(c.line)

    def _tree_menu(self, pos):
        i = self.tree.itemAt(pos)
        if i is None:
            return
        view, c, _ = i.data(0, Qt.UserRole)
        m = QMenu(self)
        if c is not None and c.line:
            m.addAction("Ver no arquivo original", lambda: view.show_source(c.line))
        m.addAction("Editar estrutura", self.edit_structure)
        m.addAction("Mover para o outro lado", self.move_other)
        if view.doc.path is not None:
            m.addAction("Copiar caminho", lambda: QApplication.clipboard().setText(str(view.doc.path)))
        m.addSeparator()
        m.addAction("Fechar", lambda: self.close_view(view))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _filter(self, text):
        t = text.lower()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            d = top.data(0, Qt.UserRole)[0].doc
            hay = " ".join([d.name, d.program, *(f"{c.title} {c.kind} {c.level or ''}" for c in d.calculations)]).lower()
            top.setHidden(t not in hay)

    # Painéis --------------------------------------------------------------------------------------

    def show_panel(self, key, raise_=True):
        if self.active is None:
            return
        av = available(self.active.doc, self.active.calc)
        if key not in av:
            key = self._first(self.active) if self._first(self.active) in av else "summary"
        w = self.panels[key]
        cur = next((p for k, p in self.panels.items() if self.data.currentWidget() is self.data_wrap[k]), None)
        if cur is not None and cur.view is not None and (cur is not w or cur.view is not self.active):
            cur.leave()
        self.active.panel = key
        self.data.setCurrentWidget(self.data_wrap[key])
        if raise_ or self.active.session is None and self.bar.currentIndex() == 3:
            self.bar.setCurrentIndex(0)
            self.dock_side.show()
        w.bind(self.active)
        self.show_plot(w)

    def _calc_changed(self, view):
        if view is self.active:
            key = getattr(view, "panel", None)
            self.show_panel(key if key in available(view.doc, view.calc) else "summary", False)
            self._refresh()

    def show_plot(self, panel, keep=False):
        p = panel.plot()
        self._custom_pick = None
        self._plot_owner = panel if p is not None else None
        self.chart.set_has_map(p is not None and panel.chart3d(self.map))
        self.chart.follow(self.active)
        if p is None:
            self._hide_chart()
            return
        self.plot.set_plot(p, keep)
        self._plot_tools()
        self._show_chart()

    def owner(self):
        """Painel dono do gráfico à vista, ou None."""
        return self._plot_owner

    def _plot_tools(self):
        self._grow_chart()
        self.pin.setEnabled(self.plot.can_pin() and len(self.plot.pins) < 6)
        self.tools.want(self.unpin, bool(self.plot.pins))
        self.peaks.setEnabled(self.plot.can_pin())

    def _peaks(self, on):
        self.plot.opts.peaks = on
        self.plot.update()

    def _pin(self):
        self.plot.pin(self.active.doc.name if self.active else self.plot.plot.title)
        w = self.panels["geometries"]
        route = w.route() if self._plot_owner is w else None
        if route is not None:               # o mesmo caminho, com a mesma cor, continua no mapa
            self.pinned.append((self.plot.pins[-1][2], route))
        self._plot_tools()
        self.notify("Curva fixada: abra outro documento para sobrepor.")

    def _unpin(self):
        self.plot.unpin()
        self.pinned = []
        self._plot_tools()
        if self._plot_owner is not None:
            self._plot_owner.refresh_plot(True)

    def show_custom_plot(self, plot, pick=None):
        self._plot_owner, self._custom_pick = None, pick
        self.chart.set_has_map(False)
        self.plot.set_plot(plot)
        self._plot_tools()
        self._show_chart()

    def _picked(self, ident):
        if self._custom_pick:
            self._custom_pick(ident)
        elif self._plot_owner is not None:
            self._plot_owner.picked(ident)

    def _chart_table(self, text):
        rows = [r.split(";") for r in text.splitlines()]
        d = dialogs.Dialog(self, "Dados do gráfico", (560, 520))
        t = W.Table([h.replace("[", "(").replace("]", ")") for h in rows[0]], sort=False)
        t.fill([[(float(v), 0 if "." not in v else 6) if re.fullmatch(r"-?[\d.]+(e[-+]?\d+)?|nan|-?inf", v) else v for v in r] for r in rows[1:20001]])
        d.box.addWidget(t, 1)
        d.buttons(None)
        d.exec()

    def _side_changed(self, k):
        self.pages.setCurrentIndex(k)
        self._bind_side()

    def _bind_side(self):
        k = self.bar.currentIndex()
        if k and self.active is not None:
            list(self.side.values())[k - 1].bind(self.active)
        self.bar.setTabEnabled(3, self.active is not None and self.active.session is not None)

    def _selected(self, view, show=False):
        if view is not self.active:
            self.activate(view)
        if show:
            self.bar.setCurrentIndex(1)
        if self.bar.currentIndex() == 1:
            self.selection.bind(view)
        self._refresh()

    def _edited(self, view):
        view.calc.frames = [view.session.frame]
        view.calc.charge, view.calc.multiplicity = view.session.state.charge, view.session.state.multiplicity
        a = self._area(view)
        if a is not None:
            a.setTabText(a.indexOf(view), view.doc.name + (" •" if view.unsaved else ""))
        if view is self.active:
            self._bind_side()
            if self.bar.currentIndex() == 0:
                self.show_panel("summary", False)
            self._refresh()

    def _refresh(self):
        for x in (self.bar, self.pages):
            x.setVisible(self.active is not None)
        v = self.active
        av = available(v.doc, v.calc) if v is not None else []
        s = v.session if v is not None else None
        for a, need in self._needs:
            on = v is not None
            if need == "edit":
                on = s is not None
            elif need == "undo":
                on = bool(s and s.undo_stack)
            elif need == "redo":
                on = bool(s and s.redo_stack)
            elif need == "select":
                on = bool(v and v.viewer.selection)
            elif need == "frames":
                on = bool(v and s is None and len(v.frames) > 1)
            elif need == "wavefunction":
                on = bool(v and s is None and v.calc is not None and v.calc.wavefunction is not None)
            elif need == "file":
                on = bool(v and v.doc.path is not None and s is None)
            elif need.startswith("panel:"):
                on = need[6:] in av and s is None
            a.setEnabled(on)
        for m in self._panel_menus:
            m.menuAction().setEnabled(any(a.isEnabled() for a in m.actions()))
        self.a_undo.setText("Desfazer" + (f" {s.undo_stack[-1][0].lower()}" if s and s.undo_stack else ""))
        self.a_redo.setText("Refazer" + (f" {s.redo_stack[-1][0].lower()}" if s and s.redo_stack else ""))
        self.dock_side.setEnabled(v is not None)
        self.bar.setTabEnabled(3, s is not None)
        self.setWindowTitle((v.doc.name + " — " if v is not None else "") + "LQCViw")

    # Tarefas e mensagens --------------------------------------------------------------------------

    def run(self, title, fn, done=None, failed=None):
        k = tasks.Task(title, fn)
        self._running.append(k)
        k.setParent(None)
        k.done.connect(lambda r: self._guard(done, r) if done else None)
        k.failed.connect(failed or (lambda e: self.error(title, e)))
        k.cancelled.connect(lambda: self.notify(f"{title}: cancelado."))
        k.progress.connect(lambda x: self._progress(k, x))
        k.finished.connect(lambda: self._task_done(k))
        self._progress(k, 0)
        return tasks.start(k)

    def _guard(self, fn, r):
        try:
            fn(r)
        except Exception as exc:
            log.exception("Falha ao aplicar o resultado")
            self.error("Falha interna", str(exc))

    def _progress(self, k, x):
        if k not in self._running:
            return
        self.busy.setText(k.title)
        self.prog.setRange(0, 0 if x <= 0 else 1000)
        self.prog.setValue(int(1000 * x))
        for w in (self.busy, self.prog, self.stop):
            w.show()

    def _task_done(self, k):
        if k in self._running:
            self._running.remove(k)
        if self._running:
            self.busy.setText(self._running[-1].title)
        else:
            for w in (self.busy, self.prog, self.stop):
                w.hide()

    def notify(self, text):
        self.msg.setText(text)
        self.msg.setToolTip(text)

    def gl_failed(self, reason):
        """Um único aviso por sessão, com a saída possível: desenhar pelo processador."""
        self.notify("Modelo 3D indisponível. Tabelas, gráficos e cálculos continuam funcionando.")
        if self._gl_warned:
            return
        self._gl_warned = True
        soft = self.settings.value("ui/software", False, bool)
        m = QMessageBox(QMessageBox.Warning, "Modelo 3D indisponível", "O modelo 3D não pôde ser iniciado neste computador.", QMessageBox.Close, self)
        m.setInformativeText("O desenho pelo processador já está ligado. Copie o relatório em Ajuda, Diagnóstico e programas externos." if soft else
                             "O LQCViw pode desenhar pelo processador, sem usar a placa de vídeo. Fica mais lento em estruturas grandes. A mudança vale na próxima abertura do programa.")
        m.setDetailedText(reason)
        m.setAttribute(Qt.WA_DeleteOnClose)
        if not soft:
            m.addButton("Desenhar pelo processador", QMessageBox.AcceptRole).clicked.connect(
                lambda: (self.settings.setValue("ui/software", True), self.notify("Feche e abra o LQCViw para usar o desenho pelo processador.")))
        m.open()

    def error(self, title, text):
        log.warning("%s: %s", title, text)
        self.notify(f"{title}: {text}")
        m = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.open()

    def save_name(self, title, name, filters):
        """Nome de destino com a extensão do filtro escolhido; o próprio diálogo confirma substituições."""
        p, f = QFileDialog.getSaveFileName(self, title, str(Path(self.settings.value("ui/out", str(Path.home()))) / name), filters)
        if not p:
            return None
        if not Path(p).suffix and "*." in f:
            p += "." + f.split("*.")[1].split(")")[0].split()[0]
        self.settings.setValue("ui/out", str(Path(p).parent))
        return p

    # Comandos -------------------------------------------------------------------------------------

    def set_mode(self, k):
        if self.active is None:
            return
        for v in self.views():
            v.viewer.set_mode(k if k != "build" or v.session is not None else "select")
        if k == "build":
            self.bar.setCurrentIndex(3)
            self._bind_side()
            self.build._tool(self.build.tool.currentData())
        elif k != "select":
            self.active.show_model()
            self.active.viewer.setFocus()

    def _erase(self):
        v = self.active.viewer
        if v.measure_chosen is not None and not v.selection:
            v.drop_measure(v.measure_chosen)
        else:
            self.build._do(lambda s: s.delete(v.selection))

    def _undo(self, redo):
        s = self.active.session
        t = s.redo() if redo else s.undo()
        if t:
            self.notify(("Refeito: " if redo else "Desfeito: ") + t)

    def _style(self, k, val):
        setattr(self.active.viewer.style_, k, val)
        self.active.show_frame(self.active.index)
        self._bind_side()

    def _flip(self, k):
        self._style(k, not getattr(self.active.viewer.style_, k))

    def _labels(self, k):
        self.active.viewer.labels = k
        self.active.viewer.refresh()
        self._bind_side()

    def _lengths(self):
        v = self.active.viewer
        v.bond_lengths = not v.bond_lengths
        v.refresh()
        self._bind_side()

    def _play(self):
        if self.active and self.active.nav.n > 1:
            self.active.nav.toggle()

    def _look_plane(self):
        s, x = self.active.viewer.selection, self.active.viewer.frame.coords
        if len(s) != 3:
            self.notify("Selecione exatamente três átomos.")
            return
        n = np.cross(x[s[1]] - x[s[0]], x[s[2]] - x[s[0]])
        if np.linalg.norm(n) < 1e-6:
            self.notify("Os três átomos são colineares.")
            return
        self.active.viewer.look(n, x[s[1]] - x[s[0]])

    def _look_bond(self):
        s, x = self.active.viewer.selection, self.active.viewer.frame.coords
        if len(s) != 2:
            self.notify("Selecione exatamente dois átomos.")
            return
        self.active.viewer.look(x[s[0]] - x[s[1]], (0, 0, 1))

    def toggle_split(self, on):
        if on:
            v = self.active
            if v is None or len(self.views()) < 2:
                self.notify("Abra dois documentos para comparar lado a lado.")
                self.a_split.setChecked(False)
                return
            self.areas[1].show()
            self._move(v, self.areas[1])
            self.split.setSizes([1000, 1000])
        else:
            for v in [self.areas[1].widget(k) for k in range(self.areas[1].count())]:
                self._move(v, self.areas[0])
            self.areas[1].hide()

    def _move(self, v, area):
        a = self._area(v)
        if a is area:
            return
        cam = v.viewer.camera.copy()
        t = a.tabText(a.indexOf(v))
        a.removeTab(a.indexOf(v))
        area.addTab(v, t)
        area.setCurrentWidget(v)
        v.viewer.camera = cam
        v.viewer.refresh()

    def move_other(self):
        v = self.active
        if len(self.views()) < 2:
            self.notify("Abra dois documentos para comparar lado a lado.")
            return
        o = self.areas[1] if self._area(v) is self.areas[0] else self.areas[0]
        self.areas[1].show()
        self._move(v, o)
        both = all(a.count() for a in self.areas)
        if not self.areas[1].count():
            self.areas[1].hide()
        elif not self.areas[0].count():
            self.toggle_split(False)
        self.a_split.blockSignals(True)
        self.a_split.setChecked(both)
        self.a_split.blockSignals(False)
        if both:
            self.split.setSizes([1000, 1000])

    def _set_sync(self, on):
        self._sync = on
        if on and self.active is not None:
            self._camera(self.active)

    def _camera(self, view):
        """Mesma orientação nas duas vistas; cada uma mantém o próprio centro."""
        if not self._sync or self._syncing:
            return
        self._syncing = True
        for a in self.areas:
            o = a.currentWidget()
            if o is not None and o is not view:
                c = o.viewer.camera
                c.quat, c.scale, c.ortho = view.viewer.camera.quat.copy(), view.viewer.camera.scale, view.viewer.camera.ortho
                o.viewer.update_view()
        self._syncing = False

    def _zoom_chart(self, on):
        """O gráfico ocupa a janela inteira; desligar repõe a disposição de antes."""
        if on == (self._unzoomed is not None):
            return
        if on:
            if self.a_focus.isChecked():
                self.a_focus.setChecked(False)
            self._unzoomed = self.saveState(3)
            self.dock_plot.setFloating(False)
            for d in (self.dock_files, self.dock_side, self.dock_jobs):
                d.hide()
            self.center.hide()
            self.dock_plot.show()
        else:
            state, self._unzoomed = self._unzoomed, None
            self.center.show()
            self.restoreState(state, 3)
        self.chart.enlarge(on)

    def _hide_chart(self):
        self.a_chart.setChecked(False)
        self.a_chart.setEnabled(False)
        self.dock_plot.hide()

    def _show_chart(self):
        self.a_chart.setEnabled(True)
        self.dock_plot.show()
        self.dock_plot.raise_()

    def _chart_mode(self, _=None):
        self.settings.setValue("ui/chart", self.chart.mode)
        self._grow_chart()

    def _grow_chart(self):
        """O mapa e as figuras quadradas pedem mais altura do que um perfil."""
        if (self.chart.solid.isVisible() or self.plot.plot.heat is not None) and self.chart.pair.height() < 400 and self._unzoomed is None:
            QTimer.singleShot(0, lambda: self.resizeDocks([self.dock_plot], [430], Qt.Vertical))

    def _focus(self, on):
        if on:
            self.a_chart.setChecked(False)
            self._before = self.saveState(3)
            for d in (self.dock_files, self.dock_side, self.dock_plot, self.dock_jobs):
                d.hide()
        elif getattr(self, "_before", None) is not None:
            self.restoreState(self._before, 3)

    def set_arrows(self, how):
        """Setas do movimento: ``off`` esconde, ``mode`` e ``speed`` escolhem o tipo, ``on`` volta ao último tipo escolhido."""
        MOTION.arrows = how != "off"
        if how in ("mode", "speed"):
            MOTION.sense = how == "speed"
        self.settings.setValue("ui/arrows", MOTION.arrows)
        self.settings.setValue("ui/arrows_speed", MOTION.sense)
        self._arrows_state()
        for v in self.views():
            v.show_arrows()

    def _arrows_state(self):
        """O menu, a barra e os painéis mostram sempre a mesma escolha."""
        net, combos = self.panels["network"].arrows, (self.panels["vibrations"].arrows, self.display.arrows)
        self.a_arrows.setChecked(MOTION.arrows)     # sem bloquear sinais: o botão da barra e o menu se redesenham por eles
        for w in (net, *combos):
            w.blockSignals(True)
        net.setChecked(MOTION.arrows)
        for w in combos:
            w.setCurrentIndex(w.findData("off" if not MOTION.arrows else "speed" if MOTION.sense else "mode"))
        for w in (net, *combos):
            w.blockSignals(False)

    def _dark(self, on):
        theme.apply(QApplication.instance(), theme.DARK if on else theme.LIGHT)
        self.settings.setValue("ui/dark", on)
        for w in self.findChildren(PlotWidget):
            w.update()
        for v in [*self.views(), self.chart]:
            v.nav.setStyleSheet(f"#nav {{ border-top: 1px solid {theme.current.line}; background: {theme.current.panel}; }}")
        for w in QApplication.allWidgets():
            w.update()

    def set_default_style(self, st):
        self.default_style = st.copy()
        self.settings.setValue("view/style", json.dumps(st.to_dict()))
        self.notify("Aparência gravada como padrão para novos documentos.")

    def _load_style(self):
        s = self.settings.value("view/style")
        if s:
            try:
                self.default_style = Style.from_dict(json.loads(s))
            except (ValueError, TypeError, KeyError, AttributeError):
                log.warning("Aparência padrão inválida; usando a original.")

    # Esquemas visuais -----------------------------------------------------------------------------

    def user_schemes(self):
        """Esquemas gravados por quem usa: {nome: dicionário}. Entradas inválidas são ignoradas."""
        try:
            d = json.loads(self.settings.value("view/schemes") or "{}")
        except ValueError:
            log.warning("Esquemas visuais gravados estão ilegíveis.")
            return {}
        out = {}
        for k, v in d.items():
            try:
                Style.from_dict(v)
                out[k] = v
            except (ValueError, TypeError, KeyError, AttributeError):
                log.warning("Esquema visual inválido ignorado: %s", k)
        return out

    def _store_schemes(self, d):
        self.settings.setValue("view/schemes", json.dumps(d))
        self._scheme_menu()

    def save_scheme(self, name=None):
        """Grava a aparência atual como esquema próprio."""
        if name is None:
            name, ok = QInputDialog.getText(self, "Gravar esquema", "Nome do esquema visual:")
            if not ok:
                return
        name = name.strip()
        if not name or name in PRESETS:
            self.error("Esquema não gravado", "Escolha um nome que não esteja vazio nem seja o de um esquema do LQCViw.")
            return
        d = self.user_schemes()
        d[name] = self.active.viewer.style_.to_dict()
        self._store_schemes(d)
        self._bind_side()
        self.notify(f"Esquema “{name}” gravado.")

    def delete_scheme(self, name):
        d = self.user_schemes()
        if d.pop(name, None) is not None:
            self._store_schemes(d)
            self._bind_side()
            self.notify(f"Esquema “{name}” apagado.")

    def apply_scheme(self, name):
        view = self.active
        if view is None:
            return
        st, old = scheme(name, self.user_schemes()), view.viewer.style_
        for k in CONTENT:
            setattr(st, k, getattr(old, k))
        view.viewer.style_ = st
        if view.mode_index is not None:
            view.pose(view._phase)          # as setas saem da superfície do átomo, que mudou de raio
        view.viewer.refresh()
        self._bind_side()
        self.notify(f"Esquema visual: {name}.")

    def _scheme_menu(self):
        m = self.schemes
        m.clear()
        self._needs = [(a, n) for a, n in self._needs if a not in self._scheme_acts]
        self._scheme_acts = []

        def add(menu, text, slot):
            a = self._act(menu, text, slot, None, None, "view")
            a.setEnabled(self.active is not None)
            self._scheme_acts.append(a)
        add(m, "Galeria com a estrutura atual…", self.scheme_gallery)
        m.addSeparator()
        mine = self.user_schemes()
        for group, names in {**SCHEMES, **({"Meus esquemas": mine} if mine else {})}.items():
            sub = m.addMenu(tr(group))
            for n in names:
                add(sub, n, lambda n=n: self.apply_scheme(n))
        m.addSeparator()
        add(m, "Gravar aparência atual como esquema…", self.save_scheme)
        add(m, "Usar aparência atual como padrão", lambda: self.set_default_style(self.active.viewer.style_))

    def scheme_gallery(self):
        f = self.active.viewer.frame
        if f is None or not len(f.numbers):
            self.notify("A galeria mostra a estrutura atual, que ainda não tem átomos.")
            return
        dialogs.SchemeDialog(self, self.active).exec()

    def _atoms_style(self, rep):
        v = self.active.viewer
        for i in v.selection or range(len(v.frame.numbers)):
            if rep:
                v.overrides.representation[i] = rep
            else:
                v.overrides.representation.pop(i, None)
        v.refresh()
        self._bind_side()

    # Câmera ---------------------------------------------------------------------------------------

    def copy_camera(self):
        c = self.active.viewer.camera
        self._camera_copy = json.dumps({"lqcviw_camera": dict(center=c.center.tolist(), quat=c.quat.tolist(), scale=c.scale, ortho=c.ortho, fov=c.fov, shift=c.shift.tolist())})
        QApplication.clipboard().setText(self._camera_copy)
        self.notify("Posição da câmera copiada. Cole em outro documento para repetir o mesmo ângulo e o mesmo zoom.")

    def paste_camera(self):
        try:
            t = QApplication.clipboard().text()
            d = json.loads(t if "lqcviw_camera" in t else self._camera_copy)["lqcviw_camera"]
            c, q, s = (np.array(d[k], float) for k in ("center", "quat", "shift"))
            size, fov = float(d["scale"]), float(d["fov"])
            if c.shape != (3,) or q.shape != (4,) or s.shape != (2,) or not np.isfinite([*c, *q, *s, size, fov]).all() or np.linalg.norm(q) < 1e-6 or size <= 0 or not 1 <= fov <= 120:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.error("Câmera não aplicada", "A área de transferência não contém uma posição de câmera do LQCViw. Use antes “Copiar posição da câmera”.")
            return
        v = self.active.viewer
        k = v.camera
        k.center, k.quat, k.shift, k.scale, k.ortho, k.fov = c, q / np.linalg.norm(q), s, size, bool(d.get("ortho")), fov
        k.radius = float(np.linalg.norm(v.frame.coords - c, axis=1).max() + 3) if len(v.frame.numbers) else 6.0
        v._auto = False
        v.update_view()
        self._bind_side()

    def copy_xyz(self):
        w = QApplication.focusWidget()
        if isinstance(w, QLineEdit) or hasattr(w, "copy") and not hasattr(w, "camera"):
            w.copy()
            return
        from ..io.writers import xyz_rows
        v = self.active.viewer
        f = v.frame
        rows = xyz_rows(f)
        s = v.selection or range(len(rows))
        QApplication.clipboard().setText("\n".join(rows[i] for i in s))
        self.notify(f"{len(s)} átomo(s) copiados como 'símbolo x y z'.")

    def paste_xyz(self):
        from ..editor.session import from_zmatrix, parse_coordinates
        w = QApplication.focusWidget()
        if hasattr(w, "paste") and not hasattr(w, "camera"):
            w.paste()
            return
        t = QApplication.clipboard().text()
        try:
            z, x = parse_coordinates(t)
        except ValueError as exc:
            try:
                z, x = from_zmatrix(t)
            except ValueError:
                self.notify(f"A área de transferência não contém coordenadas: {exc}")
                return
        from ..core.bonding import perceive
        b = perceive(Frame(z, x))
        if self.active is not None and self.active.session is not None:
            self.active.session.insert(z, x, b, "Colar")
        else:
            self.new_document(Frame(z, x), b, "Colado")

    def copy_image(self):
        v = self.active.viewer
        QApplication.clipboard().setImage(v.image(v.width() * 2, v.height() * 2))
        self.notify("Imagem copiada.")

    def export_structure(self, every, view=None):
        from ..core.bonding import perceive
        from ..io.writers import EXPORTERS, export
        v = view or self.active
        fr = v.frames if every and v.session is None else [v.viewer.frame if v.periodic["n"] != (1, 1, 1) else v.frame]
        names = [k for k in EXPORTERS if not (every and k.split(" ")[0] not in ("XYZ", "SDF", "PDB")) and not (fr[0].cell is None and k.startswith(("CIF", "POSCAR")))]
        p = self.save_name("Exportar geometrias" if every else "Salvar estrutura", v.doc.stem.replace(" (editado)", "_editado") + ".xyz", ";;".join(names))
        if not p:
            return False
        if self._protected(p):
            self.error("Destino protegido", "Os arquivos originais abertos não são sobrescritos. Escolha outro nome.")
            return False
        try:
            b = [v.bonds_for(f) if v.session is not None or f in v.frames else perceive(f) for f in fr] if every and len(fr) <= 5000 or len(fr) == 1 else [[]] * len(fr)
            export(p, fr, b)
        except (OSError, ValueError) as exc:
            self.error("Estrutura não exportada", str(exc))
            return False
        if v.session is not None:
            v.unsaved = False
            a = self._area(v)
            a.setTabText(a.indexOf(v), v.doc.name)
        self.notify(f"{len(fr)} geometria(s) gravada(s) em {p}")
        return True

    def export_animation(self, kind):
        dialogs.AnimationDialog(self, self.active, kind).exec()

    def export_plot(self, plot, title="Exportar gráfico", name="grafico.svg"):
        p = self.save_name(title, name, "SVG (*.svg);;PDF (*.pdf);;PNG (*.png);;Dados CSV (*.csv)")
        if p:
            try:
                plot.export(p)
                self.notify(f"Figura gravada em {p}" if not p.lower().endswith(".csv") else f"Dados gravados em {p}")
            except (OSError, ValueError) as exc:
                self.error("Gráfico não exportado", str(exc))

    def prepare(self, engine, task):
        if self.active is None or self.active.frame is None or not len(self.active.frame.numbers):
            self.notify("Abra ou construa uma estrutura antes.")
            return
        task, _, method = task.partition(":")
        CalculationDialog(self, self.active, engine, task, method).exec()

    def microkinetics(self):
        """Com uma rede aberta, começa pelas etapas dela."""
        c = self.active.calc if self.active is not None else None
        steps, start, note = None, None, ""
        if c is not None and c.network is not None:
            from ..science.microkinetics import from_network, has_free_energies
            try:
                steps, start = from_network(c.network)
                note = ("As energias livres gravadas na rede foram usadas" + (f", calculadas a {fmt(c.network.temperature, 2)} K." if c.network.temperature else ".") if has_free_energies(c.network) else
                        "As energias da rede foram usadas como energias livres. Se forem energias eletrônicas, as constantes são só uma estimativa.")
            except ValueError as exc:
                self.notify(str(exc).capitalize() + ".")
        studies.MicrokineticsDialog(self, steps, start, note).show()

    def show_jobs(self):
        self.dock_jobs.show()
        self.dock_jobs.raise_()

    def quick_optimize(self):
        from ..engines.forcefield import optimize
        v = self.active
        s = v.session
        if not len(s.state.numbers):
            return
        st, n = s.state, len(s.state.numbers)

        def done(r):
            fr, e, ok, field = r
            if s.state is not st:
                self.notify("A estrutura mudou durante a otimização; o resultado foi descartado.")
                return
            s.set_coords(fr[-1].coords, f"Otimizar ({field})")
            self.notify(f"{field}: {len(e)} registros, E = {e[-1]:.3f} kcal/mol, ".replace(".", ",") + ("convergido." if ok else "limite de passos atingido."))
        self.run(f"Otimizando {n} átomo{'s' * (n > 1)}", lambda k: optimize(s.frame, list(st.bonds), "auto", st.frozen, st.constraints, st.charge, cancel=k.is_cancelled), done)

    def generate_conformers(self):
        from ..engines.forcefield import conformers, rotatable
        v = self.active
        if v.frame.cell is not None:
            self.notify("A busca de confôrmeros vale para moléculas. Extraia a molécula do cristal antes.")
            return
        f, b = v.frame, v.bonds_for(v.frame)
        r = len(rotatable(f, b))
        n, ok = QInputDialog.getInt(self, "Gerar confôrmeros", f"Ligações rotativas: {r}. Quantos confôrmeros gerar (ETKDGv3 + MMFF94/UFF)?", min(300, 50 * max(1, r)), 1, 5000, 10)
        if not ok:
            return

        def done(o):
            fr, used = o
            c = Calculation(charge=v.calc.charge, multiplicity=v.calc.multiplicity, method=used)
            self.new_ensemble(fr, f"{v.doc.stem} (confôrmeros {used})", c)
            self.notify(f"{len(fr)} confôrmeros distintos. Energias do {used}: servem para triagem, não como energias eletrônicas.")
        self.run("Gerando confôrmeros", lambda k: conformers(f, b, n, threads=0, on_step=lambda i, m: k.report(i / m), cancel=k.is_cancelled), done)

    def combine(self):
        o = [v for v in self.views() if v is not self.active and v.frame is not None and len(v.frame.numbers)]
        if not o:
            self.notify("Abra outro documento para combinar.")
            return
        t, ok = QInputDialog.getItem(self, "Combinar estruturas", "Adicionar a esta estrutura:", [v.doc.name for v in o], 0, False)
        if ok:
            v = o[[q.doc.name for q in o].index(t)]
            self.active.session.insert(v.frame.numbers, v.frame.coords, [b for b in v.bonds_for(v.frame) if not any(b.shift)], f"Combinar com {t}")
            self.active.viewer.fit()

    def bond_changes(self):
        from ..core import elements as el
        from ..core.bonding import perceive
        from ..science.reaction import bond_changes
        v = self.active
        a, b = v.frames[0], v.frames[-1]
        if len(a.numbers) != len(b.numbers):
            self.notify("As geometrias inicial e final têm números diferentes de átomos.")
            return
        made, broke = bond_changes(a, b, perceive(a), perceive(b))

        def txt(ps):
            return ", ".join(f"{el.SYMBOLS[a.numbers[i]]}{i + 1}–{el.SYMBOLS[a.numbers[j]]}{j + 1}" for i, j in ps) or "nenhuma"
        QMessageBox.information(self, "Ligações entre a primeira e a última geometria", f"Formadas: {txt(made)}\nRompidas: {txt(broke)}\n\nCritério geométrico aplicado aos dois extremos deste arquivo.")
        v.viewer.set_selection(sorted({i for p in made + broke for i in p}))

    # Menus de contexto ----------------------------------------------------------------------------

    def _tab_menu(self, t, pos):
        k = t.tabBar().tabAt(pos)
        if k < 0:
            return
        v = t.widget(k)
        m = QMenu(self)
        m.addAction("Mover para o outro lado", lambda: (self.activate(v), self.move_other()))
        m.addAction("Fechar", lambda: self.close_view(v))
        m.addAction("Fechar os outros", lambda: [self.close_view(o) for o in self.views() if o is not v])
        m.exec(t.tabBar().mapToGlobal(pos))

    def _view_menu(self, view, pos):
        if getattr(view.viewer, "_dragged", False):
            return
        self.activate(view)
        v = view.viewer
        from PySide6.QtCore import QPointF
        k = v.measure_at(pos)
        if k is not None:
            self._measure_menu(view, k, v.mapToGlobal(pos))
            return
        i = v.atom_at(QPointF(pos))
        if i is not None and i not in v.selection:
            v.set_selection([i])
        m, n = QMenu(self), len(v.selection)
        if n:
            m.addAction("Propriedades da seleção", lambda: self.bar.setCurrentIndex(1))
            if n in (2, 3, 4):
                m.addAction({2: "Medir distância", 3: "Medir ângulo", 4: "Medir diedro"}[n], lambda: v.add_measure(v.selection))
            m.addAction("Selecionar fragmento", self.selection.fragment)
            m.addAction("Selecionar vizinhos", self.selection.grow)
            m.addAction("Ocultar", self.selection._hide)
            m.addAction("Isolar", self.selection._isolate)
            if view.session is not None:
                m.addSeparator()
                m.addAction("Completar H", self.build.add_h)
                m.addAction("Congelar", lambda: self.build._do(lambda s: s.freeze(v.selection)))
                m.addAction("Apagar", lambda: self.build._do(lambda s: s.delete(v.selection)))
            m.addSeparator()
        if v.hidden is not None:
            m.addAction("Mostrar tudo", self.selection._show)
        m.addActions([self.a_fit, self.a_arrows, self.a_image])
        if view.session is None:
            m.addAction(self.a_edit)
        m.addAction(self.a_calc)
        m.exec(v.mapToGlobal(pos))

    def measure_look(self):
        dialogs.MeasureDialog(self).show()

    def look_changed(self):
        self.settings.setValue("ui/measures", json.dumps(asdict(LOOK)))
        for v in self.views():
            v.viewer.over.update()
        self._bind_side()

    def _load_look(self):
        try:
            d = json.loads(self.settings.value("ui/measures", "") or "{}")
            for k, v in d.items():
                if type(getattr(LOOK, k, None)) in (type(v), float if isinstance(v, int) else type(v)):
                    setattr(LOOK, k, v)
        except (ValueError, AttributeError):
            log.warning("Aparência das medidas ilegível: usando o padrão.")

    def _measure_menu(self, view, k, where):
        v = view.viewer
        v.choose_measure(k)
        ids = v.measures[k]
        o = v.measure_options.setdefault(ids, {})
        m = QMenu(self)
        m.addAction("Copiar valor", lambda: QApplication.clipboard().setText(value_text(measure(v.frame.coords, ids), len(ids), LOOK)))
        m.addAction("Selecionar os átomos", lambda: v.set_selection(measured_atoms(ids)))
        if view.session is not None and not any(isinstance(e, tuple) for e in ids):
            m.addAction("Alterar o valor…", lambda: self.selection.change(ids))
        if len(view.frames) > 1:
            m.addAction("Evolução nas geometrias", self.selection._series)
        m.addSeparator()

        def paint():
            c = QColorDialog.getColor(QColor(o.get("color") or LOOK.color or theme.current.accent), self, "Cor da medida")
            if c.isValid():
                o["color"] = c.name()
                v.over.update()
        m.addAction("Cor…", paint)
        if o.get("at") or o.get("color"):
            m.addAction("Voltar à aparência padrão", lambda: (o.clear(), v.over.update()))
        m.addAction("Aparência de todas as medidas…", lambda: dialogs.MeasureDialog(self).show())
        m.addSeparator()
        m.addAction("Remover", lambda: v.drop_measure(k))
        m.addAction("Remover todas", lambda: (v.clear_measures(), self._bind_side()))
        m.exec(where)

    # Projeto --------------------------------------------------------------------------------------

    def _fill_project(self):
        p = self.project
        self.pname.setText(p.name + (" •" if getattr(self, "_pdirty", False) else ""))
        rows = p.search(self.pfind.text())
        self.ptree.fill([[Path(e.path).name, e.group, e.summary.get("programa"), e.summary.get("tipo"), e.summary.get("nível"), e.summary.get("fórmula"), (e.summary.get("energia"), 6), e.note] for e in rows], [e.path for e in rows])

    def _touch(self):
        self._pdirty = True
        self._fill_project()

    def project_new(self):
        if not self._project_ok():
            return
        n, ok = QInputDialog.getText(self, "Novo projeto", "Nome do projeto:")
        if ok and n.strip():
            self.project = Project(n.strip())
            self.files.setCurrentIndex(1)
            self._touch()

    def project_add(self):
        n = 0
        for v in self.views():
            if v.doc.path is not None:
                self.project.add(v.doc)
                n += 1
        self._touch()
        self.notify(f"{n} arquivo(s) no projeto. Os originais não são copiados nem alterados." if n else "Nenhum arquivo aberto para adicionar.")

    def project_check(self):
        def done(c):
            self.notify("Todos os arquivos do projeto estão íntegros." if not c else "; ".join(f"{Path(k).name}: {v}" for k, v in c.items()))
        self.run("Verificando arquivos", lambda _: self.project.changed(), done)

    def _project_ok(self):
        if not getattr(self, "_pdirty", False) or not self.project.entries:
            return True
        r = QMessageBox.question(self, "Projeto não salvo", f"Salvar as alterações de {self.project.name}?", QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return r == QMessageBox.Discard or r == QMessageBox.Save and self.project_save()

    def project_save(self, ask=False):
        p = self.project.path
        if ask or p is None:
            p = self.save_name("Salvar projeto", self.project.name + ".lqcproj", "Projeto LQCViw (*.lqcproj)")
            if not p:
                return False
        on = [v for v in self.views() if v.doc.path is not None and v.session is None]
        self.project.view = {"abertos": [str(v.doc.path) for v in on], "cenas": {**self.project.view.get("cenas", {}), **{str(v.doc.path): v.scene() for v in on}}}
        try:
            self.project.save(p)
        except OSError as exc:
            self.error("Projeto não salvo", str(exc))
            return False
        self._pdirty = False
        self._fill_project()
        self.notify(f"Projeto gravado em {p}")
        return True

    def project_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir projeto", self.settings.value("ui/folder", str(Path.home())), "Projeto LQCViw (*.lqcproj)")
        if p:
            self._project_load(p)

    def _project_load(self, p):
        if not self._project_ok():
            return
        try:
            self.project = Project.load(p)
        except (OSError, ValueError) as exc:
            self.error("Projeto não aberto", str(exc))
            return
        self._pdirty = False
        self._fill_project()
        self.files.setCurrentIndex(1)
        self._scenes.update(self.project.view.get("cenas", {}))
        self.open_paths([q for q in self.project.view.get("abertos", []) if Path(q).is_file()])
        self._remember(p)

    def _project_menu(self, pos):
        s = [e for e in self.project.entries if e.path in self.ptree.selected()]
        if not s:
            return
        m = QMenu(self)
        m.addAction("Abrir", lambda: self.open_paths([e.path for e in s]))

        def ask(title, key, many=False):
            t, ok = (QInputDialog.getMultiLineText if many else QInputDialog.getText)(self, title, title + ":", text=getattr(s[0], key))
            if ok:
                for e in s:
                    setattr(e, key, t.strip())
                self._touch()
        m.addAction("Definir grupo…", lambda: ask("Grupo", "group"))
        m.addAction("Editar nota…", lambda: ask("Nota", "note", True))

        def drop():
            for e in s:
                self.project.remove(e.path)
            self._touch()
        m.addAction("Retirar do projeto", drop)
        m.exec(self.ptree.viewport().mapToGlobal(pos))

    # Recentes e sessão ----------------------------------------------------------------------------

    def _remember(self, p):
        r = self.settings.value("ui/recent", []) or []
        r = [r] if isinstance(r, str) else list(r)
        p = str(Path(p).resolve())
        self.settings.setValue("ui/recent", ([p] + [q for q in r if q != p])[:12])
        self._recent()

    def _recent(self):
        self.recent.clear()
        while self.recent_box.count():
            self.recent_box.takeAt(0).widget().deleteLater()
        r = self.settings.value("ui/recent", []) or []
        r = [q for q in ([r] if isinstance(r, str) else r) if Path(q).exists()]
        for p in r:
            self.recent.addAction(Path(p).name, lambda p=p: self.open_paths([p])).setToolTip(p)
        for p in r[:6]:
            b = QToolButton()
            b.setText(Path(p).name)
            b.setToolTip(p)
            b.setStyleSheet(f"color: {theme.current.accent};")
            b.clicked.connect(lambda _, p=p: self.open_paths([p]))
            self.recent_box.addWidget(b, 0, Qt.AlignCenter)
        self.recent.setEnabled(bool(r))

    def state(self):
        return {"files": [str(v.doc.path) for v in self.views() if v.doc.path is not None], "scenes": {str(v.doc.path): v.scene() for v in self.views() if v.doc.path is not None and v.session is None},
                "edits": [{"name": v.doc.name, "scene": v.scene(), **pack_edit(v.session)} for v in self.views() if v.session is not None and len(v.session.state.numbers)],
                "project": str(self.project.path) if self.project.path else None}

    def save_session(self, clean=False):
        try:
            self.session.write(self.state(), clean)
        except OSError as exc:
            log.warning("Sessão não gravada: %s", exc)

    def offer_restore(self):
        """Após um encerramento inesperado, oferece reabrir arquivos e edições não salvas."""
        found = self.session.abandoned()
        if not found:
            return
        s = {**found[0][1], "files": list(dict.fromkeys(f for _, q in found for f in q["files"])), "edits": [e for _, q in found for e in q["edits"]],
             "scenes": {p: d for _, q in reversed(found) for p, d in q.get("scenes", {}).items()}}
        when = time.strftime("%d/%m/%Y %H:%M", time.localtime(s.get("time", 0)))
        r = QMessageBox.question(self, "Recuperar sessão", f"O LQCViw não foi encerrado normalmente. Recuperar a sessão de {when}, com {len(s['files'])} arquivo(s) e {len(s['edits'])} edição(ões)?")
        if r == QMessageBox.Yes:
            self.restore(s)
            self.session.write(s)       # uma nova queda antes do próximo salvamento não perde nada
        for p, _ in found:
            p.unlink(missing_ok=True)

    def restore(self, s):
        for e in s.get("edits", []):
            q = unpack_edit(e)
            v = self.new_document(q.frame, q.bonds, e["name"], q.state.charge, q.state.multiplicity)
            v.session.state = q.state
            v.show_frame(0)
            v.unsaved = True
            v.viewer.fit(True)
            if e.get("scene"):
                v.set_scene(e["scene"])
        self._scenes.update(s.get("scenes", {}))
        self.open_paths([p for p in s.get("files", []) if Path(p).exists()])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        e.acceptProposedAction()
        QTimer.singleShot(0, lambda at=self.mapToGlobal(e.position().toPoint()): self.dropped(p, at))       # o gerenciador de arquivos não espera pela resposta

    def dropped(self, paths, at):
        """Um arquivo abre direto. Vários podem ser um cálculo só: quem soltou escolhe."""
        if len(paths) < 2 or any(p.suffix.lower() in (".lqcproj", bundle.SUFFIX) for p in paths):
            self.open_paths(paths)
            return
        m = QMenu(self)
        m.addAction(tr("Abrir como um cálculo só…"), lambda: self.open_bundle(paths))
        m.addAction(tr("Abrir cada um separado"), lambda: self.open_paths(paths))
        m.addSeparator()
        m.addAction(tr("Cancelar"))
        m.exec(at)

    def closeEvent(self, e):
        run = self.jobs.running()
        if run and QMessageBox.question(self, "Cálculos em andamento", f"{len(run)} cálculo(s) serão interrompidos. Sair mesmo assim?") != QMessageBox.Yes:
            e.ignore()
            return
        if not self._project_ok():
            e.ignore()
            return
        self.a_chart.setChecked(False)          # a disposição gravada é a normal
        files = self.state()
        for v in list(self.views()):
            if v.session is not None and v.unsaved and not self.close_view(v):
                e.ignore()
                return
        for i in run:
            i.runner.cancel()
        for i in run:
            i.runner.wait(12)
        for k in list(self._running):
            k.cancel()
        self.autosave.stop()
        if not self.a_focus.isChecked():
            self.settings.setValue("ui/state3", self.saveState(3))
        self.settings.setValue("ui/geometry", self.saveGeometry())
        try:
            self.session.write({**files, "edits": []}, True)
        except OSError:
            pass
        super().closeEvent(e)

    # Ajuda ----------------------------------------------------------------------------------------

    def help(self, name):
        from importlib.resources import files
        f = files("lqcviw") / "data" / "ajuda" / f"{name}.md"
        titles = {"manual": "Manual", "formatos": "Formatos de arquivo", "recursos": "Recursos e validação", "ciencia": "Métodos e referências", "limitacoes": "Limitações conhecidas"}
        dialogs.HelpDialog(self, titles[name], f.read_text(encoding="utf-8"), (900, 720), True).show()

    def shortcuts(self):
        rows = "".join(f"<tr><td style='padding:3px 24px 3px 0'>{a.text().replace('&', '')}</td><td><b>{'  ou  '.join(k.toString(QKeySequence.NativeText) for k in a.shortcuts())}</b></td></tr>"
                       for a in self.findChildren(QAction) if a.shortcuts() and a.parent() is self)
        mouse = "<p>Arrastar gira. Ctrl e arrastar gira no plano. Botão direito ou do meio desloca. Roda aproxima. Shift e arrastar seleciona uma região. Setas giram em passos de 5°.</p>"
        dialogs.HelpDialog(self, "Atalhos de teclado", f"<h3>Mouse no 3D</h3>{mouse}<h3>Teclado</h3><table>{rows}</table>").show()

    def about(self):
        QMessageBox.about(self, "Sobre o LQCViw", f"<b>LQCViw {__version__}</b><p>Visualização, edição e análise molecular do Laboratório de Química Computacional.</p>"
                          f"<p>Código aberto, sob a licença GNU GPL versão 3. Funciona localmente, sem telemetria.</p><p>Usa Qt/PySide6 (LGPL), RDKit (BSD), PySCF (Apache-2.0), geomeTRIC (BSD), ASE (LGPL), cclib (BSD), moderngl (MIT), NumPy, SciPy e scikit-image (BSD). "
                          f"O instalador traz o xTB (LGPL). CREST, ORCA e Gaussian são programas externos, não incluídos.</p><p>Dados locais: {data_dir()}</p>")
