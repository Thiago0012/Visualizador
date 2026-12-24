"""Preparação, execução e acompanhamento de cálculos."""
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QMessageBox, QPlainTextEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ..core.geometry import measure
from ..core.units import HARTREE_KCAL, fmt
from ..engines import base, correlation, inputs, programs
from ..engines.base import TASKS, Job
from . import widgets as W
from .dialogs import Dialog
from .plot import Plot, PlotWidget, Series, number

ENGINES = [("xtb", "xTB (GFN)"), ("pyscf", "PySCF (HF, DFT e pós-HF)"), ("orca", "ORCA"), ("gaussian", "Gaussian"), ("crest", "CREST (confôrmeros)")]
NLO = ("sp", "opt", "freq", "optfreq")
_COMMON = ("sp", "opt", "freq", "optfreq", "ts", "scan", "irc")
ALLOWED = {"xtb": (*_COMMON, "neb", "strain"), "pyscf": (*_COMMON, "neb", "td", "nmr", "react", "nics", "inter", "j", "optx", "mecp", "strain"), "orca": (*_COMMON, "neb", "td", "nmr", "optx", "mecp"), "gaussian": (*_COMMON, "qst", "td", "nmr", "optx"), "crest": ("conf",)}


def memory_total():
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e6)
    except (AttributeError, ValueError, OSError):
        return 8000


class CalculationDialog(Dialog):
    def __init__(self, win, view, engine="xtb", task="opt", method=""):
        super().__init__(win, "Preparar cálculo", (940, 680))
        self.view = view
        s = view.session.state if view.session is not None else None
        self.frame = view.frame
        n = int(self.frame.numbers.sum())
        q = s.charge if s else view.calc.charge or 0
        m = s.multiplicity if s else view.calc.multiplicity or 1 + (n - q) % 2
        self.frozen = tuple(sorted(s.frozen)) if s else ()
        self.constraints = tuple(s.constraints) if s else ()
        self.engine = W.combo(ENGINES, lambda _: self._engine(), engine)
        self.task = W.combo([], lambda _: self._update())
        self.method, self.basis = W.combo([], lambda _: self._update(), editable=True), W.combo([], lambda _: self._update(), editable=True)
        for c in (self.method, self.basis):
            c.editTextChanged.connect(lambda _: self._update())
        self.solvent = W.combo(list(inputs.SOLVENTS.items()), lambda _: self._update())
        self.model = W.combo([("", "padrão"), ("SMD", "SMD")], lambda _: self._update())
        self.extra = QLineEdit(placeholderText="palavras-chave adicionais")
        self.extra.textChanged.connect(lambda _: self._update())
        self.charge, self.mult = W.spin(q, -50, 50, lambda _: self._update()), W.spin(m, 1, 50, lambda _: self._update())
        self.cores = W.spin(min(4, os.cpu_count() or 1), 1, 1024, lambda _: self._update())
        self.mem = W.spin(min(4000, max(1000, memory_total() // 2)), 200, 4_000_000, lambda _: self._update(), 500, " MB")
        self.T = W.spin(298.15, 1, 3000, lambda _: self._update(), 10, " K", 2)
        self.name = QLineEdit(view.doc.stem.replace(" ", "_")[:40] or "calculo")
        self.name.textChanged.connect(lambda _: self._update())
        self.folder = QLineEdit(win.settings.value("jobs/folder", "") or str(Path.home() / "LQCViw_calculos"))
        self.limit = W.spin(0, 0, 10000, None, 1, " h", 1)
        self.limit.setSpecialValueText("sem limite")
        ids = view.chosen(True) if len(view.viewer.selection) in (2, 3, 4) else ()
        self.scan_ids = tuple(ids)
        v0 = measure(self.frame.coords, ids) if ids else 0
        d = {0: 0, 2: 1.0, 3: 30, 4: 180}[len(ids)]
        self.s0, self.s1 = W.spin(v0, -720, 720, lambda _: self._update(), 0.05, "", 4), W.spin(v0 + d, -720, 720, lambda _: self._update(), 0.05, "", 4)
        self.sn = W.spin(11, 2, 500, lambda _: self._update())
        self.scan = W.group("Varredura", W.label("Coordenada: átomos " + "–".join(str(i + 1) for i in ids) if ids else "Selecione 2, 3 ou 4 átomos no 3D antes de abrir esta janela.", "muted", True), ("Início", self.s0), ("Fim", self.s1), ("Pontos", self.sn))
        self.ewin, self.quick = W.spin(6, 0.5, 50, lambda _: self._update(), 1, " kcal/mol", 1), W.check("Busca rápida (--quick)", False, lambda _: self._update())
        self.crest = W.group("CREST", ("Janela de energia", self.ewin), self.quick)
        self.ri = W.check("Ajuste de densidade (RI-J/K), mais rápido", True, lambda _: self._update())
        self.ir = W.check("Intensidades de IR (6N cálculos SCF adicionais)", True, lambda _: self._update())
        self.raman = W.check("Atividades Raman (6N respostas ao campo elétrico)", False, lambda _: self._update())
        up = lambda _: self._update()
        self.nlo = W.check("Polarizabilidade e hiperpolarizabilidade", False, up)
        self.nlo.setToolTip("α e β estáticos por resposta ao campo elétrico: sete cálculos SCF. Use base com funções difusas")
        self.disp = W.combo([("", "nenhuma"), ("d3bj", "D3(BJ)"), ("d4", "D4")], up)
        self.tms = W.check("Calcular também o TMS neste nível (referência de H e C)", False, up)
        self.stable = W.check("Seguir até a solução SCF estável", False, up)
        self.stable.setToolTip("Testa a estabilidade da solução e, se preciso, abre a camada: encontra dirradicais e evita SCF preso em um estado mais alto")
        self.core = W.check("Congelar os orbitais de caroço", True, up)
        self.cbs = W.combo(list(correlation.CBS.items()), up)
        self.post = W.group("Correlação", self.core, ("Extrapolar a base", self.cbs))
        self.space = W.combo([("avas", "por orbitais atômicos (AVAS)"), ("list", "por números"), ("", "em torno do gap")], up, "avas")
        self.avas = W.line("ex.: C 2pz, Fe 3d", up)
        self.act_e, self.act_n = W.spin(6, 1, 28, up), W.spin(6, 1, 14, up)
        self.act = W.line("ex.: 5-10", up)
        self.roots, self.nevpt2 = W.spin(1, 1, 20, up), W.check("Correlação dinâmica por NEVPT2", True, up)
        self.count = W.row(self.act_e, self.act_n)
        self.cas = W.group("Espaço ativo", ("Escolha", self.space), ("Orbitais atômicos", self.avas), ("Elétrons e orbitais", self.count), ("Orbitais ativos", self.act), ("Estados (média)", self.roots), self.nevpt2)
        self.py = W.group("PySCF", self.ri, self.stable, self.ir, self.raman, self.nlo, self.tms, ("Dispersão", self.disp))
        self.nto = W.check("Orbitais naturais de transição (NTO)", True, up)
        sel = sorted(view.chosen())
        first = sel if 0 < len(sel) < len(self.frame.numbers) else self._first_molecule()
        if task == "strain":
            first = self._first_molecule(self._apart())
        self.frag = W.line("ex.: 1-3, 7", up, W.ranges(first))
        self.fq, self.fm = [W.spin(0, -50, 50, up) for _ in range(2)], [W.spin(1, 1, 50, up) for _ in range(2)]
        self.parts = [W.row(self.fq[k], self.fm[k]) for k in range(2)]
        self.inter = W.group("Fragmentos", W.label("Os átomos que não estão no fragmento 1 formam o fragmento 2.", "muted", True), ("Átomos do fragmento 1", self.frag), ("Carga e mult. do 1", self.parts[0]),
                             ("Carga e mult. do 2", self.parts[1]))
        self.nstates, self.tda, self.triplets = W.spin(10, 1, 500, up), W.check("Aproximação de Tamm–Dancoff (TDA)", False, up), W.check("Incluir tripletos", False, up)
        self.td = W.group("Estados excitados", ("Número de estados", self.nstates), self.tda, self.triplets, self.nto)
        self.root, self.troot, self.tda_x = W.spin(1, 1, 50, up), W.check("Estado tripleto", False, up), W.check("Aproximação de Tamm–Dancoff (TDA)", False, up)
        self.optx = W.group("Estado a otimizar", ("Número do estado", self.root), self.troot, self.tda_x, W.label("1 é o primeiro estado excitado: S₁ ou, com a opção marcada, T₁.", "muted", True))
        self.mult2, self.ends_x = W.spin(m + 2, 1, 50, up), W.check("Otimizar também o mínimo de cada estado", True, up)
        self.mecp = W.group("Segundo estado", ("Multiplicidade", self.mult2), self.ends_x, W.label("Procura a geometria de menor energia em que os dois estados têm a mesma energia. Parta de uma estrutura intermediária entre os dois mínimos.", "muted", True))
        self.path_n, self.relax = W.spin(25, 3, 500, up), W.check("Otimizar os fragmentos isolados (referência)", True, up)
        self.strain = W.group("Caminho", W.label(self._path_text(), "muted", True), ("Pontos calculados", self.path_n), self.relax)
        self.points, self.step_ = W.spin(60, 5, 1000, up, 5), W.spin(0.10, 0.02, 0.5, up, 0.01, " u½·bohr", 2)
        self.ends_irc = W.check("Otimizar o mínimo no fim de cada ramo", True, up)
        self.irc = W.group("IRC", W.label("Parte da estrutura exibida, que precisa ser uma sela otimizada com este mesmo método.", "muted", True), ("Pontos por ramo", self.points), ("Passo", self.step_), self.ends_irc)
        self.product = W.combo([], up)
        self.images = W.spin(9, 5, 50, up)
        self.ends_neb, self.refine = W.check("Otimizar os extremos antes", True, up), W.check("Refinar o topo como estado de transição", True, up)
        self.nebs = W.group("Segundo extremo do caminho", W.label("A estrutura exibida é o reagente. O produto precisa ter os mesmos átomos, na mesma ordem.", "muted", True), ("Produto", self.product),
                            W.row(W.button("Abrir arquivo do produto…", self._product), None))
        self.nebo = W.group("NEB", ("Imagens, com os extremos", self.images), self.ends_neb, self.refine)
        self._products = []
        self._fill_products()
        con = f"{len(self.constraints)} restrição(ões) e {len(self.frozen)} átomo(s) congelado(s) definidos no editor." if self.constraints or self.frozen else ""
        self.con = W.label(con, "muted", True)
        self.con.setVisible(bool(con))
        self.note = W.label("", "warn", True)
        form = W.column(W.group("Programa", ("Motor", self.engine), ("Tarefa", self.task), ("Método", self.method), ("Base", self.basis), ("Solvente", self.solvent), ("Modelo", self.model), ("Extra", self.extra)),
                        self.scan, self.inter, self.post, self.cas, self.td, self.optx, self.mecp, self.strain, self.irc, self.nebs, self.nebo, self.crest, self.py, W.group("Sistema", ("Carga", self.charge), ("Multiplicidade", self.mult), ("Temperatura", self.T), self.con), W.group("Recursos", ("Núcleos", self.cores), ("Memória total", self.mem), ("Tempo limite", self.limit)), margins=(0, 0, 10, 0))
        from PySide6.QtWidgets import QScrollArea
        sc = QScrollArea(widgetResizable=True)
        sc.setWidget(form)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.text, self.slurm = QPlainTextEdit(), QPlainTextEdit(readOnly=True)
        for t in (self.text, self.slurm):
            t.setReadOnly(True)
            t.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; padding: 6px;")
        self.part, self.acc, self.mods = QLineEdit(), QLineEdit(), QLineEdit(placeholderText="ex.: orca/6.0 openmpi/4.1")
        self.hours, self.scratch = W.spin(24, 0.25, 2000, lambda _: self._update(), 1, " h", 2), W.check("Usar $SCRATCH", False, lambda _: self._update())
        for e in (self.part, self.acc, self.mods):
            e.textChanged.connect(lambda _: self._update())
        sl = QWidget()
        v = QVBoxLayout(sl)
        v.addWidget(W.group("Fila Slurm (preencha conforme o seu cluster)", ("Partição", self.part), ("Conta", self.acc), ("Módulos", self.mods), ("Tempo", self.hours), self.scratch))
        v.addWidget(self.slurm, 1)
        tabs = QTabWidget()
        tabs.addTab(self.text, "Entrada")
        tabs.addTab(sl, "Slurm")
        sp = QSplitter()
        sp.addWidget(sc)
        sp.addWidget(tabs)
        sp.setSizes([390, 550])
        self.box.addWidget(sp, 1)
        docs = [v for v in win.views() if v.frame is not None and len(v.frame.numbers)]
        many = [("one", "a estrutura exibida")] + [("frames", f"as {len(view.frames)} geometrias deste documento")] * (len(view.frames) > 1 and view.session is None) + [("docs", f"as {len(docs)} estruturas abertas")] * (len(docs) > 1)
        self.scope = W.combo(many, up)
        self.scope.setToolTip("Os cálculos de um lote entram em fila e rodam um de cada vez. A carga e a multiplicidade de cada estrutura vêm do seu arquivo; quando ele não as informa, valem a carga zero e o menor spin.")
        self.box.addWidget(W.group("Execução local", ("Calcular", self.scope), ("Nome", self.name), ("Pasta", W.row(self.folder, W.button("Escolher…", self._folder)))))
        self.box.addWidget(self.note)
        h = QHBoxLayout()
        self.run_btn = W.button("Executar neste computador", self._run, primary=True)
        self.save_btn = W.button("Salvar entrada…", self._save)
        self.save_sl = W.button("Salvar pacote para Slurm…", self._save_slurm)
        h.addWidget(self.save_btn)
        h.addWidget(self.save_sl)
        h.addStretch(1)
        h.addWidget(W.button("Fechar", self.reject))
        h.addWidget(self.run_btn)
        self.box.addLayout(h)
        if task == "j" and self.mult.value() < 3:         # a tarefa parte do spin alto
            self.mult.setValue(self.mult.value() + 2)
        self._engine(task)
        if method:
            self.method.setCurrentText(method)

    def _path(self):
        """Caminho do documento ativo com pelo menos dois quadros, ou None."""
        p = self.view.calc.path if self.view.session is None else None
        return p if p is not None and p.kind in ("irc", "neb", "scan") and p.x is not None and len(p.frames) > 1 and len(p.x) == len(p.frames) else None

    def _path_text(self):
        p = self._path()
        if p is None:
            return "O documento ativo não tem IRC, NEB nem varredura."
        return f"{ {'irc': 'IRC', 'neb': 'NEB', 'scan': 'Varredura'}[p.kind]} com {len(p.frames)} geometrias. As energias são recalculadas com o método escolhido aqui."

    def _apart(self):
        """Extremo do caminho em que os fragmentos estão mais separados."""
        from ..core.bonding import molecules
        p = self._path()
        if p is None:
            return self.frame
        return max((p.frames[0], p.frames[-1]), key=lambda f: len(molecules(len(f.numbers), self.view.bonds_for(f))))

    def _first_molecule(self, frame=None):
        """Átomos da primeira molécula quando a estrutura tem mais de uma."""
        import networkx as nx
        g = nx.Graph((b.a, b.b) for b in self.view.bonds_for(self.frame if frame is None else frame) if b.kind not in ("contact", "hbond"))
        g.add_nodes_from(range(len(self.frame.numbers)))
        a = sorted(nx.node_connected_component(g, 0))
        return a if len(a) < len(self.frame.numbers) else []

    def _fill_products(self, extra=None):
        """Estruturas abertas com os mesmos átomos na mesma ordem, exceto a exibida."""
        if extra:
            self._products.append(extra)
        else:
            z = self.frame.numbers
            for v in self.win.views():
                if v is not self.view and v.frame is not None and len(v.frame.numbers) == len(z) and (v.frame.numbers == z).all():
                    self._products.append((v.doc.name, v.frame.coords.copy()))
            fr = self.view.frames
            if len(fr) > 1 and self.view.session is None:
                for k, t in ((0, "primeira"), (len(fr) - 1, "última")):
                    if len(fr[k].numbers) == len(z) and (fr[k].numbers == z).all() and np.abs(fr[k].coords - self.frame.coords).max() > 1e-3:
                        self._products.append((f"{t.capitalize()} geometria deste arquivo", fr[k].coords.copy()))
        self.product.blockSignals(True)
        self.product.clear()
        for k, (n, _) in enumerate(self._products):
            self.product.addItem(n, k)
        self.product.setCurrentIndex(len(self._products) - 1 if extra else 0 if self._products else -1)
        self.product.setEnabled(bool(self._products))
        self.product.blockSignals(False)

    def _product(self):
        from ..io import registry
        p, _ = QFileDialog.getOpenFileName(self, "Estrutura do produto", self.win.settings.value("ui/folder", str(Path.home())), registry.file_filter())
        if p:
            self.add_product(p)

    def add_product(self, p):
        from ..io import registry
        try:
            _, f = registry.load(p).first_structure()
        except registry.ReadError as exc:
            self.win.error("Produto não aberto", str(exc))
            return
        if f is None or len(f.numbers) != len(self.frame.numbers) or (f.numbers != self.frame.numbers).any():
            self.win.error("Produto incompatível", "O produto precisa ter os mesmos átomos do reagente, na mesma ordem. No editor, desenhe-o a partir de uma cópia do reagente para manter a ordem.")
            return
        self._fill_products((Path(p).name, f.coords.copy()))
        self._update()

    def _engine(self, task=None):
        e = self.engine.currentData()
        for w, items in ((self.task, [(k, TASKS[k]) for k in ALLOWED[e]]), (self.method, [(m, m) for m in inputs.METHODS[e]]), (self.basis, [(m, m) for m in inputs.BASES.get(e, [])])):
            cur = task if w is self.task and task else w.currentData()
            w.blockSignals(True)
            w.clear()
            for d, t in items:
                w.addItem(t, d)
            w.setCurrentIndex(max(0, w.findData(cur)))
            w.blockSignals(False)
        self.basis.setEnabled(e in inputs.BASES)
        self.model.setEnabled(e in ("orca", "pyscf"))
        self.extra.setEnabled(e in ("orca", "gaussian"))
        self._update()

    def job(self):
        e = self.engine.currentData()
        opt = {}
        if self.model.currentData() == "SMD" and e in ("orca", "pyscf"):
            opt["solvation"] = "SMD"
        if e == "crest":
            opt.update(ewin=self.ewin.value(), quick=self.quick.isChecked())
        m = self.method.currentText().strip()
        correlated = e == "pyscf" and (correlation.is_post(m) or correlation.is_multi(m))
        if e == "pyscf":
            opt.update(ri=self.ri.isChecked(), ir=self.ir.isChecked())
            if self.raman.isChecked() and self.task.currentData() in ("freq", "optfreq", "ts") and not correlated:
                opt["raman"] = True
            if self.nlo.isChecked() and self.task.currentData() in NLO and not correlated:
                opt["nlo"] = True
            if self.disp.currentData():
                opt["disp"] = self.disp.currentData()
            if correlation.is_post(m):
                opt.update(core=self.core.isChecked(), cbs=self.cbs.currentData())
            elif correlation.is_multi(m):
                opt.update(roots=self.roots.value(), nevpt2=self.nevpt2.isChecked())
                if self.space.currentData() == "avas":
                    opt["avas"] = self.avas.text().strip()
                else:
                    opt.update(electrons=self.act_e.value(), orbitals=self.act_n.value())
                    if self.space.currentData() == "list":
                        opt["active"] = [i + 1 for i in W.parse_ranges(self.act.text(), 100000) or []] or [0]
        t = self.task.currentData()
        if t == "td":
            opt.update(nstates=self.nstates.value(), tda=self.tda.isChecked(), triplets=self.triplets.isChecked())
            if e == "pyscf":
                opt["nto"] = self.nto.isChecked()
        elif t == "nmr" and e == "pyscf":
            opt["tms"] = self.tms.isChecked()
        elif t == "sp" and e == "pyscf" and self.stable.isChecked() and not correlated:
            opt["stable"] = True
        elif t in ("inter", "j", "strain"):
            n = len(self.frame.numbers)
            a = W.parse_ranges(self.frag.text(), n) or []
            opt["fragments"] = [a, sorted(set(range(n)) - set(a))]
        if t in ("inter", "strain"):
            opt.update(fragment_charges=[w.value() for w in self.fq], fragment_multiplicities=[w.value() for w in self.fm])
        if t == "optx":
            opt.update(root=self.root.value(), triplet=self.troot.isChecked() and self.mult.value() == 1, tda=self.tda_x.isChecked())
        elif t == "mecp":
            opt.update(second_multiplicity=self.mult2.value(), ends=self.ends_x.isChecked())
        elif t == "strain" and self._path() is not None:
            p, n = self._path(), self.path_n.value()
            k = sorted({*np.linspace(0, len(p.frames) - 1, min(n, len(p.frames))).round().astype(int).tolist(), *([p.ts] if p.ts is not None else [])})
            opt.update(relax=self.relax.isChecked(), path={"kind": p.kind, "label": p.x_label, "x": [float(p.x[i]) for i in k], "ts": k.index(p.ts) if p.ts is not None else None, "frames": [p.frames[i].coords.tolist() for i in k]})
        elif t == "irc":
            opt.update(points=self.points.value(), step=self.step_.value(), ends=self.ends_irc.isChecked())
        elif t == "neb":
            opt.update(images=self.images.value(), ends=self.ends_neb.isChecked(), refine=self.refine.isChecked())
        k = self.product.currentData()
        product = self._products[k][1] if t in ("neb", "qst") and k is not None else None
        scan = (self.scan_ids, self.s0.value(), self.s1.value(), self.sn.value()) if self.task.currentData() == "scan" and self.scan_ids else None
        return Job(e, self.task.currentData(), self.method.currentText().strip(), self.basis.currentText().strip() if e in inputs.BASES else "", self.solvent.currentData(), self.extra.text().strip(),
                   self.charge.value(), self.mult.value(), self.cores.value(), self.mem.value(), self.T.value(), self.frozen, self.constraints, scan,
                   self.limit.value() * 3600 or None, self.name.text().strip() or "calculo", opt, product)

    def _update(self):
        if not hasattr(self, "run_btn"):
            return
        j = self.job()
        self.scan.setVisible(j.task == "scan")
        post, multi = j.engine == "pyscf" and correlation.is_post(j.method), j.engine == "pyscf" and correlation.is_multi(j.method)
        self.crest.setVisible(j.engine == "crest")
        self.py.setVisible(j.engine == "pyscf")
        self.ir.setVisible(j.task in ("freq", "optfreq", "ts"))
        self.raman.setVisible(j.task in ("freq", "optfreq", "ts"))
        self.nlo.setVisible(j.task in NLO and not (post or multi))
        self.ir.setEnabled(not self.raman.isChecked())      # as mesmas 6N energias dão as duas intensidades
        self.ri.setEnabled(j.task not in ("nmr", "nics", "optx") and not (post or multi) and j.method.upper() != "HF")
        self.disp.setEnabled(not (post or multi))
        self.tms.setVisible(j.task == "nmr")
        self.nto.setVisible(j.engine == "pyscf")
        self.post.setVisible(post)
        self.cbs.setEnabled(j.task in ("sp", "inter"))
        self.cas.setVisible(multi)
        way = self.space.currentData()
        for w, on in ((self.avas, way == "avas"), (self.count, way != "avas"), (self.act, way == "list")):
            self.cas.layout().setRowVisible(w, on)
        self.stable.setVisible(j.task == "sp" and not (post or multi))
        self.inter.setVisible(j.task in ("inter", "j", "strain"))
        self.optx.setVisible(j.task == "optx")
        self.scope.setEnabled(j.task not in ("scan", "irc", "neb", "qst", "inter", "j", "strain", "conf"))        # as demais tarefas valem para qualquer estrutura
        self.troot.setEnabled(j.multiplicity == 1)
        self.mecp.setVisible(j.task == "mecp")
        self.ends_x.setVisible(j.engine == "pyscf")
        self.strain.setVisible(j.task == "strain")
        for w in self.parts:
            self.inter.layout().setRowVisible(w, j.task != "j")
        self.td.setVisible(j.task == "td")
        self.triplets.setEnabled(j.multiplicity == 1)
        self.irc.setVisible(j.task == "irc")
        self.step_.setEnabled(j.engine != "orca")
        self.ends_irc.setVisible(j.engine in ("xtb", "pyscf"))
        self.nebs.setVisible(j.task in ("neb", "qst"))
        self.nebo.setVisible(j.task == "neb")
        note = ""
        try:
            name, text = inputs.input_for(j, self.frame)
            more = "".join(f"\n# {n}\n{t}" for n, t in inputs.companions(j, self.frame).items())
            self.text.setPlainText(f"# {name}\n{text}{more}" + f"\n# Comando\n{inputs.command_line(j)}")
            self.slurm.setPlainText(inputs.slurm(j, self.part.text().strip(), self.hours.value(), self.acc.text().strip(), self.mods.text().split(), self.scratch.isChecked()))
            valid = True
        except ValueError as exc:
            valid, note = False, str(exc)[:1].upper() + str(exc)[1:] + "."
            self.text.setPlainText("")
            self.slurm.setPlainText("")
        have = base.locate(j.engine) is not None if j.engine in base.PROGRAMS else dict((k, o) for k, _, o, _ in base.availability()).get(j.engine)
        if valid and not have:
            t = base.PROGRAMS[j.engine] if j.engine in base.PROGRAMS else ("", "PySCF", "Instale com 'pip install pyscf geometric'.")
            note = f"{t[1]} não foi encontrado neste computador. {t[2]} A entrada ainda pode ser salva."
        elif valid and j.cores > (os.cpu_count() or 1):
            note = f"Este computador tem {os.cpu_count()} núcleos; use mais que isso só para gerar a entrada."
        self.note.setText(note)
        self.save_btn.setEnabled(valid)
        self.save_sl.setEnabled(valid)
        self.run_btn.setEnabled(valid and have)

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta de cálculos", self.folder.text())
        if d:
            self.folder.setText(d)

    def _save(self):
        j = self.job()
        name, text = inputs.input_for(j, self.frame)
        p = self.win.save_name("Salvar entrada", f"{j.title}{Path(name).suffix}", f"Entrada (*{Path(name).suffix})")
        if p:
            from ..io.writers import atomic_write
            atomic_write(p, text)
            for n, t in inputs.companions(j, self.frame).items():
                atomic_write(Path(p).parent / n, t)
            self.win.notify(f"Entrada gravada em {p}")

    def _save_slurm(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta para o pacote Slurm")
        if not d:
            return
        from ..io.writers import atomic_write
        j = self.job()
        w = programs.workspace(d, j)
        name, text = inputs.input_for(j, self.frame)
        atomic_write(w / name, text)
        for n, t in inputs.companions(j, self.frame).items():
            atomic_write(w / n, t)
        atomic_write(w / "submeter.sh", self.slurm.toPlainText())
        self.win.notify(f"Pacote gravado em {w}. Envie-o ao cluster e use 'sbatch submeter.sh'.")

    def _run(self):
        self.win.settings.setValue("jobs/folder", self.folder.text())
        if self.scope.currentData() == "one" or not self.scope.isEnabled():
            if self.win.jobs.launch(self.job(), self.frame, self.folder.text(), self.view.doc.name):
                self.accept()
        elif self.win.jobs.launch_batch(self.batch(), self.folder.text()):
            self.accept()

    def batch(self):
        """[(cálculo, geometria, origem)] do lote."""
        j = self.job()
        if self.scope.currentData() == "frames":
            w = len(str(len(self.view.frames)))
            return [(replace(j, title=f"{j.title}_{k:0{w}d}"), f, f"{self.view.doc.name}, geometria {k}") for k, f in enumerate(self.view.frames, 1)]
        out = []
        for v in self.win.views():
            f = v.frame
            if f is None or not len(f.numbers):
                continue
            q, m = (v.session.state.charge, v.session.state.multiplicity) if v.session is not None else (v.calc.charge, v.calc.multiplicity)
            q = q or 0
            m = m or 1 + (int(f.numbers.sum()) - q) % 2
            if v is self.view:
                q, m = j.charge, j.multiplicity
            out.append((replace(j, title=v.doc.stem.replace(" ", "_")[:40], charge=q, multiplicity=m, frozen=j.frozen if v is self.view else (), constraints=j.constraints if v is self.view else ()), f, v.doc.name))
        return out


class BatchDialog(Dialog):
    """Refinamento de um ensemble: uma pasta por confôrmero, com entrada e Slurm em matriz."""

    def __init__(self, win, view):
        super().__init__(win, "Preparar refinamento do conjunto", (560, 460))
        self.view = view
        self.engine = W.combo([e for e in ENGINES if e[0] in ("orca", "gaussian", "xtb")], lambda _: self._engine())
        self.task = W.combo([(k, TASKS[k]) for k in ("sp", "opt", "optfreq")], None, "optfreq")
        self.method, self.basis = W.combo([], editable=True), W.combo([], editable=True)
        self.solvent = W.combo(list(inputs.SOLVENTS.items()))
        self.cores, self.mem = W.spin(8, 1, 512), W.spin(16000, 500, 2_000_000, None, 1000, " MB")
        self.max = W.spin(min(20, len(view.frames)), 1, len(view.frames))
        self.box.addWidget(W.group("Cálculo", ("Programa", self.engine), ("Tarefa", self.task), ("Método", self.method), ("Base", self.basis), ("Solvente", self.solvent), ("Núcleos", self.cores), ("Memória", self.mem)))
        self.box.addWidget(W.group("Conjunto", ("Confôrmeros (os mais estáveis)", self.max)))
        self.box.addStretch(1)
        self.buttons("Gerar pastas…", self._save)
        self._engine()

    def _engine(self):
        e = self.engine.currentData()
        for w, items in ((self.method, inputs.METHODS[e]), (self.basis, inputs.BASES.get(e, []))):
            w.clear()
            for m in items:
                w.addItem(m, m)
        self.basis.setEnabled(e in inputs.BASES)

    def _save(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta de destino")
        if not d:
            return
        from ..io.writers import atomic_write
        fr = self.view.frames
        e = [f.energy for f in fr]
        order = sorted(range(len(fr)), key=lambda k: e[k]) if None not in e else range(len(fr))
        order = list(order)[:self.max.value()]
        c = self.view.calc
        n = int(fr[0].numbers.sum())
        q = c.charge or 0
        j = Job(self.engine.currentData(), self.task.currentData(), self.method.currentText(), self.basis.currentText() if self.basis.isEnabled() else "", self.solvent.currentData(), "", q,
                c.multiplicity or 1 + (n - q) % 2, self.cores.value(), self.mem.value(), title=self.view.doc.stem.replace(" ", "_")[:30])
        try:
            root = programs.workspace(d, j)
            for r, k in enumerate(order, 1):
                p = root / f"conf_{r:03d}"
                p.mkdir()
                name, text = inputs.input_for(j, fr[k])
                atomic_write(p / name, text)
            s = inputs.slurm(j).replace("#SBATCH --output=slurm-%j.out", f"#SBATCH --output=slurm-%A_%a.out\n#SBATCH --array=1-{len(order)}")
            s = s.replace('cd "$SLURM_SUBMIT_DIR"', 'cd "$SLURM_SUBMIT_DIR/$(printf \'conf_%03d\' "$SLURM_ARRAY_TASK_ID")"')
            atomic_write(root / "submeter.sh", s)
        except (OSError, ValueError) as exc:
            self.win.error("Refinamento não preparado", str(exc))
            return
        self.win.notify(f"{len(order)} entradas e um script Slurm em matriz gravados em {root}")
        self.accept()


class JobItem(QObject):
    updated = Signal()

    def __init__(self, runner, source):
        super().__init__()
        self.runner, self.source, self.opened = runner, source, False
        self.batch = None           # número do lote


class JobsPanel(QWidget):
    """Lista de cálculos locais com convergência ao vivo e cancelamento."""

    def __init__(self, win):
        super().__init__()
        self.win, self.items = win, []
        self.table = W.Table(["Cálculo", "Estado", "Energia (Eh)", "Passos", "Tempo"], sort=False)
        self.table.picked.connect(lambda _: self._detail())
        self.plot = PlotWidget()
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; padding: 4px;")
        self.cancel = W.button("Cancelar", self._cancel, "stop")
        self.open = W.button("Abrir resultado", self._open)
        self.dir = W.button("Copiar caminho", self._copy)
        self.all = W.button("Abrir o lote", self._open_batch)
        self.table_ = W.button("Tabela…", self._export)
        self.table_.setToolTip("Grava em CSV a energia, a energia de Gibbs, o estado e a pasta de cada cálculo da lista")
        self.msg = W.label("", "muted", True)
        left = QWidget()
        v = QVBoxLayout(left)
        v.setContentsMargins(8, 6, 6, 6)
        v.addWidget(self.table, 1)
        v.addWidget(self.msg)
        v.addWidget(W.row(self.cancel, self.open, self.all, self.table_, self.dir, None))
        t = QTabWidget()
        t.addTab(self.plot, "Convergência")
        t.addTab(self.log, "Saída")
        s = QSplitter()
        s.addWidget(left)
        s.addWidget(t)
        s.setSizes([420, 600])
        h = QVBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(s)
        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self._tick)
        self._buttons()

    def launch(self, job, frame, folder, source):
        try:
            r = programs.prepare(job, frame, folder)
        except (base.EngineMissing, OSError, ValueError) as exc:
            self.win.error("O cálculo não foi iniciado", str(exc))
            return False
        self.items.append(JobItem(r, source))
        r.status.state = "executando"       # não entra na fila de um lote
        r.start()
        self.timer.start()
        self.fill()
        self.table.choose(len(self.items) - 1)
        self.win.show_jobs()
        self._detail()
        return True

    def launch_batch(self, tasks, folder):
        """Prepara todos antes de iniciar: um erro de entrada aparece já, e não no meio da fila."""
        new = []
        for job, frame, source in tasks:
            try:
                new.append(JobItem(programs.prepare(job, frame, folder), source))
            except (base.EngineMissing, OSError, ValueError) as exc:
                self.win.error("O lote não foi iniciado", f"{source}: {exc}")
                return False
        n = 1 + max((i.batch or 0 for i in self.items), default=0)
        for i in new:
            i.batch = n
        self.items += new
        self._next()
        self.timer.start()
        self.fill()
        self.table.choose(len(self.items) - len(new))
        self.win.show_jobs()
        self._detail()
        return True

    def _next(self):
        """Inicia o próximo da fila quando nada mais está em execução."""
        if not any(i.runner.status.state == "executando" for i in self.items):
            i = next((i for i in self.items if i.runner.status.state == "preparado"), None)
            if i:
                i.runner.status.state = "executando"
                i.runner.start()

    def running(self):
        return [i for i in self.items if i.runner.status.state in ("preparado", "executando")]

    def _current(self):
        s = self.table.selected()
        return self.items[s[0]] if s else None

    def fill(self):
        cur = self.table.selected()
        rows = []
        for i in self.items:
            s, j = i.runner.status, i.runner.job
            t = s.elapsed
            rows.append([f"{f'Lote {i.batch} · ' if i.batch else ''}{j.title}: {TASKS[j.task]} ({j.method or j.engine}{'/' + j.basis if j.basis else ''})", "na fila" if s.state == "preparado" else s.state, (s.energies[-1] if s.energies else None, 8), (float(len(s.energies)), 0), "" if t is None else f"{int(t // 60)}:{int(t % 60):02d}"])
        self.table.fill(rows)
        if cur:
            self.table.choose(cur[0])
        self._buttons()

    def _buttons(self):
        i = self._current()
        s = i.runner.status if i else None
        self.cancel.setEnabled(bool(s and s.state in ("preparado", "executando")))
        self.all.setEnabled(bool(i and i.batch and any(q.batch == i.batch and q.runner.status.outputs for q in self.items)))
        self.table_.setEnabled(bool(self.items))
        self.open.setEnabled(bool(s and s.outputs))
        self.dir.setEnabled(bool(i))
        self.msg.setText(s.message if s else "Nenhum cálculo iniciado nesta sessão." if not self.items else "")

    def _detail(self):
        i = self._current()
        self._buttons()
        if i is None:
            return
        s = i.runner.status
        e = np.array(list(s.energies), float)
        if len(e) > 1:
            self.plot.set_plot(Plot("Energia por passo", "Passo", "E − E mínima (kcal/mol)", [Series(np.arange(1, len(e) + 1.0), (e - e.min()) * HARTREE_KCAL, ids=list(range(len(e))), tips=[f"Passo {k + 1}: {number(v, 12)} Eh" for k, v in enumerate(e)])], zero=True), True)
        else:
            self.plot.set_plot(Plot(note="Aguardando energias" if s.state == "executando" else "Este cálculo não registrou energias por passo"))
        t = "\n".join(list(s.tail))
        if t != self.log.toPlainText():
            bar = self.log.verticalScrollBar()
            end = bar.value() >= bar.maximum() - 4
            self.log.setPlainText(t)
            if end:
                bar.setValue(bar.maximum())

    def _tick(self):
        self.fill()
        self._detail()
        for i in self.items:
            s = i.runner.status
            if s.finished and not i.opened:
                i.opened = True
                n = i.runner.job.title
                if i.batch:
                    if not any(q.batch == i.batch and not q.runner.status.finished for q in self.items):
                        own = [q.runner.status.state for q in self.items if q.batch == i.batch]
                        self.win.notify(f"Lote {i.batch}: {own.count('concluído')} de {len(own)} cálculos concluídos. Use “Abrir o lote” ou “Tabela…” no painel de cálculos.")
                    continue
                if s.state == "concluído":
                    self.win.notify(f"{n}: concluído em {fmt(s.elapsed, 0)} s. Resultado aberto.")
                    self._open(i)
                elif s.state == "falhou":
                    self.win.notify(f"{n}: falhou. {s.message}")
        self._next()
        if not self.running():
            self.timer.stop()
            self.fill()

    def _cancel(self):
        i = self._current()
        rest = [q for q in self.items if i and i.batch and q.batch == i.batch and q.runner.status.state == "preparado"]
        if i is None:
            return
        box = QMessageBox(QMessageBox.Question, "Cancelar cálculo", f"Interromper {i.runner.job.title}? Os arquivos parciais serão mantidos.", QMessageBox.Yes | QMessageBox.No, self)
        lot = box.addButton(f"Cancelar o lote inteiro ({len(rest)} na fila)", QMessageBox.DestructiveRole) if rest else None
        r = box.exec()
        if lot is not None and box.clickedButton() is lot:
            for q in [*rest, i]:
                self._drop(q)
        elif r == QMessageBox.Yes:
            self._drop(i)
        self._tick()

    def _drop(self, i):
        s = i.runner.status
        if s.state == "preparado":          # ainda na fila: não há processo a encerrar
            s.state, s.message, s.finished = "cancelado", "Retirado da fila antes de começar.", time.time()
        else:
            i.runner.cancel()

    def _open_batch(self):
        i = self._current()
        p = [q.runner.status.outputs[0] for q in self.items if q.batch == i.batch and q.runner.status.outputs]
        if len(p) > 12 and QMessageBox.question(self, "Abrir o lote", f"Abrir {len(p)} documentos?") != QMessageBox.Yes:
            return
        self.win.open_paths(p)

    def _export(self):
        p = self.win.save_name("Exportar tabela de cálculos", "calculos.csv", "Tabela CSV (*.csv)")
        if not p:
            return
        from ..io.writers import atomic_write
        atomic_write(p, self.csv())
        self.win.notify(f"Tabela gravada em {p}")

    def csv(self):
        """Uma linha por cálculo, com os valores lidos dos arquivos de resultado."""
        import csv
        import io

        from ..io import registry
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["lote", "nome", "origem", "tarefa", "nível", "carga", "multiplicidade", "estado", "energia_eh", "gibbs_eh", "n_imag", "tempo_s", "pasta"])
        for i in self.items:
            j, s, e, g, im = i.runner.job, i.runner.status, None, None, None
            if s.outputs and s.state == "concluído":
                try:
                    for c in registry.load(Path(s.outputs[0])).calculations:
                        e = c.energy if c.energy is not None else e
                        g = c.value("Energia livre G") or g
                        im = len(c.modes.imaginary) if c.modes is not None else im
                except registry.ReadError:
                    pass
            w.writerow([i.batch or "", j.title, i.source, TASKS[j.task], "/".join(filter(None, (j.method or j.engine, j.basis))), j.charge, j.multiplicity, "na fila" if s.state == "preparado" else s.state,
                        "" if e is None else f"{e:.10f}", "" if g is None else f"{g:.10f}", "" if im is None else im, "" if s.elapsed is None else f"{s.elapsed:.1f}", i.runner.workdir])
        return out.getvalue()

    def _open(self, i=None):
        i = i or self._current()
        if i:
            self.win.open_paths(i.runner.status.outputs[:1])

    def _copy(self):
        from PySide6.QtGui import QGuiApplication
        QGuiApplication.clipboard().setText(str(self._current().runner.workdir))
        self.win.notify(str(self._current().runner.workdir))
