"""Conjunto de arquivos: a janela que os reúne em um cálculo só e o painel que mostra de onde veio cada informação."""
import hashlib
import re
from pathlib import Path

import shiboken6
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QDialogButtonBox, QFileDialog, QListView, QTableWidgetItem, QTreeView

from ..core.units import many
from ..io import bundle, registry
from ..project.store import data_dir
from . import theme, widgets as W
from .dialogs import Dialog
from .i18n import t as tr
from .panels import Panel

HEAD = ["Arquivo", "Situação", "O que foi feito", "Formato"]


def stored_path(name, roots, excluded):
    """Lugar em que um conjunto ainda não salvo fica guardado, para reabrir pelos recentes e depois de uma queda."""
    key = hashlib.sha256("\n".join([name, *map(str, roots), "-", *map(str, excluded)]).encode()).hexdigest()[:12]
    d = data_dir() / "conjuntos" / key
    d.mkdir(parents=True, exist_ok=True)
    return d / ((re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(". ") or "Conjunto")[:80] + bundle.SUFFIX)


def rows(parts):
    """Linhas da tabela de arquivos: primeiro o que foi usado; o que ficou à parte vem em destaque."""
    order = {bundle.USED: 0, bundle.APART: 1, bundle.SAME: 2, bundle.UNREAD: 3}
    ids = sorted(range(len(parts)), key=lambda k: order[parts[k].state])
    out = []
    for k in ids:
        p = parts[k]
        state = QTableWidgetItem(p.state.capitalize())
        if p.state in (bundle.APART, bundle.UNREAD):
            state.setForeground(QColor(theme.current.warn if p.state == bundle.APART else theme.current.muted))
        name, what = QTableWidgetItem(p.name), QTableWidgetItem(p.text[:1].upper() + p.text[1:])
        name.setToolTip(str(p.path))
        what.setToolTip(p.text)
        out.append([name, state, what, p.kind or "—"])
    return out, ids


def counts(parts):
    n = {s: sum(p.state == s for p in parts) for s in (bundle.USED, bundle.SAME, bundle.APART, bundle.UNREAD)}
    words = ((bundle.USED, "usado"), (bundle.SAME, "repetido"), (bundle.APART, "à parte"), (bundle.UNREAD, "não lido"))
    return ", ".join(f"{n[s]} {w}" + ("s" if n[s] > 1 and s != bundle.APART and s != bundle.UNREAD else "") for s, w in words if n[s]).replace("não lido", "não lido(s)")


def pick_folders(parent, start):
    """Uma ou mais pastas. O seletor do sistema só aceita uma por vez; o do Qt aceita várias."""
    d = QFileDialog(parent, tr("Escolher pastas (Ctrl ou Shift para várias)"), start)
    d.setFileMode(QFileDialog.Directory)
    d.setOptions(QFileDialog.DontUseNativeDialog | QFileDialog.ShowDirsOnly)
    d.setLabelText(QFileDialog.Accept, tr("Escolher"))
    for v in [d.findChild(QListView, "listView"), d.findChild(QTreeView, "treeView")]:
        if v is not None:
            v.setSelectionMode(QAbstractItemView.ExtendedSelection)
    if d.exec() != QFileDialog.Accepted:
        return []
    found = [Path(p) for p in d.selectedFiles()]
    return [p for p in found if p.is_dir() and not (len(found) > 1 and any(p in q.parents for q in found))]       # a pasta de cima vem junto quando se escolhem várias


class BundleDialog(Dialog):
    """Junta arquivos e pastas e mostra, antes de abrir, o que cada um traz."""

    def __init__(self, win, roots=(), name="", excluded=(), replaces=None):
        super().__init__(win, "Abrir cálculo completo", (980, 580))
        self.setAcceptDrops(True)
        self.roots, self.excluded, self.replaces = [], [Path(p) for p in excluded], replaces
        self.doc, self.parts, self.cache, self.task = None, [], {}, None
        self.box.addWidget(W.label("Junte aqui os arquivos e as pastas de um mesmo cálculo: um NEB com as imagens, a otimização com as frequências, os dois sentidos de um IRC, uma busca do ADTS. "
                                   "Eles abrem como se fossem um arquivo só. O que for de outra molécula ou de outro estado fica à parte.", "muted", True))
        self.name = W.line("Nome do conjunto", text=name)
        self.named = bool(name)
        self.name.textEdited.connect(lambda t: setattr(self, "named", bool(t.strip())))
        self.box.addWidget(W.row(W.button("Adicionar arquivos…", self._files, "add"), W.button("Adicionar pastas…", self._folders, "open"), W.button("Retirar da lista", self._drop), W.label("Nome"), self.name))
        self.table = W.Table(HEAD, multi=True, shortest=150)
        self.table.setAcceptDrops(False)
        self.box.addWidget(self.table, 1)
        self.info = W.label("Adicione arquivos ou pastas, ou arraste-os para esta janela.", "", True)
        self.box.addWidget(self.info)
        b = self.buttons("Abrir como um cálculo só", self._open)
        self.apart = b.addButton(tr("Abrir os que ficaram à parte"), QDialogButtonBox.ActionRole)
        self.apart.clicked.connect(self._open_apart)
        self._state()
        self.add(roots)

    # Lista ------------------------------------------------------------------------------------------------

    def add(self, paths):
        new = [Path(p).absolute() for p in paths]
        for p in list(new):
            if p.suffix.lower() == bundle.SUFFIX and p.is_file():       # um conjunto gravado traz a própria lista
                try:
                    name, roots, out, _ = bundle.stored(p)
                except (OSError, ValueError) as exc:
                    self.info.setText(f"{p.name}: {exc}")
                    roots, out, name = [], [], ""
                new.remove(p)
                new += roots
                self.excluded += out
                if name and not self.named:
                    self.name.setText(name)
                    self.named = True
        new = [p for p in dict.fromkeys(new) if p.exists()]
        if not new:
            return
        self.excluded = [p for p in self.excluded if p not in new]
        self.roots += [p for p in new if p not in self.roots]
        self._read()

    def _files(self):
        p, _ = QFileDialog.getOpenFileNames(self, tr("Adicionar arquivos"), self._folder(), registry.file_filter())
        self._remember(p)
        self.add(p)

    def _folders(self):
        p = pick_folders(self, self._folder())
        self._remember(p)
        self.add(p)

    def _folder(self):
        return self.win.settings.value("ui/folder", str(Path.home()))

    def _remember(self, paths):
        if paths:
            self.win.settings.setValue("ui/folder", str(Path(paths[0]).parent))

    def _drop(self):
        gone = [self.parts[k].path for k in self.table.selected()]
        if not gone:
            self.info.setText("Selecione na tabela o que quer retirar.")
            return
        for p in gone:
            if p in self.roots:
                self.roots.remove(p)
            else:
                self.excluded.append(p)
        self.roots = [r for r in self.roots if not r.is_dir() or bundle.collect([r], self.excluded)[0]]
        self._read()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        e.acceptProposedAction()
        self.add([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    # Leitura ----------------------------------------------------------------------------------------------

    def _read(self):
        """Lê o que falta e remonta. Só a última lista pedida vale."""
        if self.task is not None and shiboken6.isValid(self.task):
            self.task.cancel()
        self.doc, self.wrong = None, ""
        if not self.named:
            self.name.setText(bundle.suggest(self.roots) if self.roots else "")
        if not self.roots:
            self.parts, self.task = [], None
            self.table.fill([])
            self.info.setText("Adicione arquivos ou pastas, ou arraste-os para esta janela.")
            self._state()
            return
        self.info.setText("Lendo os arquivos…")
        roots, out, name, cache = list(self.roots), list(self.excluded), self.name.text(), dict(self.cache)

        def work(k):
            files, more = bundle.collect(roots, out)
            parts = bundle.read_parts(files, k.report, k.is_cancelled, cache)
            try:
                doc, wrong = bundle.assemble(name, roots, parts, out), ""
                if more:
                    doc.warnings.append(f"As pastas têm mais de {bundle.MAX_FILES} arquivos: {more} não foram lidos. Escolha pastas menores.")
            except bundle.ReadError as exc:         # a tabela ainda mostra o motivo de cada arquivo
                doc, wrong = None, str(exc)
            return parts, doc, wrong, cache
        want = (roots, out)

        def got(r):
            if shiboken6.isValid(self) and want == (self.roots, self.excluded):
                self.parts, self.doc, self.wrong, self.cache = r
                self._show()
        self.task = self.win.run("Lendo o conjunto", work, got, lambda e: shiboken6.isValid(self) and self.info.setText(f"Não foi possível ler: {e}"))
        self._state()

    def _show(self):
        self.table.fill(*rows(self.parts))
        if self.doc is None:
            self.info.setText((self.wrong[:1].upper() + self.wrong[1:] or "Nenhum arquivo para ler") + ".")
        else:
            c = self.doc.main
            others = len(self.doc.calculations) - 1
            text = f"Principal: {c.title}, {c.frames[-1].formula if c.frames else ''}" + (f", {c.level}" if c.level else "") + (f". Mais {many(others, 'cálculo')} da mesma molécula" if others else "")
            warn = [w for w in self.doc.warnings if "à parte" not in w]
            self.info.setText(f"{text}. Arquivos: {counts(self.parts)}." + ("\n" + "\n".join(warn) if warn else ""))
        self._state()

    def _state(self):
        self.ok.setEnabled(self.doc is not None)
        self.apart.setEnabled(any(p.state == bundle.APART for p in self.parts))

    # Abrir ------------------------------------------------------------------------------------------------

    def _open(self):
        if self.doc is None:
            return
        doc, win, old = self.doc, self.win, self.replaces
        doc.name = doc.bundle.name = self.name.text().strip() or doc.name
        self.accept()
        win.show_bundle(doc, old)

    def _open_apart(self):
        self.win.open_paths([p.path for p in self.parts if p.state == bundle.APART and p.doc is not None and not p.doc.format.startswith("Entrada")])


class Sources(Panel):
    """Arquivos que formam o documento e o que cada um trouxe."""
    key, title = "sources", "Arquivos do conjunto"

    def build(self, v):
        self.head = W.label("", "title", True)
        self.note = W.label("", "muted", True)
        self.table = W.Table(HEAD, shortest=70, tall=16)
        self.table.picked.connect(self._pick)
        self.table.opened.connect(lambda _: self._text())
        self.why = W.label("", "", True)
        self.read = W.button("Ver texto", self._text, tip="Mostra o texto original deste arquivo")
        self.alone = W.button("Abrir à parte", self._alone, tip="Abre só este arquivo, em outra aba")
        self.change = W.button("Mudar arquivos…", self._change, tip="Acrescenta ou retira arquivos deste conjunto")
        self.keep = W.button("Salvar conjunto…", self._save, tip="Grava a lista de arquivos em um .lqcconj, para reabrir tudo com um clique")
        v.addWidget(W.column(self.head, self.note, self.table, self.why, W.row(self.read, self.alone, None), W.row(self.change, self.keep, None),
                             W.label("Os originais não são copiados nem alterados. Se um deles mudar, use Recarregar (F5).", "muted", True)))

    @property
    def parts(self):
        return self.view.doc.bundle.parts

    def fill(self):
        self.head.setText(self.view.doc.name)
        self.note.setText(f"Arquivos: {counts(self.parts)}.")
        self.table.fill(*rows(self.parts))
        self.table.choose(self.table.ident(0))
        self._pick(self.table.ident(0))

    def _pick(self, k):
        p = self.parts[k]
        self.why.setText(f"{p.name}: {p.text}." if p.text else p.name)
        self.read.setEnabled(self.view.readable(p.path))
        self.alone.setEnabled(p.doc is not None)

    def _chosen(self):
        s = self.table.selected()
        return self.parts[s[0]] if s else None

    def _text(self):
        p = self._chosen()
        if p is not None and self.view.readable(p.path):
            self.view.show_file(p.path)

    def _alone(self):
        p = self._chosen()
        if p is not None:
            self.win.open_paths([p.path])

    def _change(self):
        b = self.view.doc.bundle
        BundleDialog(self.win, b.roots, self.view.doc.name, b.excluded, self.view).show()

    def _save(self):
        self.win.save_bundle(self.view)
