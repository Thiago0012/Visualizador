"""Abrir pastas de resultados e tabelas de números que não são arquivos de química."""
import os
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCompleter, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QScrollArea, QWidget

from ..core.model import Cancelled, ReadError
from . import widgets as W
from .dialogs import Dialog
from .i18n import t as tr

SKIP = {"node_modules", "__pycache__", "site-packages", ".git"}


def scan(folder, report=lambda x: None, cancelled=lambda: False, depth=6, most=5000):
    """[(caminho, formato, bytes, data)] dos arquivos reconhecidos pelo conteúdo, e o número de arquivos olhados. Só o início de cada um é lido."""
    from ..io import convert, registry
    folder, out, seen = Path(folder), [], 0
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP and len(Path(base).relative_to(folder).parts) < depth)
        for n in sorted(names):
            if cancelled():
                raise Cancelled("busca cancelada")
            p = Path(base) / n
            if n.startswith(".") or seen >= most:
                continue
            try:
                st = p.stat()
                if not p.is_file() or not st.st_size:
                    continue
                seen += 1
                if p.suffix.lower() in registry._PACKED:
                    kind = "Compactado: " + (Path(n).with_suffix("").suffix.lstrip(".") or p.suffix.lstrip("."))
                else:
                    f = registry.detect(p)
                    kind = f.title if f else None
                    if f and f.key == "turbomole" and n != "control" and "control" in names:        # uma linha por cálculo: o control lê a pasta toda
                        continue
            except convert.NeedsConversion as exc:
                kind = f"Binário do {exc.program}, a converter"
            except (ReadError, OSError, ValueError):
                kind = None
            if kind:
                out.append((p, kind, st.st_size, st.st_mtime))
            report(min(0.99, seen / 500))
    return out, seen


class FolderDialog(Dialog):
    """Arquivos de uma pasta que o LQCViw sabe abrir."""

    def __init__(self, win, folder):
        super().__init__(win, "Abrir pasta de resultados", (900, 560))
        self.folder, self.files, self.seen = Path(folder), [], 0
        self.where = W.label(str(folder), "muted", True)
        self.find = W.line("Filtrar: nome, pasta ou formato…", lambda _: self._fill())
        self.info = W.label("Procurando…", "muted", True)
        self.table = W.Table(["Arquivo", "Formato", "Pasta", "Tamanho (kB)", "Modificado"], multi=True, shortest=200)
        self.table.opened.connect(lambda k: self._open([k]))
        top = QHBoxLayout()
        top.addWidget(self.where, 1)
        top.addWidget(W.button("Outra pasta…", self._other))
        self.box.addLayout(top)
        self.box.addWidget(self.find)
        self.box.addWidget(self.table, 1)
        self.box.addWidget(self.info)
        b = self.buttons("Abrir selecionados", lambda: self._open(self.table.selected()))
        b.addButton(tr("Abrir como um cálculo só…"), QDialogButtonBox.ActionRole).clicked.connect(self._together)
        b.addButton(tr("Tabela de resultados"), QDialogButtonBox.ActionRole).clicked.connect(self._results)
        self.read(folder)

    def _other(self):
        d = QFileDialog.getExistingDirectory(self, "Pasta de resultados", str(self.folder))
        if d:
            self.read(d)

    def read(self, folder):
        self.folder = Path(folder)
        self.where.setText(str(self.folder))
        self.info.setText("Procurando…")
        self.win.run(f"Procurando em {self.folder.name}", lambda k: scan(folder, k.report, k.is_cancelled), lambda r, f=self.folder: self._got(f, r))

    def _got(self, folder, r):
        import shiboken6
        if not shiboken6.isValid(self) or folder != self.folder:       # janela fechada, ou outra pasta pedida, durante a busca
            return
        self.files, self.seen = r
        self._fill()

    def _fill(self):
        q = self.find.text().lower()
        rel = lambda p: "" if p.parent == self.folder else str(p.parent.relative_to(self.folder))
        k = [i for i, (p, kind, _, _) in enumerate(self.files) if q in f"{p.name} {kind} {rel(p)}".lower()]
        self.table.fill([[p.name, kind, rel(p) or "—", (max(1.0, n / 1e3), 0), time.strftime("%Y-%m-%d %H:%M", time.localtime(t))] for p, kind, n, t in (self.files[i] for i in k)], k)
        self.info.setText(f"{len(k)} arquivo(s) reconhecido(s) entre {self.seen} examinados." if self.files else f"Nenhum arquivo reconhecido entre {self.seen} examinados.")

    def _open(self, ids):
        if not ids:
            self.info.setText("Selecione um ou mais arquivos na tabela.")
            return
        paths = [self.files[i][0] for i in ids]
        self.accept()
        self.win.open_paths(paths)

    def _together(self):
        """Os selecionados, ou a pasta inteira, reunidos em um conjunto."""
        ids, win = self.table.selected(), self.win
        paths = [self.files[i][0] for i in ids] if len(ids) > 1 else [self.folder]
        self.accept()
        win.open_bundle(paths)

    def _results(self):
        from .dialogs import ResultsDialog
        folder, win = self.folder, self.win
        self.accept()
        d = ResultsDialog(win)
        d.show()
        d.read_folder(folder)


def ask_table(win, path, why):
    """Texto que nenhum leitor reconhece, mas que tem uma tabela de números: abre o gráfico e diz isso. Devolve se abriu."""
    from ..io import columns
    from .dialogs import DataPlotDialog
    try:
        t = columns.read(path)
    except (ReadError, OSError, ValueError, MemoryError):
        return False
    if sum(len(b.data) for b in t) < 3:
        return False
    DataPlotDialog(win, path, t).show()
    win.notify(f"{Path(path).name}: não é um formato de química reconhecido; a tabela de números foi aberta como gráfico.")
    return True


def ask_elements(win, path, need):
    """Pergunta o elemento de cada tipo do LAMMPS. Devolve a escolha como texto (``lammps.pack``), ou None se a pessoa desistir."""
    from ..core.elements import SYMBOLS
    from ..io import lammps
    d = Dialog(win, "Elementos dos tipos do LAMMPS", (440, 200))
    d.setAttribute(Qt.WA_DeleteOnClose, False)       # os campos são lidos depois de fechar
    d.box.addWidget(W.label(f"{Path(path).name} identifica os átomos só pelo número do tipo. Escreva o símbolo de cada um; X para partículas que não são um átomo.", wrap=True))
    form, fields = QFormLayout(), {}
    known = QCompleter(SYMBOLS[1:])
    known.setCaseSensitivity(Qt.CaseInsensitive)
    for t in need.types:
        e = QLineEdit(need.found.get(t, ""))
        e.setCompleter(known)
        e.setMaximumWidth(90)
        e.setAccessibleName(f"Elemento do tipo {t}")
        form.addRow(f"Tipo {t}", e)
        fields[t] = e
    inner = QWidget()
    inner.setLayout(form)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setMinimumHeight(min(360, 24 + 38 * len(fields)))
    area.setWidget(inner)
    d.box.addWidget(area)
    b = QDialogButtonBox()
    ok = b.addButton("Abrir", QDialogButtonBox.AcceptRole)
    file = b.addButton("Usar arquivo de dados ou script…", QDialogButtonBox.ActionRole)
    b.addButton(tr("Cancelar"), QDialogButtonBox.RejectRole)
    b.accepted.connect(d.accept)
    b.rejected.connect(d.reject)
    d.box.addWidget(b)

    def symbol(e):
        s = e.text().strip().capitalize()
        return s if s in SYMBOLS else None

    def check():
        ok.setEnabled(all(symbol(e) for e in fields.values()))

    def from_file():
        f, _ = QFileDialog.getOpenFileName(d, "Arquivo de dados ou script do LAMMPS", str(Path(path).parent), "LAMMPS (*.data *.lmp *.lammps *.in in.* data.*);;Todos os arquivos (*)")
        if not f:
            return
        try:
            got = lammps.types_of(f)
        except (OSError, ValueError):
            got = {}
        for t, z in got.items():
            if t in fields and z:
                fields[t].setText(SYMBOLS[z])
        if not any(z for t, z in got.items() if t in fields):
            win.error("Nenhum elemento encontrado", f"{Path(f).name} não tem a seção Masses, nem os comandos mass, pair_coeff ou dump_modify element com os tipos deste dump.")
    file.clicked.connect(from_file)
    for e in fields.values():
        e.textChanged.connect(check)
    check()
    ok.setProperty("primary", "true")
    d.fields, d.ok = fields, ok
    said = lammps.pack({t: symbol(e) for t, e in fields.items()}) if d.exec() == Dialog.Accepted else None
    d.deleteLater()
    return said
