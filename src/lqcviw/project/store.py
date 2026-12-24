"""Projetos (.lqcproj) e recuperação de sessão. Guarda referências, notas e estado; nunca modifica os arquivos originais."""
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..io.writers import atomic_write

SCHEMA = "lqcviw-project-1"


@dataclass
class Entry:
    path: str
    group: str = ""
    note: str = ""
    tags: list = field(default_factory=list)
    sha256: str = ""
    added: float = 0.0
    summary: dict = field(default_factory=dict)     # programa, tipo, nível, energia… para busca sem reabrir


@dataclass
class Project:
    name: str = "Projeto sem título"
    entries: list = field(default_factory=list)
    notes: str = ""
    view: dict = field(default_factory=dict)
    path: Path | None = None
    created: float = field(default_factory=time.time)

    def add(self, doc, group=""):
        p = str(Path(doc.path).resolve())
        e = next((e for e in self.entries if e.path == p), None)
        if e is None:
            e = Entry(p, group, sha256=digest(p), added=time.time())
            self.entries.append(e)
        e.summary = summarize(doc)
        return e

    def remove(self, path):
        self.entries = [e for e in self.entries if e.path != str(path)]

    def groups(self):
        return sorted({e.group for e in self.entries if e.group})

    def changed(self):
        """Entradas ausentes ou cujo conteúdo mudou desde que foram adicionadas."""
        out = {}
        for e in self.entries:
            if not Path(e.path).is_file():
                out[e.path] = "ausente"
            elif e.sha256 and digest(e.path) != e.sha256:
                out[e.path] = "alterado"
        return out

    def search(self, text="", program="", kind=""):
        words = text.lower().split()

        def ok(e):
            s = e.summary
            hay = " ".join([Path(e.path).name, e.group, e.note, *e.tags, *(str(v) for v in s.values())]).lower()
            return all(w in hay for w in words) and (not program or s.get("programa") == program) and (not kind or kind in s.get("tipo", ""))
        return [e for e in self.entries if ok(e)]

    def save(self, path=None):
        path = Path(path or self.path)
        base = path.resolve().parent
        data = {"schema": SCHEMA, "name": self.name, "notes": self.notes, "view": self.view, "created": self.created, "saved": time.time(), "entries": []}
        for e in self.entries:
            d = asdict(e)
            try:                # caminho relativo permite mover a pasta inteira
                d["relative"] = os.path.relpath(e.path, base)
            except ValueError:
                pass
            data["entries"].append(d)
        atomic_write(path, json.dumps(data, ensure_ascii=False, indent=1))
        self.path = path

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError("o arquivo de projeto está corrompido") from exc
        if d.get("schema") != SCHEMA:
            raise ValueError("este arquivo não é um projeto do LQCViw ou foi criado por uma versão mais nova")
        out, moved, view = [], {}, d.get("view", {})
        for e in d["entries"]:
            rel = e.pop("relative", None)
            if rel and not Path(e["path"]).is_file():
                p = (path.resolve().parent / rel).resolve()
                if p.is_file():
                    moved[e["path"]] = str(p)
                    e["path"] = str(p)
            out.append(Entry(**{k: v for k, v in e.items() if k in Entry.__dataclass_fields__}))
        if moved:
            view = {**view, "abertos": [moved.get(p, p) for p in view.get("abertos", [])], "cenas": {moved.get(p, p): s for p, s in view.get("cenas", {}).items()}}
        return cls(d["name"], out, d.get("notes", ""), view, path, d.get("created", 0.0))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as st:
        while block := st.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def summarize(doc):
    c, f = doc.first_structure()
    if c is None:
        return {"programa": doc.program or doc.format}
    d = {"programa": doc.program or doc.format, "tipo": c.kind, "nível": c.level, "fórmula": f.formula, "energia": c.energy, "estado": c.status,
         "carga": c.charge, "multiplicidade": c.multiplicity}
    return {k: v for k, v in d.items() if v is not None}


def data_dir():
    base = os.environ.get("XDG_DATA_HOME") or (os.environ.get("LOCALAPPDATA") if os.name == "nt" else None) or Path.home() / ".local/share"
    p = Path(base) / "LQCViw"
    p.mkdir(parents=True, exist_ok=True)
    return p


class Session:
    """Salvamento automático, um arquivo por janela aberta. O que sobra de um processo que já não existe indica encerramento inesperado."""

    def __init__(self, path=None):
        self.path = Path(path) if path else data_dir() / f"sessao-{os.getpid()}.json"

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write(self, state, clean=False):
        if clean:
            self.path.unlink(missing_ok=True)
        else:
            atomic_write(self.path, json.dumps({**state, "time": time.time()}, ensure_ascii=False))

    def abandoned(self):
        """Sessões deixadas por processos encerrados sem aviso, da mais recente para a mais antiga: [(arquivo, estado)]."""
        out = []
        for p in self.path.parent.glob("sessao-*.json"):
            if p != self.path and not _alive(int(p.stem.split("-")[1])):
                s = Session(p).read()
                if s and (s.get("files") or s.get("edits")):
                    out.append((p, s))
                else:
                    p.unlink(missing_ok=True)
        return sorted(out, key=lambda k: -k[1].get("time", 0))


def _alive(pid):
    """Se o processo existe e ainda é o LQCViw (o número pode ter sido reaproveitado)."""
    f = Path(f"/proc/{pid}/cmdline")
    if Path("/proc/self").exists():
        try:
            return any(k in f.read_bytes() for k in (b"lqcviw", b"python"))
        except OSError:
            return False
    if os.name == "nt":             # os.kill(pid, 0) mandaria um Ctrl+C no Windows
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype, k.OpenProcess.argtypes = ctypes.c_void_p, (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        k.QueryFullProcessImageNameW.argtypes = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)
        k.GetExitCodeProcess.argtypes, k.CloseHandle.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)), (ctypes.c_void_p,)
        h = k.OpenProcess(0x1000, False, pid)           # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code, size, name = ctypes.c_uint32(), ctypes.c_uint32(1024), ctypes.create_unicode_buffer(1024)
        ok = k.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259 and k.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(size))
        k.CloseHandle(h)
        return bool(ok) and any(t in Path(name.value).name.lower() for t in ("python", "lqcviw"))
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def pack_edit(session):
    s = session.state
    return {"numbers": s.numbers.tolist(), "coords": s.coords.tolist(), "bonds": [[b.a, b.b, b.order, b.kind, b.source] for b in s.bonds], "frozen": sorted(s.frozen),
            "constraints": [[list(i), v] for i, v in s.constraints], "cell": None if s.cell is None else s.cell.tolist(), "pbc": list(s.pbc),
            "charge": s.charge, "multiplicity": s.multiplicity, "label": s.label}


def unpack_edit(d):
    from dataclasses import replace

    from ..core.model import Bond, Frame
    from ..editor.session import EditSession
    f = Frame(d["numbers"], d["coords"], d["cell"], tuple(d["pbc"]), label=d["label"])
    e = EditSession(f, [Bond(a, b, o, k, s) for a, b, o, k, s in d["bonds"]], d["charge"], d["multiplicity"])
    e.state = replace(e.state, frozen=frozenset(d["frozen"]), constraints=tuple((tuple(i), v) for i, v in d["constraints"]))
    return e
