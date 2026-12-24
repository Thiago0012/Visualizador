"""Motores de cálculo: disponibilidade, preparação e execução local cancelável.

Regras: nada é executado sem pedido explícito; argumentos sempre separados (nunca um shell); pasta de trabalho própria;
um motor ausente gera ``EngineMissing`` com instruções, nunca um resultado substituto.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

TASKS = {"sp": "Energia (single point)", "opt": "Otimização de geometria", "freq": "Frequências", "optfreq": "Otimização + frequências",
         "ts": "Estado de transição", "scan": "Varredura relaxada", "irc": "Caminho a partir da sela (IRC)", "neb": "Caminho entre duas estruturas (NEB)", "qst": "Estado de transição entre duas estruturas (QST2)",
         "td": "Estados excitados e UV-Vis (TD-DFT)", "nmr": "Blindagens de RMN (GIAO)",
         "react": "Reatividade: N, N + 1 e N − 1 elétrons", "nics": "Aromaticidade (NICS)", "inter": "Energia de interação com correção de BSSE", "j": "Acoplamento magnético J (quebra de simetria)", "optx": "Otimização de estado excitado (TD-DFT)", "mecp": "Cruzamento entre estados de spin (MECP)", "strain": "Distorção e interação ao longo do caminho", "conf": "Busca conformacional"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)          # no Windows, um programa de terminal abriria uma janela preta
PATHS = ("irc", "neb", "optx", "mecp", "strain")          # tarefas do executor de caminhos do LQCViw


class EngineMissing(RuntimeError):
    pass


@dataclass
class Job:
    engine: str
    task: str = "opt"
    method: str = ""
    basis: str = ""
    solvent: str = ""
    extra: str = ""
    charge: int = 0
    multiplicity: int = 1
    cores: int = 1
    memory_mb: int = 2000       # total
    temperature: float = 298.15
    frozen: tuple = ()
    constraints: tuple = ()     # ((átomos, valor), …)
    scan: tuple | None = None   # (átomos, início, fim, pontos)
    timeout: float | None = None    # s
    title: str = "LQCViw"
    options: dict = field(default_factory=dict)
    product: object = None      # coordenadas (N, 3) do segundo extremo de NEB e QST2, na mesma ordem de átomos


@dataclass
class Status:
    """Estado observado de um cálculo, atualizado a partir da saída real do programa."""
    state: str = "preparado"    # preparado | executando | concluído | falhou | cancelado
    energies: list = field(default_factory=list)
    gradients: list = field(default_factory=list)
    message: str = ""
    started: float | None = None
    finished: float | None = None
    outputs: list = field(default_factory=list)     # arquivos para abrir ao final
    tail: deque = field(default_factory=lambda: deque(maxlen=400))

    @property
    def elapsed(self):
        return None if self.started is None else (self.finished or time.time()) - self.started


_CONFIG = {}                    # caminhos definidos pelo usuário: {"orca": "/opt/orca/orca"}


def configure(paths):
    _CONFIG.clear()
    _CONFIG.update({k: v for k, v in paths.items() if v})


PROGRAMS = {
    "xtb": ("xtb", "xTB", "GFN-xTB. " + "Acompanha o instalador do LQCViw; reinstale-o" + ". Ou informe o caminho em Ajuda → Diagnóstico."),
    "crest": ("crest", "CREST", "Busca conformacional. " + ("O CREST não tem versão para Windows; use os confôrmeros do RDKit." if os.name == "nt" else "Instale com 'conda install -c conda-forge crest'.")),
    "orca": ("orca", "ORCA", "Programa com licença acadêmica própria; instale-o e informe o caminho completo."),
    "gaussian": (("g16", "g09"), "Gaussian", "Programa comercial; instale-o e informe o caminho do executável g16."),
}


def locate(name):
    """Caminho do executável, ou None: o escolhido nas configurações, o que vem com o LQCViw ou o do sistema. ORCA é validado para não confundir com o leitor de tela 'orca' do GNOME."""
    names = PROGRAMS[name][0]
    names = (names,) if isinstance(names, str) else names
    for c in ([_CONFIG[name]] if _CONFIG.get(name) else []) + [w for n in names for w in (shutil.which(n, path=os.environ.get("LQCVIW_PROGRAMAS") or os.devnull), shutil.which(n))]:
        if not c or not os.access(c, os.X_OK) or Path(c).is_dir():
            continue
        if name == "orca" and not _is_quantum_orca(Path(c)):
            continue
        return str(Path(c))
    return None


def _is_quantum_orca(path):
    real = path.resolve()
    return any((real.parent / f"{n}{x}").exists() for n in ("orca_scf", "orca_startup", "orca_2mkl") for x in ("", ".exe"))


def version(name):
    exe = locate(name)
    if exe is None:
        return None
    if name in ("xtb", "crest"):
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, errors="replace", timeout=20, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            return "versão não identificada"
        m = re.search(r"[Vv]ersion\s+(\d+(?:\.\d+)+)", r.stdout + r.stderr)
        return m.group(1) if m else "versão não identificada"
    return "instalado"


def availability():
    """[(chave, nome, disponível, detalhe)] para o diagnóstico e para habilitar comandos."""
    out = []
    for mod, title, text in (("rdkit", "RDKit (MMFF94, UFF, confôrmeros)", "pip install rdkit"),
                             ("pyscf", "PySCF (HF, DFT, potencial eletrostático)", "pip install pyscf geometric")):
        if find_spec(mod):
            from importlib.metadata import version as v
            out.append((mod, title, True, v(mod)))
        else:
            out.append((mod, title, False, text))
    for k, (_, title, text) in PROGRAMS.items():
        exe = locate(k)
        out.append((k, title, exe is not None, exe or text))
    return out


def require(name):
    exe = locate(name)
    if exe is None:
        _, title, text = PROGRAMS[name]
        raise EngineMissing(f"{title} não foi encontrado neste computador. {text}")
    return exe


def kill_tree(p):
    """Encerra no Windows o processo e os que ele abriu: ``terminate`` deixaria os filhos rodando."""
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
    if p.poll() is None:
        p.kill()


def python():
    """Interpretador para processos de cálculo. O pythonw da janela do Windows não escreve a saída."""
    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    return str(console if exe.name.lower() == "pythonw.exe" and console.is_file() else exe)


class Runner:
    """Executa um processo em um grupo próprio, acompanha a saída e permite cancelamento seguro."""

    def __init__(self, job, command, workdir, stdout, parse=None, env=None, collect=None, on_update=None, stdin=None):
        self.job, self.command, self.workdir = job, [str(c) for c in command], Path(workdir)
        self.stdout_path, self.parse, self.env, self.collect = Path(stdout), parse, env or {}, collect
        self.on_update, self.stdin = on_update, stdin
        self.status = Status()
        self._cancel = threading.Event()
        self._thread = None
        self.process = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def cancel(self):
        self._cancel.set()

    def wait(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)
        return self.status

    def _emit(self):
        if self.on_update:
            self.on_update(self.status)

    def _kill(self):
        p = self.process
        for sig, wait in ((signal.SIGTERM, 5), (getattr(signal, "SIGKILL", signal.SIGTERM), 5)):
            try:
                if os.name == "posix":
                    os.killpg(p.pid, sig)
                else:
                    kill_tree(p)
                p.wait(wait)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue

    def _run(self):
        s = self.status
        s.state, s.started = "executando", time.time()
        self._emit()
        try:
            env = {**os.environ, **self.env}
            inp = open(self.stdin, "rb") if self.stdin else subprocess.DEVNULL
            with open(self.stdout_path, "wb") as out:
                self.process = subprocess.Popen(self.command, cwd=self.workdir, stdout=out, stderr=subprocess.STDOUT, stdin=inp, env=env,
                                                start_new_session=os.name == "posix", creationflags=NO_WINDOW)
            if self.stdin:
                inp.close()
            pos, rest = 0, b""
            while True:
                code = self.process.poll()
                with open(self.stdout_path, "rb") as st:
                    st.seek(pos)
                    data = st.read()
                    pos = st.tell()
                if data:
                    rest += data
                    *lines, rest = rest.split(b"\n")
                    for ln in lines:
                        t = ln.decode("utf-8", "replace")
                        s.tail.append(t)
                        if self.parse:
                            self.parse(t, s)
                    self._emit()
                if code is not None and not data:
                    break
                if self._cancel.is_set():
                    self._kill()
                    s.state, s.message = "cancelado", "Cancelado. Os arquivos parciais foram mantidos na pasta de trabalho."
                    return
                if self.job.timeout and time.time() - s.started > self.job.timeout:
                    self._kill()
                    s.state, s.message = "falhou", "O tempo limite foi atingido."
                    return
                time.sleep(0.15)
            if self.collect:
                self.collect(self, code)
            if s.state == "executando":
                s.state = "concluído" if code == 0 else "falhou"
                if code and not s.message:
                    s.message = f"O programa terminou com código {code}."
        except Exception as exc:
            s.state, s.message = "falhou", str(exc)
        finally:
            s.finished = time.time()
            self._emit()
