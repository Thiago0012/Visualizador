"""Binários próprios do ORCA (.gbw) e do Gaussian (.chk), convertidos pelo utilitário de cada programa, quando ele está instalado.

Só roda depois do sim de quem usa. O arquivo original é copiado para uma pasta temporária, e nada é gravado ao lado dele.
"""
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

from ..core.model import Cancelled, ReadError, display_name

TOOLS = {".gbw": ("orca", "orca_2mkl", "ORCA"), ".chk": ("gaussian", "formchk", "Gaussian")}
MANUAL = {".gbw": "orca_2mkl nome -molden", ".chk": "formchk nome.chk nome.fchk"}


class NeedsConversion(ReadError):
    """O arquivo só é lido depois de convertido por ``tool``."""

    def __init__(self, path, tool, program):
        super().__init__(f"este binário do {program} precisa ser convertido por {Path(tool).name}")
        self.path, self.tool, self.program = Path(path), tool, program


def tool_for(suffix):
    """Caminho do conversor instalado, ou None: ao lado do programa configurado ou no PATH."""
    from ..engines.base import locate
    if suffix not in TOOLS:
        return None
    engine, name, _ = TOOLS[suffix]
    name += ".exe" if os.name == "nt" else ""
    exe = locate(engine)
    near = [str(Path(exe).resolve().parent / name), str(Path(exe).parent / name)] if exe else []
    return next((c for c in [*near, shutil.which(name)] if c and os.access(c, os.X_OK) and Path(c).is_file()), None)


def refusal(path):
    """Exceção para um binário reconhecido: pedido de conversão, ou instruções quando falta o programa."""
    s = Path(path).suffix.lower()
    if s not in TOOLS:
        return ReadError("arquivo binário não suportado")
    tool = tool_for(s)
    if tool:
        return NeedsConversion(path, tool, TOOLS[s][2])
    return ReadError(f"este é um binário do {TOOLS[s][2]}. Converta-o com '{MANUAL[s]}' onde o programa estiver instalado, ou informe o caminho do {TOOLS[s][2]} em Ajuda, Diagnóstico e programas externos")


def convert(path, tool, cancelled=lambda: False, timeout=600):
    """Converte em pasta temporária e devolve (caminho do texto, pasta). Quem chama apaga a pasta."""
    from ..engines.base import NO_WINDOW, kill_tree
    path = Path(path)
    folder = Path(tempfile.mkdtemp(prefix="lqcviw_"))
    try:
        s = path.suffix.lower()
        shutil.copyfile(path, folder / ("entrada" + s))
        args = [tool, "entrada", "-molden"] if s == ".gbw" else [tool, "entrada.chk", "entrada.fchk"]
        out = folder / ("entrada.molden.input" if s == ".gbw" else "entrada.fchk")
        with open(folder / "conversao.txt", "wb") as log:
            p = subprocess.Popen(args, cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt", creationflags=NO_WINDOW)
            waited = 0.0
            while True:
                try:
                    p.wait(0.2)
                    break
                except subprocess.TimeoutExpired:
                    waited += 0.2
                    if cancelled() or waited > timeout:
                        if os.name == "nt":
                            kill_tree(p)
                        else:
                            os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
                        if cancelled():
                            raise Cancelled("conversão cancelada") from None
                        raise ReadError(f"{Path(tool).name} passou de {timeout} s e foi interrompido") from None
        if not out.is_file() or not out.stat().st_size:
            tail = (folder / "conversao.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            raise ReadError(f"{Path(tool).name} não gerou o arquivo convertido" + (": " + " ".join(tail)[:300] if tail else ""))
        return out, folder
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def load(path, tool, progress=None, cancelled=None):
    """Documento lido da conversão, com o nome e o caminho do arquivo original."""
    from .registry import load as read
    out, folder = convert(path, tool, cancelled or (lambda: False))
    try:
        doc = read(out, progress, cancelled or (lambda: False))
        doc.path, doc.name = Path(path), display_name(path)
        doc.text = False
        doc.warnings.insert(0, f"Convertido por {Path(tool).name} em uma pasta temporária; o original não foi alterado.")
        return doc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
