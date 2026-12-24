"""Utilitários de leitura: linhas numeradas, blocos e tabelas tolerantes a truncamento."""
import re

import numpy as np

from ..core.elements import atomic_number
from ..core.model import Cancelled

FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?")
MAX_TEXT = 1_500_000_000


def read_lines(path):
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    return text.splitlines()


def num(text):
    """float com expoente Fortran; None para asteriscos ou texto inválido."""
    try:
        return float(text.replace("D", "E").replace("d", "e"))
    except (ValueError, AttributeError):
        return None


def last_float(line):
    found = FLOAT.findall(line)
    return num(found[-1]) if found else None


def xyz_block(lines, start, symbol=0, xyz=1):
    """Lê linhas 'símbolo x y z' até a primeira linha incompatível."""
    z, pts, i = [], [], start
    while i < len(lines):
        f = lines[i].split()
        if len(f) < xyz + 3:
            break
        try:
            zi = atomic_number(f[symbol])
            p = [float(v) for v in f[xyz:xyz + 3]]
        except ValueError:
            break
        z.append(zi)
        pts.append(p)
        i += 1
    return np.array(z, int), np.array(pts, float).reshape(-1, 3), i


def matrix_blocks(lines, start, rows, columns):
    """Matriz impressa em blocos de colunas com cabeçalho de índices; retorna (matriz, próxima linha)."""
    m = np.full((rows, columns), np.nan)
    i = start
    while i < len(lines) and np.isnan(m).any():
        head = lines[i].split()
        if not head and i > start and i + 1 < len(lines) and lines[i + 1].split():
            i += 1                              # o ORCA 6 separa os blocos com uma linha vazia
            continue
        if not head or not all(h.isdigit() for h in head):
            break
        cols = [int(h) for h in head]
        if cols[-1] >= columns:
            break
        i += 1
        if i < len(lines) and lines[i].split() and not lines[i].split()[0].isdigit():
            i += 1                          # linha de representações irredutíveis (ORCA 6 com simetria)
        for r in range(rows):
            if i >= len(lines):
                return m, i
            f = lines[i].split()
            if len(f) != len(cols) + 1:
                return m, i
            m[r, cols] = [float(v) for v in f[1:]]
            i += 1
    return m, i


class Progress:
    """Contexto de leitura com progresso (0–1) e cancelamento cooperativo."""

    def __init__(self, callback=None, cancelled=None):
        self.callback, self.cancelled = callback, cancelled

    def __call__(self, fraction=None):
        if self.cancelled is not None and self.cancelled():
            raise Cancelled("leitura cancelada")
        if self.callback is not None and fraction is not None:
            self.callback(min(1.0, fraction))
