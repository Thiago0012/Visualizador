"""Tabelas de números em texto: CSV, colunas separadas por espaço, .xvg do GROMACS, .gnu e .dat. Só para gráficos; nada é interpretado como química."""
import re
from dataclasses import dataclass, field

import numpy as np

from ..core.model import ReadError
from .text import num, read_lines


class Table:
    """``blocks``: matrizes com o mesmo número de colunas (blocos separados por linha em branco); ``names``: título de cada coluna."""

    def __init__(self, names, blocks, title="", x_label="", y_label=""):
        self.names, self.blocks, self.title, self.x_label, self.y_label = names, blocks, title, x_label, y_label

    @property
    def rows(self):
        return sum(len(b) for b in self.blocks)


def _split(ln, sep):
    if sep == "space":
        return ln.split()
    return [v.strip().strip('"') for v in ln.split(sep)]


def _value(t, comma):
    t = t.strip()
    if comma:
        t = t.replace(".", "").replace(",", ".") if t.count(",") == 1 and re.fullmatch(r"-?\d{1,3}(\.\d{3})+,\d+", t) else t.replace(",", ".")
    try:
        return float(re.sub(r"(?<=\d)[dD](?=[+-]?\d)", "e", t))
    except ValueError:
        return None


def read_columns(path, limit=2_000_000):
    """Tabela numérica de um arquivo de texto. Recusa quando menos de 70 % das linhas com conteúdo são numéricas."""
    with open(path, "rb") as st:
        raw = st.read(200_000_000)
    if b"\0" in raw[:4096] and raw[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        raise ReadError("arquivo binário, sem tabela de texto")
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    L = text.splitlines()[:limit]
    body = [ln for ln in L if ln.strip() and ln.lstrip()[0] not in "#@!%&"]
    if len(body) < 2:
        raise ReadError("o arquivo não tem uma tabela de números")
    mid = body[len(body) // 4:len(body) // 4 + 50]
    count = lambda c: min(ln.count(c) for ln in mid)
    if count("\t"):
        sep = "\t"
    elif count(";"):
        sep = ";"
    elif count(",") and not all(re.fullmatch(r"\s*-?\d+(,\d+)?(\s+-?\d+(,\d+)?([eE][-+]?\d+)?)+\s*", ln) for ln in mid):
        sep = ","
    else:
        sep = "space"
    comma = sep != "," and any("," in ln for ln in mid)
    blocks, cur, wide, head, text_head, legends, info, good = [], [], {}, None, None, {}, {}, 0
    for ln in L:
        s = ln.strip()
        if not s:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        if s[0] in "#@!%&":
            if m := re.match(r'@\s+s(\d+)\s+legend\s+"(.*)"', s):
                legends[int(m[1])] = m[2]
            elif m := re.match(r'@\s+(title|xaxis\s+label|yaxis\s+label)\s+"(.*)"', s):
                info[m[1].split()[0]] = m[2]
            elif s[0] == "&" and cur:
                blocks.append(cur)
                cur = []
            elif s[0] in "#!" and not good:
                head = s.lstrip("#! ")
            continue
        v = [_value(t, comma) for t in _split(ln, sep)]
        while v and v[-1] is None and _split(ln, sep)[len(v) - 1] == "":
            v.pop()
        if v and all(q is not None for q in v):
            good += 1
            cur.append(v)
            wide[len(v)] = wide.get(len(v), 0) + 1
        elif not good:
            text_head = _split(ln, sep)
    if cur:
        blocks.append(cur)
    if good < 2 or good < 0.7 * len(body):
        raise ReadError("o arquivo não tem uma tabela de números")
    n = max(wide, key=lambda k: wide[k])
    blocks = [np.array(r) for b in blocks if len(r := [q for q in b if len(q) == n])]
    names = None
    if text_head and len(text_head) == n:
        names = [t.strip() or f"Coluna {k + 1}" for k, t in enumerate(text_head)]
    elif legends:
        names = [info.get("xaxis", "Coluna 1")] + [legends.get(k, f"Coluna {k + 2}") for k in range(n - 1)]
    elif head:
        for parts in (re.split(r"\s{2,}|\t", head), head.split()):
            if len(parts) == n:
                names = parts
                break
    if n == 1:
        k = 0
        out = []
        for b in blocks:
            out.append(np.column_stack([np.arange(k + 1, k + len(b) + 1), b]))
            k += len(b)
        blocks, names, n = out, ["Linha"] + (names or ["Coluna 1"]), 2
    return Table(names or [f"Coluna {k + 1}" for k in range(n)], blocks, info.get("title", ""), info.get("xaxis", ""), info.get("yaxis", ""))


@dataclass
class Sheet:
    """Tabela pronta para o gráfico: ``data`` tem uma linha de NaN entre os blocos, que interrompe a curva."""
    names: list
    data: np.ndarray
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    lines: list = field(default_factory=list)


def read(path):
    """Lista de ``Sheet``: uma por bloco termodinâmico do LAMMPS, ou uma só para os demais arquivos. Abre também os compactados."""
    from pathlib import Path

    from .registry import _PACKED, unpacked
    if Path(path).suffix.lower() in _PACKED:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix="lqcviw-") as d:
            inner = Path(d) / Path(path).stem
            try:
                inner.write_bytes(unpacked(path))
            except (OSError, EOFError) as exc:
                raise ReadError(f"arquivo compactado corrompido: {exc}") from exc
            return read(inner)
    with open(path, "rb") as st:
        start = st.read(4096)
    if b"LAMMPS" in start and b"\0" not in start:
        return _lammps(read_lines(path))
    t = read_columns(path)
    gap = np.full((1, len(t.names)), np.nan)
    return [Sheet(t.names, np.concatenate([q for b in t.blocks for q in (b, gap)][:-1]), t.title, t.x_label, t.y_label)]


def _lammps(L):
    out, i = [], 0
    while i < len(L):
        f = L[i].split()
        told = i and L[i - 1].startswith(("Per MPI rank memory", "Memory usage per processor"))      # thermo_style custom sem step na frente
        if len(f) > 1 and (f[0] == "Step" or told and all(num(t) is None for t in f)):
            rows, where, j = [], [], i + 1
            while j < len(L):
                v = [num(t) for t in L[j].split()]
                if len(v) != len(f) or None in v:
                    if L[j].startswith(("Loop time", "ERROR")) or not L[j].strip() or not rows:
                        break
                    j += 1
                    continue
                rows.append(v)
                where.append(j + 1)
                j += 1
            if rows:
                out.append(Sheet(f, np.array(rows), f"Bloco {len(out) + 1}", lines=where))
            i = j
        i += 1
    if not out:
        raise ReadError("nenhuma tabela termodinâmica no registro do LAMMPS")
    return out
