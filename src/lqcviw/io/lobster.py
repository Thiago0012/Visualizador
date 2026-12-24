"""Arquivos do LOBSTER: COHP, COOP e COBI ao longo da energia, as listas integradas e a DOSCAR.lobster.

COHPCAR.lobster (e COOPCAR, COBICAR): título; ``n spins pontos Emin Emax EF``; ``Average``; uma linha por interação, ``No.1:Fe1->Fe2(2.456)``, com
orbitais entre colchetes quando resolvida por orbital; e uma tabela com energia, média, média integrada e um par de colunas por interação, com o
segundo spin depois do primeiro. As energias já vêm relativas ao nível de Fermi. Nenhum desses arquivos traz as posições dos átomos.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..core.elements import atomic_number
from ..core.model import ReadError
from .periodic import StateDensity
from .solid import _document, _floats
from .text import num, read_lines

KINDS = {"COHP": "população de Hamilton (COHP)", "COOP": "população de sobreposição (COOP)", "COBI": "índice de ligação (COBI)"}
_PAIR = re.compile(r"\s*No\.\s*(\d+):([A-Za-z]+)(\d+)(?:\[(.+?)\])?->([A-Za-z]+)(\d+)(?:\[(.+?)\])?\((\d+\.\d+)\)\s*$")
_SITE = re.compile(r"([A-Za-z]+)(\d+)(?:_(.+))?$")


@dataclass
class Bonding:
    """Interações entre pares de átomos. ``curves`` e ``integrals``: (spin, par, energia); ``totals``: (spin, par) até o nível de Fermi."""
    kind: str
    pairs: list                                 # [(i, j, distância em Å)]
    totals: np.ndarray
    energies: np.ndarray | None = None          # eV, com o nível de Fermi em zero
    curves: np.ndarray | None = None
    integrals: np.ndarray | None = None
    fermi: float | None = None                  # eV, na escala do cálculo
    orbitals: dict = field(default_factory=dict)        # par → [(rótulo, curva (spin, E), integral (spin,))]

    @property
    def unit(self):
        return "eV" if self.kind == "COHP" else "elétrons" if self.kind == "COOP" else ""


def _kind(path, head):
    m = re.search(r"CO(HP|OP|BI)", path.name.upper()) or re.search(r"CO(HP|OP|BI)", head.upper())
    return "CO" + m[1] if m else "COHP"


def looks_like(h):
    L = h.splitlines()
    return len(L) > 3 and len(L[1].split()) == 6 and L[2].strip().lower() == "average" and bool(_PAIR.match(L[3]))


def looks_like_list(h):
    L = h.splitlines()
    return len(L) > 1 and "atomMU" in L[0] and "atomNU" in L[0] and re.search(r"IC(OHP|OOP|OBI)", L[0]) is not None


def looks_like_doscar(h, p):
    L = h.splitlines()
    return "lobster" in p.name.lower() and len(L) > 6 and len(L[0].split()) >= 4 and len(L[5].split()) >= 4 and L[0].split()[0].isdigit()


def _structure(path, sites, natoms=None):
    """Geometria do mesmo cálculo: precisa ter os elementos do arquivo nas mesmas posições da lista de átomos."""
    from .registry import load
    names = ["POSCAR.lobster.vasp", "CONTCAR", "POSCAR", "CONTCAR.vasp", "POSCAR.vasp"]
    found = [path.with_name(n) for n in names] + sorted(q for q in path.parent.iterdir() if q.suffix.lower() in (".cif", ".vasp", ".xsf"))
    for p in found:
        if not p.is_file() or not p.stat().st_size or p.stat().st_size > 5_000_000:
            continue
        try:
            f = load(p).calculations[0].frames[-1]
        except Exception:
            continue
        if (natoms is None or len(f.numbers) == natoms) and all(i < len(f.numbers) and f.numbers[i] == z for i, z in sites.items()):
            return f, p
    need = f"{natoms} átomos" if natoms else f"pelo menos {max(sites) + 1} átomos, na mesma ordem"
    raise ReadError(f"falta a geometria: coloque o POSCAR ou o CONTCAR do mesmo cálculo ({need}) na pasta deste arquivo")


def _finish(path, sites, b, title):
    f, src = _structure(path, sites)
    doc, c = _document(path, f, src, "LOBSTER", path.name.split(".")[0], title, "ligação em sólidos")
    c.cohp = b
    if b.fermi is not None:
        c.add("Energia de Fermi", b.fermi, "eV", 2)
    c.add("Interações", len(b.pairs), "")
    return doc


def read_curves(path, progress):
    L = read_lines(path)
    head = L[1].split()
    n, spins, points, fermi = int(head[0]), int(head[1]), int(head[2]), float(head[5])
    if n < 2 or spins not in (1, 2):
        raise ValueError("cabeçalho do COHPCAR não reconhecido")
    rows = []
    for k in range(points):
        r = _floats(L[n + 2 + k]) if n + 2 + k < len(L) else []
        if len(r) != 1 + 2 * n * spins:
            raise ValueError(f"arquivo truncado: {k} de {points} energias completas")
        rows.append(r)
        if k % 200 == 0:
            progress(k / points)
    t = np.array(rows)
    x = t[:, 0]
    y = t[:, 1:].T.reshape(spins, n, 2, points)
    at = int(np.argmin(np.abs(x)))                  # as energias são relativas ao nível de Fermi
    if x[0] > 0 or x[-1] < 0:
        at = None
    pairs, index, orbitals, parts, sites = [], [], defaultdict(list), defaultdict(list), {}
    for k in range(1, n):
        m = _PAIR.match(L[2 + k])
        if not m:
            raise ValueError(f"interação não reconhecida: {L[2 + k].strip()[:60]}")
        i, j, d = int(m[3]) - 1, int(m[6]) - 1, float(m[8])
        sites[i], sites[j] = atomic_number(m[2]), atomic_number(m[5])
        if m[4] is None:
            pairs.append((i, j, d))
            index.append(k)
            continue
        if not pairs or pairs[-1] != (i, j, d):     # versões antigas não escrevem a soma dos orbitais
            pairs.append((i, j, d))
            index.append(None)
        parts[len(pairs) - 1].append(k)
        orbitals[len(pairs) - 1].append((f"{m[4]} – {m[7]}", y[:, k, 0], y[:, k, 1, at] if at is not None else np.full(spins, np.nan)))
    both = np.array([y[:, k] if k is not None else y[:, parts[p]].sum(1) for p, k in enumerate(index)])     # (par, spin, 2, E)
    curves, integ = both[:, :, 0].transpose(1, 0, 2), both[:, :, 1].transpose(1, 0, 2)
    tot = integ[:, :, at] if at is not None else np.full(integ.shape[:2], np.nan)
    kind = _kind(path, L[0])
    doc = _finish(path, sites, Bonding(kind, pairs, tot, x, curves, integ, fermi, dict(orbitals)), KINDS[kind][:1].upper() + KINDS[kind][1:])
    if at is None:
        doc.calculations[0].warnings.append("A faixa de energia do arquivo não contém o nível de Fermi: os valores integrados até ele não foram calculados.")
    return doc


def read_list(path, progress):
    """ICOHPLIST, ICOOPLIST e ICOBILIST: valores integrados até o nível de Fermi, um bloco por spin."""
    L = read_lines(path)
    blocks, sites = [], {}
    for ln in L:
        if "atomMU" in ln:
            blocks.append([])
            continue
        f = ln.split()
        if len(f) < 5 or not blocks:
            continue
        a, b = _SITE.match(f[1]), _SITE.match(f[2])
        if not a or not b:
            continue
        if a[3] or b[3]:                # linhas por orbital: já estão somadas na linha do par
            continue
        # LOBSTER ≥ 3: rótulo, átomos, distância, translação (3), valor. Antes: rótulo, átomos, distância, valor, número de ligações.
        v = float(f[7]) if len(f) >= 8 else float(f[4])
        i, j = int(a[2]) - 1, int(b[2]) - 1
        sites[i], sites[j] = atomic_number(a[1]), atomic_number(b[1])
        blocks[-1].append((i, j, float(f[3]), v))
    blocks = [b for b in blocks if b]
    if not blocks or len(blocks) > 2 or len({len(b) for b in blocks}) != 1:
        raise ValueError("lista sem interações completas")
    kind = _kind(path, L[0])
    b = Bonding(kind, [q[:3] for q in blocks[0]], np.array([[q[3] for q in s] for s in blocks]))
    return _finish(path, sites, b, f"Valores integrados: {KINDS[kind]}")


def read_doscar(path, progress):
    """DOSCAR.lobster: como a do VASP, mas cada átomo tem no cabeçalho o número atômico e o nome dos orbitais (Z= 9; 2s 2p_y 2p_z 2p_x)."""
    L = read_lines(path)
    natoms, i, dos, sites = int(L[0].split()[0]), 5, None, {}
    for a in range(-1, natoms):
        if i >= len(L) or not L[i].strip():
            raise ValueError(f"arquivo truncado: projeções de {max(a, 0)} dos {natoms} átomos")
        h = L[i].split(";")[0].split()
        n = int(float(h[2]))
        t = np.array([_floats(ln) for ln in L[i + 1:i + 1 + n]])
        if t.ndim != 2 or len(t) < n:
            raise ValueError("arquivo truncado")
        if a < 0:
            two = t.shape[1] == 5
            dos = StateDensity(t[:, 0], t[:, 1:3].T if two else t[:, 1:2].T, {}, 0.0)
            spins = 2 if two else 1
            words = L[4].split()            # o nível de Fermi do cálculo fica no fim do comentário; as energias já o têm em zero
            shift = num(words[17]) if len(words) > 17 else None
        else:
            z = re.search(r"Z=\s*(\d+)", L[i])
            if z:
                sites[a] = int(z[1])
            names = L[i].split(";")[-1].split()
            if t.shape[1] != 1 + spins * len(names):
                raise ValueError("as colunas não correspondem aos orbitais do cabeçalho")
            for k, name in enumerate(names):
                m = re.match(r"\d*([spdfg])", name)
                key = (a, m[1] if m else name)
                dos.partial[key] = dos.partial.get(key, 0) + t[:, 1 + k * spins:1 + (k + 1) * spins].T
        i += n + 1
        progress(i / len(L))
    f, src = _structure(path, sites or {0: 0}, natoms)
    doc, c = _document(path, f, src, "LOBSTER", "DOSCAR", "Densidade de estados", "densidade de estados")
    c.dos = dos
    c.add("Energia de Fermi", shift, "eV", 6)
    return doc
