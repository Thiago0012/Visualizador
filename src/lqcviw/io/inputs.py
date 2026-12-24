"""Geometria de arquivos de entrada: GAMESS, Q-Chem, Psi4, Molpro, OpenMolcas, Jaguar, ADF, DALTON, CFOUR e GAMESS-UK.

Aceita coordenadas cartesianas e matriz Z, com variáveis. No GAMESS, os átomos únicos são completados pelo grupo pontual, no referencial
padrão do manual; nos outros programas, entradas só com os átomos únicos são recusadas.
"""
import re

import numpy as np

from ..core.elements import atomic_number
from ..core.model import Calculation, Document, Frame, ReadError
from ..core.units import BOHR
from .text import num, read_lines

_EXT = {".inp", ".in", ".com", ".dat", ".input", ".adfin", ".ams", ".run", ".dal", ".mol", ".jag", ".qcin", ".molpro", ".gms", ".job", ".sh", ".txt", ".zmat", ""}


def kind(h, p):
    """Programa a que a entrada pertence, ou None. ``h``: começo do arquivo."""
    if p.suffix.lower() not in _EXT:
        return None
    low = h.lower()
    if "o   r   c   a" in low or "entering gaussian" in low or "psi4: an open-source" in low or "gamess version" in low or "northwest computational" in low:
        return None
    if re.search(r"^\s*\$contrl\b", low, re.M) and re.search(r"^\s*\$data\b", low, re.M):
        return "GAMESS"
    if re.search(r"^\s*\$molecule\b", low, re.M) and re.search(r"^\s*\$rem\b", low, re.M) and "welcome to q-chem" not in low:
        return "Q-Chem"
    if re.search(r"^\s*molecule\s+\w*\s*\{", low, re.M):
        return "Psi4"
    if re.search(r"^\s*geometry\s*=\s*\{", low, re.M) and "primary working directories" not in low:
        return "Molpro"
    if re.search(r"^\s*&(gateway|seward)\b", low, re.M) and "this run of molcas" not in low and "()()" not in low and re.search(r"^\s*(coord\b|basis set)", low, re.M):
        return "OpenMolcas"
    if re.search(r"^\s*&zmat\b", low, re.M):
        return "Jaguar"
    if re.search(r"^\s*(atoms|system)\b.*$", low, re.M) and re.search(r"^\s*end\s*$", low, re.M) and (re.search(r"adfbin|\$amsbin|^\s*engine\s+adf", low, re.M) or re.search(r"^\s*basis\s*$", low, re.M) and re.search(r"^\s*type\s+\w+", low, re.M)):
        return "ADF"
    if re.search(r"^\s*(atombasis|basis|intgrl)\s*$", low, re.M) and re.search(r"^\s*(charge=\s*[\d.]+\s+atoms=|atomtypes=)", low, re.M) and "dalton - an electronic structure" not in low:
        return "DALTON"
    if re.search(r"^\*(cfour|aces2)\s*\(", low, re.M):
        return "CFOUR"
    if re.search(r"^\s*(geometry|zmatrix)\b[^={]*$", low, re.M) and re.search(r"^\s*enter\b", low, re.M) and "g a m e s s - u k" not in low and "gamess-uk version" not in low:
        return "GAMESS-UK"
    return None


def looks_like(h, p):
    return kind(h, p) is not None


def read(path, progress):
    L = read_lines(path)
    k = kind("\n".join(L[:3000]), path)
    c = {"GAMESS": _gamess, "Q-Chem": _qchem, "Psi4": _psi4, "Molpro": _molpro, "OpenMolcas": _molcas, "Jaguar": _jaguar, "ADF": _adf, "DALTON": _dalton, "CFOUR": _cfour, "GAMESS-UK": _gamess_uk}[k](L)
    if not c.frames:
        raise ReadError(f"entrada do {k} sem geometria legível")
    c.title, c.kind, c.line = "Geometria", "geometria", 1
    return Document(path, k, format=f"Entrada {k}", calculations=[c])


# Blocos de átomos -------------------------------------------------------------------------------------------------------

def _element(t):
    """Número atômico de rótulos como C1, H12a, cl, 6 ou 6.0. Zero para centros fictícios (X, XX, Bq, Gh)."""
    if (v := num(t)) is not None and float(v).is_integer():
        return int(v)
    m = re.match(r"@?([A-Za-z]{1,3})", t)
    if not m:
        raise ValueError(f"átomo não reconhecido: {t}")
    s = m[1].capitalize()
    if s in ("X", "Xx", "Bq", "Gh", "Q", "Du") or t[0] == "@":
        return 0
    for n in (2, 1):
        try:
            if len(s) >= n and (z := atomic_number(s[:n])):
                return z
        except ValueError:
            pass
    raise ValueError(f"elemento desconhecido: {t}")


def _value(t, v):
    """Número, variável ou variável com sinal."""
    q = num(t)
    if q is not None:
        return float(q)
    s = -1.0 if t.startswith("-") else 1.0
    k = t.lstrip("+-").lower()
    if k in v:
        return s * v[k]
    raise ValueError(f"valor sem definição na geometria: {t}")


def zmatrix_variables(L):
    v = {}
    for ln in L:
        for a, b in re.findall(r"([A-Za-z_]\w*)\s*(?:=|\s)\s*(-?\d+\.?\d*(?:[EeDd][+-]?\d+)?)", ln):
            v.setdefault(a.lower(), float(b.replace("D", "E").replace("d", "e")))
    return v


def atoms(rows, variables=None, scale=1.0, skip=0):
    """Frame de linhas já separadas em campos: 'símbolo x y z' ou matriz Z com referências por número ou rótulo. ``skip``: colunas a ignorar depois do símbolo."""
    v = variables or {}
    z, x, names = [], [], {}
    cart = None
    for r in rows:
        r = [r[0], *r[1 + skip:]]
        z.append(_element(r[0]))
        n = len(z) - 1
        names.setdefault(r[0].lower(), n)
        if cart is None:
            cart = len(r) >= 4 and all(num(t) is not None and "." in t for t in r[1:3])
        if cart:
            x.append(np.array([_value(t, v) for t in r[1:4]]) * scale)
            continue
        ref, val = [], []
        for q in range(min(n, 3)):
            t = r[1 + 2 * q]
            i = names[t.lower()] if t.lower() in names else int(t) - 1
            if not 0 <= i < n:
                raise ValueError(f"referência inválida na matriz Z, átomo {n + 1}")
            ref.append(i)
            val.append(_value(r[2 + 2 * q], v))
        if n == 0:
            x.append(np.zeros(3))
        elif n == 1:
            x.append(np.array([0, 0, val[0] * scale]))
        else:
            a, b = x[ref[0]], x[ref[1]]
            u = (b - a) / np.linalg.norm(b - a)
            w = x[ref[2]] - b if n > 2 else np.array([1.0, 0, 0])
            w = w - (w @ u) * u
            if np.linalg.norm(w) < 1e-8:
                raise ValueError(f"diedro indefinido no átomo {n + 1} da matriz Z")
            w /= np.linalg.norm(w)
            t, f = np.radians(val[1]), np.radians(val[2]) if n > 2 else 0.0
            x.append(a + val[0] * scale * (np.cos(t) * u + np.sin(t) * (np.cos(f) * w + np.sin(f) * np.cross(w, u))))
    if not z:
        return []
    keep = np.array(z) > 0
    return [Frame(np.array(z)[keep], np.array(x)[keep], label="Geometria")]


def _molecule(c, L):
    """Bloco no estilo Q-Chem, Psi4 e CFOUR: 'carga multiplicidade', átomos, linha vazia e variáveis. Fragmentos separados por '--'."""
    rows, rest, scale, first = [], [], 1.0, True
    for ln in L:
        s = re.sub(r"[#!].*", "", ln).strip()
        f = s.replace(",", " ").split()
        if not f or f[0].startswith("--"):
            continue
        if re.fullmatch(r"[+-]?\d+[\s,]+\d+", s):
            if first:
                c.charge, c.multiplicity, first = int(f[0]), int(f[1]), False
            continue
        if f[0].lower() == "units" and len(f) > 1:
            scale = BOHR if f[1].lower() in ("bohr", "au", "a.u.") else 1.0
        elif "=" in s:
            rest.append(s)
        elif f[0].lower() in ("symmetry", "no_reorient", "no_com", "noreorient", "nocom", "read"):
            continue
        elif re.match(r"(pubchem|\d)", f[0].lower()) and len(f) < 4 and rows == []:
            raise ReadError("a geometria desta entrada vem de fora do arquivo")
        elif len(f) == 2 and rows and num(f[1]) is not None and re.match(r"[A-Za-z]", f[0]) and "." in f[1]:
            rest.append(s)
        else:
            rows.append(f)
    c.frames = atoms(rows, zmatrix_variables(rest), scale)


# Programas --------------------------------------------------------------------------------------------------------------

def _section(L, start, stop):
    """Linhas entre as que casam com ``start`` e ``stop`` (sem elas), ou None."""
    a = next((i for i, ln in enumerate(L) if re.match(start, ln, re.I)), None)
    if a is None:
        return None
    b = next((i for i in range(a + 1, len(L)) if re.match(stop, L[i], re.I)), len(L))
    return L[a + 1:b]


def _option(text, key, flags=re.I):
    m = re.search(rf"\b{key}\s*=?\s*([^\s,;]+)", text, flags)
    return m[1] if m else None


def group_operations(name, n=1):
    """Matrizes do grupo pontual no referencial padrão do GAMESS: z no eixo principal, x em um C2, xz em σv e xy em σh."""
    g, n = name.upper(), max(1, int(n or 1))
    rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    c, sh, sv, c2x, inv = rz(2 * np.pi / n), np.diag([1.0, 1, -1]), np.diag([1.0, -1, 1]), np.diag([1.0, -1, -1]), -np.eye(3)
    c3, c4, s4 = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]), rz(np.pi / 2), rz(np.pi / 2) @ sh
    s2n = rz(np.pi / n) @ sh
    gens = {"C1": [], "CS": [sh], "CI": [inv], "CN": [c], "CNH": [c, sh], "CNV": [c, sv], "DN": [c, c2x], "DNH": [c, c2x, sh], "DND": [c, c2x, s2n], "S2N": [s2n],
            "T": [c3, np.diag([-1.0, -1, 1])], "TD": [c3, s4], "TH": [c3, np.diag([-1.0, -1, 1]), inv], "O": [c3, c4], "OH": [c3, c4, inv]}.get(g)
    if gens is None:
        raise ReadError(f"grupo pontual não reconhecido na entrada: {name}")
    ops = [np.eye(3)]
    for op in ops:                  # a lista cresce durante o laço até fechar o grupo
        for q in gens:
            new = q @ op
            if not any(np.allclose(new, o, atol=1e-6) for o in ops):
                ops.append(new)
        if len(ops) > 200:
            raise ReadError(f"grupo pontual inválido na entrada: {name} {n}")
    return ops


def expand(z, xyz, ops):
    """Molécula inteira a partir dos átomos únicos."""
    nz, nx = [], []
    for a, x in zip(z, xyz):
        images = []
        for op in ops:
            y = op @ x
            if not any(np.linalg.norm(y - q) < 1e-3 for q in images):
                images.append(y)
        nz += [a] * len(images)
        nx += images
    return np.array(nz), np.array(nx)


def _gamess(L):
    c = Calculation()
    t = "\n".join(re.sub(r"^!.*", "", ln) for ln in L)
    c.charge, c.multiplicity = int(_option(t, "ICHARG") or 0), int(_option(t, "MULT") or 1)
    c.method = _option(t, "DFTTYP") or _option(t, "SCFTYP")
    b = _option(t, "GBASIS")
    c.basis = b and b + (f"-{n}G" if (n := _option(t, "NGAUSS")) else "")
    q = _section(L, r"\s*\$DATA\b", r".*\$END\b")
    if q is None or len(q) < 2:
        return c
    group = " ".join(q[1].split()).upper()
    k = 2 if group.startswith("C1") and not re.match(r"C1\d", group) else 3
    way = (_option(t, "COORD") or "UNIQUE").upper()
    scale = BOHR if (_option(t, "UNITS") or "").upper().startswith("BOHR") else 1.0
    if way.startswith("ZMT"):
        body = q[k - 1 if k == 3 and q[2].strip() else k:]
        cut = next((i for i, ln in enumerate(body) if not ln.strip()), len(body))
        c.frames = atoms([ln.replace(",", " ").split() for ln in body[:cut]], zmatrix_variables(body[cut:]), scale)
        return c
    rows = [f for ln in q[2:] if len(f := ln.split()) >= 5 and re.match(r"[A-Za-z]", f[0]) and all(num(v) is not None for v in f[1:5])]
    c.frames = atoms([[f[1], *f[2:5]] for f in rows], None, scale)
    w = group.split()
    if w[0] != "C1" and way == "UNIQUE" and c.frames:
        if q[2].strip():
            raise ReadError(f"a entrada do GAMESS usa eixos próprios para o grupo {group}. Abra a saída (.log), que tem a molécula inteira")
        f = c.frames[0]
        c.frames = [Frame(*expand(f.numbers, f.coords, group_operations(w[0], w[1] if len(w) > 1 else 1)), label="Geometria")]
    return c


def _qchem(L):
    c = Calculation()
    rem = " ".join(_section(L, r"\s*\$rem\b", r"\s*\$end\b") or [])
    c.method, c.basis = _option(rem, "method") or _option(rem, "exchange"), _option(rem, "basis")
    q = _section(L, r"\s*\$molecule\b", r"\s*\$end\b") or []
    _molecule(c, q)
    if c.frames and (_option(rem, "input_bohr") or "").lower() == "true":
        c.frames[0].coords = c.frames[0].coords * BOHR
    return c


def _psi4(L):
    c = Calculation()
    t = "\n".join(re.sub(r"#.*", "", ln) for ln in L)
    m = re.search(r"^\s*molecule\s+\w*\s*\{(.*?)\}", t, re.M | re.S | re.I)
    _molecule(c, m[1].splitlines())
    b = re.search(r"^\s*(?:set\s+)?basis\s+(\S+)", t, re.M | re.I)
    e = re.search(r"\b(?:energy|optimize|opt|frequency|frequencies|gradient|properties|property)\s*\(\s*['\"]([^'\"]+)", t)
    c.basis, c.method = b and b[1], e and e[1]
    return c


def _molpro(L):
    c = Calculation()
    t = "\n".join(re.sub(r"!.*", "", ln) for ln in L)
    m = re.search(r"^\s*geometry\s*=\s*\{(.*?)\}", t, re.M | re.S | re.I)
    # Coordenadas no estilo XYZ (separadas por espaços) são em Å; com vírgulas ou em matriz Z, em bohr, salvo indicação.
    xyz = re.search(r"^\s*[A-Za-z]\w*(?:\s+-?\d*\.\d+){3}\s*$", m[1], re.M)
    rows, scale = [], 1.0 if xyz or re.search(r"^\s*angstrom", t, re.M | re.I) else BOHR
    for s in re.split(r"[;\n]", m[1]):
        s = s.strip()
        words = {w.strip().lower() for w in s.split(",")}
        if words & {"angstrom", "bohr"}:
            scale = 1.0 if "angstrom" in words else BOHR
        elif s and not re.match(r"(?i)(nosym|noorient|symmetry|orient)\b", s) and not s.isdigit():
            rows.append([f for f in re.split(r"[,\s]+", s) if f])
    v = zmatrix_variables((t[:m.start()] + t[m.end():]).splitlines())
    if rows and len(rows[0]) > 1 and any(len(r) < 4 for r in rows):         # bloco XYZ: título depois do número de átomos
        rows = [r for r in rows if len(r) >= 4 and num(r[1]) is not None]
    c.frames = atoms(rows, v, scale)
    b = re.search(r"\bbasis\s*=\s*([^\s,;{]+)", t, re.I)
    c.basis = b and b[1]
    w = re.search(r"\b(?:u?ks|rks)\s*,\s*(\w+)", t, re.I) or re.search(r"^\s*\{?\s*(ccsd\(t\)[\w-]*|ccsd[\w-]*|mp[234][\w-]*|casscf|mrci|(?:df-)?hf)\b", t, re.M | re.I)
    c.method = w and w[1]
    return c


def _molcas(L):
    c = Calculation()
    t = "\n".join(re.sub(r"(//|\*).*", "", ln) for ln in L)
    m = re.search(r"^\s*coord\s*=?\s*(\S*)[^\n]*\n(.*)", t, re.M | re.S | re.I)
    if not m:
        raise ReadError("a entrada do OpenMolcas usa a sintaxe de átomos únicos; abra a saída, que tem a molécula inteira")
    if m[1] and not m[1].isdigit():
        raise ReadError(f"a geometria desta entrada está em outro arquivo: {m[1]}")
    body = m[2].splitlines()
    n = int(m[1]) if m[1] else int(body.pop(0).split()[0])
    body = [ln for ln in body[1:] if ln.strip()][:n]
    scale = BOHR if re.search(r"\b(bohr|a\.u\.)", m[2].splitlines()[0 if m[1] else 1], re.I) else 1.0
    c.frames = atoms([ln.split() for ln in body], None, scale)
    c.basis, k = _option(t, "basis"), re.search(r"\b(?:ksdft|functional)\s*=?\s*(\S+)", t, re.I)
    c.method = k and k[1]
    return c


def _jaguar(L):
    c = Calculation()
    q = _section(L, r"\s*&zmat\b", r"\s*&")
    gen = " ".join(_section(L, r"\s*&gen\b", r"\s*&") or [])
    v = zmatrix_variables(_section(L, r"\s*&zvar\b", r"\s*&") or [])
    scale = BOHR if (_option(gen, "iunit") or "1") in ("0", "2") else 1.0
    c.frames = atoms([[t.rstrip("#") for t in ln.split()] for ln in q if ln.strip()], v, scale)
    c.charge, c.multiplicity = int(_option(gen, "molchg") or 0), int(_option(gen, "multip") or 1)
    c.basis, c.method = _option(gen, "basis"), _option(gen, "dftname")
    return c


def _adf(L):
    c = Calculation()
    q = _section(L, r"\s*atoms\b", r"\s*end\s*$") or []
    unit = " ".join(_section(L, r"\s*units\s*$", r"\s*end\s*$") or [])
    scale = BOHR if re.search(r"length\s+bohr", unit, re.I) or any(re.match(r"\s*atoms\s*\[?bohr", ln, re.I) for ln in L) else 1.0
    rows = [ln.split() for ln in q if ln.strip()]
    rows = [r[1:] if r[0].isdigit() and len(r) > 1 and re.match(r"[A-Za-z]", r[1]) else r for r in rows]        # numeração opcional na frente
    v = zmatrix_variables(_section(L, r"\s*(define|geovar)\s*$", r"\s*end\s*$") or [])
    c.frames = atoms(rows, v, scale)
    t = "\n".join(L)
    if m := re.search(r"^\s*charge\s+(-?\d+)", t, re.M | re.I):
        c.charge = int(m[1])
    b, x = re.search(r"^\s*type\s+(\S+)", t, re.M | re.I), re.search(r"^\s*(?:gga|hybrid|metagga|lda)\s+(\S+)", t, re.M | re.I)
    c.basis, c.method = b and b[1], x and x[1]
    return c


def _dalton(L):
    c = Calculation()
    t = "\n".join(L)
    k = next(i for i, ln in enumerate(L) if re.match(r"\s*(atombasis|basis|intgrl)\s*$", ln, re.I))
    if re.match(r"\s*basis\s*$", L[k], re.I):
        c.basis = L[k + 1].split()[0]
    head = next(ln for ln in L[k:] if re.search(r"atomtypes\s*=", ln, re.I)) if re.search(r"atomtypes\s*=", t, re.I) else ""
    if re.search(r"generators\s*=\s*[1-9]", head, re.I):
        raise ReadError("a entrada do DALTON traz só os átomos únicos do grupo pontual. Abra a saída, que tem a molécula inteira")
    scale = 1.0 if re.search(r"angstrom", head, re.I) else BOHR
    if m := re.search(r"(?<!\w)charge\s*=\s*(-?\d+)", head, re.I):
        c.charge = int(m[1])
    rows, i = [], k
    while i < len(L):
        m = re.match(r"\s*charge\s*=\s*([\d.]+).*?atoms\s*=\s*(\d+)", L[i], re.I)
        if m:
            for ln in L[i + 1:i + 1 + int(m[2])]:
                rows.append([str(int(float(m[1]))), *ln.split()[-3:]])
            i += int(m[2])
        i += 1
    c.frames = atoms(rows, None, scale)
    w = re.search(r"^\.dft\s*\n\s*(\S+)", t, re.M | re.I)
    c.method = w[1] if w else "HF" if re.search(r"^\.hf\b", t, re.M | re.I) else None
    return c


def _cfour(L):
    c = Calculation()
    stop = next(i for i, ln in enumerate(L) if re.match(r"\*(cfour|aces2)", ln, re.I))
    body = L[1:stop]
    while body and not body[0].strip():
        body.pop(0)
    cut = next((i for i, ln in enumerate(body) if not ln.strip()), len(body))
    opt = " ".join(L[stop:])
    scale = BOHR if (_option(opt, "UNITS") or "").upper().startswith("BOHR") else 1.0
    c.frames = atoms([[t.rstrip("*") for t in ln.split()] for ln in body[:cut]], zmatrix_variables(body[cut:]), scale)
    c.charge, c.multiplicity = int((_option(opt, "CHARGE") or "0").strip(")")), int((_option(opt, "MULT(?:IPLICITY)?") or "1").strip(")"))
    c.method, c.basis = (_option(opt, "CALC(?:_LEVEL)?") or "").strip(")") or None, (_option(opt, "BASIS") or "").strip(")") or None
    return c


def _gamess_uk(L):
    """GEOMETRY (x, y, z, carga nuclear, rótulo) ou ZMATRIX, em bohr quando a entrada não diz a unidade."""
    c = Calculation()
    head = next(ln for ln in L if re.match(r"\s*(geometry|zmatrix)\b", ln, re.I))
    scale = 1.0 if re.search(r"\bangs", head, re.I) else BOHR
    body = [ln for ln in _section(L, r"\s*(geometry|zmatrix)\b", r"\s*end\b") if ln.strip()]
    if any((f := ln.split()) and f[0].lower() == "charge" and len(f) > 1 for ln in L):
        c.charge = int(float(next(ln.split()[1] for ln in L if ln.split()[:1] and ln.split()[0].lower() == "charge")))
    if m := next((m for ln in L if (m := re.match(r"\s*mult\w*\s+(\d+)", ln, re.I))), None):
        c.multiplicity = int(m[1])
    if re.match(r"\s*geometry", head, re.I) and all(num(t) is not None for t in body[0].split()[:4]):
        rows = [ln.split() for ln in body]
        rows = [[str(int(round(float(r[3])))) if float(r[3]) else "Bq", *r[:3]] for r in rows if len(r) >= 4]
        c.frames = atoms(rows, scale=scale)
        return c
    cut = next((i for i, ln in enumerate(body) if re.match(r"\s*(variables|constants)\b", ln, re.I)), len(body))
    rows = [ln.replace(",", " ").split() for ln in body[:cut] if ln.split()[0].lower() not in ("zmatrix", "geometry", "coordinates")]
    c.frames = atoms(rows, zmatrix_variables(body[cut:]), scale)
    return c
