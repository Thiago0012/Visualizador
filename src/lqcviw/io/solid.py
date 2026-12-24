"""Arquivos de bandas e densidade de estados sem estrutura própria (DOSCAR, EIGENVAL, bands.x, dos.x, projwfc.x) e fônons do phonopy.

Os arquivos de VASP e Quantum ESPRESSO desta lista não contêm a geometria. Ela é lida de outro arquivo da mesma pasta, e o nome dele fica
escrito nos avisos do documento; sem esse arquivo, a leitura é recusada com o motivo.
"""
import re
from pathlib import Path

import numpy as np

from ..core.elements import MASSES, atomic_number
from ..core.model import OK, Calculation, Document, Frame, Modes, ReadError
from ..core.units import BOHR
from .periodic import Bands, StateDensity, _with_path, merged_ticks
from .text import num, read_lines

THZ_CM = 33.35640951981521


def _acoustic(f):
    """Modos acústicos em Γ: o ruído numérico em torno de zero não é uma frequência imaginária."""
    return np.where(np.abs(f) < 0.05, 0.0, f)


def _floats(ln):
    """Números de uma linha, inclusive os colados pelo formato fixo do Fortran (-10.123-11.456) e expoentes sem a letra (1.0-100)."""
    out = []
    for t in ln.split():
        try:
            out.append(float(t))
        except ValueError:
            m = re.fullmatch(r"([+-]?\d*\.\d+)([+-]\d{3})", t)
            out += [float(f"{m[1]}E{m[2]}")] if m else [float(v) for v in re.findall(r"[+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?", t.replace("D", "E"))]
    return out


def _document(path, frame, source, program, fmt, title, kind):
    c = Calculation(title, kind, [Frame(frame.numbers, frame.coords, frame.cell, frame.pbc, label="Geometria")], line=1, status=OK)
    d = Document(path, program, format=fmt, calculations=[c])
    d.warnings.append(f"Este arquivo não contém a geometria: ela foi lida de {source.name}, na mesma pasta.")
    return d, c


def _gap(c):
    e = c.bands.edges() if c.bands is not None else None
    if e:
        c.add("Gap de banda", e[1] - e[0], "eV", origin="derivado", note="direto, nos pontos k do arquivo" if e[2] else "indireto, nos pontos k do arquivo")


# VASP -----------------------------------------------------------------------------------------------------------------

def _vasp_structure(path, natoms):
    """CONTCAR é a geometria final; a POSCAR só serve quando a primeira não existe ou não combina."""
    from .structures import read_poscar
    for name in ("CONTCAR", "POSCAR"):
        for p in (path.with_name(path.name.replace("DOSCAR", name).replace("EIGENVAL", name)), path.with_name(name)):
            if p.is_file() and p.stat().st_size and p != path:
                try:
                    f = read_poscar(p, lambda _: None).calculations[0].frames[-1]
                except Exception:
                    continue
                if len(f.numbers) == natoms:
                    return f, p
    from .structures import read_ase
    for name, kind in (("vasprun.xml", "vasp-xml"), ("OUTCAR", "vasp-out")):
        p = path.with_name(name)
        if p.is_file() and p.stat().st_size < 300_000_000:
            try:
                f = read_ase(kind, name if kind == "vasp-xml" else "", "VASP")(p, lambda _=None: None).calculations[0].frames[-1]
            except Exception:
                continue
            if len(f.numbers) == natoms:
                return f, p
    raise ReadError(f"falta a geometria: coloque o CONTCAR, o POSCAR, o vasprun.xml ou o OUTCAR do mesmo cálculo ({natoms} átomos) na pasta deste arquivo")


def kpoint_labels(folder, bands):
    """Nomes dos pontos especiais escritos no KPOINTS em modo de linhas (terceira linha com L), postos nas quebras do caminho."""
    p = Path(folder) / "KPOINTS"
    if bands is None or not p.is_file() or not bands.is_path:
        return
    L = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(L) < 5 or L[2].strip()[:1].lower() != "l" or L[3].strip()[:1].lower() in "ck":
        return
    names = []
    for ln in L[4:]:
        f = ln.replace("!", " ").split()
        if len(f) >= 4 and all(num(v) is not None for v in f[:3]):
            names.append(([float(v) for v in f[:3]], {"GAMMA": "Γ", "G": "Γ", "\\GAMMA": "Γ"}.get(f[-1].upper(), f[-1].strip("$"))))
    name = lambda i, t: next((n for k, n in names if np.allclose(k, bands.k[i], atol=1e-4)), t)
    out = []
    for i, t in bands.ticks:
        if "|" in t:            # os dois lados de um salto: o segundo é o ponto seguinte de mesma abscissa
            j = next((j for j in range(i + 1, len(bands.k)) if not np.allclose(bands.k[j], bands.k[i], atol=1e-6)), i)
            a, b = t.split("|")[:2]
            t = f"{name(i, a)}|{name(j, b)}"
        else:
            t = name(i, t)
        out.append((i, t))
    bands.ticks = out


def looks_like_doscar(h):
    L = h.splitlines()
    f = L[5].split() if len(L) > 6 else []
    return len(L) > 6 and len(L[0].split()) == 4 and L[3].strip() == "CAR" and len(f) == 5 and f[2].isdigit()


def looks_like_eigenval(h):
    L = h.splitlines()
    f = L[5].split() if len(L) > 7 else []
    return len(L) > 7 and len(L[0].split()) == 4 and L[3].strip() == "CAR" and len(f) == 3 and all(v.isdigit() for v in f)


def read_doscar(path, progress):
    L = read_lines(path)
    natoms = int(L[0].split()[0])
    _, _, n, fermi = [float(v) for v in L[5].split()[:4]]
    n = int(n)

    def block(i):
        rows = [_floats(ln) for ln in L[i:i + n]]
        if len(rows) < n or len({len(r) for r in rows}) != 1:
            raise ValueError("arquivo truncado")
        return np.array(rows)
    t = block(6)
    two = t.shape[1] == 5
    if t.shape[1] not in (3, 5):
        raise ValueError(f"a DOS total tem {t.shape[1]} colunas; eram esperadas 3 ou 5")
    dos = StateDensity(t[:, 0], t[:, 1:3].T if two else t[:, 1:2].T, {}, fermi)
    i, atoms = 6 + n, 0
    while i + n < len(L) and atoms < natoms:
        p = block(i + 1)
        q = p.shape[1] - 1
        # Colunas: por camada (s p d f) ou por orbital (1 + 3 + 5 + 7); duplicadas com spin; com spin-órbita, total e três componentes de magnetização.
        step = 2 if two else 4 if q in (12, 16, 36, 64) or q == 4 and not two and _soc(p) else 1
        m = q // step
        groups = {1: [1], 2: [1, 1], 3: [1, 1, 1], 4: [1, 1, 1, 1] if m == 4 and q // step == 4 else [1, 3], 9: [1, 3, 5], 16: [1, 3, 5, 7]}.get(m)
        if groups is None:
            raise ValueError(f"projeção com {q} colunas não reconhecida")
        k = 1
        for l, g in zip("spdf", groups):
            cols = [k + j * step for j in range(g)]
            dos.partial[atoms, l] = np.array([p[:, [c + s for c in cols]].sum(1) for s in range(2 if two else 1)])
            k += g * step
        atoms += 1
        i += n + 1
        progress(i / len(L))
    f, src = _vasp_structure(path, natoms)
    doc, c = _document(path, f, src, "VASP", "DOSCAR", "Densidade de estados", "densidade de estados")
    c.dos = dos
    c.add("Energia de Fermi", fermi, "eV", 6)
    c.add("Pontos de energia", n, "", 6)
    if atoms and atoms < natoms:
        c.warnings.append(f"Projeções de apenas {atoms} dos {natoms} átomos: o arquivo parece interrompido.")
    return doc


def _soc(p):
    """Quatro colunas podem ser s, p, d, f ou, com spin-órbita e só s, total e magnetização: a magnetização tem sinal."""
    return bool((p[:, 2:] < -1e-6).any())


def read_eigenval(path, progress):
    L = read_lines(path)
    natoms, spins = int(L[0].split()[0]), int(L[0].split()[3])
    nk, nb = [int(v) for v in L[5].split()[1:]]
    ks, eig, occ, i = [], [], [], 6
    while i < len(L) and len(ks) < nk:
        if not L[i].strip():
            i += 1
            continue
        rows = [_floats(ln) for ln in L[i + 1:i + 1 + nb]]
        if len(rows) < nb or any(len(r) != len(rows[0]) for r in rows):
            break
        ks.append(_floats(L[i])[:3])
        rows = np.array(rows)[:, 1:]
        eig.append(rows[:, :spins])
        occ.append(rows[:, spins:2 * spins])
        i += nb + 1
        progress(i / len(L))
    if not ks:
        raise ValueError("arquivo sem autovalores completos")
    f, src = _vasp_structure(path, natoms)
    doc, c = _document(path, f, src, "VASP", "EIGENVAL", "Estrutura de bandas", "bandas")
    o = np.array(occ).transpose(2, 0, 1) if occ[0].shape[1] == spins else None
    c.bands = _with_path(Bands(np.array(ks), np.array(eig).transpose(2, 0, 1), o, _fermi_near(path), line=7), f.cell)
    kpoint_labels(path.parent, c.bands)
    c.add("Pontos k", len(ks), "", 6)
    c.add("Bandas", nb, "", 6)
    if len(ks) < nk:
        c.warnings.append(f"Arquivo interrompido: {len(ks)} de {nk} pontos k.")
    _gap(c)
    return doc


def _fermi_near(path):
    p = path.with_name(path.name.replace("EIGENVAL", "DOSCAR"))
    if p != path and p.is_file():
        with open(p, encoding="utf-8", errors="replace") as st:
            f = [st.readline() for _ in range(6)][5].split()
        return num(f[3]) if len(f) == 5 else None
    return None


# Quantum ESPRESSO -----------------------------------------------------------------------------------------------------

def _common(a, b):
    n = 0
    for x, y in zip(a.lower(), b.lower()):
        if x != y:
            break
        n += 1
    return n


def ibrav_cell(ibrav, d):
    """Vetores da célula (bohr) da tabela de ``ibrav`` da documentação do pw.x. ``d``: celldm(1) a celldm(6)."""
    d = list(d) + [0.0] * (6 - len(d))
    a, b, c = d[0], d[1] * d[0], d[2] * d[0]
    root = lambda v: np.sqrt(max(0.0, v))
    if ibrav == 1:
        m = [[a, 0, 0], [0, a, 0], [0, 0, a]]
    elif ibrav == 2:
        m = np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]]) * a / 2
    elif ibrav == 3:
        m = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1]]) * a / 2
    elif ibrav == -3:
        m = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * a / 2
    elif ibrav == 4:
        m = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]]
    elif ibrav in (5, -5):
        t = d[3]
        tx, ty, tz = root((1 - t) / 2), root((1 - t) / 6), root((1 + 2 * t) / 3)
        if ibrav == 5:
            m = np.array([[tx, -ty, tz], [0, 2 * ty, tz], [-tx, -ty, tz]]) * a
        else:
            u, v = tz - 2 * np.sqrt(2) * ty, tz + np.sqrt(2) * ty
            m = np.array([[u, v, v], [v, u, v], [v, v, u]]) * a / np.sqrt(3)
    elif ibrav == 6:
        m = [[a, 0, 0], [0, a, 0], [0, 0, c]]
    elif ibrav == 7:
        m = np.array([[a, -a, c], [a, a, c], [-a, -a, c]]) / 2
    elif ibrav == 8:
        m = [[a, 0, 0], [0, b, 0], [0, 0, c]]
    elif ibrav == 9:
        m = [[a / 2, b / 2, 0], [-a / 2, b / 2, 0], [0, 0, c]]
    elif ibrav == -9:
        m = [[a / 2, -b / 2, 0], [a / 2, b / 2, 0], [0, 0, c]]
    elif ibrav == 91:
        m = [[a, 0, 0], [0, b / 2, -c / 2], [0, b / 2, c / 2]]
    elif ibrav == 10:
        m = np.array([[a, 0, c], [a, b, 0], [0, b, c]]) / 2
    elif ibrav == 11:
        m = np.array([[a, b, c], [-a, b, c], [-a, -b, c]]) / 2
    elif ibrav in (12, -12, 13, -13):
        g = d[3] if ibrav > 0 else d[4]
        s = root(1 - g * g)
        m = {12: [[a, 0, 0], [b * g, b * s, 0], [0, 0, c]], -12: [[a, 0, 0], [0, b, 0], [c * g, 0, c * s]],
             13: [[a / 2, 0, -c / 2], [b * g, b * s, 0], [a / 2, 0, c / 2]], -13: [[a / 2, b / 2, 0], [-a / 2, b / 2, 0], [c * g, 0, c * s]]}[ibrav]
    elif ibrav == 14:
        bc, ac, ab = d[3:6]
        s = root(1 - ab * ab)
        m = [[a, 0, 0], [b * ab, b * s, 0], [c * ac, c * (bc - ac * ab) / s, c * root(1 + 2 * bc * ac * ab - bc * bc - ac * ac - ab * ab) / s]]
    else:
        raise ReadError(f"ibrav = {ibrav} não existe na documentação do pw.x")
    m = np.array(m, float)
    if a <= 0 or abs(np.linalg.det(m)) < 1e-6:
        raise ReadError(f"celldm insuficiente para ibrav = {ibrav}")
    return m


def qe_input_cell(text):
    """(células em Å, alat em Å) de uma entrada do pw.x com ``ibrav`` diferente de zero; None quando a célula está em CELL_PARAMETERS."""
    s = re.sub(r"!.*", "", text)
    get = lambda k: (m := re.search(rf"(?i)(?<![\w]){k}\s*=\s*([-+]?[\d.]+(?:[deDE][-+]?\d+)?)", s)) and float(re.sub("[dD]", "e", m[1]))
    ibrav = int(get("ibrav") or 0)
    if ibrav == 0:
        return None
    d = [get(rf"celldm\(\s*{k}\s*\)") or 0.0 for k in range(1, 7)]
    if not d[0]:
        a = get("a")
        if not a:
            raise ReadError("a entrada tem ibrav, mas nem celldm(1) nem A")
        ab, ac, bc = (get(k) or 0.0 for k in ("cosab", "cosac", "cosbc"))
        d = [a / BOHR, (get("b") or 0) / a, (get("c") or 0) / a, *((bc, ac, ab) if ibrav == 14 else (0.0, ac, 0.0) if ibrav in (-12, -13) else (ab, 0.0, 0.0))]
    return ibrav_cell(ibrav, d) * BOHR, d[0] * BOHR


def read_qe_input(path, progress):
    """Entrada do pw.x. O ASE lê o caso com CELL_PARAMETERS; com ``ibrav`` a célula é montada aqui."""
    from .structures import read_ase
    text = "\n".join(read_lines(path))
    made = qe_input_cell(text)
    if made is None:
        return read_ase("espresso-in", "Entrada pw.x", "Quantum ESPRESSO")(path, progress)
    cell, alat = made
    L = text.splitlines()
    k = next(i for i, ln in enumerate(L) if ln.strip().upper().startswith("ATOMIC_POSITIONS"))
    n = int(re.search(r"(?i)\bnat\s*=\s*(\d+)", text)[1])
    unit = (re.search(r"[({]?\s*(alat|bohr|angstrom|crystal_sg|crystal)", L[k].lower()[16:]) or [0, "alat"])[1]
    if unit == "crystal_sg":
        raise ReadError("posições em crystal_sg dependem do grupo espacial; abra a saída do pw.x")
    rows = [ln.split() for ln in L[k + 1:] if ln.strip() and ln.strip()[0] not in "!#"][:n]
    ev = lambda s: float(s.replace("d", "e").replace("D", "e")) if num(s) is not None or "/" not in s else float(s.split("/")[0]) / float(s.split("/")[1])
    x = np.array([[ev(v) for v in r[1:4]] for r in rows])
    if len(x) < n:
        raise ValueError(f"{len(x)} de {n} posições")
    x = x @ cell if unit == "crystal" else x * {"alat": alat, "bohr": BOHR, "angstrom": 1.0}[unit]
    f = Frame([atomic_number(re.match(r"[A-Za-z]{1,2}", r[0])[0].capitalize()) or atomic_number(r[0][0].upper()) for r in rows], x, cell, (True,) * 3, label="Geometria", line=k + 1)
    return Document(path, "Quantum ESPRESSO", format="Entrada pw.x", calculations=[Calculation("Geometria", "geometria", [f], line=1)])


def looks_like_qe_dyn(h):
    L = h.splitlines()
    return len(L) > 6 and ("Dynamical matrix file" in L[0] or "Dynamical  Matrix in cartesian axes" in h and "celldm" not in h) and len(L[2].split()) == 9


def _blocks(L):
    """[(q, frequências em cm⁻¹, deslocamentos)] dos blocos de modos do Quantum ESPRESSO."""
    out, cur = [], None
    for ln in L:
        if m := re.match(r"\s*q\s*=\s*\(?\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", ln):
            cur = ([float(m[k]) for k in (1, 2, 3)], [], [])
            out.append(cur)
        elif cur is not None and (m := re.match(r"\s*(?:freq|omega)\s*\(\s*\d+\)\s*=.*?=\s*(-?[\d.]+)\s*\[cm-1\]", ln)):
            cur[1].append(float(m[1]))
        elif cur is not None and cur[1] and re.match(r"\s*\(.*\)\s*$", ln) and len(v := _floats(ln.replace("(", " ").replace(")", " "))) == 6:
            cur[2].append(v)
    return [b for b in out if b[1]]


def _qe_modes(c, frame, block, line=None):
    f, v = np.array(block[1]), np.array(block[2])
    n = len(frame.numbers)
    if len(v) == len(f) * n:
        v = v.reshape(len(f), n, 6)
        w = v[..., ::2] + 1j * v[..., 1::2]
        top = w.reshape(len(f), -1)[np.arange(len(f)), np.abs(w).reshape(len(f), -1).argmax(1)]
        v = (w * np.exp(-1j * np.angle(top))[:, None, None]).real
        v /= np.linalg.norm(v.reshape(len(f), -1), axis=1)[:, None, None]
    else:
        v = None
    c.modes = Modes(_acoustic(f), v, frame=frame, line=line, limit=20.0, phonon=True)
    return c.modes


def read_qe_dyn(path, progress):
    """Matriz dinâmica do ph.x (fildyn): estrutura, modos e, em Γ com epsil, cargas de Born, ε∞ e intensidades de infravermelho."""
    L = read_lines(path)
    h = L[2].split()
    nt, n, ib = [int(v) for v in h[:3]]
    d = [float(v) for v in h[3:9]]
    i = 3
    if ib == 0:
        i = next(k for k in range(3, 8) if "Basis" in L[k]) + 1
        cell = np.array([[float(v) for v in L[i + k].split()[:3]] for k in range(3)]) * d[0]
        i += 3
    else:
        cell = ibrav_cell(ib, d)
    types = [re.match(r"\s*\d+\s+'\s*([A-Za-z]+)[^']*'\s+([\d.Ee+]+)", ln) for ln in L[i:i + nt]]
    rows = [ln.split() for ln in L[i + nt:i + nt + n]]
    sym = [types[int(r[1]) - 1][1] for r in rows]
    mass = np.array([float(types[int(r[1]) - 1][2]) for r in rows]) / 911.4442431
    z = [atomic_number(s[:2].capitalize()) or atomic_number(s[0].upper()) for s in sym]
    f = Frame(z, np.array([[float(v) for v in r[2:5]] for r in rows]) * d[0] * BOHR, cell * BOHR, (True,) * 3, label="Célula primitiva")
    c = Calculation("Fônons", "fônons", [f], line=1, status=OK)
    doc = Document(path, "Quantum ESPRESSO", format="Matriz dinâmica do ph.x", calculations=[c])
    s = next((k for k, ln in enumerate(L) if "Diagonalizing the dynamical matrix" in ln), None)
    b = _blocks(L[s:]) if s is not None else []
    if not b:
        raise ValueError("o arquivo não contém a matriz diagonalizada")
    q = b[0][0]
    m = _qe_modes(c, f, b[0], s + 1)
    if max(map(abs, q)) > 1e-6:
        c.title = "Fônons em q = (" + "; ".join(f"{v:.4f}" for v in q) + ")"
        doc.warnings.append("Modos fora de Γ: a animação mostra só a célula primitiva; nas células vizinhas a fase do movimento é outra.")
        return doc
    tens = lambda key: next((np.array([_floats(ln) for ln in L[k + 1:k + 9] if ln.strip()][:3]) for k, ln in enumerate(L) if key in ln), None)
    eps = tens("Dielectric Tensor:")
    if eps is not None and eps.shape == (3, 3):
        c.add("Constante dielétrica ε∞ (média)", float(np.trace(eps) / 3), "", note="traço do tensor dividido por 3")
    k = next((k for k, ln in enumerate(L) if "Effective Charges E-U" in ln), None)
    if k is not None and m.vectors is not None:
        v = [r for ln in L[k + 1:s] if ln.strip() and "atom" not in ln and len(r := _floats(ln)) == 3]
        if len(v) >= 3 * n:
            born = np.array(v[:3 * n]).reshape(n, 3, 3)             # Z(campo, deslocamento)
            u = m.vectors / np.sqrt(np.einsum("a,mai->m", mass, m.vectors ** 2))[:, None, None]
            m.ir = (np.einsum("aij,maj->mi", born, u) ** 2).sum(1) * 4.80320471 ** 2 * 42.2561
            doc.warnings.append("Intensidades de infravermelho calculadas pelo LQCViw das cargas de Born e dos modos deste arquivo, sem a separação LO-TO.")
    return doc


def looks_like_qe_modes(h):
    return "diagonalizing the dynamical matrix" in h[:200] and "[THz]" in h


def read_qe_modes(path, progress):
    """matdyn.modes e dynmat.out: um bloco de modos por ponto q; a estrutura vem da matriz dinâmica ou do pw.x da pasta."""
    b = _blocks(read_lines(path))
    if not b:
        raise ValueError("arquivo sem modos completos")
    n = len(b[0][1]) // 3
    f = src = None
    for p in sorted(path.parent.iterdir(), key=lambda p: -_common(p.name, path.name)):
        if p.is_file() and p != path and p.stat().st_size < 50_000_000:
            with open(p, encoding="utf-8", errors="replace") as st:
                ok = looks_like_qe_dyn(st.read(20000))
            if ok:
                try:
                    f, src = read_qe_dyn(p, progress).calculations[0].frames[0], p
                except Exception:
                    continue
                break
    if f is None:
        ref, src = _qe_structure(path)
        f = ref.frames[-1]
    if len(f.numbers) != n:
        raise ReadError(f"os modos são de {n} átomos, e {src.name} tem {len(f.numbers)}")
    doc, c = _document(path, f, src, "Quantum ESPRESSO", "Modos do Quantum ESPRESSO", "Fônons", "fônons")
    b = [q for q in b if len(q[1]) == 3 * n]
    if len(b) > 1:
        a = np.linalg.norm(f.cell[0])
        alat = next((num(ln.split("=")[1].split()[0]) * BOHR for ln in read_lines(src) if "lattice parameter (alat)" in ln), None)
        alat = alat or next((float(ln.split()[3]) * BOHR for ln in read_lines(src)[2:3] if len(ln.split()) == 9), a)
        c.bands = _with_path(Bands(np.array([q[0] for q in b]) / alat @ np.asarray(f.cell).T, np.array([q[1] for q in b])[None], unit="cm⁻¹"), f.cell)
    g = next((q for q in b if max(map(abs, q[0])) < 1e-6), b[0] if len(b) == 1 else None)
    if g is not None:
        _qe_modes(c, c.frames[0], g)
    return doc


def _qe_structure(path, prefer=""):
    """Saída ou entrada do pw.x na mesma pasta, com preferência para o nome mais parecido e para a saída."""
    from .structures import read_ase
    out = read_ase("espresso-out", "Saída pw.x", "Quantum ESPRESSO")
    found = []
    for p in path.parent.iterdir():
        if p == path or not p.is_file() or p.suffix.lower() not in (".out", ".pwo", ".log", ".in", ".pwi"):
            continue
        with open(p, encoding="utf-8", errors="replace") as st:
            h = st.read(20000)
        if "Program PWSCF" in h:
            found.append((_common(p.name, path.name) + 100 * bool(prefer and prefer in p.name), 1, p, out))
        elif "&control" in h.lower() and "atomic_positions" in h.lower():
            found.append((_common(p.name, path.name), 0, p, read_qe_input))
    for _, _, p, read in sorted(found, key=lambda t: (-t[0], -t[1], t[2].name)):
        try:
            return read(p, lambda *_: None).calculations[-1], p
        except Exception:
            continue
    raise ReadError("falta a geometria: coloque a entrada ou a saída do pw.x do mesmo cálculo na pasta deste arquivo")


def looks_like_qe_bands(h):
    return bool(re.match(r"\s*&plot\s+nbnd\s*=\s*\d+\s*,\s*nks\s*=\s*\d+", h))


def read_qe_bands(path, progress):
    L = read_lines(path)
    nb, nk = [int(v) for v in re.findall(r"=\s*(\d+)", L[0])[:2]]
    v = []
    for ln in L[1:]:
        v += _floats(ln)
    size = nb + 3
    if len(v) < size:
        raise ValueError("arquivo sem autovalores completos")
    m = len(v) // size
    a = np.array(v[:min(m, nk) * size]).reshape(-1, size)
    ref, src = _qe_structure(path)
    f = ref.frames[-1]
    doc, c = _document(path, f, src, "Quantum ESPRESSO", "Bandas do bands.x", "Estrutura de bandas", "bandas")
    alat = next((num(ln.split("=")[1].split()[0]) for ln in read_lines(src) if "lattice parameter (alat)" in ln), None)
    if alat is None:
        alat = np.linalg.norm(f.cell[0]) / BOHR
        doc.warnings.append(f"{src.name} não informa alat: foi usado o comprimento do primeiro vetor da célula.")
    fermi = ref.bands.fermi if ref.bands is not None else None
    fermi = fermi if fermi is not None else ref.value("Topo da valência")
    c.bands = _with_path(Bands(a[:, :3] / (alat * BOHR) @ np.asarray(f.cell).T, a[None, :, 3:], None, fermi, line=1), f.cell)
    c.add("Pontos k", len(a), "", 1)
    c.add("Bandas", nb, "", 1)
    if len(a) < nk:
        c.warnings.append(f"Arquivo interrompido: {len(a)} de {nk} pontos k.")
    return doc


def looks_like_qe_dos(h):
    first = h.splitlines()[0] if h.strip() else ""
    return bool(re.match(r"\s*#\s*E \(eV\)\s+(dos|ldos)", first, re.I))


_PDOS = re.compile(r"(.*)\.pdos_atm#(\d+)\((\w+)\)_wfc#(\d+)\(([spdf])(?:_j[\d.]+)?\)$")


def read_qe_dos(path, progress):
    """dos.x e projwfc.x. As projeções por átomo do mesmo prefixo são somadas às do arquivo aberto."""
    def table(p):
        L = read_lines(p)
        rows = [_floats(ln) for ln in L[1:] if ln.strip()]
        n = len(rows[0])
        return L[0], np.array([r for r in rows if len(r) == n])
    m = _PDOS.match(path.name)
    prefix = m[1] if m else path.name.removesuffix(".pdos_tot") if path.name.endswith(".pdos_tot") else path.stem
    head, t = table(path)
    tot = path.with_name(prefix + ".pdos_tot")
    if m:
        if not tot.is_file():
            raise ReadError(f"falta {tot.name}, com a densidade total, na mesma pasta")
        head, t = table(tot)
    fermi = re.search(r"EFermi\s*=\s*(-?[\d.]+)", head)
    two = head.lower().count("dosup") > 0 or len(re.findall(r"dos\w*\(E\)", head)) >= 2 and "dw" in head.lower()
    ref, src = _qe_structure(path, "nscf")
    f = ref.frames[-1]
    ref_f = ref.bands.fermi if ref.bands is not None else None
    dos = StateDensity(t[:, 0], t[:, 1:3].T if two else t[:, 1:2].T, {}, float(fermi[1]) if fermi else ref_f if ref_f is not None else ref.value("Topo da valência"))
    skipped = None
    files = [(q, p) for p in path.parent.iterdir() if (q := _PDOS.match(p.name)) and q[1] == prefix]
    for k, (q, p) in enumerate(files):
        progress(k / len(files))
        _, v = table(p)
        a = int(q[2]) - 1
        if a >= len(f.numbers):
            raise ReadError(f"{p.name} não combina com a geometria de {src.name}")
        if len(v) != len(t) or not np.allclose(v[:, 0], t[:, 0], atol=1e-3):        # dos.x e projwfc.x rodados com malhas diferentes
            dos.partial.clear()
            skipped = f"As projeções do projwfc.x usam outra malha de energia e não foram somadas a este arquivo: abra {prefix}.pdos_tot para vê-las."
            break
        dos.partial[a, q[5]] = dos.partial.get((a, q[5]), 0) + (v[:, 1:3].T if two else v[:, 1:2].T)
    doc, c = _document(path, f, src, "Quantum ESPRESSO", "DOS do Quantum ESPRESSO", "Densidade de estados", "densidade de estados")
    c.dos = dos
    if skipped:
        doc.warnings.append(skipped)
    c.add("Energia de Fermi", dos.fermi, "eV", note="do arquivo da DOS" if fermi else f"de {src.name}")
    return doc


# phonopy --------------------------------------------------------------------------------------------------------------

_ATOMIC_UNITS = {"abinit", "qe", "wien2k", "elk", "siesta", "dftbp", "turbomole", "fleur"}      # programas em que o phonopy usa bohr
_N = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"


def looks_like_phonopy(h):
    return bool(re.search(r"^nqpoint:\s*\d+", h, re.M) and re.search(r"^natom:\s*\d+", h, re.M))


def read_phonopy(path, progress):
    """band.yaml, mesh.yaml e qpoints.yaml do phonopy. Frequências do arquivo em THz, guardadas em cm⁻¹."""
    L = read_lines(path)
    trip = lambda ln: [float(v) for v in re.findall(_N, ln.split("[", 1)[1].split("]")[0])]
    cell, sym, x, mass, labels, seg, calc = [], [], [], [], [], [], ""
    q, dist, freq, vec, single = [], [], [], [], {}
    part = ""
    for i, ln in enumerate(L):
        s = ln.strip()
        if ln[:1].isalpha():
            part, _, v = ln.partition(":")
            if part == "calculator":
                calc = v.strip().lower()
        elif part == "lattice" and s.startswith("- ["):
            cell.append(trip(s))
        elif part in ("points", "atoms"):
            if m := re.match(r"-?\s*symbol:\s*([A-Za-z]+)", s):
                sym.append(m[1])
            elif "coordinates:" in s or s.startswith("position:"):
                x.append(trip(s))
            elif s.startswith("mass:"):
                mass.append(float(s.split(":")[1].split()[0]))
        elif part == "segment_nqpoint" and s.startswith("-"):
            seg.append(int(s[1:]))
        elif part == "labels" and s.startswith("- ["):
            labels.append([re.sub(r"[$\\{}]", "", t.strip(" '\"")).replace("Gamma", "Γ").replace("GAMMA", "Γ").replace("mathrm", "") for t in s[s.index("[") + 1:s.rindex("]")].split(",")])
        elif part == "phonon":
            if "q-position:" in s:
                q.append(trip(s))
                freq.append([])
                vec.append([])
                if i % 2000 < 40:
                    progress(i / len(L))
            elif s.startswith("distance:"):
                dist.append(float(s.split(":")[1]))
            elif s.startswith("label:"):
                single[len(q) - 1] = s.split(":", 1)[1].strip(" '\"").replace("\\Gamma", "Γ").strip("$")
            elif s.startswith("frequency:") or s.startswith("- frequency:"):
                freq[-1].append(float(s.split(":")[1]))
            elif s.startswith("- [") and np.abs(q[-1]).max() < 1e-6 and not any(len(w) for w in vec[:-1]):
                vec[-1].append(trip(s)[:2])
    if not sym or len(cell) != 3 or not q:
        raise ValueError("arquivo do phonopy sem estrutura ou sem pontos q")
    n = min(len(f) for f in freq[:-1]) if len(freq) > 1 else len(freq[0])
    if len(freq[-1]) < n:
        for z in (q, freq, vec):
            z.pop()
    cell = np.array(cell) * (BOHR if calc in _ATOMIC_UNITS else 1)
    frame = Frame([atomic_number(s) for s in sym], np.array(x) @ cell, cell, (True,) * 3, label="Célula primitiva")
    c = Calculation("Fônons", "fônons", [frame], line=1, status=OK)
    doc = Document(path, "phonopy", format="phonopy", calculations=[c])
    e = np.array(freq) * THZ_CM
    b = Bands(np.array(q), e[None], line=next(i for i, ln in enumerate(L) if "q-position:" in ln) + 1, unit="cm⁻¹")
    _with_path(b, cell)
    if len(dist) >= len(q):
        b.path = 2 * np.pi * np.array(dist[:len(q)])
    if "band" in path.name.lower() or seg:
        if seg and sum(seg) == len(q):
            ends = np.cumsum([0, *seg])
            t = []
            for k, (a, z) in enumerate(zip(ends[:-1], ends[1:])):
                names = labels[k] if k < len(labels) and len(labels[k]) == 2 else [None, None]
                t += [(int(a), names[0]), (int(z - 1), names[1])]
            auto = dict(_with_path(Bands(b.k, b.energies), cell).ticks)
            b.ticks = merged_ticks(b.path, [(i, s or single.get(i) or auto.get(i, "")) for i, s in t])
        elif single:
            b.ticks = merged_ticks(b.path, sorted(single.items()))
    else:
        b.path = None
    c.bands = b
    c.add("Átomos na célula primitiva", len(sym))
    c.add("Pontos q", len(q))
    low = float(e.min())
    c.add("Menor frequência de fônon", low, "cm⁻¹")
    c.add("Maior frequência de fônon", float(e.max()), "cm⁻¹")
    if low < -5:
        k = int(np.argwhere(e == low)[0][0])
        c.warnings.append(f"Há fônons imaginários, até {low:.0f} cm⁻¹ em q = ({'; '.join(f'{v:.3f}' for v in q[k])}): a estrutura é instável nessa direção ou o cálculo precisa de supercélula ou precisão maior.")
    g = next((k for k in range(len(q)) if np.abs(q[k]).max() < 1e-6), None)
    if g is not None:
        v = None
        if len(vec[g]) == n * len(sym) * 3:
            w = np.array(vec[g]).reshape(n, len(sym), 3, 2)
            w = w[..., 0] + 1j * w[..., 1]                                      # em Γ os autovetores são reais, a menos de uma fase
            top = w.reshape(n, -1)[np.arange(n), np.abs(w).reshape(n, -1).argmax(1)]
            w = (w * np.exp(-1j * np.angle(top))[:, None, None]).real
            w = w / np.sqrt(mass if len(mass) == len(sym) else [MASSES[a] for a in frame.numbers])[None, :, None]
            v = w / np.linalg.norm(w.reshape(n, -1), axis=1)[:, None, None]
        c.modes = Modes(_acoustic(e[g]), v, frame=frame, line=b.line, limit=5.0, phonon=True)
        if v is None:
            doc.warnings.append("O arquivo não tem autovetores: as frequências em Γ são listadas, sem animação. Rode o phonopy com EIGENVECTORS = .TRUE. para animá-las.")
    return doc

