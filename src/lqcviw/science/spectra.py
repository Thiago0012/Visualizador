"""Espectros simulados por convolução de linhas teóricas. Perfis normalizados à unidade de área.

IR:     ε(ν̃) = 100 A g(ν̃) / ln 10, com A em km/mol, g em cm e ε em L mol⁻¹ cm⁻¹.
UV-Vis: ε(ν̃) = f · g(ν̃) / 4,319·10⁻⁹   (g em cm; ∫ε dν̃ = f/4,319·10⁻⁹).
ECD:    Δε(ν̃) = R · ν̃ · g(ν̃) / 22,97    (R em 10⁻⁴⁰ cgs; ∫Δε/ν̃ dν̃ = R/22,97).
VCD:    a mesma expressão, com R em 10⁻⁴⁴ esu² cm².
Raman:  I ∝ (ν̃₀ − ν̃)⁴ / [ν̃ (1 − e^{−hcν̃/kT})] · S   (S = atividade; Polavarapu, J. Phys. Chem. 94, 8106, 1990).
RMN:    δ = σ_ref − σ, com referência informada pelo usuário no mesmo nível de cálculo.
"""
from dataclasses import dataclass

import numpy as np

from ..core.units import C, EV_CM, H, KB

PROFILES = {"gauss": "Gaussiana", "lorentz": "Lorentziana", "voigt": "Pseudo-Voigt (50 %)"}
HCK = H * C * 100 / KB          # K·cm


@dataclass
class Spectrum:
    kind: str                   # ir | raman | vcd | uvvis | ecd | xas | nmr
    x: np.ndarray               # posições das linhas (unidade x_unit)
    heights: np.ndarray         # intensidade de cada linha (unidade stick_unit)
    x_label: str
    y_label: str
    stick_label: str
    fwhm: float                 # largura padrão
    fwhm_unit: str
    ids: list                   # índice da origem (modo, transição ou átomo)
    reverse: bool = False
    note: str = ""


def profile(dx, fwhm, shape="gauss"):
    """g(Δx), com ∫g = 1 e largura à meia altura ``fwhm``."""
    if fwhm <= 0:
        raise ValueError("a largura de linha deve ser positiva")
    if shape == "gauss":
        s = fwhm / (2 * np.sqrt(2 * np.log(2)))
        return np.exp(-0.5 * (dx / s) ** 2) / (s * np.sqrt(2 * np.pi))
    if shape == "lorentz":
        return (fwhm / 2 / np.pi) / (dx ** 2 + (fwhm / 2) ** 2)
    return 0.5 * profile(dx, fwhm, "gauss") + 0.5 * profile(dx, fwhm, "lorentz")


def ir(modes, scale=1.0):
    if modes is None or modes.ir is None:
        return None
    k = [i for i, f in enumerate(modes.freqs) if f > 0]
    return Spectrum("ir", modes.freqs[k] * scale, np.asarray(modes.ir)[k], "Número de onda (cm⁻¹)", "ε (L mol⁻¹ cm⁻¹)", "Intensidade (km/mol)",
                    12.0, "cm⁻¹", k, True, "" if scale == 1 else f"frequências multiplicadas por {scale:g}")


def raman(modes, scale=1.0, laser_nm=532.0, temperature=298.15):
    if modes is None or modes.raman is None:
        return None
    k = [i for i, f in enumerate(modes.freqs) if f > 0]
    nu, s = modes.freqs[k] * scale, np.asarray(modes.raman)[k]
    v0 = 1e7 / laser_nm
    inten = (np.maximum(v0 - nu, 0) ** 4) / (nu * (1 - np.exp(-HCK * nu / temperature))) * s
    top = inten.max() if len(inten) and inten.max() > 0 else 1
    return Spectrum("raman", nu, inten / top * 100, "Deslocamento Raman (cm⁻¹)", "Intensidade relativa", "Intensidade relativa",
                    12.0, "cm⁻¹", k, False, f"laser de {laser_nm:g} nm, {temperature:g} K; atividades convertidas em intensidades relativas")


def vcd(modes, scale=1.0):
    if modes is None or modes.vcd is None:
        return None
    k = [i for i, f in enumerate(modes.freqs) if f > 0]
    return Spectrum("vcd", modes.freqs[k] * scale, np.asarray(modes.vcd)[k], "Número de onda (cm⁻¹)", "Δε (L mol⁻¹ cm⁻¹)", "R (10⁻⁴⁴ esu² cm²)",
                    12.0, "cm⁻¹", k, True, "" if scale == 1 else f"frequências multiplicadas por {scale:g}")


CORE = 100 * EV_CM          # acima de 100 eV a excitação parte de uma camada interna


def _states(tr, core):
    return [k for k, e in enumerate(tr.energies) if (e > CORE) == core]


def xas(tr):
    """Absorção de raios X: energias em eV e seção de choque em Mb, de ∫σ dE = 109,76 Mb eV por unidade de f."""
    k = [] if tr is None or tr.osc is None else _states(tr, True)
    if not k:
        return None
    return Spectrum("xas", np.asarray(tr.energies)[k] / EV_CM, np.asarray(tr.osc)[k], "Energia (eV)", "σ (Mb)", "Força do oscilador", 1.0, "eV", k)


def uvvis(tr):
    if tr is None or tr.osc is None:
        return None
    k = _states(tr, False)
    return Spectrum("uvvis", np.asarray(tr.energies)[k], np.asarray(tr.osc)[k], "Comprimento de onda (nm)", "ε (L mol⁻¹ cm⁻¹)", "Força do oscilador",
                    2700.0, "cm⁻¹", k)


def ecd(tr):
    if tr is None or tr.rot is None:
        return None
    k = _states(tr, False)
    return Spectrum("ecd", np.asarray(tr.energies)[k], np.asarray(tr.rot)[k], "Comprimento de onda (nm)", "Δε (L mol⁻¹ cm⁻¹)", "R (10⁻⁴⁰ cgs)",
                    2700.0, "cm⁻¹", k)


def nmr(shieldings, numbers, element, reference, groups=()):
    """Deslocamentos δ = σ_ref − σ. ``groups``: conjuntos de átomos equivalentes por troca rápida, cuja média é usada."""
    sig = {a: s for a, s, *_ in shieldings if numbers[a] == element}
    for g in groups:
        g = [a for a in g if a in sig]
        if len(g) > 1:
            m = float(np.mean([sig[a] for a in g]))
            sig.update(dict.fromkeys(g, m))
    k = list(sig)
    return Spectrum("nmr", np.array([reference - sig[a] for a in k]), np.ones(len(k)), "δ (ppm)", "Intensidade (núcleos)", "Núcleos",
                    0.02 if element == 1 else 0.5, "ppm", k, True, f"σ de referência = {reference:g} ppm")


def limits(sp):
    """Intervalo natural do eixo x na unidade exibida."""
    if sp.kind in ("ir", "raman", "vcd"):
        return 0.0, max(4000.0, float(sp.x.max()) + 200 if len(sp.x) else 0)
    if sp.kind == "nmr":
        if not len(sp.x):
            return 0.0, 10.0
        pad = max(0.5, 0.08 * np.ptp(sp.x))
        return float(sp.x.min() - pad), float(sp.x.max() + pad)
    if sp.kind == "xas":
        return float(sp.x.min()) - 5, float(sp.x.max()) + 5
    nm = 1e7 / sp.x[sp.x > 0]
    if len(nm) and nm.max() < 100:           # ultravioleta de vácuo
        return max(5.0, float(nm.min()) - 10), float(nm.max()) + 20
    return max(100.0, float(nm.min()) - 40), min(2000.0, float(np.max(nm[sp.heights[sp.x > 0] != 0], initial=nm.min())) + 120)


def curve(sp, x, fwhm=None, shape="gauss"):
    """Curva em ``x`` na unidade exibida (cm⁻¹, nm ou ppm)."""
    fwhm = fwhm or sp.fwhm
    x = np.asarray(x, float)
    q = 1e7 / x if sp.kind in ("uvvis", "ecd") else x
    g = np.zeros_like(q)
    for p, h in zip(sp.x, sp.heights):
        g += h * profile(q - p, fwhm, shape)
    if sp.kind == "ir":
        return g * 100 / np.log(10)
    if sp.kind == "uvvis":
        return g / 4.319e-9
    if sp.kind == "xas":
        return g * 109.761
    if sp.kind in ("ecd", "vcd"):
        return g * q / 22.97 * (1e-4 if sp.kind == "vcd" else 1)
    if sp.kind == "nmr":
        return g / profile(0.0, fwhm, shape)
    return g / profile(0.0, fwhm, shape)


def positions(sp):
    return 1e7 / sp.x if sp.kind in ("uvvis", "ecd") else sp.x


def similarity(x, a, b):
    """Sobreposição normalizada (cosseno) entre duas curvas na mesma grade."""
    n = np.sqrt(np.trapezoid(a * a, x) * np.trapezoid(b * b, x))
    return float(np.trapezoid(a * b, x) / n) if n else float("nan")


def on_grid(data, x):
    """Curva experimental (n, 2) na grade ``x``, com a linha de base no menor valor; zero fora do intervalo medido."""
    y = np.interp(x, data[:, 0], data[:, 1], left=np.nan, right=np.nan)
    return np.nan_to_num(y)


def absorbance(data):
    """Transmitância em % ou em fração vira absorbância; o que já é absorbância passa igual. Retorna (dados, convertido)."""
    y = data[:, 1]
    top, mid = float(y.max()), float(np.median(y))
    if y.min() >= 0 and mid > 0.6 * top and (top > 20 or 0.5 < top <= 1.1):
        t = np.clip(y / (100 if top > 20 else 1), 1e-4, None)
        return np.column_stack([data[:, 0], -np.log10(t / t.max())]), True
    return data, False


def best_scale(sp, x, y, fwhm, span=(0.9, 1.05), step=0.001):
    """Fator de escala das frequências que mais aproxima o espectro calculado do experimental ``y`` em ``x``. Retorna (fator, semelhança)."""
    f = np.arange(span[0], span[1] + step / 2, step)
    q = [similarity(x, y, curve(Spectrum(**{**vars(sp), "x": sp.x * k}), x, fwhm)) for k in f]
    k = int(np.nanargmax(q))
    return float(f[k]), float(q[k])


def best_shift(sp, x, y, fwhm, span=6000.0, step=50.0):
    """Deslocamento (cm⁻¹) das transições que mais aproxima UV-Vis ou ECD do experimento."""
    f = np.arange(-span, span + step / 2, step)
    q = [similarity(x, y, curve(Spectrum(**{**vars(sp), "x": sp.x + k}), x, fwhm)) for k in f]
    k = int(np.nanargmax(q))
    return float(f[k]), float(q[k])


def read_experimental(path):
    """Lê duas colunas (x, y) de CSV/TXT, ou JCAMP-DX em (XY..XY) e (X++(Y..Y)), inclusive comprimido."""
    text = open(path, encoding="utf-8", errors="replace").read()
    if "##" in text[:2000] and "JCAMP" in text[:4000].upper():
        return _jcamp(text)
    rows = []
    for ln in text.splitlines():
        t = ln.strip()
        if not t or t[0] in "#%;":
            continue
        if ";" in t:
            f = [v.strip().replace(",", ".") for v in t.split(";")]
        elif "\t" in t or "," not in t:
            f = [v.replace(",", ".") for v in t.split()]
        else:
            f = t.split(",")
        try:
            rows.append((float(f[0]), float(f[1])))
        except (ValueError, IndexError):
            continue
    if len(rows) < 2:
        raise ValueError("o arquivo não contém duas colunas numéricas")
    a = np.array(rows)
    return a[np.argsort(a[:, 0])]


def _asdf(body):
    """Ordenadas em ASDF (SQZ, DIF, DUP e PAC): R. S. McDonald e P. A. Wilks, Appl. Spectrosc. 42, 151 (1988)."""
    import re
    lead = {c: (k, "y") for k, c in enumerate("@ABCDEFGHI")} | {c: (-k - 1, "y") for k, c in enumerate("abcdefghi")} | \
        {c: (k, "d") for k, c in enumerate("%JKLMNOPQR")} | {c: (-k - 1, "d") for k, c in enumerate("jklmnopqr")} | {c: (k + 1, "n") for k, c in enumerate("STUVWXYZs")}
    ys, check = [], False
    for ln in body:
        t = re.findall(r"[@A-Za-z%]\d*|[+-]?\d+\.?\d*", ln)
        row, kind, step = [], "", 0.0
        for q in t[1:]:         # o primeiro número é a abscissa
            if q[0] in lead:
                k, mode = lead[q[0]]
                v = float(("-" if k < 0 else "") + str(abs(k)) + q[1:])
            else:
                v, mode = float(q), "y"
            if mode == "n":
                for _ in range(int(v) - 1):
                    row.append(row[-1] + step if kind == "d" else row[-1])
                continue
            if mode == "d":
                prev = row[-1] if row else ys[-1]
                step = v
                row.append(prev + v)
            else:
                row.append(v)
            kind = mode
        if check and row:       # depois de uma linha em DIF, a seguinte repete o último valor para conferência
            if abs(row[0] - ys[-1]) > 1e-6 * max(1.0, abs(ys[-1])):
                raise ValueError("JCAMP-DX comprimido: a conferência entre linhas falhou; o arquivo está corrompido")
            row = row[1:]
        ys += row
        check = kind == "d"
    return ys


def _jcamp(text):
    import re
    lab, body, fac = {}, [], None
    for ln in text.splitlines():
        ln = ln.split("$$")[0].strip()
        if ln.startswith("##"):
            k, _, v = ln[2:].partition("=")
            k = k.strip().upper()
            if fac and k == "END":
                break
            lab[k] = v.strip()
            fac = k if k in ("XYDATA", "XYPOINTS", "PEAK TABLE") else None
        elif fac and ln:
            body.append(ln)
    fx, fy = float(lab.get("XFACTOR", 1)), float(lab.get("YFACTOR", 1))
    if "XYDATA" in lab and "X++" in lab["XYDATA"].upper():
        ys = _asdf(body) if any(re.search(r"[A-DF-Za-df-z%@]", b) for b in body) else \
            [float(v) for b in body for v in re.findall(r"[+-]?\d+\.?\d*(?:[eE][+-]?\d+)?", b)[1:]]
        want = re.match(r"\d+", lab.get("NPOINTS", ""))
        if want and int(want[0]) != len(ys):
            raise ValueError(f"JCAMP-DX com {len(ys)} pontos, e o cabeçalho anuncia {want[0]}")
        x = np.linspace(float(lab["FIRSTX"]), float(lab["LASTX"]), len(ys))
        a = np.column_stack([x, np.array(ys) * fy])
    else:
        v = [float(t) for b in body for t in re.findall(r"[+-]?\d+\.?\d*(?:[eE][+-]?\d+)?", b)]
        a = np.array(v).reshape(-1, 2) * [fx, fy]
    if len(a) < 2:
        raise ValueError("JCAMP-DX sem pontos legíveis")
    return a[np.argsort(a[:, 0])]
