"""Material suplementar: energias compostas e texto pronto para artigo, a partir de cálculos lidos.

Energia composta: E do nível alto na geometria do nível baixo, mais a correção térmica do nível baixo:
G = E(alto) + [G − E](baixo). Todas as correções são refeitas nas mesmas condições, para que os valores sejam comparáveis.
"""
from dataclasses import dataclass
from html import escape

import numpy as np

from ..core.elements import SYMBOLS
from ..core.geometry import kabsch
from ..core.units import HARTREE_KCAL
from .kinetics import Species
from .thermo import ideal_gas

SAME = 0.02         # Å, desvio máximo por átomo para considerar que duas geometrias são a mesma


@dataclass
class Entry:
    name: str
    program: str
    calc: object
    single: object = None       # cálculo de energia no nível alto, na mesma geometria
    single_program: str = ""

    @property
    def frame(self):
        m = self.calc.modes
        return m.frame if m is not None and m.frame is not None else self.calc.frames[-1]


def same_structure(a, b):
    """Mesmos átomos, na mesma ordem, e mesma geometria a menos de rotação e translação."""
    if len(a.numbers) != len(b.numbers) or (a.numbers != b.numbers).any():
        return False
    r, t, _ = kabsch(a.coords, b.coords)
    return float(np.linalg.norm(a.coords @ r.T + t - b.coords, axis=1).max()) < SAME


def pair(items):
    """``items``: [(nome, programa, cálculo)]. Junta cada energia de nível alto ao cálculo com frequências da mesma geometria.

    Um cálculo sem frequências que combina com mais de um nível alto disponível fica com o último lido. Retorna [Entry].
    """
    full = [Entry(n, p, c) for n, p, c in items if c.modes is not None and c.energy is not None and c.frames]
    rest = []
    for n, p, c in items:
        if c.modes is not None or c.energy is None or not c.frames:
            continue
        for e in full:
            if c.charge == e.calc.charge and c.multiplicity == e.calc.multiplicity and c.level != e.calc.level and same_structure(c.frames[-1], e.frame):
                e.single, e.single_program = c, p
                break
        else:
            rest.append(Entry(n, p, c))
    order = {id(c): k for k, (_, _, c) in enumerate(items)}
    return sorted(full + rest, key=lambda e: order[id(e.calc)])


def energies(entry, temperature=298.15, method="rrho", cutoff=100.0, scale=1.0, solution=False, symmetry=True):
    """{E, ZPE, H, G, S, E_alto, H_composta, G_composta} em Eh (S em J/(mol K)); ausente = None."""
    c = entry.calc
    out = dict.fromkeys(("E", "ZPE", "H", "G", "S", "E_high", "H_comp", "G_comp"))
    out["E"] = c.energy
    out["E_high"] = entry.single.energy if entry.single is not None else None
    if c.modes is not None or len(c.frames[-1].numbers) == 1:
        s = Species.of(c, symmetry=symmetry)
        t = ideal_gas(s.frame, s.freqs, s.multiplicity, temperature, sigma=s.sigma, method=method, cutoff=cutoff, scale=scale, concentration=1.0 if solution else None)
        out.update(ZPE=t.zpe, H=c.energy + t.h_corr, G=c.energy + t.g_corr, S=t.s)
        if out["E_high"] is not None:
            out.update(H_comp=out["E_high"] + t.h_corr, G_comp=out["E_high"] + t.g_corr)
    return out


TEXT = {
    "en": dict(title="Supporting Information", details="Computational details", energies="Energies", structures="Optimized structures", charge="Charge", mult="multiplicity", level="Level of theory", single="Single point",
               freq="Harmonic frequencies (cm⁻¹)", imag="Imaginary frequency", lowest="Lowest frequency", coords="Cartesian coordinates (Å)", species="Species", note="Energies in hartree. Relative energies in kcal/mol, with respect to", none="none",
               gas="ideal gas at 1 atm", sol="1 mol/L standard state", minimum="minimum", saddle="transition state", higher="higher-order saddle point", nofreq="stationary point not characterized", rel="Rel.",
               opt="Geometries and frequencies: {}.", sp="Electronic energies: {}, at those geometries.", th="Thermal corrections: {} K, {}, {}{}.", scale="frequencies scaled by {}",
               comp="Composite energies: G* = E(high level) + [G − E](low level).",
               methods={"rrho": "rigid rotor–harmonic oscillator", "grimme": "quasi-RRHO entropy with the free-rotor interpolation of Grimme (cutoff {c:g} cm⁻¹)", "truhlar": "frequencies below {c:g} cm⁻¹ raised to that value for the entropy"}),
    "pt": dict(title="Material suplementar", details="Detalhes computacionais", energies="Energias", structures="Estruturas otimizadas", charge="Carga", mult="multiplicidade", level="Nível de teoria", single="Energia em geometria fixa",
               freq="Frequências harmônicas (cm⁻¹)", imag="Frequência imaginária", lowest="Menor frequência", coords="Coordenadas cartesianas (Å)", species="Espécie", note="Energias em hartree. Energias relativas em kcal/mol, em relação a", none="nenhuma",
               gas="gás ideal a 1 atm", sol="estado padrão de 1 mol/L", minimum="mínimo", saddle="estado de transição", higher="sela de ordem superior", nofreq="ponto estacionário não caracterizado", rel="Rel.",
               opt="Geometrias e frequências: {}.", sp="Energias eletrônicas: {}, nessas geometrias.", th="Correções térmicas: {} K, {}, {}{}.", scale="frequências multiplicadas por {}",
               comp="Energias compostas: G* = E(nível alto) + [G − E](nível baixo).",
               methods={"rrho": "rotor rígido e oscilador harmônico", "grimme": "entropia quasi-RRHO com a interpolação de Grimme (corte de {c:g} cm⁻¹)", "truhlar": "frequências abaixo de {c:g} cm⁻¹ elevadas a esse valor na entropia"}),
}


def nature(entry, t):
    m = entry.calc.modes
    if m is None:
        return t["nofreq"]
    n = len(m.imaginary)
    return t["minimum"] if n == 0 else t["saddle"] if n == 1 else t["higher"]


def html(entries, language="en", temperature=298.15, method="rrho", cutoff=100.0, scale=1.0, solution=False, symmetry=True, reference=0, frequencies=True, title=""):
    """Documento HTML simples, que o Qt grava também em ODT e PDF."""
    t, dec = TEXT[language], (lambda s: s.replace(".", ",")) if language == "pt" else (lambda s: s)
    minus = lambda s: s.replace("-", "−")
    num = lambda v, d: "" if v is None else dec(minus(f"{v:.{d}f}"))
    rows = [energies(e, temperature, method, cutoff, scale, solution, symmetry) for e in entries]
    comp = any(r["E_high"] is not None for r in rows)
    H = [f"<h1>{escape(title or t['title'])}</h1>", f"<h2>{t['details']}</h2>"]
    level = lambda c, p: escape(" ".join(q for q in (c.level or "?", f"({p})" if p else "") if q))
    low = list(dict.fromkeys(level(e.calc, e.program) for e in entries))
    high = list(dict.fromkeys(level(e.single, e.single_program) for e in entries if e.single is not None))
    H.append("<p>" + t["opt"].format("; ".join(low)) + (" " + t["sp"].format("; ".join(high)) if high else ""))
    if any(r["G"] is not None for r in rows):
        H.append(t["th"].format(dec(f"{temperature:g}"), t["sol" if solution else "gas"], dec(t["methods"][method].format(c=cutoff)), "" if scale == 1 else ", " + t["scale"].format(dec(f"{scale:g}"))))
    if comp:
        H.append(t["comp"])
    H.append("</p>")
    heads = [("E", "E"), ("ZPE", "ZPE"), ("H", "H"), ("G", "G")] + ([("E_high", "E*"), ("H_comp", "H*"), ("G_comp", "G*")] if comp else [])
    heads = [(k, h) for k, h in heads if any(r[k] is not None for r in rows)]
    # Energia relativa pela melhor grandeza que todas as espécies com a fórmula da referência têm.
    formula = entries[reference].frame.formula
    same = [k for k, e in enumerate(entries) if e.frame.formula == formula]
    best = next((k for k in ("G_comp", "G", "E_high", "E") if len(same) > 1 and all(rows[i][k] is not None for i in same)), None)
    H.append(f"<h2>{t['energies']}</h2><table border='1' cellspacing='0' cellpadding='4'><tr><th align='left'>{t['species']}</th>" + "".join(f"<th align='right'>{h}</th>" for _, h in heads)
             + (f"<th align='right'>{t['rel']} ({dict(heads)[best]})</th>" if best else "") + "</tr>")
    for k, (e, r) in enumerate(zip(entries, rows)):
        H.append(f"<tr><td>{escape(e.name)}</td>" + "".join(f"<td align='right'>{num(r[q], 6)}</td>" for q, _ in heads)
                 + (f"<td align='right'>{num((r[best] - rows[reference][best]) * HARTREE_KCAL, 1) if k in same else ''}</td>" if best else "") + "</tr>")
    H.append("</table>" + (f"<p>{t['note']} {escape(entries[reference].name)}.</p>" if best else ""))
    H.append(f"<h2>{t['structures']}</h2>")
    for e in entries:
        c, f = e.calc, e.frame
        H.append(f"<h3>{escape(e.name)}</h3><p>{f.formula}. {t['charge']} {c.charge if c.charge is not None else '?'}, {t['mult']} {c.multiplicity or '?'}; {nature(e, t)}.<br>{t['level']}: {level(c, e.program)}. E = {num(c.energy, 8)}"
                 + (f"<br>{t['single']}: {level(e.single, e.single_program)}. E = {num(e.single.energy, 8)}" if e.single is not None else ""))
        if c.modes is not None and len(c.modes.freqs):
            v = np.sort(np.asarray(c.modes.freqs, float))
            im = v[v < 0]
            H.append(f"<br>{t['imag']}: " + ", ".join(dec(f"{abs(q):.1f}") + "i" for q in im) + " cm⁻¹" if len(im) else f"<br>{t['lowest']}: {dec(f'{v[0]:.1f}')} cm⁻¹")
        H.append(f"</p><p>{t['coords']}</p><pre>" + "\n".join(f"{SYMBOLS[z]:<3s}{x:13.6f}{y:13.6f}{w:13.6f}" for z, (x, y, w) in zip(f.numbers, f.coords)) + "</pre>")
        if frequencies and c.modes is not None and len(c.modes.freqs):
            H.append(f"<p>{t['freq']}</p><p>" + "; ".join(dec(f"{abs(q):.1f}") + ("i" if q < 0 else "") for q in np.sort(np.asarray(c.modes.freqs, float))) + "</p>")
    return "<html><head><meta charset='utf-8'></head><body>" + "\n".join(H) + "</body></html>"


def xyz(entries):
    """Todas as estruturas em um só XYZ, com nome e energia no comentário."""
    out = []
    for e in entries:
        f = e.frame
        out.append(f"{len(f.numbers)}\n{e.name.replace(chr(10), ' ')} E={e.calc.energy:.8f} Eh charge={e.calc.charge if e.calc.charge is not None else '?'} mult={e.calc.multiplicity or '?'}")
        out += [f"{SYMBOLS[z]:<3s}{x:15.8f}{y:15.8f}{w:15.8f}" for z, (x, y, w) in zip(f.numbers, f.coords)]
    return "\n".join(out) + "\n"
