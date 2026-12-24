"""Leitor de ``.lqcres``, o resultado gravado pelos executores do LQCViw (PySCF e caminhos com xTB)."""
import json
from pathlib import Path

import numpy as np

from ..core.model import Calculation, Document, Frame, Path_, Property, Transitions
from ..core.units import AU_DEBYE, HARTREE_CM, HARTREE_EV, HARTREE_KCAL, fmt
from ..science.magnetism import yamaguchi
from ..science.nocv import Channels
from ..science.reactivity import Reactivity
from ..science.strain import Strain
from ..science import nlo
from ..science.vibrations import ir_intensities, raman_activities, modes_from_hessian


def looks_like(head):
    return '"schema": "lqcviw-result-1"' in head


def _energy_note(d):
    if "post" in d:
        q = d["post"].get("cbs")
        return d["method"] + (f", base completa extrapolada de {d['basis']} e {q['basis']}" if q else "")
    if "cas" in d:
        q = d["cas"]
        return ("NEVPT2 sobre " if "nevpt2" in q["states"][0] else "") + f"CASSCF({q['electrons']},{q['orbitals']})" + (", estado 1" if len(q["states"]) > 1 else "")
    if "coupling" in d:
        return "solução de simetria quebrada"
    return "com ajuste de densidade (RI)" if d.get("density_fit") else ""


def _correlation(d, c):
    """Propriedades e avisos dos métodos pós-HF e multirreferência; devolve o registro para o painel."""
    if "cas" in d:
        q = d["cas"]
        if "nevpt2" in q["states"][0]:
            c.add("Energia CASSCF", q["states"][0]["energy"], "Eh", 1)
        c.add("Energia Hartree–Fock", q["hf"], "Eh", 1)
        return {"cas": q}
    q = d["post"]
    c.add("Energia Hartree–Fock", q["hf"], "Eh", 1)
    c.add("Correlação MP2", q["mp2"], "Eh", 1)
    c.add("Correlação CCSD", q.get("ccsd"), "Eh", 1)
    c.add("Triplas (T)", q.get("triples"), "Eh", 1)
    c.add("Diagnóstico T1", q.get("t1"), "", 1)
    limit = 0.02 if d["multiplicity"] == 1 else 0.044
    if q.get("t1", 0) > limit:
        c.warnings.append(f"T1 = {q['t1']:.3f}".replace(".", ",") + f", acima de {fmt(limit, 3)}: há caráter multirreferência, e o método de uma só referência pode não ser confiável. Compare com CASSCF e NEVPT2.")
    c.warnings.append("Orbitais, densidade, cargas e dipolo são os do Hartree–Fock de referência; só a energia é a do método correlacionado.")
    return {"post": q}


def _surfaces(d, c):
    """Estado excitado otimizado, cruzamento entre estados de spin, e distorção e interação."""
    if "excited" in d:
        q = d["excited"]
        name = ("T" if q["triplet"] else "S" if d["multiplicity"] == 1 else "estado ") + str(q["root"])
        c.props["Energia eletrônica"].note = f"estado excitado {name}"
        c.add("Energia do estado fundamental nesta geometria", q["end"]["ground"], "Eh", 1)
        c.add("Absorção vertical, geometria inicial", q["start"]["gap"] * HARTREE_EV, "eV", 1)
        c.add("Emissão vertical, geometria final", q["end"]["gap"] * HARTREE_EV, "eV", 1)
        c.add("ΔE adiabática", (d["energy"] - q["start"]["ground"]) * HARTREE_EV, "eV", None, "derivado", "em relação ao estado fundamental na geometria inicial, sem ponto zero")
        c.add("Reorganização no estado excitado", (q["start"]["ground"] + q["start"]["gap"] - d["energy"]) * HARTREE_EV, "eV", None, "derivado")
        c.add("Reorganização no estado fundamental", (q["end"]["ground"] - q["start"]["ground"]) * HARTREE_EV, "eV", None, "derivado", "em relação à geometria inicial")
        c.warnings.append(f"A geometria é a do estado excitado {name}; orbitais, densidade, cargas e dipolo são os do estado fundamental nela.")
        if q["near"] is not None and q["near"] < 0.1:
            c.warnings.append(f"Durante a otimização, outro estado chegou a {fmt(q['near'], 2)} eV do estado {name}: o caráter pode ter mudado no caminho. Confira os orbitais naturais de transição.")
    if "crossing" in d:
        q = d["crossing"]
        (a, b), m = q["energies"], q["multiplicities"]
        c.add("Diferença entre os estados no cruzamento", (a - b) * HARTREE_KCAL, "kcal/mol", 1)
        for r in d.get("minima", ()):
            c.add(f"Cruzamento acima do mínimo de multiplicidade {r['multiplicity']}", (d["energy"] - r["energy"]) * HARTREE_KCAL, "kcal/mol", None, "derivado", "energia eletrônica, sem ponto zero")
        if len(d.get("minima", ())) == 2:
            e = [r["energy"] for r in d["minima"]]
            c.add("Separação adiabática", (e[1] - e[0]) * HARTREE_KCAL, "kcal/mol", None, "derivado", f"multiplicidade {m[1]} menos multiplicidade {m[0]}")
        c.warnings.append("O ponto é o mínimo da costura entre as duas superfícies, não um ponto estacionário de nenhuma delas: frequências comuns não se aplicam a ele.")
    if "strain" in d:
        q = d["strain"]
        c.strain = Strain(q["fragments"], np.array(q["complex"]), np.array(q["parts"]), np.array(q["references"]), q["relaxed"])


def read(path, progress):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("schema") != "lqcviw-result-1":
        raise ValueError("esquema de resultado desconhecido")
    z = d["numbers"]
    kind = {"sp": "ponto único", "opt": "otimização", "freq": "frequências", "optfreq": "otimização + frequências", "ts": "estado de transição", "scan": "varredura", "td": "estados excitados", "nmr": "RMN", "react": "reatividade", "nics": "aromaticidade", "inter": "energia de interação", "j": "acoplamento magnético", "irc": "IRC", "neb": "NEB", "optx": "otimização de estado excitado", "mecp": "cruzamento entre estados de spin", "strain": "distorção e interação"}[d["task"]]
    c = Calculation(d.get("title") or "PySCF", kind, charge=d["charge"], multiplicity=d["multiplicity"], method=d["method"], basis=d["basis"],
                    solvation=f"{d['solvation']} {d['solvent']}" if d["solvent"] else None, status=d["status"], line=1)
    c.frames = [Frame(z, f["coords"], energy=f["energy"], label=f"Passo {k + 1}", line=1) for k, f in enumerate(d["frames"])]
    c.sought = {"ts": "sela", "irc": "sela", "neb": "sela" if d.get("refined") else None, "opt": "mínimo", "optfreq": "mínimo", "optx": "mínimo"}.get(d["task"])
    c.convergence = [{"RMS do gradiente": (f["rms_gradient"], 3e-4, f["rms_gradient"] <= 3e-4), "Máximo do gradiente": (f["max_gradient"], 4.5e-4, f["max_gradient"] <= 4.5e-4)}
                     for f in d["frames"]]
    c.scf_cycles = [[(k + 1, e) for k, e in enumerate(s)] for s in d["scf"]]
    if "scan" in d:
        s = d["scan"]
        fr = [Frame(z, x, energy=e, label=f"Ponto {k + 1}: {v:.4f}", line=1) for k, (x, e, v) in enumerate(zip(s["frames"], s["energies"], s["values"]))]
        c.frames = fr
        n = len(s["atoms"])
        lab = {2: "Distância (Å)", 3: "Ângulo (°)", 4: "Diedro (°)"}[n]
        c.path = Path_("scan", fr, np.array(s["values"]), f"{lab} {'–'.join(str(i + 1) for i in s['atoms'])}", np.array(s["energies"]))
    elif "path" in d:
        s = d["path"]
        last, what = len(s["frames"]) - 1, "Ponto" if s["kind"] == "irc" else "Imagem"
        c.frames = [Frame(z, x, energy=e, label="Estado de transição" if k == s["ts"] and s["kind"] == "irc" else
                          {0: "Extremo inicial", last: "Extremo final"}.get(k, "") if s["kind"] == "neb" and k in (0, last) else f"{what} {k + 1}", line=1)
                    for k, (x, e) in enumerate(zip(s["frames"], s["energies"]))]
        c.path = Path_(s["kind"], list(c.frames), np.array(s["x"]), s.get("label") or "Coordenada de reação (u½·bohr)" if s["kind"] == "irc" or s.get("label") else "Distância ao longo do caminho (Å)",
                       np.array(s["energies"]), s["ts"], s["note"])
        if s["note"]:
            c.warnings.append(s["note"])
    elif len(c.frames) > 1:
        c.path = Path_("opt", c.frames, np.arange(1, len(c.frames) + 1.0), "Passo", np.array([f.energy for f in c.frames]))
    if "coords" in d and "scan" not in d:
        label = "Cruzamento" if "crossing" in d else "Geometria final" if "path" not in d else "Estado de transição" if d["task"] == "irc" or d["task"] == "strain" and d["path"]["kind"] == "irc" or d.get("refined") else "Imagem de maior energia"
        c.frames.append(Frame(z, d["coords"], energy=d["energy"], label=label, line=1))
    if "energy" in d:
        c.add("Energia eletrônica", d["energy"], "Eh", 1, note=_energy_note(d))
        if "dipole_au" in d:
            c.add("Vetor dipolo", np.array(d["dipole_au"]), "ua", 1)
            c.add("Momento dipolar", float(np.linalg.norm(d["dipole_au"])) * AU_DEBYE, "D", 1)
        c.add("⟨S²⟩", d.get("s2"), "", 1)
    c.correlation = _correlation(d, c) if "post" in d or "cas" in d else {"j": d["coupling"]} if "coupling" in d else None
    if "coupling" in d:
        q = d["coupling"]
        c.add("J", yamaguchi(q["high"], q["low"], q["s2_high"], q["s2_low"]) * HARTREE_CM, "cm⁻¹", None, "derivado", "Yamaguchi, H = −2J S₁·S₂")
        c.add("E spin alto", q["high"], "Eh", 1, note=f"multiplicidade {q['multiplicity']}")
        c.add("⟨S²⟩ spin alto", q["s2_high"], "", 1)
        c.add("⟨S²⟩ simetria quebrada", q["s2_low"], "", 1)
        c.props.pop("⟨S²⟩", None)
        c.multiplicity = None           # a solução exibida mistura estados de spin
    _surfaces(d, c)
    if "stability" in d:
        q = d["stability"]
        c.add("Estabilidade do SCF", "solução estável" if q["stable"] else "ainda instável", "", 1)
        if q["drop"] < -1e-6:
            c.add("Ganho ao seguir a instabilidade", q["drop"] * HARTREE_KCAL, "kcal/mol", 1)
        if q["opened"]:
            c.warnings.append("A solução de camada fechada era instável. O resultado é a solução de camada aberta com simetria de spin quebrada, de energia menor: há caráter dirradicalar.")
        if not q["stable"]:
            c.warnings.append("A solução SCF continua instável depois de seis tentativas; a energia não é a do estado fundamental deste método.")
    if "hessian" in d:
        h = np.array(d["hessian"])
        c.modes = modes_from_hessian(h, c.frames[-1])
        c.modes.line = 1
        c.add("Hessiana", h, "Eh/bohr²", 1)
        if "dipole_derivatives" in d and c.modes is not None and c.modes.vectors is not None:
            c.modes.ir = ir_intensities(c.modes, np.array(d["dipole_derivatives"]))
            if "polarizability_derivatives" in d:
                c.modes.raman, c.modes.depolarization = raman_activities(c.modes, np.array(d["polarizability_derivatives"]))
        elif "ir" in d and len(d["ir"]) == len(c.modes.freqs):
            c.modes.ir = np.array(d["ir"])
        else:
            c.warnings.append("Este resultado não tem intensidades de IR: só as frequências são exibidas.")
    if "polarizability" in d:
        b = np.array(d["hyperpolarizability"]) if "hyperpolarizability" in d else None
        nlo.describe(c, np.array(d["polarizability"]), b, d.get("dipole_au"), 1)
        if b is not None and d["hyperpolarizability_error"] > max(1.0, 0.02 * np.abs(b).max()):
            c.warnings.append("Os componentes da hiperpolarizabilidade diferem entre permutações dos eixos mais do que o esperado: o resultado tem ruído numérico.")
    if "transitions" in d:
        t = d["transitions"]
        rot = [q["rot"] for q in t]
        c.transitions = Transitions(np.array([q["energy"] for q in t]) * HARTREE_CM, np.array([q["osc"] for q in t]), None if None in rot else np.array(rot), [q["label"] for q in t], 1,
                                    [[tuple(p) for p in q["parts"]] for q in t] if t and "parts" in t[0] else None)
        c.transitions.amps = [[tuple(p) for p in q["amps"]] for q in t] if t and "amps" in t[0] else None
        files = [path.parent / q["nto"] if q.get("nto") else None for q in t]
        c.transitions.nto = [f if f is not None and f.parent == path.parent and f.is_file() else None for f in files]
    if "shieldings" in d:
        rows = []
        for k, m in enumerate(np.array(d["shieldings"])):
            w = np.linalg.eigvalsh((m + m.T) / 2)
            rows.append((k, float(w.mean()), float(w[2] - (w[0] + w[1]) / 2)))
        c.shieldings = Property(rows, "ppm", 1)
    c.references = {int(k): v for k, v in d["references"].items()} if "references" in d else None
    c.nics = [(tuple(r["atoms"]), tuple(r["nics"])) for r in d["rings"]] if "rings" in d else None
    if "interaction" in d:
        e, note = d["interaction"]["energies"], "fragmentos na geometria do complexo"
        c.add("ΔE interação (CP)", (e["ab"] - e["a_ab"] - e["b_ab"]) * HARTREE_KCAL, "kcal/mol", None, "derivado", "com a correção de contrapeso (BSSE); " + note)
        c.add("ΔE interação", (e["ab"] - e["a"] - e["b"]) * HARTREE_KCAL, "kcal/mol", None, "derivado", note)
        c.add("BSSE", (e["a"] - e["a_ab"] + e["b"] - e["b_ab"]) * HARTREE_KCAL, "kcal/mol", None, "derivado")
    if d.get("nocv_error"):
        c.warnings.append("A interação não foi dividida em canais: " + d["nocv_error"] + ".")
    if "nocv" in d:
        n = d["nocv"]
        f = path.parent / Path(n["file"]).name
        c.nocv = Channels([(q["value"], q["energy"], q["spin"], q["flow"]) for q in n["pairs"]], n["orbital"], n["frozen"], d["interaction"]["fragments"], f if f.is_file() else None)
        c.add("ΔE orbital (NOCV)", n["orbital"] * HARTREE_KCAL, "kcal/mol", None, "derivado", "relaxação a partir dos orbitais dos fragmentos ortogonalizados entre si")
        c.add("ΔE eletrostática + Pauli", n["frozen"] * HARTREE_KCAL, "kcal/mol", None, "derivado", "com a dispersão, quando o método a inclui; fragmentos na geometria do complexo")
    if "reactivity" in d:
        r = d["reactivity"]
        q = {k: np.array(v["hirshfeld"]) for k, v in r.items()}
        c.charges["Hirshfeld"] = Property(q["n"], "e", None, "derivado", f"Elétrons integrados: {r['n']['electrons']:.4f}".replace(".", ","))
        c.reactivity = Reactivity(r["menos"]["energy"] - r["n"]["energy"], r["n"]["energy"] - r["mais"]["energy"], np.c_[q["n"] - q["mais"], q["menos"] - q["n"]],
                                  f"Multiplicidades: {r['n']['multiplicity']} (N), {r['mais']['multiplicity']} (N + 1) e {r['menos']['multiplicity']} (N − 1).")
    if d.get("disp") and c.method:
        c.method += {"d3bj": "-D3(BJ)", "d4": "-D4"}.get(d["disp"], "")
    if d.get("error"):
        c.warnings.append(d["program"] + ": " + d["error"])
    mol = path.parent / "orbitais.molden"
    progress(0.4)
    if "energy" in d and mol.is_file():
        from .wfn import read_molden
        try:
            q = read_molden(mol, progress).calculations[0]
            if q.frames and np.abs(q.frames[-1].coords - c.frames[-1].coords).max() < 1e-3:
                c.wavefunction, c.orbitals = q.wavefunction, q.orbitals
                w = q.wavefunction
                if w is not None:
                    c.charges["Mulliken"] = Property(w.mulliken(), "e", None, "derivado")
                    c.charges["Löwdin"] = Property(w.lowdin(), "e", None, "derivado")
                    if c.reactivity is not None:
                        w.ions = tuple(read_molden(path.parent / f"orbitais_{k}.molden", lambda _: None).calculations[0].wavefunction for k in ("mais", "menos"))
        except Exception as exc:
            c.warnings.append(f"orbitais.molden não pôde ser lido: {exc}")
    if not c.frames:
        raise ValueError(d.get("error") or "o cálculo não gerou geometria")
    more = []           # o cálculo principal fica por último: é o que a janela mostra ao abrir
    for m in d.get("minima", []):
        q = Calculation(m["title"], "otimização", [Frame(z, m["coords"], energy=m["energy"], label="Geometria final", line=1)], c.charge, m.get("multiplicity", c.multiplicity), c.method, c.basis, c.solvation, d["status"], line=1)
        q.add("Energia eletrônica", m["energy"], "Eh", 1)
        more.append(q)
    return Document(path, d["program"], d["version"], f"Resultado {d['program']}", [*more, c])
