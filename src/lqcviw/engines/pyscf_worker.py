"""Executor PySCF em processo separado: HF, DFT e pós-HF, otimização, TS e varredura (geomeTRIC), frequências e solvente.

Lê a entrada JSON, grava ``resultado.lqcres`` (JSON) e ``orbitais.molden``. Cada número gravado vem do PySCF.
"""
import json
import sys
from pathlib import Path

import numpy as np

from .correlation import is_multi, is_post
from .response import coarse, hessian, solve


def build(d, coords, ghosts=()):
    """Molécula e método prontos para o SCF. ``ghosts``: átomos sem núcleo nem elétrons, só com as funções de base."""
    from pyscf import dft, gto, scf
    from pyscf.data.elements import ELEMENTS
    mol = gto.M(atom=[("ghost-" + ELEMENTS[z] if i in ghosts else int(z), tuple(p)) for i, (z, p) in enumerate(zip(d["numbers"], coords))], unit="Angstrom", basis=d["basis"], charge=d["charge"],
                spin=d["multiplicity"] - 1, verbose=3, ecp=_ecp(d), max_memory=d["memory_mb"])
    m = "HF" if is_post(d["method"]) else d["method"].upper()
    closed = mol.spin == 0 and not d["options"].get("broken")
    if m == "HF":
        mf = scf.RHF(mol) if closed else scf.UHF(mol)
    else:
        mf = dft.RKS(mol) if closed else dft.UKS(mol)
        mf.xc = d["method"].replace("-", "") if m == "M06-2X" else d["method"]
        mf.grids.level = d["options"].get("grid", 4)
    if d["options"].get("ri", True) and m != "HF":
        mf = mf.density_fit()
    if d["options"].get("disp"):
        mf.disp = d["options"]["disp"]
    if d["solvent"]:
        if d["options"].get("solvation") == "SMD":
            mf = mf.SMD()
            mf.with_solvent.solvent = d["solvent"]
        else:
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = d["eps"]
    mf.conv_tol = 1e-9
    mf.max_cycle = 150
    return mf


def _ecp(d):
    return d["basis"] if max(d["numbers"]) > 36 and d["basis"].lower().startswith("def2") else {}


def scf_run(mf, cycles):
    log = []
    mf.callback = lambda env: log.append(float(env["e_tot"]))
    mf.kernel()
    cycles.append(log)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError("o SCF não convergiu")
    return mf


def constraint_text(d, scan_value=None):
    freeze, sets = [], []
    if d["frozen"]:
        freeze.append("xyz " + ",".join(str(i + 1) for i in d["frozen"]))
    cons = [tuple(c) for c in d["constraints"]]
    if scan_value is not None:
        cons = [(d["scan"][0], scan_value)] + [c for c in cons if list(c[0]) != list(d["scan"][0])]
    for ids, v in cons:
        sets.append(f"{('distance', 'angle', 'dihedral')[len(ids) - 2]} {' '.join(str(i + 1) for i in ids)} {v}")
    return ("$freeze\n" + "\n".join(freeze) + "\n" if freeze else "") + ("$set\n" + "\n".join(sets) + "\n" if sets else "")


def optimise(d, coords, out, ts=False, scan_value=None, record=True):
    from pyscf.geomopt.geometric_solver import kernel
    mf = build(d, coords)
    if is_post(d["method"]):
        from .correlated import gradient_method
        mf = gradient_method(d, mf)
    from pyscf.data.nist import BOHR
    last = {}

    def callback(env):
        e, g = float(env["energy"]), np.asarray(env["gradients"])
        x = np.asarray(env["coords"]).reshape(-1, 3) * BOHR
        last.update(e=e, x=x)
        rms = float(np.sqrt((g ** 2).mean()))
        if record:
            out["frames"].append({"coords": x.tolist(), "energy": e, "rms_gradient": rms, "max_gradient": float(np.abs(g).max())})
        print(f"@passo {e:.10f} {rms:.3e}", flush=True)
    kw = {"maxsteps": 200, "callback": callback}
    txt = constraint_text(d, scan_value)
    if txt:
        Path("restricoes.txt").write_text(txt, encoding="utf-8")
        kw["constraints"] = "restricoes.txt"
    if ts:
        kw.update(transition=True, hessian=True if d["options"].get("hessian", True) else None)
    conv, mol = kernel(mf, **kw)
    return conv, mol.atom_coords(unit="Angstrom")


def field_derivatives(d, x, mf, raman=False, step=0.005):
    """(∂μ/∂R, ∂α/∂R ou None) em ua por diferenças centrais do dipolo e da polarizabilidade analíticos: 6N SCF que partem da densidade
    convergida. ``step`` em Å."""
    from .polar import polarizability
    from pyscf.data.nist import BOHR
    dm, n = mf.make_rdm1(), 3 * len(x)
    out, polar = np.empty((n, 3)), np.empty((n, 3, 3))
    for k in range(n):
        mu, al = [], []
        for s in (1, -1):
            y = x.copy()
            y.ravel()[k] += s * step
            q = build(d, y)
            q.conv_tol = 1e-10
            q.kernel(dm0=dm)
            if not q.converged:
                raise RuntimeError("o SCF não convergiu no cálculo das intensidades")
            mu.append(q.dip_moment(unit="AU", verbose=0))
            if raman:
                al.append(polarizability(q))
        if raman:
            polar[k] = (al[0] - al[1]) / (2 * step / BOHR)
        out[k] = (mu[0] - mu[1]) / (2 * step / BOHR)
        print(f"Derivada do dipolo{' e da polarizabilidade' if raman else ''} {k + 1} de {n}", flush=True)
    return out.tolist(), polar.tolist() if raman else None


def excited(d, mf, out):
    """TD-DFT ou TDA: energias (Eh), forças do oscilador, forças rotatórias (10⁻⁴⁰ cgs) e excitações dominantes."""
    o = d["options"]
    rows, small = [], coarse(mf)
    closed = d["multiplicity"] == 1
    for singlet in (True, False) if closed and o.get("triplets") else (True,):
        td = small.TDA() if o.get("tda") else small.TDHF() if d["method"].upper() == "HF" else small.TDDFT()
        td.nstates = int(o.get("nstates", 10))
        td.max_cycle = 100
        if closed:
            td.singlet = singlet
        print(f"Resolvendo {td.nstates} estados {'singleto' if singlet else 'tripleto'}" if closed else f"Resolvendo {td.nstates} estados", flush=True)
        solve(td)
        if not np.all(td.converged):
            raise RuntimeError(f"{int((~np.asarray(td.converged)).sum())} estados excitados não convergiram")
        n = len(td.e)
        f = np.asarray(td.oscillator_strength()) if singlet else np.zeros(n)
        try:
            # R = Im(⟨0|μ|n⟩·⟨n|m|0⟩) = ½⟨0|∇|n⟩·⟨0|r×∇|n⟩/ω, na forma de velocidade, que não depende da origem.
            # O PySCF devolve ⟨0|∇|n⟩ e −⟨0|r×∇|n⟩.
            v, m = np.asarray(td.transition_velocity_dipole()), np.asarray(td.transition_magnetic_dipole())
            rot = -ROTATORY * np.einsum("sx,sx->s", v, m) / td.e if singlet else np.zeros(n)
        except NotImplementedError:         # pseudopotenciais
            rot = None
        for k in range(n):
            rows.append({"energy": float(td.e[k]), "osc": float(f[k]), "rot": None if rot is None else float(rot[k]),
                         "label": ("S" if singlet else "T") + f"{k + 1}: " + leading(td.xy[k], mf) if closed else leading(td.xy[k], mf), "parts": weights(td.xy[k], mf), "amps": weights(td.xy[k], mf, 0.0, True)})
        if o.get("nto", True):          # por último: o get_nto do PySCF renormaliza as amplitudes no próprio objeto
            for r, name in zip(rows[-n:], natural_transitions(td, mf, "S" if closed and singlet else "T" if closed else "")):
                r["nto"] = name
    rows.sort(key=lambda r: r["energy"])
    out["transitions"] = rows


def natural_transitions(td, mf, prefix, least=0.02):
    """Orbitais naturais de transição (Martin, J. Chem. Phys. 118, 4775, 2003), um Molden por estado: buraco e partícula de cada par, com o peso como ocupação."""
    from pyscf.tools import molden
    out = []
    for k in range(len(td.e)):
        w, c = td.get_nto(k + 1, verbose=0)
        spins = ((w, c, mf.mo_occ),) if np.ndim(mf.mo_occ) == 1 else tuple(zip(w, c, mf.mo_occ))
        name = f"nto_{prefix}{k + 1}.molden"
        total = sum(float(np.sum(q[0])) for q in spins)
        with open(name, "w", encoding="utf-8") as f:
            molden.header(mf.mol, f)
            head = False
            for s, (v, m, occ) in enumerate(spins):
                n = int(np.sum(np.asarray(occ) > 0))
                keep = [i for i in range(min(len(v), n, m.shape[1] - n)) if v[i] / total > least or i == 0 and len(spins) == 2]        # os dois spins sempre aparecem: o arquivo não fica ambíguo
                cols = [j for i in keep for j in (i, n + i)]        # buraco, partícula
                if cols:
                    if s and not head:
                        f.write("[MO]\n")                          # o PySCF só abre a seção junto com os orbitais α
                    head = True
                    molden.orbital_coeff(mf.mol, f, m[:, cols], spin=("Alpha", "Beta")[s], symm=[t for i in range(len(keep)) for t in ("buraco", "particula")],
                                         ene=np.repeat([float(td.e[k])], len(cols)), occ=np.repeat([v[i] / total for i in keep], 2))
        out.append(name)
    return out


ROTATORY = 471.4436078822227 / 2        # ua → 10⁻⁴⁰ erg·esu·cm/G; o ½ vem de m = −½ L


def weights(xy, mf, least=0.01, signed=False):
    """[(spin, ocupado, virtual, peso)] a partir de 0, do maior para o menor. ``signed``: X + Y no lugar do peso, que dá o dipolo de transição."""
    spin = isinstance(xy[0], (tuple, list)) or np.ndim(xy[0]) == 3
    out = []
    for s in range(2 if spin else 1):
        x, y = (np.asarray(t[s] if isinstance(t, (tuple, list)) or spin and np.ndim(t) == 3 else t) for t in xy)
        occ = np.asarray(mf.mo_occ[s] if spin else mf.mo_occ)
        o, v = np.flatnonzero(occ > 0), np.flatnonzero(occ == 0)
        w = (x ** 2 - (y ** 2 if y.shape == x.shape else 0)) * (1 if spin else 2)
        if signed:
            z = (x + y if y.shape == x.shape else x) * (1 if spin else 2 ** 0.5)
            out += [(s, int(o[i]), int(v[a]), round(float(z[i, a]), 6)) for i, a in np.argwhere(np.abs(z) > 2e-3)]
            continue
        out += [(s, int(o[i]), int(v[a]), float(w[i, a])) for i, a in np.argwhere(w > least)]
    return sorted(out, key=lambda q: -q[3])


def leading(xy, mf):
    """Excitações com mais de 10%, com orbitais numerados a partir de 1."""
    w = weights(xy, mf, 0.1)
    t = ["αβ"[s] if isinstance(xy[0], (tuple, list)) or np.ndim(xy[0]) == 3 else "" for s, *_ in w]
    return ", ".join(f"{i + 1}{k}→{a + 1}{k} ({100 * p:.0f}%)" for k, (_, i, a, p) in list(zip(t, w))[:4])


def reactivity(d, x, mf, out):
    """Energias e cargas de Hirshfeld com um elétron a mais e a menos, na geometria do sistema com N elétrons."""
    from pyscf.tools import molden

    from ..io.wfn import read_molden
    from ..science.hirshfeld import charges
    rows = {}
    for name, dq in (("n", 0), ("mais", -1), ("menos", 1)):
        best = mf if not dq else None
        for m in () if not dq else (2,) if d["multiplicity"] == 1 else (d["multiplicity"] - 1, d["multiplicity"] + 1):
            if sum(d["numbers"]) - d["charge"] - dq < m - 1:
                continue
            print(f"Sistema com carga {d['charge'] + dq} e multiplicidade {m}…", flush=True)
            q = scf_run(build({**d, "charge": d["charge"] + dq, "multiplicity": m}, x), out["scf"])
            if best is None or q.e_tot < best.e_tot:
                best = q
        if best is None:
            raise RuntimeError("não há elétrons suficientes para a espécie oxidada")
        f = "orbitais.molden" if not dq else f"orbitais_{name}.molden"
        molden.from_scf(best, f)
        print("Cargas de Hirshfeld…", flush=True)
        q, _, total = charges(read_molden(Path(f), lambda _: None).calculations[0].wavefunction)
        rows[name] = {"energy": float(best.e_tot), "charge": d["charge"] + dq, "multiplicity": best.mol.spin + 1, "hirshfeld": q.tolist(), "electrons": total}
    out["reactivity"] = rows


def interaction(d, x, mf, out):
    """Energia de interação entre dois fragmentos com a correção de contrapeso de Boys e Bernardi (Mol. Phys. 19, 553, 1970)."""
    o = d["options"]
    parts = [sorted(int(i) for i in f) for f in o["fragments"]]
    charge, mult = o["fragment_charges"], o["fragment_multiplicities"]
    e, alone = {"ab": out["energy"]}, []
    for k, (ids, q, m) in enumerate(zip(parts, charge, mult)):
        name = "ab"[k]
        rest = set(range(len(x))) - set(ids)
        f = {**d, "charge": q, "multiplicity": m}
        print(f"Fragmento {k + 1} com a base do complexo…", flush=True)
        e[name + "_ab"] = energy(f, x, out, rest)
        print(f"Fragmento {k + 1} sozinho…", flush=True)
        e[name] = energy({**f, "numbers": [d["numbers"][i] for i in ids]}, x[ids], out, keep=alone)
    out["interaction"] = {"fragments": parts, "energies": e}
    if len(alone) == 2 and not d["solvent"]:
        from .nocv import analyse
        print("Canais da interação (NOCV)…", flush=True)
        try:
            out["nocv"] = analyse(mf, parts, alone)
        except ValueError as exc:
            out["nocv_error"] = str(exc)


def energy(d, x, out, ghosts=(), keep=None):
    """Energia total (Eh) no nível pedido, HF, DFT ou pós-HF. ``keep`` recebe o SCF convergido, quando o nível é HF ou DFT."""
    if is_post(d["method"]):
        from .correlated import energy as post
        return post(d, x, scf_run, build, out["scf"], ghosts)[1]["total"]
    mf = scf_run(build(d, x, ghosts), out["scf"])
    if keep is not None:
        keep.append(mf)
    return float(mf.e_tot)


def header(d):
    ri = bool(d["options"].get("ri", True)) and d["method"].upper() != "HF" and not is_post(d["method"]) and not is_multi(d["method"]) and d["engine"] == "pyscf" and d["task"] not in ("nmr", "nics", "optx")
    return {"schema": "lqcviw-result-1", "program": "PySCF", "version": "", "task": d["task"], "method": d["method"], "basis": d["basis"],
            "solvent": d["solvent"], "solvation": (d["options"].get("solvation") or ("IEF-PCM" if d["engine"] == "pyscf" else "ALPB")) if d["solvent"] else "",
            "charge": d["charge"], "multiplicity": d["multiplicity"], "density_fit": ri, "disp": d["options"].get("disp") or "", "numbers": d["numbers"], "title": d["title"], "frames": [], "scf": [], "status": "incompleto"}


def finish(out, work):
    """Executa ``work``, registra o erro se houver e grava o resultado de uma vez só."""
    try:
        work()
        out["status"], code = "concluído", 0
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["status"] = "falhou"
        print("@erro " + str(exc).replace("\n", " "), flush=True)
        code = 1
    tmp = Path("resultado.lqcres.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace("resultado.lqcres")
    return code


def main(name):
    d = json.loads(Path(name).read_text(encoding="utf-8"))
    import pyscf
    from pyscf import lib
    lib.num_threads(d["cores"])
    out = header(d)
    out["version"] = pyscf.__version__
    if d["task"] in ("nmr", "nics"):
        d["options"]["ri"] = False          # a resposta magnética usa as integrais completas
    return finish(out, lambda: run(d, out))


def run(d, out):
    from pyscf import scf
    from pyscf.tools import molden
    x = np.array(d["coords"], float)
    task = d["task"]
    if task in ("opt", "optfreq", "ts"):
        out["converged"], x = optimise(d, x, out, task == "ts")
        if not out["converged"]:
            raise RuntimeError("a otimização não convergiu no limite de passos")
    if task == "scan":
        ids, a, b, n = d["scan"]
        out["scan"] = {"atoms": ids, "values": [], "energies": [], "frames": []}
        for v in np.linspace(a, b, int(n)):
            conv, x = optimise(d, x, out, False, float(v), False)
            if not conv:
                raise RuntimeError(f"a otimização restrita em {v:.4f} não convergiu")
            out["scan"]["values"].append(float(v))
            out["scan"]["energies"].append(energy(d, x, out))
            out["scan"]["frames"].append(x.tolist())
    if task == "j":
        from .correlated import coupling
        mf = coupling(d, x, scf_run, build, out)
    elif is_multi(d["method"]):
        from .correlated import casscf
        mf, e = casscf(d, x, scf_run, build, out)
        print(f"@passo {e:.10f} -", flush=True)
        out.update(coords=x.tolist(), energy=e, dipole_au=scf.hf.dip_moment(mf.mol, mf.make_rdm1(), unit="AU", verbose=0).tolist())
        molden.from_mcscf(mf, "orbitais.molden")
        return
    elif is_post(d["method"]):
        from .correlated import energy as post
        mf, out["post"] = post(d, x, scf_run, build, out["scf"])
    else:
        mf = scf_run(build(d, x), out["scf"])
        if d["options"].get("stable") and task == "sp":
            from .correlated import stable
            mf = stable(mf, out)
    e = out["post"]["total"] if "post" in out else float(mf.e_tot)
    print(f"@passo {e:.10f} -", flush=True)
    out.update(coords=x.tolist(), energy=e, dipole_au=mf.dip_moment(unit="AU", verbose=0).tolist())
    if np.ndim(mf.mo_occ) == 2:
        out["s2"] = float(mf.spin_square()[0])
    if task != "j":
        molden.from_scf(mf, "orbitais.molden")
    if task == "td":
        excited(d, mf, out)
    if task == "nmr":
        from .giao import shieldings
        print("Blindagens GIAO…", flush=True)
        out["shieldings"] = np.asarray(shieldings(mf)).tolist()
        if d["options"].get("tms"):
            print("TMS no mesmo nível…", flush=True)
            from .giao import TMS
            q = {**d, "numbers": TMS[0], "charge": 0, "frozen": [], "constraints": []}
            _, y = optimise(q, np.array(TMS[1]), out, record=False)
            t = np.asarray(shieldings(scf_run(build(q, y), out["scf"])))
            iso = np.trace(t, axis1=1, axis2=2) / 3
            z = np.array(TMS[0])
            out["references"] = {str(k): float(iso[z == k].mean()) for k in (1, 6, 14)}
    if task == "nics":
        from .giao import shieldings
        from ..core.bonding import perceive
        from ..core.model import Frame
        from ..science import aromaticity
        fr = Frame(d["numbers"], x)
        rs = aromaticity.rings(fr, perceive(fr))
        if not rs:
            raise RuntimeError("a estrutura não tem anéis de até 8 átomos")
        print(f"Blindagem no centro de {len(rs)} anéis…", flush=True)
        t = np.asarray(shieldings(mf, aromaticity.probes(rs)))
        n = len(x)
        out["shieldings"] = t[:n].tolist()
        out["rings"] = [{"atoms": list(r.atoms), "nics": list(v)} for r, v in zip(rs, aromaticity.nics(t[n:], np.array([r.normal for r in rs])))]
    if task == "react":
        reactivity(d, x, mf, out)
    if task == "inter":
        interaction(d, x, mf, out)
    if d["options"].get("nlo"):
        from .polar import hyperpolarizability, polarizability
        print("Polarizabilidade…", flush=True)
        out["polarizability"] = polarizability(mf).tolist()
        b, err = hyperpolarizability(lambda: build(d, x), mf.make_rdm1())
        out["hyperpolarizability"], out["hyperpolarizability_error"] = b.tolist(), err
    if task in ("freq", "optfreq", "ts"):
        print("Hessiana analítica…", flush=True)
        h = hessian(mf)
        n = len(d["numbers"])
        out["hessian"] = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n).tolist()
        raman = bool(d["options"].get("raman"))
        if raman:
            from .polar import polarizability
            out["polarizability"] = polarizability(mf).tolist()
        if d["options"].get("ir", True) or raman:
            out["dipole_derivatives"], polar = field_derivatives(d, x, mf, raman)
            if raman:
                out["polarizability_derivatives"] = polar


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
