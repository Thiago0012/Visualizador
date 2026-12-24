"""Métodos pós-Hartree–Fock do executor PySCF: MP2, CCSD, CCSD(T), extrapolação de base, CASSCF e NEVPT2.

Extrapolação: E_HF(X) = E_∞ + A·exp(−α√X) e E_corr(X) = E_∞ + B·X^(−β), com os expoentes de Neese e Valeev, JCTC 7, 33 (2011).
Diagnóstico T1: Lee e Taylor, Int. J. Quantum Chem. 36, 199 (1989). AVAS: Sayfutyarova et al., JCTC 13, 4063 (2017).
"""
import re

import numpy as np

from .correlation import ALPHA_BETA, CORES, larger_basis


def hf_like(d):
    return {**d, "method": "HF"}


def frozen_core(mol, ghosts=()):
    """Orbitais de caroço congelados: camada de gás nobre anterior, menos o que o pseudopotencial já removeu."""
    n = 0
    for i in range(mol.natm):
        z = mol.atom_charge(i)
        if i in ghosts or not z:
            continue
        full = z + mol.atom_nelec_core(i)
        n += max(0, next(c for limit, c in CORES if full <= limit) - mol.atom_nelec_core(i)) // 2
    return n


def correlated(d, mf, ghosts=(), quiet=False):
    """{hf, mp2, ccsd, triples, t1, d1, noon, core, total} em Eh, para MP2, CCSD ou CCSD(T)."""
    from pyscf import cc, mp
    m = d["method"].upper()
    core = frozen_core(mf.mol, ghosts) if d["options"].get("core", True) else 0
    occ = min(mf.mol.nelec)
    if core > occ:
        core = occ
    r = {"hf": float(mf.e_tot), "core": core}
    if mf.mol.nelectron < 2 or max(mf.mol.nelec) <= core:
        r.update(mp2=0.0, total=r["hf"])
        if m != "MP2":
            r.update(ccsd=0.0, triples=0.0)
        return r
    frozen = core or None
    if not quiet:
        print("MP2…", flush=True)
    pt = mp.MP2(mf, frozen=frozen)
    pt.kernel()
    r["mp2"] = float(pt.e_corr)
    r["total"] = r["hf"] + r["mp2"]
    if m == "MP2":
        if not ghosts and not quiet:
            r["noon"] = natural(mf, pt.make_rdm1())
        return r
    if not quiet:
        print("CCSD…", flush=True)
    c = cc.CCSD(mf, frozen=frozen)
    c.conv_tol, c.max_cycle = 1e-8, 200
    e = c.ao2mo()
    c.kernel(eris=e)
    if not c.converged:
        c.level_shift, c.iterative_damping = 0.2, 0.7
        c.kernel(eris=e)
        if not c.converged:
            raise RuntimeError("as equações do CCSD não convergiram")
    r["ccsd"] = float(c.e_corr)
    t1 = c.t1 if isinstance(c.t1, (tuple, list)) else (c.t1, c.t1)
    n = sum(t.shape[0] for t in t1)         # elétrons correlacionados
    r["t1"] = float(np.sqrt(sum((np.asarray(t) ** 2).sum() for t in t1) / max(1, n)))
    if not isinstance(c.t1, (tuple, list)):
        r["d1"] = float(c.get_d1_diagnostic())
        r["t1"] = float(c.get_t1_diagnostic())
    r["total"] = r["hf"] + r["ccsd"]
    if m == "CCSD(T)":
        if not quiet:
            print("Triplas perturbativas (T)…", flush=True)
        r["triples"] = float(c.ccsd_t(eris=e))
        r["total"] += r["triples"]
    elif not ghosts and not quiet:
        r["noon"] = natural(mf, c.make_rdm1())
    return r


def natural(mf, dm):
    """Ocupações dos orbitais naturais espaciais, em ordem decrescente. ``dm``: matriz de densidade na base dos orbitais moleculares."""
    if isinstance(dm, (tuple, list)) or np.ndim(dm) == 3:
        s = mf.get_ovlp()
        a = sum(c @ q @ c.T for c, q in zip(mf.mo_coeff, dm))
        v, u = np.linalg.eigh(s)
        h = (u * np.sqrt(np.maximum(v, 0))) @ u.T
        n = np.linalg.eigvalsh(h @ a @ h)
    else:
        n = np.linalg.eigvalsh(dm)
    return [float(v) for v in n[::-1]]


def energy(d, x, scf_run, build, cycles, ghosts=()):
    """Energia total no nível pedido, com extrapolação se houver. Devolve (mf da menor base, registro)."""
    mf = scf_run(build(hf_like(d), x, ghosts), cycles)
    r = correlated(d, mf, ghosts)
    way = d["options"].get("cbs")
    if way:
        big = larger_basis(d["basis"])
        q = {**hf_like(d), "basis": big}
        print(f"Repetindo com a base {big}…", flush=True)
        mg = scf_run(build(q, x, ghosts), cycles)
        g = correlated({**d, "basis": big, "method": "MP2" if way == "delta" else d["method"]}, mg, ghosts, quiet=True)
        r["cbs"] = combine(r, g, d["basis"], way)
        r["cbs"]["basis"] = big
        r["total"] = r["cbs"]["total"]
    return mf, r


def combine(small, big, basis, way):
    """Limite de base completa por dois pontos. ``way``: "same" extrapola o método inteiro; "delta" extrapola o MP2 e soma o que falta na base menor."""
    key = re.sub(r"\(.*\)", "", basis.lower()).replace(" ", "")
    n, a, b = ALPHA_BETA[key]
    p, q = np.exp(-a * np.sqrt(n)), np.exp(-a * np.sqrt(n + 1))
    hf = (small["hf"] * q - big["hf"] * p) / (q - p)
    corr = lambda r: r["ccsd"] + r.get("triples", 0) if "ccsd" in r else r["mp2"]
    u, v = (small["mp2"], big["mp2"]) if way == "delta" else (corr(small), corr(big))
    e = (n ** b * u - (n + 1) ** b * v) / (n ** b - (n + 1) ** b)
    more = corr(small) - small["mp2"] if way == "delta" else 0.0
    return {"hf": float(hf), "corr": float(e), "delta": float(more), "total": float(hf + e + more), "way": way, "hf_big": big["hf"], "corr_big": float(v)}


def active_space(mc_mol, mf, o):
    """(elétrons, orbitais, coeficientes) do espaço ativo pedido em ``o``."""
    from pyscf.mcscf import avas
    if o.get("avas"):
        labels = [re.sub(r"^\d+\s*", lambda m: f"{int(m[0]) - 1} ", t.strip()) for t in o["avas"].split(",") if t.strip()]        # o PySCF numera de 0
        n, e, c = avas.avas(mf, labels, threshold=0.2, with_iao=False)[:3]
        return int(round(e if np.ndim(e) == 0 else sum(e))), int(n), c
    return int(o["electrons"]), int(o["orbitals"]), None


def casscf(d, x, scf_run, build, out):
    """CASSCF, com média de estados e NEVPT2 opcionais. Preenche ``out['cas']`` e devolve o objeto convergido."""
    from pyscf import mcscf, mrpt, scf
    o = d["options"]
    mf = scf_run(build(hf_like(d), x), out["scf"])
    ref = mf
    if mf.mol.spin:             # orbitais iguais para α e β: ponto de partida restrito de camada aberta
        ref = scf.ROHF(mf.mol).run(conv_tol=1e-9, max_cycle=200)
        if not ref.converged:
            ref = ref.newton().run()
    ne, no, c = active_space(mf.mol, ref, o)
    if ne > 2 * no or ne < 1 or (ne - mf.mol.spin) % 2 or ne < mf.mol.spin or mf.mol.nelectron - ne < 0:
        raise RuntimeError(f"espaço ativo impossível: {ne} elétrons em {no} orbitais, com {mf.mol.spin} elétrons desemparelhados")
    if no > 14:
        raise RuntimeError(f"o espaço ativo tem {no} orbitais; o limite aqui é 14")
    print(f"CASSCF({ne},{no})…", flush=True)
    mc = mcscf.CASSCF(ref, no, ne)
    mc.fix_spin_(ss=mf.mol.spin / 2 * (mf.mol.spin / 2 + 1))
    mc.max_cycle_macro, mc.conv_tol = 200, 1e-8
    pick = o.get("active") or []
    if c is None and pick:
        if len(pick) != no:
            raise RuntimeError(f"a lista tem {len(pick)} orbitais, mas o espaço ativo pede {no}")
        c = mc.sort_mo(pick)
    roots = int(o.get("roots", 1))
    if roots > 1:
        mc = mc.state_average_([1 / roots] * roots)
    mc.natorb = True
    mc.kernel(c if c is not None else ref.mo_coeff)
    if not mc.converged:
        raise RuntimeError("o CASSCF não convergiu; troque o espaço ativo ou a lista de orbitais")
    energies = [float(e) for e in np.atleast_1d(mc.e_states if roots > 1 else mc.e_tot)]
    states = []
    for k in range(len(energies)):
        states.append({"energy": energies[k], "configurations": configurations(mc, mc.ci[k] if roots > 1 else mc.ci)})
    if o.get("nevpt2"):
        print("NEVPT2…", flush=True)
        if roots > 1:           # correção estado a estado, com os orbitais médios
            q = mcscf.CASCI(ref, no, ne)
            q.fix_spin_(ss=mf.mol.spin / 2 * (mf.mol.spin / 2 + 1))
            q.fcisolver.nroots = roots
            q.kernel(mc.mo_coeff)
            for k, s in enumerate(states):
                s["nevpt2"] = float(q.e_tot[k] + mrpt.NEVPT(q, root=k).kernel())
        else:
            states[0]["nevpt2"] = energies[0] + float(mrpt.NEVPT(mc).kernel())
    n = mc.ncore
    occ = [float(v) for v in mc.mo_occ[n:n + no]]
    out["cas"] = {"electrons": ne, "orbitals": no, "first": n, "occupations": occ, "states": states, "hf": float(mf.e_tot)}
    return mc, states[0].get("nevpt2", energies[0])


def configurations(mc, ci, least=0.05):
    """[(ocupação ativa, peso)] das configurações com mais de 5%. 2, u, d e 0: par, α, β e vazio."""
    from pyscf import fci
    a, b = mc.nelecas
    sa, sb = fci.cistring.make_strings(range(mc.ncas), a), fci.cistring.make_strings(range(mc.ncas), b)
    q = np.asarray(ci).reshape(len(sa), len(sb)) ** 2
    out = []
    for i, j in np.argwhere(q > least):
        u, v = int(sa[i]), int(sb[j])
        out.append(["".join("2" if u >> k & 1 and v >> k & 1 else "u" if u >> k & 1 else "d" if v >> k & 1 else "0" for k in range(mc.ncas)), float(q[i, j])])
    return sorted(out, key=lambda t: -t[1])


def stable(mf, out):
    """Segue as instabilidades até uma solução SCF estável, também de camada fechada para aberta; registra o resultado em ``out['stability']``."""
    start, opened = float(mf.e_tot), False
    if np.ndim(mf.mo_occ) == 1:
        mf, ok = follow(mf)
        r = mf.stability(internal=False, external=True, return_status=True)
        if not r[3]:
            print("A solução restrita é instável: abrindo a camada…", flush=True)
            q = mf.to_uks() if hasattr(mf, "xc") else mf.to_uhf()
            q.mo_coeff = q.mo_occ = None
            q = settle(q, np.array([c[:, mf.mo_occ > 0] @ c[:, mf.mo_occ > 0].T for c in r[1]]))
            q, ok = follow(q)
            if q.e_tot < mf.e_tot - 1e-6:
                mf, opened = q, True
    else:
        mf, ok = follow(mf)
    out["stability"] = {"stable": ok, "drop": float(mf.e_tot) - start, "opened": opened}
    return mf


def settle(mf, dm):
    mf.kernel(dm0=dm)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError("o SCF não convergiu ao seguir a instabilidade")
    return mf


def follow(mf):
    for _ in range(6):
        r = mf.stability(internal=True, external=False, return_status=True)
        if r[2]:
            return mf, True
        print("Solução SCF instável: seguindo a direção de menor energia…", flush=True)
        mf = settle(mf, mf.make_rdm1(r[0], mf.mo_occ))
    return mf, False


def gradient_method(d, mf):
    """Método com gradiente analítico para a otimização: MP2 ou CCSD."""
    from pyscf import cc, mp
    core = min(frozen_core(mf.mol), min(mf.mol.nelec)) if d["options"].get("core", True) else 0
    m = (mp.MP2 if d["method"].upper() == "MP2" else cc.CCSD)(mf, frozen=core or None)
    if d["method"].upper() != "MP2":
        m.conv_tol, m.max_cycle = 1e-8, 200
    return m


def coupling(d, x, scf_run, build, out):
    """Constante de acoplamento magnético J (H = −2J S₁·S₂) por quebra de simetria, na fórmula de Yamaguchi (Chem. Lett. 1986, 625)."""
    from pyscf.tools import molden
    ids = sorted(d["options"]["fragments"][0])
    print("Estado de spin alto…", flush=True)
    hs = scf_run(build(d, x), out["scf"])
    dm, s, mol = np.asarray(hs.make_rdm1()), hs.get_ovlp(), hs.mol
    sl = mol.aoslice_by_atom()
    where = np.concatenate([np.arange(sl[i][2], sl[i][3]) for i in ids])
    pop = float(np.einsum("ij,ji->i", dm[0] - dm[1], s)[where].sum())
    n = int(round(pop))
    if n < 1 or mol.spin - 2 * n < 0:
        raise RuntimeError(f"o fragmento 1 tem {pop:.2f} elétrons desemparelhados no spin alto: não há como inverter o spin dele. Confira os átomos do fragmento 1 e a multiplicidade")
    print(f"Quebra de simetria: invertendo {n} elétron(s) no fragmento 1…", flush=True)
    low = build({**d, "multiplicity": mol.spin - 2 * n + 1, "options": {**d["options"], "broken": True}}, x)
    g = dm.copy()
    ix = np.ix_(where, where)
    g[0][ix], g[1][ix] = dm[1][ix], dm[0][ix]
    low.kernel(dm0=g)
    if not low.converged:
        low = low.newton()
        low.kernel(dm0=g)
        if not low.converged:
            raise RuntimeError("o estado de simetria quebrada não convergiu")
    a, b = float(hs.spin_square()[0]), float(low.spin_square()[0])
    if a - b < 0.1:
        raise RuntimeError("a solução de simetria quebrada voltou ao estado de spin alto")
    sp = np.einsum("nij,ji->ni", np.asarray(low.make_rdm1()), s)
    atoms = [[float((sp[0] - sp[1])[sl[i][2]:sl[i][3]].sum()) for i in range(mol.natm)]]
    molden.from_scf(low, "orbitais.molden")
    out["coupling"] = {"high": float(hs.e_tot), "low": float(low.e_tot), "s2_high": a, "s2_low": b, "multiplicity": mol.spin + 1, "low_ms": low.mol.spin / 2, "spins": atoms[0], "fragment": ids}
    return low
