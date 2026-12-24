"""Canais da interação entre dois fragmentos: orbitais naturais para a valência química (ETS-NOCV).

Mitoraj, Michalak e Ziegler, J. Chem. Theory Comput. 5, 962 (2009). O ponto de partida são os orbitais ocupados dos dois fragmentos isolados,
ortogonalizados entre si (P₀). ΔP = P − P₀ é diagonalizada em pares ±ν: cada par leva |ν| elétrons de um orbital para outro. A energia de cada par usa a
matriz de Fock no ponto médio entre P₀ e P, e a soma dos pares reproduz E[P] − E[P₀] a menos de termos de ordem superior.
"""
import numpy as np

LEAST = 0.005           # |ν| dos pares gravados, em elétrons


def analyse(mf, parts, fragments):
    """``parts``: átomos de cada fragmento; ``fragments``: SCF de cada um sem a base do outro. Em cada par, ``flow`` é o que o
    primeiro fragmento ganha, em elétrons, pela partição de Löwdin. Devolve o dicionário do resultado e grava nocv.molden."""
    mol, S = mf.mol, mf.get_ovlp()
    ao = mol.aoslice_by_atom()[:, 2:]
    where = [np.concatenate([np.arange(*ao[i]) for i in ids]) for ids in parts]
    occupied = lambda m: [m.mo_coeff[:, m.mo_occ > 0]] * 2 if np.ndim(m.mo_occ) == 1 else [m.mo_coeff[s][:, m.mo_occ[s] > 0] for s in (0, 1)]
    whole, (fa, fb) = occupied(mf), [occupied(f) for f in fragments]
    count = [c.shape[1] for c in whole]
    if [fa[s].shape[1] + fb[s].shape[1] for s in (0, 1)] != count:
        fb = fb[::-1]                       # dois radicais que se emparelham: os spins do segundo ficam opostos aos do primeiro
        if [fa[s].shape[1] + fb[s].shape[1] for s in (0, 1)] != count:
            raise ValueError("os spins dos fragmentos não se combinam no do complexo")
    P, P0 = [], []
    for s in (0, 1):
        c = np.zeros((mol.nao, count[s]))
        n = fa[s].shape[1]
        c[where[0], :n], c[where[1], n:] = fa[s], fb[s]
        w, v = np.linalg.eigh(c.T @ S @ c)
        if w.min() < 1e-7:
            raise ValueError("os orbitais dos fragmentos são linearmente dependentes")
        c = c @ (v / np.sqrt(w)) @ v.T
        P0.append(c @ c.T)
        P.append(whole[s] @ whole[s].T)
    closed = np.ndim(mf.mo_occ) == 1
    if closed and np.abs(P0[0] - P0[1]).max() > 1e-8:           # fragmentos radicais: α e β partem de densidades diferentes
        mf, closed = mf.to_uks() if hasattr(mf, "xc") else mf.to_uhf(), False
    pack = (lambda q: 2 * q[0]) if closed else np.array
    e0, e1 = float(mf.energy_tot(dm=pack(P0))), float(mf.energy_tot(dm=pack(P)))
    mid = pack([(a + b) / 2 for a, b in zip(P, P0)])
    F = np.asarray(mf.get_hcore() + mf.get_veff(dm=mid))
    w, v = np.linalg.eigh(S)
    half, back = (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T
    pairs, columns = [], []
    for s in ((0,) if closed else (0, 1)):
        f, g = (F, 2.0) if closed else (F[s], 1.0)
        n, c = np.linalg.eigh(half @ (P[s] - P0[s]) @ half)
        c = back @ c
        for k in range(len(n) // 2):
            if k and g * n[-1 - k] < LEAST:         # o primeiro par de cada spin sempre entra: o arquivo não fica ambíguo
                break
            lost, won = c[:, k], c[:, -1 - k]           # autovalores −ν e +ν
            v = g * float(n[-1 - k])
            to_first = float(((half @ won)[where[0]] ** 2).sum() - ((half @ lost)[where[0]] ** 2).sum())
            pairs.append({"value": v, "energy": v * float(won @ f @ won - lost @ f @ lost), "spin": None if closed else s, "flow": v * to_first})
            columns.append((lost, won))
    order = sorted(range(len(pairs)), key=lambda k: pairs[k]["energy"])
    pairs, columns = [pairs[k] for k in order], [columns[k] for k in order]
    dp = [a - b for a, b in zip(P, P0)]
    total = float(sum(np.einsum("ij,ji->", d, f) for d, f in zip(dp, (F, F) if closed else F)))
    _write(mol, pairs, columns, closed)
    return {"pairs": pairs, "orbital": e1 - e0, "transition": total, "frozen": e0 - sum(float(f.e_tot) for f in fragments), "file": "nocv.molden"}


def _write(mol, pairs, columns, closed):
    """Um Molden com os pares em ordem, cada spin na sua lista: primeiro o orbital que perde carga (ocupação −ν), depois o que ganha (+ν)."""
    from pyscf.tools import molden
    with open("nocv.molden", "w", encoding="utf-8") as f:
        molden.header(mol, f)
        head = False
        for s in ((None,) if closed else (0, 1)):
            k = [k for k, p in enumerate(pairs) if p["spin"] == s]
            if s and not head:
                f.write("[MO]\n")                          # o PySCF só abre a seção junto com os orbitais α
            if k:
                head = True
                molden.orbital_coeff(mol, f, np.column_stack([c for i in k for c in columns[i]]), spin="Beta" if s else "Alpha", ene=np.repeat([pairs[i]["energy"] for i in k], 2),
                                     occ=np.array([x * pairs[i]["value"] for i in k for x in (-1, 1)]))
