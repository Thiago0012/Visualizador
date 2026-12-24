"""Representações irredutíveis contra as tabelas dos livros e os orbitais do PySCF."""
from collections import Counter

import numpy as np
import pytest

from lqcviw.core.model import Frame
from lqcviw.io.registry import load
from lqcviw.science import irreps

# Γ_vib de livro-texto (Wilson, Decius e Cross; Herzberg).
KNOWN = {"H2O": ("C2v", {"A1": 2, "B2": 1}), "NH3": ("C3v", {"A1": 2, "E": 2}), "CH4": ("Td", {"A1": 1, "E": 1, "T2": 2}), "BF3": ("D3h", {"A1′": 1, "A2″": 1, "E′": 2}),
         "C6H6": ("D6h", {"A1g": 2, "A2g": 1, "B2g": 2, "E1g": 1, "E2g": 4, "A2u": 1, "B1u": 2, "B2u": 2, "E1u": 3, "E2u": 2}),
         "C2H6": ("D3d", {"A1g": 3, "A1u": 1, "A2u": 2, "Eg": 3, "Eu": 3}), "CO2": ("D∞h", {"Σg⁺": 1, "Σu⁺": 1, "Πu": 1}), "HCN": ("C∞v", {"Σ⁺": 2, "Π": 1}),
         "C2H4": ("D2h", {"Ag": 3, "B1g": 0, "B2g": 1, "B3g": 2, "Au": 1, "B1u": 2, "B2u": 2, "B3u": 1}), "C3H4_D2d": ("D2d", {"A1": 3, "B1": 1, "B2": 3, "E": 4}), "HCOOH": ("Cs", {"A′": 7, "A″": 2})}


def g2(name):
    a = pytest.importorskip("ase.build").molecule(name)
    return Frame(a.numbers, a.positions)


@pytest.mark.parametrize("name", KNOWN)
def test_representacao_vibracional(name):
    t = irreps.table(g2(name))
    group, want = KNOWN[name]
    got = dict(zip((r.label for r in t.irreps), irreps.vibrations(t)))
    assert t.group == group and {k: v for k, v in got.items() if v} == {k: v for k, v in want.items() if v}
    n = len(t.rotations)
    chi = np.array([r.characters for r in t.irreps])
    gram = chi @ chi.T / n
    assert np.allclose(gram, np.diag(np.diag(gram)), atol=0.02)         # ortogonalidade


def test_octaedro_e_grupo_com_par_complexo():
    x = np.vstack([np.zeros(3), 1.56 * np.eye(3), -1.56 * np.eye(3)])
    t = irreps.table(Frame([16] + [9] * 6, x))
    v = {r.label: k for r, k in zip(t.irreps, irreps.vibrations(t)) if k}
    assert t.group == "Oh" and v == {"A1g": 1, "Eg": 1, "T2g": 1, "T1u": 2, "T2u": 1}
    assert {r.label for r in t.irreps if r.infrared} == {"T1u"} and {r.label for r in t.irreps if r.raman} == {"A1g", "Eg", "T2g"}
    r = [[np.cos(a) * q, np.sin(a) * q, h] for q, h, s in ((1.0, 0, 0), (1.9, 0.6, 0.5)) for a in s + np.arange(3) * 2 * np.pi / 3]
    t = irreps.table(Frame([7, 7, 7, 1, 1, 1], r))
    assert t.group == "C3" and [(q.label, q.dimension) for q in t.irreps] == [("A", 1), ("E", 2)]


def test_modos_da_agua_e_do_benzeno(arq):
    c = load(arq("formaldeido_b3lyp/resultado.lqcres")).calculations[-1]
    t = irreps.table(c.modes.frame or c.frames[-1])
    assert Counter(irreps.modes(t, c.modes.vectors)) == {"A1": 3, "B1": 1, "B2": 2}


@pytest.mark.parametrize("name", ["H2O", "NH3", "C2H4", "C6H6", "CO", "N2", "CH4"])
def test_orbitais_iguais_aos_do_pyscf(name, tmp_path):
    """Mesmas multiplicidades por representação do PySCF; B1, B2 e B3 dependem da escolha dos eixos e são comparados como conjunto."""
    pytest.importorskip("pyscf")
    from pyscf import gto, scf
    from pyscf.tools import molden

    from lqcviw.io.wfn import read_molden
    f = g2(name)
    mol = gto.M(atom=list(zip(f.numbers.tolist(), f.coords.tolist())), basis="cc-pvdz" if name in ("H2O", "NH3", "CO") else "6-31g", symmetry=True, verbose=0)
    mf = scf.RHF(mol).run()
    molden.from_scf(mf, tmp_path / "a.molden")
    d = read_molden(tmp_path / "a.molden", lambda _: None).calculations[0]
    mine = irreps.orbitals(irreps.table(d.frames[-1]), d.wavefunction)
    assert "" not in mine
    import re

    def common(s):
        s = s.replace("⁺", "").replace("⁻", "").replace("Σ", "A1").replace("Π", "E1").replace("Δ", "E2")
        s = re.sub(r"^(E\\d?[gu]?)[xy]$", r"\\1", s)
        return re.sub(r"[xyz]$", "", s)
    from pyscf import symm
    if name == "C6H6":                  # o PySCF responde em D2h; a ordem abaixo é a dos livros para os 21 ocupados
        assert mine[:21] == "A1g E1u E1u E2g E2g B1u A1g E1u E1u E2g E2g A1g B1u B2u E1u E1u A2u E2g E2g E1g E1g".split()
        return
    ref = [common(q) for q in symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)]
    mine = [common(q) for q in mine]
    if mol.topgroup in ("C2v", "D2h"):
        fold = lambda s: re.sub(r"\\d", "", s) if s[0] == "B" else s
        ref, mine = [fold(q) for q in ref], [fold(q) for q in mine]
    if name in ("NH3", "CH4"):          # o PySCF usa o subgrupo abeliano ou outra notação nesses casos: confere só a degenerescência
        e = mf.mo_energy
        for i, q in enumerate(mine):
            assert int((np.abs(e - e[i]) < 1e-5).sum()) == {"A": 1, "E": 2, "T": 3}[q[0]]
        return
    assert ref == mine
