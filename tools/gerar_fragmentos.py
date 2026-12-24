"""Gera src/lqcviw/data/fragments.json com geometrias MMFF94/UFF do RDKit. Uso: python tools/gerar_fragmentos.py

O átomo marcado com [*] é o ponto de conexão; o primeiro átomo do fragmento é o que se liga ao resto da molécula.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

GROUPS = {
    "Alquilas": {"Metil": "[*]C", "Etil": "[*]CC", "n-Propil": "[*]CCC", "Isopropil": "[*]C(C)C", "n-Butil": "[*]CCCC", "terc-Butil": "[*]C(C)(C)C", "Ciclo-hexil": "[*]C1CCCCC1"},
    "Insaturados": {"Vinil": "[*]C=C", "Alil": "[*]CC=C", "Etinil": "[*]C#C", "Fenil": "[*]c1ccccc1", "Benzil": "[*]Cc1ccccc1", "p-Tolil": "[*]c1ccc(C)cc1", "Mesitil": "[*]c1c(C)cc(C)cc1C", "1-Naftil": "[*]c1cccc2ccccc12"},
    "Oxigenados": {"Hidroxila": "[*]O", "Metoxi": "[*]OC", "Etoxi": "[*]OCC", "Formil": "[*]C=O", "Acetil": "[*]C(C)=O", "Carboxila": "[*]C(=O)O", "Carboxilato": "[*]C(=O)[O-]", "Éster metílico": "[*]C(=O)OC", "Acetoxi": "[*]OC(C)=O"},
    "Nitrogenados": {"Amino": "[*]N", "Dimetilamino": "[*]N(C)C", "Amônio": "[*][NH3+]", "Nitro": "[*][N+](=O)[O-]", "Ciano": "[*]C#N", "Isociano": "[*][N+]#[C-]", "Amida": "[*]C(N)=O", "Azida": "[*]N=[N+]=[N-]", "2-Piridil": "[*]c1ccccn1"},
    "S, P, Si, B": {"Tiol": "[*]S", "Metiltio": "[*]SC", "Sulfônico": "[*]S(=O)(=O)O", "Mesil": "[*]S(C)(=O)=O", "Tosil": "[*]S(=O)(=O)c1ccc(C)cc1", "Fosfino": "[*]P", "Difenilfosfino": "[*]P(c1ccccc1)c1ccccc1", "Fosfato": "[*]OP(=O)(O)O", "Silanol": "[*][Si](O)(O)O", "Trimetilsilil": "[*][Si](C)(C)C", "Ácido borônico": "[*]B(O)O"},
    "Halogenados": {"Fluoro": "[*]F", "Cloro": "[*]Cl", "Bromo": "[*]Br", "Iodo": "[*]I", "Trifluorometil": "[*]C(F)(F)F"},
}
FREE = {
    "Anéis": {"Ciclopropano": "C1CC1", "Ciclobutano": "C1CCC1", "Ciclopentano": "C1CCCC1", "Ciclo-hexano": "C1CCCCC1", "Benzeno": "c1ccccc1", "Naftaleno": "c1ccc2ccccc2c1",
              "Piridina": "n1ccccc1", "Pirimidina": "n1cnccc1", "Pirrol": "[nH]1cccc1", "Imidazol": "n1c[nH]cc1", "Furano": "o1cccc1", "Tiofeno": "s1cccc1", "Indol": "[nH]1ccc2ccccc12",
              "Piperidina": "N1CCCCC1", "Morfolina": "O1CCNCC1", "THF": "O1CCCC1", "Dioxano": "O1CCOCC1", "18-coroa-6": "C1COCCOCCOCCOCCOCCO1"},
    "Moléculas": {"Metano": "C", "Etanol": "OCC", "Metanol": "OC", "Acetona": "O=C(C)C", "DMSO": "O=S(C)C", "Acetonitrila": "N#CC", "Diclorometano": "ClCCl", "Clorofórmio": "C(Cl)(Cl)Cl",
                  "Glicina": "NCC(=O)O", "L-Alanina": "N[C@@H](C)C(=O)O", "Ureia": "O=C(N)N", "Dióxido de carbono": "C(=O)=O", "Ácido ortossilícico": "[Si](O)(O)(O)O"},
}
LIGANDS = {"Aqua (H₂O)": ("O", 0), "Amin (NH₃)": ("N", 0), "Carbonil (CO)": ("[C-]#[O+]", 0), "Cianeto (CN⁻)": ("[C-]#N", 0), "Hidróxido (OH⁻)": ("[OH-]", 0),
           "Cloreto (Cl⁻)": ("[Cl-]", 0), "Brometo (Br⁻)": ("[Br-]", 0), "Iodeto (I⁻)": ("[I-]", 0), "Fluoreto (F⁻)": ("[F-]", 0), "Fosfina (PH₃)": ("P", 0),
           "Trimetilfosfina": ("P(C)(C)C", 0), "Trifenilfosfina": ("P(c1ccccc1)(c1ccccc1)c1ccccc1", 0), "Piridina (κN)": ("n1ccccc1", 0), "Acetonitrila (κN)": ("N#CC", 0),
           "Imidazol (κN)": ("n1c[nH]cc1", 0), "Nitrosil (NO)": ("N#[O+]", 0), "Azida (N₃⁻)": ("[N-]=[N+]=[N-]", 0), "Tiocianato (κN)": ("[N-]=C=S", 0)}


def geometry(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3()
    p.randomSeed = 7
    ids = list(AllChem.EmbedMultipleConfs(m, 20, p))
    if AllChem.MMFFHasAllMoleculeParams(m):
        e = [q[1] for q in AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=5000)]
    elif AllChem.UFFHasAllMoleculeParams(m):
        e = [q[1] for q in AllChem.UFFOptimizeMoleculeConfs(m, maxIters=5000)]
    else:
        e = [0] * len(ids)
    x = m.GetConformer(ids[int(np.argmin(e))]).GetPositions() if m.GetNumAtoms() > 1 else np.zeros((1, 3))
    return m, x


def pack(m, x, order, vector=None):
    pos = {o: k for k, o in enumerate(order)}
    b = [[pos[q.GetBeginAtomIdx()], pos[q.GetEndAtomIdx()], q.GetBondTypeAsDouble(), "aromatic" if q.GetIsAromatic() else "covalent"]
         for q in m.GetBonds() if q.GetBeginAtomIdx() in pos and q.GetEndAtomIdx() in pos]
    y = x[order] - x[order[0]]
    d = {"z": [m.GetAtomWithIdx(i).GetAtomicNum() for i in order], "x": np.round(y, 4).tolist(), "b": b}
    if vector is not None:
        d["v"] = np.round(vector / np.linalg.norm(vector), 5).tolist()
    return d


out = {}
for g, items in GROUPS.items():
    for name, smi in items.items():
        # O H explícito inicial marca a direção de saída.
        m, x = geometry(smi.replace("[*]", "[2H]"))
        d = next(a.GetIdx() for a in m.GetAtoms() if a.GetIsotope() == 2)
        c = m.GetAtomWithIdx(d).GetNeighbors()[0].GetIdx()
        order = [c] + [i for i in range(m.GetNumAtoms()) if i not in (c, d)]
        out[name] = {"group": g, **pack(m, x, order, x[d] - x[c])}
for g, items in FREE.items():
    for name, smi in items.items():
        m, x = geometry(smi)
        out[name] = {"group": g, **pack(m, x, list(range(m.GetNumAtoms())))}
for name, (smi, k) in LIGANDS.items():
    m, x = geometry(smi)
    near = [a.GetIdx() for a in m.GetAtomWithIdx(k).GetNeighbors()]
    u = [(x[j] - x[k]) / np.linalg.norm(x[j] - x[k]) for j in near]
    v = -np.sum(u, axis=0) if u else np.array([0, 0, 1.0])
    if np.linalg.norm(v) < 0.2:
        raise SystemExit(f"{name}: direção de coordenação indefinida")
    out[name] = {"group": "Ligantes", **pack(m, x, [k] + [i for i in range(m.GetNumAtoms()) if i != k], v)}
path = Path(__file__).parents[1] / "src/lqcviw/data/fragments.json"
path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(out), "fragmentos,", path.stat().st_size, "bytes")
