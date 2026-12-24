"""MMFF94/MMFF94s/UFF e geração de confôrmeros pelo RDKit. Rápido, para pré-otimização; não substitui um método quântico."""
import numpy as np

from ..core.elements import SYMBOLS
from ..core.model import Cancelled, Frame
from ..core.units import HARTREE_KCAL

FIELDS = {"auto": "Automático (MMFF94, senão UFF)", "MMFF94": "MMFF94", "MMFF94s": "MMFF94s", "UFF": "UFF"}


def to_rdkit(frame, bonds, charge=0):
    """Molécula RDKit com a conectividade exibida. Cargas formais são deduzidas da valência; metais usam ligações dativas."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.RWMol()
    for z in frame.numbers:
        a = Chem.Atom(int(z))
        a.SetNoImplicit(True)
        m.AddAtom(a)
    types = {1: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    total = np.zeros(len(frame.numbers))
    for b in bonds:
        if b.kind in ("hbond", "contact", "ionic") or b.shift != (0, 0, 0):
            continue
        if b.kind in ("coordination", "metallic", "partial"):
            from ..core.elements import METALS
            lig, met = (b.b, b.a) if frame.numbers[b.a] in METALS else (b.a, b.b)
            m.AddBond(lig, met, Chem.BondType.DATIVE)
            continue
        o = min((1, 1.5, 2, 3), key=lambda k: abs(k - b.order))
        m.AddBond(b.a, b.b, types[o])
        total[b.a] += b.order
        total[b.b] += b.order
        if o == 1.5:
            m.GetAtomWithIdx(b.a).SetIsAromatic(True)
            m.GetAtomWithIdx(b.b).SetIsAromatic(True)
    normal = {5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 17: 1, 35: 1, 53: 1, 15: 3, 16: 2, 14: 4}
    for i, z in enumerate(frame.numbers):
        a, v = m.GetAtomWithIdx(i), round(float(total[i]) + 1e-6)
        if a.GetIsAromatic():
            continue
        if z in (7, 8) and v == normal[z] + 1:
            a.SetFormalCharge(1)
        elif z == 5 and v == 4:
            a.SetFormalCharge(-1)
        elif z in (7, 8, 9, 16, 17, 35, 53) and v == normal[z] - 1 and not any(q.GetBondType() == Chem.BondType.DATIVE for q in a.GetBonds()):
            a.SetFormalCharge(-1)
    conf = Chem.Conformer(len(frame.numbers))
    for i, p in enumerate(frame.coords):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    m.AddConformer(conf)
    mol = m.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(f"o RDKit não aceitou a conectividade atual ({str(exc).strip().splitlines()[-1]}). Confira valências e ordens de ligação.") from exc
    return mol


def _field(mol, name, conf=-1):
    from rdkit.Chem import AllChem
    if name in ("auto", "MMFF94", "MMFF94s"):
        variant = "MMFF94" if name == "auto" else name
        p = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=variant)
        if p is not None:
            return AllChem.MMFFGetMoleculeForceField(mol, p, confId=conf, ignoreInterfragInteractions=False), variant
        if name != "auto":
            raise ValueError(f"{name} não tem parâmetros para todos os átomos; use UFF")
    if not AllChem.UFFHasAllMoleculeParams(mol):
        raise ValueError("o UFF não tem parâmetros para todos os átomos desta estrutura")
    return AllChem.UFFGetMoleculeForceField(mol, confId=conf, ignoreInterfragInteractions=False), "UFF"


def optimize(frame, bonds, field="auto", frozen=(), constraints=(), charge=0, max_steps=2000, on_step=None, cancel=None):
    """Retorna (quadros, energias kcal/mol, convergiu, campo). Energias de campo de força não são comparáveis às eletrônicas."""
    mol = to_rdkit(frame, bonds, charge)
    ff, used = _field(mol, field)
    ff.Initialize()
    for i in frozen:
        ff.AddFixedPoint(int(i))
    for ids, v in constraints:
        ids = [int(i) for i in ids]
        pre = "MMFF" if used.startswith("MMFF") else "UFF"
        k = {2: ("AddDistanceConstraint", 50000.0), 3: ("AddAngleConstraint", 2000.0), 4: ("AddTorsionConstraint", 2000.0)}[len(ids)]
        getattr(ff, pre + k[0])(*ids, False, float(v), float(v), k[1])
    conf = mol.GetConformer()
    frames, energies, done, step = [], [], False, 0
    while step < max_steps:
        if cancel is not None and cancel():
            raise Cancelled("otimização cancelada")
        n = 1 if step < 20 else 10
        done = ff.Minimize(maxIts=n) == 0
        step += n
        frames.append(frame.copy(coords=conf.GetPositions(), energy=None, label=f"{used}, passo {step}"))
        energies.append(ff.CalcEnergy())
        if on_step:
            on_step(frames[-1], energies[-1])
        if done:
            break
    return frames, np.array(energies), done, used


def from_smiles(smiles):
    """(Frame, ligações, SMILES canônico) com geometria ETKDG + MMFF94/UFF."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    from ..core.model import Bond
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles.strip())
    if m is None or not m.GetNumAtoms():
        raise ValueError("SMILES inválido")
    m = Chem.AddHs(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    if AllChem.EmbedMolecule(m, p) != 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(m, p) != 0:
            raise ValueError("não foi possível gerar coordenadas 3D para este SMILES")
    try:
        ff, _ = _field(m, "auto")
        ff.Minimize(maxIts=2000)
    except ValueError:
        pass
    bonds = [Bond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble(), "aromatic" if b.GetIsAromatic() else "covalent", "usuário") for b in m.GetBonds()]
    f = Frame([a.GetAtomicNum() for a in m.GetAtoms()], m.GetConformer().GetPositions(), label=smiles.strip())
    return f, bonds, Chem.MolToSmiles(Chem.RemoveHs(m)), Chem.GetFormalCharge(m)


def conformers(frame, bonds, count=50, field="auto", seed=42, prune=0.1, threads=1, on_step=None, cancel=None):
    """ETKDGv3 (Wang et al., JCIM 60, 2044, 2020) + minimização. Energias em Eh, relativas ao campo de força usado."""
    if not len(frame.numbers):
        raise ValueError("a estrutura não tem átomos")
    from rdkit.Chem import AllChem
    mol = to_rdkit(frame, bonds)
    p = AllChem.ETKDGv3()
    p.randomSeed, p.pruneRmsThresh, p.numThreads = seed, prune, threads
    ids = list(AllChem.EmbedMultipleConfs(mol, count, p))
    if not ids:
        raise ValueError("a geração de confôrmeros falhou para esta conectividade")
    out, used = [], ""
    for k, i in enumerate(ids):
        if cancel is not None and cancel():
            raise Cancelled("geração cancelada")
        ff, used = _field(mol, field, i)
        ff.Initialize()
        for _ in range(20):
            if ff.Minimize(maxIts=500) == 0:
                break
        e = ff.CalcEnergy()
        out.append(frame.copy(coords=mol.GetConformer(i).GetPositions(), energy=e / HARTREE_KCAL, label=f"Confôrmero {k + 1} ({used})", bonds=None))
        if on_step:
            on_step(k + 1, len(ids))
    out.sort(key=lambda f: f.energy)
    return out, used


def rotatable(frame, bonds):
    """Diedros (a, b, c, d) em torno de ligações simples acíclicas entre átomos não terminais."""
    from ..core.geometry import fragment_side
    adj = {}
    for b in bonds:
        if b.kind not in ("hbond", "contact"):
            adj.setdefault(b.a, []).append(b.b)
            adj.setdefault(b.b, []).append(b.a)
    out = []
    for b in bonds:
        if b.kind != "covalent" or b.order > 1.2:
            continue
        pa, pb = [i for i in adj[b.a] if i != b.b], [i for i in adj[b.b] if i != b.a]
        if not pa or not pb or fragment_side(bonds, len(frame.numbers), b.a, b.b) is None:
            continue
        if all(frame.numbers[i] == 1 for i in pa) or all(frame.numbers[i] == 1 for i in pb):
            continue                # rotação de metila ou de grupo XHn equivalente
        def heavy(p):
            return min(p, key=lambda i: (frame.numbers[i] == 1, i))
        out.append((heavy(pa), b.a, b.b, heavy(pb)))
    return out


def symbols(frame):
    return [SYMBOLS[z] for z in frame.numbers]
