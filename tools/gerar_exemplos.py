"""Gera ``exemplos/`` com cálculos executados de verdade pelos motores do LQCViw (xTB, CREST, PySCF, ASE).

Uso: PYTHONPATH=src python tools/gerar_exemplos.py [grupo …]
Os arquivos de terceiros são copiados de ``vendor/cclib/data`` (BSD-3) e registrados em exemplos/ORIGEM.md.
"""
import gzip
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from lqcviw.core.elements import atomic_number
from lqcviw.core.model import Frame
from lqcviw.engines import forcefield as ff
from lqcviw.engines import programs
from lqcviw.engines.base import Job
from lqcviw.io import writers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exemplos"
KEEP = {"calc.out", "calc.json", "resultado.lqcres", "orbitais.molden", "mol.xyz", "xcontrol.inp", "xtbopt.log", "xtbopt.xyz", "xtbscan.log", "vibspectrum", "hessian",
        "g98.out", "wbo", "charges", "xtb.trj", "crest_conformers.xyz", "crest_best.xyz", "crest.energies"}


def frame(text):
    rows = [ln.split() for ln in text.strip().splitlines()]
    return Frame([atomic_number(r[0]) for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]))


def run(name, job, fr):
    with tempfile.TemporaryDirectory() as tmp:
        r = programs.prepare(job, fr, tmp).start()
        s = r.wait()
        if s.state != "concluído":
            raise SystemExit(f"{name}: {s.state}: {s.message}\n" + "\n".join(list(s.tail)[-20:]))
        dst = OUT / name
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        for f in r.workdir.iterdir():
            if f.name in KEEP:
                text = f.read_bytes().replace(str(r.workdir).encode(), b"/calculo")
                (dst / f.name).write_bytes(text)
    print(name, f"{s.elapsed:.0f} s", s.energies[-1:], flush=True)


WATER = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"
CH2O = "O 0 0 1.205\nC 0 0 0\nH 0 0.943 -0.587\nH 0 -0.943 -0.587"


def moleculas():
    d = OUT / "moleculas"
    d.mkdir(parents=True, exist_ok=True)
    for name, smi in (("aspirina", "CC(=O)Oc1ccccc1C(=O)O"), ("cafeina", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"), ("alanina_dipeptideo", "CC(=O)NC(C)C(=O)NC")):
        f, b, *_ = ff.from_smiles(smi)
        f.label = name
        writers.export(d / f"{name}.mol", [f], [b])
        writers.export(d / f"{name}.xyz", [f], [b])
    fr = ["Fe 0 0 0"] + [f"C {1.2 * np.cos(t):.6f} {1.2 * np.sin(t):.6f} {z}" for z in (1.66, -1.66) for t in np.arange(5) * 2 * np.pi / 5] + \
         [f"H {2.28 * np.cos(t):.6f} {2.28 * np.sin(t):.6f} {z}" for z in (1.66, -1.66) for t in np.arange(5) * 2 * np.pi / 5]
    run("ferroceno_xtb", Job("xtb", "opt", "GFN2-xTB", title="Ferroceno"), frame("\n".join(fr)))


def pyscf():
    run("formaldeido_b3lyp", Job("pyscf", "optfreq", "B3LYP", "6-31G(d)", cores=4, title="Formaldeído"), frame(CH2O))
    run("agua_cation_uhf", Job("pyscf", "sp", "HF", "6-31G(d)", cores=4, charge=1, multiplicity=2, title="H2O radical cátion"), frame(WATER))
    kw = dict(method="B3LYP", basis="6-31G(d)", cores=4)
    run("hcn_hnc/hcn", Job("pyscf", "optfreq", title="HCN", **kw), frame("H 0 0 -1.07\nC 0 0 0\nN 0 0 1.15"))
    run("hcn_hnc/ts", Job("pyscf", "ts", title="TS HCN-HNC", **kw), frame("H 1.18 0 0.35\nC 0 0 0\nN 0 0 1.19"))
    run("hcn_hnc/hnc", Job("pyscf", "optfreq", title="HNC", **kw), frame("H 0 0 2.17\nC 0 0 0\nN 0 0 1.17"))


def xtb():
    f, *_ = ff.from_smiles("OCCO")
    run("etilenoglicol_xtb", Job("xtb", "optfreq", "GFN2-xTB", title="Etilenoglicol"), f)
    f, *_ = ff.from_smiles("CCCC")
    run("butano_diedro_xtb", Job("xtb", "scan", "GFN2-xTB", scan=((0, 1, 2, 3), 180.0, 540.0, 37), title="Butano"), f)
    f, *_ = ff.from_smiles("CC(O)CO")
    run("propanodiol_crest", Job("crest", "conf", "GFN2-xTB", cores=4, options={"quick": True, "ewin": 6.0}, title="Propano-1,2-diol"), f)


def mapa():
    src = Path("/tmp/scan2d/mapa.xyz")
    if src.is_file():
        (OUT / "mapa_2d").mkdir(parents=True, exist_ok=True)
        shutil.copy(src, OUT / "mapa_2d" / "etilenoglicol_mapa.xyz")


def dinamica():
    """Argônio líquido, Lennard-Jones (ASE), 87 atm·108 átomos a 94,4 K; e alanina dipeptídeo com GFN-FF."""
    from ase import units
    from ase.calculators.lj import LennardJones
    from ase.lattice.cubic import FaceCenteredCubic
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    rng = np.random.default_rng(7)
    a = FaceCenteredCubic("Ar", latticeconstant=5.72, size=(3, 3, 3), pbc=True)
    a.calc = LennardJones(sigma=3.405, epsilon=0.010324, rc=8.0, smooth=True)
    MaxwellBoltzmannDistribution(a, temperature_K=190, rng=rng)
    dyn = Langevin(a, 5 * units.fs, temperature_K=94.4, friction=0.02 / units.fs, rng=rng)
    dyn.run(1500)
    frames = []
    for _ in range(100):
        dyn.run(10)
        frames.append(Frame(a.numbers.copy(), a.get_positions(wrap=True), a.cell.array.copy(), (True,) * 3, energy=a.get_potential_energy() / 27.211386245988))
    d = OUT / "dinamica"
    d.mkdir(parents=True, exist_ok=True)
    writers.export(d / "argonio_liquido.xyz", frames, [[]] * len(frames))
    print("dinamica", len(frames), frames[-1].energy, flush=True)
    import subprocess

    from lqcviw.engines.base import require
    f, *_ = ff.from_smiles("CC(=O)NC(C)C(=O)NC")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "mol.xyz").write_text(writers.xyz([f]))
        (t / "md.inp").write_text("$md\n  temp=300\n  time=10.0\n  dump=50.0\n  step=1.0\n  hmass=1\n  shake=0\n  velo=false\n$end\n")
        subprocess.run([require("xtb"), "mol.xyz", "--gfnff", "--omd", "--input", "md.inp"], cwd=t, check=True, env={**__import__("os").environ, "OMP_NUM_THREADS": "1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
        shutil.copy(t / "xtb.trj", d / "alanina_dipeptideo_300K.xyz")
    print("md xtb", flush=True)


def cristais():
    d = OUT / "cristais"
    d.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "benchmarks/data/cod").glob("*.cif"):
        shutil.copy(f, d / f"cod_{f.name}")
    a = 5.6402
    s = [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]
    x = np.array(s + [((p[0] + .5) % 1, p[1], p[2]) for p in s])
    f = Frame([11] * 4 + [17] * 4, x * a, np.eye(3) * a, (True,) * 3, label="NaCl, a = 5,6402 Å")
    writers.export(d / "nacl.vasp", [f], [[]])


THIRD = {
    "Gaussian/basicGaussian09/dvb_td.out": "gaussian/dvb_uvvis_td.log", "Gaussian/basicGaussian16/dvb_ir.out": "gaussian/dvb_ir.log",
    "ORCA/basicORCA5.0/dvb_ir.out": "orca/dvb_ir.out", "ORCA/basicORCA5.0/dvb_td.out": "orca/dvb_uvvis_td.out",
    "ORCA/basicORCA5.0/dvb_nmr.out": "orca/dvb_rmn.out", "ORCA/basicORCA5.0/dvb_raman.out": "orca/dvb_raman.out",
}


def terceiros():
    for a, b in THIRD.items():
        src = ROOT / "vendor/cclib/data" / a
        if not src.is_file():
            print("ausente:", a)
            continue
        dst = OUT / "programas" / (b + ".gz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as st, gzip.GzipFile("", "wb", 9, st, mtime=0) as g:
            g.write(src.read_bytes())


GROUPS = {g.__name__: g for g in (moleculas, pyscf, xtb, mapa, dinamica, cristais, terceiros)}
if __name__ == "__main__":
    for g in sys.argv[1:] or GROUPS:
        GROUPS[g]()
