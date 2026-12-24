"""Executor de caminhos de reação em processo separado: IRC, NEB com imagem escaladora e, com o xTB, estado de transição.
As superfícies de estado excitado, o cruzamento de spin e a análise por fragmentos estão em ``surfaces``.

Energias e gradientes vêm do PySCF ou do executável do xTB. Os algoritmos são os publicados:
IRC de Gonzalez e Schlegel (JCP 90, 2154, 1989; J. Phys. Chem. 94, 5523, 1990) em coordenadas ponderadas pela massa;
NEB com tangente melhorada e imagem escaladora (Henkelman, Uberuaga e Jónsson, JCP 113, 9901 e 9978, 2000), pelo ASE;
interpolação inicial IDPP (Smidstrup et al., JCP 140, 214106, 2014); otimizações com o geomeTRIC.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core.elements import MASSES, SYMBOLS
from ..core.geometry import kabsch
from ..core.units import BOHR, HARTREE_CM, HARTREE_EV, HARTREE_KCAL, ME_AMU


class PySCF:
    """Superfície do PySCF. Reaproveita a densidade convergida do ponto anterior."""
    name, parallel = "PySCF", 1

    def __init__(self, d):
        import pyscf
        self.d, self.dm, self.version = d, None, pyscf.__version__
        self.mf = None

    def energy(self, x):
        """(energia, None), com a densidade guardada para o próximo ponto."""
        from .pyscf_worker import build
        mf = build(self.d, x)
        mf.verbose = 0
        mf.kernel(dm0=self.dm)
        if not mf.converged:
            mf = mf.newton()
            mf.kernel()
        if not mf.converged:
            raise RuntimeError("o SCF não convergiu em um ponto do caminho")
        self.dm, self.mf = mf.make_rdm1(), mf
        return float(mf.e_tot), None

    def grad(self, x):
        e, _ = self.energy(x)
        g = self.mf.nuc_grad_method()
        g.verbose = 0
        return e, np.asarray(g.kernel())

    def hessian(self, x):
        self.grad(x)
        from .response import hessian
        h = hessian(self.mf)
        n = len(x)
        return h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


class XTB:
    """Superfície do xTB: uma execução por ponto, em pasta temporária."""
    name = "xTB"

    def __init__(self, d):
        from .inputs import xtb_args
        from .base import NO_WINDOW, Job
        self.exe = os.environ.get("LQCVIW_XTB") or shutil.which("xtb")
        if not self.exe:
            raise RuntimeError("o executável do xTB não foi encontrado")
        self.d, self.parallel, self.flags = d, max(1, d["cores"]), NO_WINDOW
        r = subprocess.run([self.exe, "--version"], capture_output=True, text=True, errors="replace", timeout=30, creationflags=NO_WINDOW)
        self.version = next((w for w in (r.stdout + r.stderr).split() if w[:1].isdigit() and "." in w), "")
        j = Job("xtb", "sp", d["method"], solvent=d["solvent"], charge=d["charge"], multiplicity=d["multiplicity"], cores=1)
        self.args = xtb_args(j)

    def _run(self, x, extra, files, cores=1):
        with tempfile.TemporaryDirectory(prefix="ponto-", dir=".") as w:
            w = Path(w)
            rows = [f"{SYMBOLS[z]} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for z, p in zip(self.d["numbers"], x)]
            (w / "mol.xyz").write_text("\n".join([str(len(rows)), "", *rows, ""]), encoding="utf-8")
            args = [a if a != "1" or self.args[k - 1] != "-P" else str(cores) for k, a in enumerate(self.args)]
            env = {**os.environ, "OMP_NUM_THREADS": str(cores), "MKL_NUM_THREADS": str(cores)}
            r = subprocess.run([self.exe, *args, "--acc", "0.1", *extra], cwd=w, capture_output=True, text=True, errors="replace", env=env, creationflags=self.flags)
            if r.returncode:
                raise RuntimeError("o xTB falhou em um ponto do caminho: " + " ".join((r.stderr or r.stdout).split()[-30:]))
            return [(w / f).read_text() if (w / f).is_file() else "" for f in files]

    def energy(self, x):
        return self.grad(x)

    def grad(self, x):
        v = [float(t) for ln in self._run(x, ["--grad"], ["mol.engrad"])[0].splitlines() if not ln.startswith("#") for t in ln.split()]
        n = int(v[0])
        return v[1], np.array(v[2:2 + 3 * n]).reshape(n, 3)

    def hessian(self, x):
        h, self.spectrum = self._run(x, ["--hess"], ["hessian", "vibspectrum"], self.parallel)
        v = np.array([float(t) for ln in h.splitlines() if not ln.startswith("$") for t in ln.split()])
        n = 3 * len(x)
        return 0.5 * (v.reshape(n, n) + v.reshape(n, n).T)


def step(e, g):
    print(f"@passo {e:.10f} {float(np.sqrt((np.asarray(g) ** 2).mean())):.3e}", flush=True)


# Otimização --------------------------------------------------------------------------------------------

def optimise(level, z, x, ts=False, hessian=None, record=None, maxiter=200):
    """Mínimo ou sela com o geomeTRIC. Retorna a geometria (Å)."""
    import geometric.engine
    import geometric.molecule
    import geometric.optimize
    m = geometric.molecule.Molecule()
    m.elem = [SYMBOLS[k] for k in z]
    m.xyzs = [np.array(x)]

    class Engine(geometric.engine.Engine):
        def calc_new(self, q, dirname):
            y = q.reshape(-1, 3) * BOHR
            e, g = level.grad(y)
            step(e, g)
            if record is not None:
                record.append({"coords": y.tolist(), "energy": e, "rms_gradient": float(np.sqrt((g ** 2).mean())), "max_gradient": float(np.abs(g).max())})
            return {"energy": e, "gradient": g.ravel()}
    with tempfile.TemporaryDirectory(prefix="geometric-", dir=".", ignore_cleanup_errors=True) as w:
        kw = {}
        if ts:
            np.savetxt(Path(w) / "h.txt", level.hessian(x) if hessian is None else hessian)
            kw.update(transition=True, hessian=f"file:{w}/h.txt")
        try:
            r = geometric.optimize.run_optimizer(customengine=Engine(m), input=str(Path(w) / "geo"), maxiter=maxiter, verbose=0, logIni=str(_log(w)), **kw)
        except geometric.errors.GeomOptNotConvergedError as exc:
            raise RuntimeError("a otimização não convergiu no limite de passos") from exc
    return np.asarray(r.xyzs[-1])


def _log(w):
    p = Path(w) / "log.ini"
    p.write_text("[loggers]\nkeys=root\n[handlers]\nkeys=f\n[formatters]\nkeys=f\n[logger_root]\nlevel=INFO\nhandlers=f\n"
                 "[handler_f]\nclass=geometric.nifty.RawFileHandler\nlevel=INFO\nformatter=f\nargs=(r'geometric.log',)\n[formatter_f]\nformat=%(message)s\n")
    return p


# IRC -----------------------------------------------------------------------------------------------------

def _project(z, x, h):
    """Hessiana ponderada pela massa (Eh/(u·bohr²)) sem translações e rotações."""
    m = np.repeat(MASSES[z], 3)
    h = h / np.sqrt(np.outer(m, m))
    r = (x - MASSES[z] @ x / MASSES[z].sum()) / BOHR
    s = np.sqrt(MASSES[z])[:, None]
    D = [(s * np.eye(3)[k]).ravel() for k in range(3)] + [(s * np.cross(np.eye(3)[k], r)).ravel() for k in range(3)]
    u, w, _ = np.linalg.svd(np.array(D).T, full_matrices=False)
    u = u[:, w > 1e-4 * w[0]]
    P = np.eye(len(h)) - u @ u.T
    return P @ h @ P


def _bfgs(H, s, y):
    sy = s @ y
    if sy > 1e-10:
        Hs = H @ s
        return H + np.outer(y, y) / sy - np.outer(Hs, Hs) / (s @ Hs)
    r = y - H @ s                       # curvatura negativa: atualização SR1, que não impõe H positiva
    d = r @ s
    return H + np.outer(r, r) / d if abs(d) > 1e-8 * np.linalg.norm(r) * np.linalg.norm(s) else H


def irc(level, z, ts, hessian, ds=0.1, points=60, tol=4e-4):
    """Os dois ramos a partir da sela. Retorna (geometrias, energias, s em u½·bohr, índice da sela, avisos)."""
    z = np.asarray(z)
    sq = np.sqrt(np.repeat(MASSES[z], 3))
    H0 = _project(z, ts, hessian)
    w, v = np.linalg.eigh(H0)
    freq = np.sign(w) * np.sqrt(np.abs(w) * ME_AMU) * HARTREE_CM
    if freq[0] > -20:
        raise RuntimeError("a estrutura não é um estado de transição neste nível de cálculo: não há frequência imaginária. Otimize a sela com o mesmo método antes do IRC.")
    neg = int((freq < -50).sum())
    e0, g0 = level.grad(ts)
    if np.abs(g0).max() > 5e-3:
        raise RuntimeError(f"a estrutura não é estacionária neste nível de cálculo (maior componente do gradiente: {np.abs(g0).max():.1e} Eh/bohr). Otimize a sela com o mesmo método antes do IRC.")
    notes = [] if neg == 1 else [f"A sela tem {neg} frequências imaginárias; o caminho segue a maior."]
    q0 = ts.ravel() / BOHR * sq
    print(f"Sela: E = {e0:.8f} Eh, frequência imaginária {freq[0]:.1f} cm-1", flush=True)
    step(e0, g0)

    def grad(q):
        e, g = level.grad((q / sq).reshape(-1, 3) * BOHR)
        return e, g.ravel() / sq
    out = []
    for sign in (-1, 1):
        t = v[:, 0] * sign
        # Primeiro ponto: ao longo do modo imaginário, até ~0,5 mEh abaixo da sela ou um passo inteiro.
        d0 = min(ds, np.sqrt(2 * 5e-4 / abs(w[0])))
        q, H = q0 + d0 * t, H0.copy()
        e, g = grad(q)
        rows, s, last, peak = [], d0, e0, 0.0
        for k in range(points):
            rms = np.sqrt((g ** 2).mean())
            if e > last + 1e-7:
                break
            rows.append((q, e, sign * s))
            last = e
            step(e, g)
            peak = max(peak, rms)
            if rms < tol / 4 and rms < 0.5 * peak:      # perto de uma sela plana o gradiente também é pequeno, mas cresce
                break
            u = g / np.linalg.norm(g)
            pivot = q - 0.5 * ds * u
            p = pivot - 0.5 * ds * u
            e1, g1 = grad(p)
            H = _bfgs(H, p - q, g1 - g)
            for _ in range(12):
                d = p - pivot
                n = d / np.linalg.norm(d)
                if np.linalg.norm(g1 - (g1 @ n) * n) < max(2e-5, 0.02 * np.linalg.norm(g1)):
                    break
                p2 = pivot + _sphere(H, g1, d, 0.5 * ds)
                if np.linalg.norm(p2 - p) < 1e-6:
                    break
                e2, g2 = grad(p2)
                H = _bfgs(H, p2 - p, g2 - g1)
                p, e1, g1 = p2, e2, g2
            # Comprimento do arco entre os dois pontos com tangentes conhecidas.
            c = np.linalg.norm(p - q)
            a = 2 * np.arccos(np.clip(np.linalg.norm(p - q) / ds, -1, 1))
            s += c * (a / 2 / np.tan(a / 2) if a > 1e-4 else 1) if a < 3 else c
            q, e, g = p, e1, g1
        else:
            notes.append(f"O ramo {'positivo' if sign > 0 else 'negativo'} parou no limite de {points} pontos, antes do mínimo.")
        out.append(rows)
        print(f"Ramo {'positivo' if sign > 0 else 'negativo'}: {len(rows)} pontos", flush=True)
    rows = out[0][::-1] + [(q0, e0, 0.0)] + out[1]
    return [(q / sq).reshape(-1, 3) * BOHR for q, _, _ in rows], [e for _, e, _ in rows], [s for _, _, s in rows], len(out[0]), notes


def _sphere(H, g, d, r):
    """Minimiza g·δ + ½ δHδ com |d + δ| = r: retorna o novo raio-vetor d + δ."""
    w, v = np.linalg.eigh(H)
    a, b = v.T @ d, v.T @ g
    # (H − λ)δ = −(g − λd)  ⇒  d + δ = (H − λ)⁻¹ (Hd − g)
    c = w * a - b

    def size(lam):
        return np.sqrt(((c / (w - lam)) ** 2).sum()) - r
    hi = w[0] - 1e-9
    lo = w[0] - 1.0
    while size(lo) > 0:
        lo -= 2 * (w[0] - lo) + 1
    if size(hi) < 0:
        return r * (d - g * 0.1) / np.linalg.norm(d - g * 0.1)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if size(mid) > 0 else (mid, hi)
    x = v @ (c / (w - lo))
    return x * r / np.linalg.norm(x)


# NEB -----------------------------------------------------------------------------------------------------

def neb(level, z, a, b, images=9, fmax=0.15, steps=300, spring=0.1):
    """Caminho mínimo entre duas geometrias. ``images`` inclui os extremos. Retorna (geometrias, energias, índice do máximo, convergiu)."""
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.mep.neb import NEB, NEBOptimizer, idpp_interpolate
    lock = threading.Lock()

    class Surface(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if level.parallel == 1:
                with lock:
                    e, g = level.grad(atoms.positions)
            else:
                e, g = level.grad(atoms.positions)
            self.results = {"energy": e * HARTREE_EV, "forces": -g * HARTREE_EV / BOHR}
    fr = [Atoms(numbers=z, positions=a) for _ in range(images - 1)] + [Atoms(numbers=z, positions=b)]

    class Band(NEB):
        def get_forces(self):
            with ThreadPoolExecutor(level.parallel) as pool:
                list(pool.map(lambda i: i.get_forces(), self.images))
            return super().get_forces()
    # Interpolação com os extremos já alinhados pela massa: alinhar por posição giraria moléculas pequenas em 180°.
    for k, im in enumerate(fr):
        im.positions = a + (b - a) * k / (images - 1)
    if min((im.get_all_distances() + 9 * np.eye(len(z))).min() for im in fr) < 0.75:
        # Um átomo passaria por cima de outro e, em linha reta, não teria para onde desviar: cada um segue um arco lateral.
        move = b - a
        far = move[np.linalg.norm(move, axis=1).argmax()]
        side = np.cross(far, np.eye(3)[np.abs(far).argmin()])
        side /= np.linalg.norm(side)
        for k, im in enumerate(fr):
            im.positions += 0.4 * np.sin(np.pi * k / (images - 1)) * np.linalg.norm(move, axis=1)[:, None] * side
    idpp_interpolate(fr, traj=None, log=None, fmax=0.02, steps=1000)
    band = Band(fr, k=spring, climb=False, method="improvedtangent")
    for im in fr:
        im.calc = Surface()

    def report():
        e = np.array([im.get_potential_energy() for im in fr]) / HARTREE_EV
        f = band.get_residual()
        print(f"@passo {e.max():.10f} {f * BOHR / HARTREE_EV:.3e}", flush=True)
        print(f"  barreira {HARTREE_KCAL * (e.max() - e[0]):.2f} kcal/mol, maior força {f:.3f} eV/Å", flush=True)
    done, ok = 0, False
    for climb, tol in ((False, max(2 * fmax, 1.0)), (True, fmax)):
        band.climb = climb
        opt = NEBOptimizer(band, logfile=None)          # passo adaptativo por EDO (Makri, Ortner e Kermode, JCP 150, 094109, 2019)
        opt.attach(report)
        ok = opt.run(fmax=tol, steps=max(1, steps - done))
        done += opt.nsteps
    e = [im.get_potential_energy() / HARTREE_EV for im in fr]
    return [im.positions.copy() for im in fr], e, int(np.argmax(e)), bool(ok)


# Execução ------------------------------------------------------------------------------------------------

def _ir(level, freqs):
    """Intensidades do ``vibspectrum`` do xTB, só quando as frequências coincidem com as da Hessiana."""
    rows = [ln.split() for ln in getattr(level, "spectrum", "").splitlines() if ln[:1] == " " and len(ln.split()) >= 4]
    # As versões diferem no número de colunas depois da intensidade; número de onda e intensidade são os dois únicos decimais.
    v = [tuple(float(t) for t in r if "." in t)[:2] for r in rows]
    v = [t for t in v if len(t) == 2 and abs(t[0]) > 1e-3]
    if len(v) == len(freqs) and all(abs(a[0] - f) < 5 for a, f in zip(v, freqs)):
        return [a[1] for a in v]
    return None


def beyond(d, out, make, level):
    """Estado excitado, cruzamento entre estados de spin, e distorção e interação."""
    from . import surfaces
    z, x, o, task = np.array(d["numbers"]), np.array(d["coords"], float), d["options"], d["task"]
    if task == "optx":
        s, x, out["excited"] = surfaces.relax_excited(level, z, x, o, optimise, out["frames"])
        out.update(converged=True, coords=x.tolist(), energy=out["excited"]["end"]["ground"] + out["excited"]["end"]["gap"])
        from .pyscf_worker import excited
        excited({**d, "options": {"tda": o.get("tda"), "nstates": o.get("root", 1) + 2, "triplets": o.get("triplet"), "nto": True}}, level.mf, out)
    elif task == "mecp":
        m = o["second_multiplicity"]
        two = make({**d, "multiplicity": m})
        x, e1, e2, g = surfaces.crossing(level, two, z, x, out["frames"])
        out.update(converged=True, coords=x.tolist(), energy=e1, crossing={"multiplicities": [d["multiplicity"], m], "energies": [e1, e2], "difference": np.asarray(g).tolist()})
        if o.get("ends", True):
            out["minima"] = []
            for s, k in ((level, d["multiplicity"]), (two, m)):
                print(f"Otimizando o mínimo com multiplicidade {k}", flush=True)
                y = optimise(s, z, x)
                out["minima"].append({"title": f"Mínimo, multiplicidade {k}", "coords": y.tolist(), "energy": s.grad(y)[0], "multiplicity": k})
        level.grad(x)
    else:
        q = o["path"]
        out["strain"] = surfaces.strain(make, d, z, q["frames"], o["fragments"], o.get("relax", True), optimise)
        e = out["strain"]["complex"]
        k = q["ts"] if q.get("ts") is not None else int(np.argmax(e))
        out["path"] = {"kind": q["kind"], "frames": q["frames"], "energies": e, "x": q["x"], "ts": q.get("ts"), "note": "", "label": q["label"]}
        out.update(coords=q["frames"][k], energy=e[k])
        level.energy(np.array(q["frames"][k]))
    if level.name == "PySCF":
        from pyscf.tools import molden
        out["dipole_au"] = level.mf.dip_moment(unit="AU", verbose=0).tolist()
        molden.from_scf(level.mf, "orbitais.molden")


def run(d, out):
    make = {"pyscf": PySCF, "xtb": XTB}[d["engine"]]
    level = make(d)
    out.update(program=level.name, version=level.version)
    z, x, o = np.array(d["numbers"]), np.array(d["coords"], float), d["options"]
    task = d["task"]
    if task in ("optx", "mecp", "strain"):
        return beyond(d, out, make, level)
    h = None
    if task == "ts":
        x = optimise(level, z, x, True, record=out["frames"])
        out["converged"] = True
    elif task == "irc":
        h = level.hessian(x)
        fr, e, s, k, notes = irc(level, z, x, h, o.get("step", 0.1), o.get("points", 60))
        out["path"] = {"kind": "irc", "frames": [f.tolist() for f in fr], "energies": e, "x": s, "ts": k, "note": " ".join(notes)}
        if o.get("ends", True):
            out["minima"] = []
            for f, name in ((fr[0], "Mínimo do ramo negativo"), (fr[-1], "Mínimo do ramo positivo")):
                print(f"Otimizando: {name}", flush=True)
                y = optimise(level, z, f)
                out["minima"].append({"title": name, "coords": y.tolist(), "energy": level.grad(y)[0]})
    elif task == "neb":
        y = np.array(d["product"], float)
        refine = o.get("refine", True)          # a sela refinada com Hessiana dispensa uma banda muito apertada
        if o.get("ends", True):
            print("Otimizando os extremos", flush=True)
            x, y = optimise(level, z, x), optimise(level, z, y)
        R, t = kabsch(y, x, MASSES[z])[:2]
        y = y @ R.T + t if R is not None else y
        fr, e, k, ok = neb(level, z, x, y, o.get("images", 9), o.get("fmax", 0.5 if refine else 0.15), o.get("steps", 300))
        s = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(fr, fr[1:])])])
        notes = [] if ok else ["O NEB parou no limite de iterações, sem atingir a convergência pedida."]
        if k in (0, len(fr) - 1):
            notes.append("O ponto de maior energia é um dos extremos: não há barreira neste caminho, ou faltam imagens.")
        out["path"] = {"kind": "neb", "frames": [f.tolist() for f in fr], "energies": e, "x": s.tolist(), "ts": k, "note": " ".join(notes)}
        x = fr[k]
        if refine and k not in (0, len(fr) - 1):
            print("Refinando a imagem de maior energia como estado de transição", flush=True)
            x = optimise(level, z, x, True)
            out["refined"] = True
    e, _ = level.grad(x)
    out.update(coords=np.asarray(x).tolist(), energy=e)
    if task != "neb" or out.get("refined"):
        h = level.hessian(x) if h is None or task == "neb" else h
        out["hessian"] = np.asarray(h).tolist()
    if level.name == "PySCF":
        from pyscf.tools import molden
        out["dipole_au"] = level.mf.dip_moment(unit="AU", verbose=0).tolist()
        molden.from_scf(level.mf, "orbitais.molden")
    elif "hessian" in out:
        from ..core.model import Frame
        from ..science.vibrations import modes_from_hessian
        ir = _ir(level, modes_from_hessian(np.asarray(h), Frame(z, x)).freqs)
        if ir is not None:
            out["ir"] = ir


def main(name):
    from .pyscf_worker import finish, header
    d = json.loads(Path(name).read_text(encoding="utf-8"))
    if d["task"] == "optx":
        d["options"].update(ri=False, grid=3)          # o gradiente do TD-DFT usa as integrais completas, e o custo está na malha
    out = header(d)
    if d["engine"] == "pyscf":
        from pyscf import lib
        lib.num_threads(d["cores"])
    return finish(out, lambda: run(d, out))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
