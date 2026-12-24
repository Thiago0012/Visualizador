"""Montagem de cálculos executáveis: pasta de trabalho, entradas, comando e leitura da convergência ao vivo."""
import os
import re
import sys
from pathlib import Path

from . import inputs
from .base import EngineMissing, Runner, python, require


def workspace(root, job):
    """Cria uma pasta nova e exclusiva para o cálculo; nunca reutiliza uma existente."""
    name = re.sub(r"[^\w.-]+", "_", job.title).strip("._")[:60] or "calculo"
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for k in range(1, 10000):
        p = root / f"{name}_{job.engine}_{job.task}_{k:03d}"
        try:
            p.mkdir()
            return p
        except FileExistsError:
            continue
    raise OSError("não foi possível criar a pasta de trabalho")


_NUM = r"-?\d+\.\d+(?:[EeDd][+-]?\d+)?"


def _parse_xtb(t, s):
    m = re.search(rf"total energy\s*:\s*({_NUM}) Eh", t)
    if m:
        s.energies.append(float(m.group(1)))
        return
    m = re.search(rf"gradient norm\s*:\s*({_NUM}) Eh", t)
    if m:
        s.gradients.append(float(m.group(1)))
    elif "| TOTAL ENERGY" in t and not s.energies:
        s.energies.append(float(re.search(_NUM, t).group()))
    elif "[ERROR]" in t or "abnormal termination" in t:
        s.message = t.strip()


def _parse_orca(t, s):
    if t.startswith("FINAL SINGLE POINT ENERGY"):
        s.energies.append(float(t.split()[4]))
    elif "RMS gradient" in t and re.search(_NUM, t):
        s.gradients.append(float(re.search(_NUM, t).group()))
    elif "ORCA finished by error" in t or "INPUT ERROR" in t:
        s.message = t.strip()


def _parse_gaussian(t, s):
    m = re.search(rf"SCF Done:\s+E\(\S+\)\s*=\s*({_NUM})", t)
    if m:
        s.energies.append(float(m.group(1)))
    elif "RMS     Force" in t:
        m = re.search(_NUM, t)
        if m:
            s.gradients.append(float(m.group()))
    elif "Error termination" in t:
        s.message = t.strip()


def _parse_pyscf(t, s):
    m = re.match(rf"@passo\s+({_NUM})\s+({_NUM}|-)", t)
    if m:
        s.energies.append(float(m.group(1)))
        if m.group(2) != "-":
            s.gradients.append(float(m.group(2)))
    elif t.startswith("@erro "):
        s.message = t[6:].strip()


def _parse_crest(t, s):
    m = re.search(rf"E lowest\s*:?\s*({_NUM})", t)
    if m:
        s.energies.append(float(m.group(1)))


def _collector(*names):
    def collect(run, code):
        run.status.outputs = [str(run.workdir / n) for n in names if (run.workdir / n).is_file()]
        if code == 0 and not run.status.outputs:
            run.status.state, run.status.message = "falhou", "O programa terminou sem gravar o resultado esperado."
    return collect


def prepare(job, frame, root, on_update=None):
    """Grava as entradas e devolve um ``Runner`` pronto, ainda não iniciado."""
    e = job.engine
    if e == "pyscf":
        from importlib.util import find_spec
        if not find_spec("pyscf"):
            raise EngineMissing("O PySCF não está instalado. Instale com 'pip install pyscf geometric'.")
        exe = None
    else:
        exe = require(e)
    name, text = inputs.input_for(job, frame)
    paths = inputs.uses_paths(job)
    args = None if paths else inputs.xtb_args(job) if e == "xtb" else inputs.crest_args(job) if e == "crest" else None
    w = workspace(root, job)
    (w / name).write_text(text, encoding="utf-8")
    for k, t in inputs.companions(job, frame).items():
        (w / k).write_text(t, encoding="utf-8")
    env = {"OMP_NUM_THREADS": str(job.cores), "MKL_NUM_THREADS": str(job.cores), "OPENBLAS_NUM_THREADS": str(job.cores)}
    if paths and e == "xtb":
        env["LQCVIW_XTB"] = exe
    if e in ("xtb", "crest"):
        env["OMP_STACKSIZE"] = "2G"
        env["OPENBLAS_NUM_THREADS"] = "1"       # BLAS aninhado em laços OpenMP trava as compilações com OpenBLAS sem USE_OPENMP
        env["PATH"] = str(Path(exe).parent) + os.pathsep + os.environ.get("PATH", "")
        params = Path(exe).resolve().parents[1] / "share" / "xtb"
        if params.is_dir():
            env.setdefault("XTBPATH", os.environ.get("XTBPATH") or str(params))
    if e == "xtb" and not paths:
        names = ["xtbscan.log"] if job.task == "scan" else []
        return Runner(job, [exe, *args], w, w / "calc.out", _parse_xtb, env, _collector("calc.out", *names), on_update)
    if e == "crest":
        return Runner(job, [exe, *args], w, w / "calc.out", _parse_crest, env, _collector("calc.out"), on_update)
    if e == "orca":
        names = {"neb": ["calc_MEP_trj.xyz"], "irc": ["calc_IRC_Full_trj.xyz"]}.get(job.task, [])
        return Runner(job, [exe, name], w, w / "calc.out", _parse_orca, {}, _collector("calc.out", *names), on_update)
    if e == "gaussian":
        env["GAUSS_SCRDIR"] = str(w)
        return Runner(job, [exe], w, w / "calc.log", _parse_gaussian, env, _collector("calc.log"), on_update, stdin=w / name)
    isolated = [] if any("-packages" in p for p in sys.path) else ["-S"]         # no programa instalado: sem as bibliotecas Python do sistema
    env["PYTHONPATH"] = str(Path(__file__).parents[2]) + ("" if isolated else os.pathsep + os.environ.get("PYTHONPATH", ""))
    env["PYSCF_MAX_MEMORY"] = str(job.memory_mb)
    return Runner(job, [python(), *isolated, "-X", "utf8", "-u", "-m", "lqcviw.engines." + ("paths_worker" if paths else "pyscf_worker"), name], w, w / "calc.out", _parse_pyscf, env, _collector("resultado.lqcres"), on_update)
