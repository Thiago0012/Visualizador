"""Geração de entradas para ORCA, Gaussian, xTB, CREST e PySCF, e de scripts Slurm. Texto puro, sempre revisável."""
import json
import re
from dataclasses import asdict, replace

from ..core.elements import SYMBOLS
from ..core.geometry import measure
from . import correlation
from .base import PATHS

SOLVENTS = {"": "Fase gasosa", "water": "Água", "methanol": "Metanol", "ethanol": "Etanol", "acetonitrile": "Acetonitrila", "dmso": "DMSO", "dmf": "DMF",
            "acetone": "Acetona", "thf": "THF", "dichloromethane": "Diclorometano", "chloroform": "Clorofórmio", "toluene": "Tolueno", "hexane": "Hexano"}
EPS = {"water": 78.3553, "methanol": 32.613, "ethanol": 24.852, "acetonitrile": 35.688, "dmso": 46.826, "dmf": 37.219, "acetone": 20.493, "thf": 7.4257,
       "dichloromethane": 8.93, "chloroform": 4.7113, "toluene": 2.3741, "hexane": 1.8819}
METHODS = {
    "orca": ["r2SCAN-3c", "B3LYP D3BJ", "PBE0 D3BJ", "wB97X-D3", "M06-2X", "BP86 D3BJ", "HF", "RI-MP2", "DLPNO-CCSD(T)", "XTB2"],
    "gaussian": ["B3LYP EmpiricalDispersion=GD3BJ", "PBE1PBE EmpiricalDispersion=GD3BJ", "wB97XD", "M062X", "M06L", "HF", "MP2", "CCSD(T)"],
    "pyscf": ["B3LYP", "PBE0", "PBE", "TPSS", "r2SCAN", "CAM-B3LYP", "M06-2X", "HF", "MP2", "CCSD", "CCSD(T)", "CASSCF"],
    "xtb": ["GFN2-xTB", "GFN1-xTB", "GFN0-xTB", "GFN-FF"],
    "crest": ["GFN2-xTB", "GFN1-xTB", "GFN-FF", "GFN2//GFN-FF"],
}
BASES = {"orca": ["def2-SVP", "def2-TZVP", "def2-TZVPP", "def2-QZVPP", "6-31G(d)", "6-311++G(d,p)", "cc-pVDZ", "cc-pVTZ", "aug-cc-pVTZ"],
         "gaussian": ["6-31G(d)", "6-311++G(d,p)", "def2SVP", "def2TZVP", "cc-pVDZ", "cc-pVTZ", "aug-cc-pVTZ", "LANL2DZ"],
         "pyscf": ["def2-svp", "def2-tzvp", "6-31g(d)", "6-311++g(d,p)", "cc-pvdz", "cc-pvtz", "aug-cc-pvdz", "aug-cc-pvtz", "sto-3g"]}
_G_SOLV = {"dmso": "DiMethylSulfoxide", "dmf": "n,n-DiMethylFormamide", "thf": "TetraHydroFuran", "hexane": "n-Hexane"}
_COMPOSITE = re.compile(r"-3c\b|^xtb|^pm3|^am1|^gfn", re.I)


def _check(job, frame):
    if not len(frame.numbers):
        raise ValueError("a estrutura está vazia")
    if (frame.numbers < 1).any():
        raise ValueError("há átomos sem elemento definido")
    if len(frame.numbers) > 1:
        from scipy.spatial import cKDTree
        d = cKDTree(frame.coords).query(frame.coords, 2)[0][:, 1]
        if d.min() < 0.4:
            raise ValueError(f"os átomos próximos ao átomo {int(d.argmin()) + 1} estão a {d.min():.2f} Å um do outro; corrija a geometria antes de calcular")
    n = int(frame.numbers.sum()) - job.charge
    if n <= 0 or (n - job.multiplicity + 1) % 2 or job.multiplicity < 1 or job.multiplicity - 1 > n:
        raise ValueError(f"carga {job.charge} e multiplicidade {job.multiplicity} são incompatíveis com {n} elétrons")
    if job.task == "scan" and not job.scan:
        raise ValueError("defina a coordenada da varredura")
    if job.task in ("neb", "qst"):
        if job.product is None:
            raise ValueError("escolha a estrutura do produto")
        if len(job.product) != len(frame.numbers):
            raise ValueError("reagente e produto têm números de átomos diferentes")
        if abs(frame.coords - job.product).max() < 1e-3:
            raise ValueError("reagente e produto são a mesma geometria")
    if job.task in ("irc", "neb", "qst", "td", "nmr", "nics", "react", "inter", "j", "optx", "mecp", "strain") and (job.constraints or job.frozen):
        raise ValueError("esta tarefa não usa as restrições nem os átomos congelados do editor; remova-os antes")
    if job.task in ("irc", "neb", "qst") and len(frame.numbers) < 3:
        raise ValueError("um caminho de reação exige pelo menos três átomos")
    if job.cores < 1 or job.memory_mb < 100:
        raise ValueError("recursos inválidos")
    for f in (job.extra, job.method, job.basis):
        if "\0" in f:
            raise ValueError("texto inválido")


def _satisfied(job, frame):
    for ids, v in job.constraints:
        now = measure(frame.coords, ids)
        diff = abs(now - v) if len(ids) < 4 else abs((now - v + 180) % 360 - 180)
        if diff > (2e-3 if len(ids) == 2 else 0.05):
            raise ValueError("a geometria atual não satisfaz uma restrição; ajuste a coordenada no editor antes de gerar a entrada do Gaussian")


def orca(job, frame):
    _check(job, frame)
    task = {"sp": "", "opt": "Opt", "freq": "Freq", "optfreq": "Opt Freq", "ts": "OptTS Freq", "scan": "Opt",
            "irc": "IRC", "neb": "NEB-TS Freq" if job.options.get("refine", True) else "NEB-CI", "td": "", "nmr": "NMR", "optx": "Opt", "mecp": "SurfCrossOpt"}
    if job.task not in task:
        raise ValueError("tarefa não disponível para o ORCA nesta interface")
    basis = "" if _COMPOSITE.search(job.method) else job.basis
    model = job.options.get("solvation", "CPCM")
    key = " ".join(t for t in ("!", job.method, basis, task[job.task], f"{model}({job.solvent})" if job.solvent and model != "SMD" else "", job.extra) if t)
    L = [f"# {job.title}", key, f"%maxcore {max(100, int(0.75 * job.memory_mb / job.cores))}"]
    if job.cores > 1:
        L.append(f"%pal nprocs {job.cores} end")
    if job.solvent and model == "SMD":
        L.append(f'%cpcm smd true SMDsolvent "{job.solvent}" end')
    o = job.options
    if job.task == "td":
        L.append(f"%tddft\n  nroots {o.get('nstates', 10)}\n  tda {str(bool(o.get('tda'))).lower()}" + ("\n  triplets true" if o.get("triplets") and job.multiplicity == 1 else "") + "\nend")
    if job.task == "optx":
        L.append(f"%tddft\n  nroots {o.get('root', 1) + 2}\n  iroot {o.get('root', 1)}\n  tda {str(bool(o.get('tda'))).lower()}" + ("\n  triplets true\n  irootmult triplet" if o.get("triplet") and job.multiplicity == 1 else "") + "\nend")
    if job.task == "mecp":
        _second(job, frame)
        L.append(f"%mecp\n  Mult {o['second_multiplicity']}\nend")
    if job.task == "irc":
        L.append(f"%irc\n  MaxIter {o.get('points', 60)}\n  Direction both\n  InitHess calc_anfreq\nend")
    if job.task == "neb":
        L.append(f'%neb\n  NEB_End_XYZFile "produto.xyz"\n  NImages {max(1, o.get("images", 9) - 2)}\n  PreOpt {str(bool(o.get("ends", True))).lower()}\nend')
    geom = []
    if job.constraints or job.frozen:
        geom.append("  Constraints")
        for ids, v in job.constraints:
            geom.append(f"    {{ {'BAD'[len(ids) - 2]} {' '.join(map(str, ids))} {v:.4f} C }}")
        geom += [f"    {{ C {i} C }}" for i in sorted(job.frozen)]
        geom.append("  end")
    if job.task == "scan":
        ids, a, b, n = job.scan
        geom.append(f"  Scan {'BAD'[len(ids) - 2]} {' '.join(map(str, ids))} = {a:.4f}, {b:.4f}, {n} end")
    if job.task == "ts":
        geom += ["  Calc_Hess true", "  Recalc_Hess 5"]
    if geom:
        L += ["%geom", *geom, "end"]
    if (job.task in ("freq", "optfreq", "ts") or "Freq" in task[job.task]) and abs(job.temperature - 298.15) > 1e-6:
        L.append(f"%freq Temp {job.temperature:g} end")
    L.append(f"* xyz {job.charge} {job.multiplicity}")
    L += [f"  {SYMBOLS[z]:<3s}{p[0]:15.8f}{p[1]:15.8f}{p[2]:15.8f}" for z, p in zip(frame.numbers, frame.coords)]
    return "\n".join(L + ["*", ""])


def gaussian(job, frame):
    _check(job, frame)
    _satisfied(job, frame)
    red = bool(job.constraints or job.frozen or job.task == "scan")
    mod = "modredundant" if red else ""
    o = {"opt": [mod], "optfreq": [mod], "optx": [], "ts": ["ts", "calcfc", "noeigentest", mod], "scan": [mod]}.get(job.task)
    opt = ""
    if o is not None:
        o = [t for t in o if t]
        opt = "opt" + (f"=({','.join(o)})" if o else "")
    n = job.options
    special = {"irc": f"irc=(calcfc,maxpoints={n.get('points', 60)},stepsize={max(1, round(100 * n.get('step', 0.1)))})", "qst": "opt=(qst2)", "nmr": "nmr=giao",
               "td": f"{'tda' if n.get('tda') else 'td'}=({'50-50,' if n.get('triplets') and job.multiplicity == 1 else ''}nstates={n.get('nstates', 10)})"}
    if job.task not in ("sp", "freq", "opt", "optfreq", "ts", "scan", "optx", *special):
        raise ValueError("tarefa não disponível para o Gaussian nesta interface")
    opt = special.get(job.task, opt)
    if job.task == "optx":
        opt = f"opt {'tda' if n.get('tda') else 'td'}=({'triplets,' if n.get('triplet') and job.multiplicity == 1 else ''}nstates={n.get('root', 1) + 2},root={n.get('root', 1)})"
    m, *ex = job.method.split()
    solv = f"scrf=(smd,solvent={_G_SOLV.get(job.solvent, job.solvent)})" if job.solvent else ""
    temp = f"temperature={job.temperature:g}" if job.task in ("freq", "optfreq", "ts", "qst") and abs(job.temperature - 298.15) > 1e-6 else ""
    route = " ".join(t for t in ("#p", f"{m}/{job.basis}" if job.basis else m, *ex, opt, "freq" if job.task in ("freq", "optfreq", "ts", "qst") else "", solv, temp, job.extra) if t)
    L = [f"%nprocshared={job.cores}", f"%mem={job.memory_mb}MB", f"%chk={re.sub(r'[^A-Za-z0-9_.-]', '_', job.title) or 'calc'}.chk", route, "", job.title.replace("\n", " "), "",
         f"{job.charge} {job.multiplicity}"]
    L += [f" {SYMBOLS[z]:<3s}{p[0]:15.8f}{p[1]:15.8f}{p[2]:15.8f}" for z, p in zip(frame.numbers, frame.coords)]
    L.append("")
    if job.task == "qst":
        L += [job.title.replace("\n", " ") + " (produto)", "", f"{job.charge} {job.multiplicity}"]
        L += [f" {SYMBOLS[z]:<3s}{p[0]:15.8f}{p[1]:15.8f}{p[2]:15.8f}" for z, p in zip(frame.numbers, job.product)] + [""]
    if red:
        L += [f"{'BAD'[len(i) - 2]} {' '.join(str(k + 1) for k in i)} F" for i, _ in job.constraints] + [f"X {i + 1} F" for i in sorted(job.frozen)]
        if job.task == "scan":
            ids, a, b, n = job.scan
            if n < 2:
                raise ValueError("a varredura exige pelo menos dois pontos")
            now = measure(frame.coords, ids)
            if abs(now - a) > (2e-3 if len(ids) == 2 else 0.05):
                raise ValueError("no Gaussian a varredura parte da geometria atual; ajuste a coordenada ao valor inicial")
            L.append(f"{'BAD'[len(ids) - 2]} {' '.join(str(k + 1) for k in ids)} S {n - 1} {(b - a) / (n - 1):.6f}")
        L.append("")
    return "\n".join(L + [""])


def xcontrol(job):
    """Arquivo de controle do xTB com restrições, átomos fixos e varredura."""
    L = []
    cons = list(job.constraints)
    if job.task == "scan":
        ids, a, _, _ = job.scan
        cons = [(ids, a)] + [c for c in cons if tuple(c[0]) != tuple(ids)]
    if cons:
        L += ["$constrain", "  force constant=1.0"]
        L += [f"  {('distance', 'angle', 'dihedral')[len(i) - 2]}: {','.join(str(k + 1) for k in i)},{v:.5f}" for i, v in cons]
    if job.frozen:
        L += ["$fix", "  atoms: " + ",".join(str(i + 1) for i in sorted(job.frozen))]
    if job.task == "scan":
        _, a, b, n = job.scan
        L += ["$scan", f"  1: {a:.5f},{b:.5f},{n}"]
    return "\n".join(L + ["$end", ""]) if L else ""


def xtb_args(job, xyz="mol.xyz", control="xcontrol.inp"):
    m = job.method or "GFN2-xTB"
    level = {"GFN2-xTB": ["--gfn", "2"], "GFN1-xTB": ["--gfn", "1"], "GFN0-xTB": ["--gfn", "0"], "GFN-FF": ["--gfnff"]}.get(m)
    if level is None:
        raise ValueError(f"método xTB desconhecido: {m}")
    task = {"sp": [], "opt": ["--opt"], "freq": ["--hess"], "optfreq": ["--ohess"], "scan": ["--opt"]}.get(job.task)
    if task is None:
        raise ValueError("tarefa não disponível para o xTB nesta interface")
    return [xyz, *task, *level, "--chrg", str(job.charge), "--uhf", str(job.multiplicity - 1), "-P", str(job.cores),
            *(["--alpb", {"dichloromethane": "ch2cl2", "chloroform": "chcl3"}.get(job.solvent, job.solvent)] if job.solvent else []),
            *(["--input", control] if xcontrol(job) else [])]


def crest_args(job, xyz="mol.xyz"):
    level = {"GFN2-xTB": "--gfn2", "GFN1-xTB": "--gfn1", "GFN-FF": "--gfnff", "GFN2//GFN-FF": "--gfn2//gfnff"}.get(job.method or "GFN2-xTB")
    if level is None:
        raise ValueError(f"método CREST desconhecido: {job.method}")
    return [xyz, level, "--chrg", str(job.charge), "--uhf", str(job.multiplicity - 1), "-T", str(job.cores), "--ewin", str(job.options.get("ewin", 6.0)),
            *(["--alpb", job.solvent] if job.solvent else []), *(["--quick"] if job.options.get("quick") else [])]


def _fragments(job, frame, f):
    o = job.options
    q, m = o["fragment_charges"], o["fragment_multiplicities"]
    if sum(q) != job.charge:
        raise ValueError(f"as cargas dos fragmentos somam {sum(q)}, mas o complexo tem carga {job.charge}")
    for k in range(2):
        e = int(sum(frame.numbers[i] for i in f[k])) - q[k]
        if e < 0 or m[k] - 1 > e or (e - m[k] + 1) % 2:
            raise ValueError(f"a carga {q[k]} e a multiplicidade {m[k]} são incompatíveis com o fragmento {k + 1}, de {e} elétrons")


def _second(job, frame):
    m, n = job.options.get("second_multiplicity", 0), int(frame.numbers.sum()) - job.charge
    if m < 1 or m - 1 > n or (n - m + 1) % 2:
        raise ValueError(f"a multiplicidade {m} do segundo estado é incompatível com {n} elétrons")
    if m == job.multiplicity:
        raise ValueError("os dois estados precisam ter multiplicidades diferentes")
    if len(frame.numbers) < 2:
        raise ValueError("o cruzamento exige pelo menos dois átomos")


def _surfaces(job, frame):
    """Exigências do estado excitado, do cruzamento e da análise por fragmentos."""
    if correlation.is_post(job.method) or correlation.is_multi(job.method):
        raise ValueError("esta tarefa usa HF, DFT ou xTB")
    if job.task == "optx":
        if job.solvent:
            raise ValueError("a otimização de estado excitado com o PySCF está disponível só em fase gasosa; para incluir o solvente, use o ORCA ou o Gaussian")
        if job.options.get("disp") or job.method.upper() in ("TPSS", "M06-2X", "R2SCAN"):
            raise ValueError("a otimização de estado excitado com o PySCF não aceita correção de dispersão nem funcionais meta-GGA; escolha B3LYP, CAM-B3LYP, PBE0, PBE ou HF")
        if len(frame.numbers) < 2:
            raise ValueError("a otimização exige pelo menos dois átomos")
    if job.task == "mecp":
        if job.engine == "xtb":
            raise ValueError("os métodos GFN não têm energia de polarização de spin, e a diferença entre estados de spin não é confiável; use o PySCF ou o ORCA")
        _second(job, frame)
    if job.task == "strain":
        q = job.options.get("path") or {}
        if len(q.get("frames", ())) < 2:
            raise ValueError("abra um IRC, NEB ou varredura: a análise percorre as geometrias do documento ativo")


def pyscf_job(job, frame):
    """Entrada JSON do executor PySCF do LQCViw."""
    _check(job, frame)
    if job.options.get("disp") and job.method.upper() == "M06-2X":
        raise ValueError("a correção de dispersão não é aplicada ao M06-2X, que já descreve parte dela na parametrização; escolha outro funcional ou desligue a correção")
    if job.engine == "pyscf":
        correlation.validate(job, {SYMBOLS[z] for z in frame.numbers})
    if job.task in ("optx", "mecp", "strain"):
        _surfaces(job, frame)
    if job.task in ("inter", "j", "strain"):
        o, n = job.options, len(frame.numbers)
        f = o.get("fragments") or [[], []]
        if len(f) != 2 or not f[0] or not f[1] or sorted(i for k in f for i in k) != list(range(n)):
            raise ValueError("defina o fragmento 1 com parte dos átomos; os demais formam o fragmento 2")
        if job.task != "j":
            _fragments(job, frame, f)
    if job.task in ("nmr", "nics"):
        if job.solvent:
            raise ValueError("a blindagem magnética com o PySCF está disponível só em fase gasosa; para incluir o solvente na RMN, use o ORCA ou o Gaussian")
        if job.multiplicity != 1:
            raise ValueError("a blindagem magnética com o PySCF está disponível só para camada fechada; use o ORCA para radicais")
        if job.method.upper() in ("TPSS", "M06-2X", "R2SCAN", "CAM-B3LYP"):
            raise ValueError("a blindagem magnética com o PySCF não aceita funcionais meta-GGA nem de longo alcance corrigido; escolha B3LYP, PBE0, PBE ou HF")
    if job.engine == "xtb":
        xtb_args(replace(job, task="sp"))       # valida o método
        if job.method == "GFN-FF":
            raise ValueError("o GFN-FF tem topologia fixa e não descreve quebra e formação de ligações; use GFN2-xTB")
    d = asdict(replace(job, product=None))
    if job.product is not None:
        d["product"] = [[float(v) for v in p] for p in job.product]
    d.update(schema="lqcviw-pyscf-1", numbers=[int(z) for z in frame.numbers], coords=frame.coords.tolist(), eps=EPS.get(job.solvent))
    t = json.dumps(d, ensure_ascii=False, indent=1)
    # Listas de números em uma linha: a entrada fica legível na prévia.
    return re.sub(r"\[\s+((?:-?[\d.eE+-]+,\s+)*-?[\d.eE+-]+)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", t)


def uses_paths(job):
    """Tarefas feitas pelo executor de caminhos: IRC e NEB, e também a sela quando o motor é o xTB."""
    return job.engine in ("pyscf", "xtb") and job.task in PATHS or job.engine == "xtb" and job.task == "ts"


def companions(job, frame):
    """{nome: texto} dos arquivos que acompanham a entrada principal."""
    from ..io.writers import xyz_rows
    if job.engine == "orca" and job.task == "neb":
        q = frame.copy(coords=job.product)
        return {"produto.xyz": "\n".join([str(len(q.numbers)), "Produto", *xyz_rows(q)]) + "\n"}
    if job.engine == "xtb" and not uses_paths(job) and xcontrol(job):
        return {"xcontrol.inp": xcontrol(job)}
    return {}


def input_for(job, frame):
    """(nome do arquivo, texto) da entrada principal do programa."""
    from ..io.writers import xyz_rows
    if job.engine == "orca":
        return "calc.inp", orca(job, frame)
    if job.engine == "gaussian":
        return "calc.gjf", gaussian(job, frame)
    if job.engine == "pyscf" or uses_paths(job):
        return "calc.json", pyscf_job(job, frame)
    _check(job, frame)
    return "mol.xyz", "\n".join([str(len(frame.numbers)), job.title.replace("\n", " "), *xyz_rows(frame)]) + "\n"


def command_line(job):
    """Linha de comando equivalente, para conferência e scripts de fila."""
    import shlex
    if uses_paths(job):
        return "python -m lqcviw.engines.paths_worker calc.json > calc.out"
    return {"orca": "$(which orca) calc.inp > calc.out", "gaussian": "g16 < calc.gjf > calc.log", "pyscf": "python -m lqcviw.engines.pyscf_worker calc.json > calc.out"}.get(job.engine) or \
        (shlex.join(["xtb", *xtb_args(job)]) + " > calc.out" if job.engine == "xtb" else shlex.join(["crest", *crest_args(job)]) + " > calc.out")


def slurm(job, partition="", hours=24, account="", modules=(), scratch=False, extra=()):
    """Script Slurm genérico. Partição, conta e módulos dependem do cluster e ficam a cargo do usuário."""
    def clean(t):
        return re.sub(r"[^\w.+/=:,@-]", "_", str(t))
    if hours <= 0:
        raise ValueError("tempo de parede inválido")
    h = int(hours)
    L = ["#!/bin/bash", f"#SBATCH --job-name={clean(job.title)}", "#SBATCH --nodes=1",
         f"#SBATCH --ntasks={job.cores}" if job.engine == "orca" else f"#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={job.cores}",
         f"#SBATCH --mem={job.memory_mb}M", f"#SBATCH --time={h // 24}-{h % 24:02d}:{int(round((hours - h) * 60)):02d}:00", "#SBATCH --output=slurm-%j.out"]
    if partition:
        L.append(f"#SBATCH --partition={clean(partition)}")
    if account:
        L.append(f"#SBATCH --account={clean(account)}")
    L += [f"#SBATCH {e}" for e in extra]
    L += ["", "set -euo pipefail", 'cd "$SLURM_SUBMIT_DIR"', *[f"module load {clean(m)}" for m in modules]]
    if job.engine != "orca":
        L += [f"export OMP_NUM_THREADS={job.cores}", "export OMP_STACKSIZE=2G"]
    if scratch:
        L += ['WORK="${SCRATCH:-/tmp}/$SLURM_JOB_ID"', 'mkdir -p "$WORK"', 'cp -r ./* "$WORK"/', "trap 'cp -r \"$WORK\"/* \"$SLURM_SUBMIT_DIR\"/' EXIT", 'cd "$WORK"']
    return "\n".join(L + ["", command_line(job), ""])
