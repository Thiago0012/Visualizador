"""Leitura complementar de saídas: diagnóstico, tempos, sumário de seções e tabelas que os leitores principais não usam.

Trabalha sobre as linhas do arquivo e aponta sempre a linha de origem. Nada aqui altera o documento, exceto ``enrich``,
que acrescenta cargas NPA, polarizabilidade e diagnósticos numéricos às propriedades do cálculo correspondente.
"""
import re
from dataclasses import dataclass, field

import numpy as np

from ..core.model import INCOMPLETE, Property
from .text import FLOAT, num, read_lines

ERROR, WARN, INFO = "erro", "aviso", "informação"


@dataclass
class Message:
    severity: str
    title: str
    detail: str = ""
    line: int | None = None


@dataclass
class Table:
    """Tabela extraída. ``atoms[k]`` são os átomos (base 0) ligados à linha k; ``lines[k]`` é a linha no arquivo."""
    key: str
    title: str
    headers: list
    rows: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    atoms: list = field(default_factory=list)
    note: str = ""
    bars: list = field(default_factory=list)        # [(rótulo, valor)] do gráfico que resume a tabela, em kcal/mol

    def add(self, row, line, atoms=()):
        self.rows.append(row)
        self.lines.append(line)
        self.atoms.append(tuple(atoms))

    def csv(self):
        def cell(v):
            t = "" if v is None else repr(v) if isinstance(v, float) else str(v)
            return '"' + t.replace('"', '""') + '"' if ";" in t or '"' in t else t
        return "\n".join([";".join(self.headers)] + [";".join(cell(v) for v in r) for r in self.rows]) + "\n"


@dataclass
class Report:
    messages: list = field(default_factory=list)
    timings: list = field(default_factory=list)     # [(etapa, segundos, linha)]
    wall: float | None = None                       # s
    cpu: float | None = None                        # s
    cores: int | None = None
    memory: str | None = None
    sections: list = field(default_factory=list)    # [(título, linha)]
    tables: list = field(default_factory=list)
    input: str = ""


# (texto procurado, gravidade, título, explicação)
_KNOWN = {
    "ORCA": [
        ("SCF NOT CONVERGED AFTER", ERROR, "SCF não convergiu", "Alternativas usuais: SlowConv ou VerySlowConv, mais ciclos (%scf MaxIter), partir de orbitais de um cálculo mais simples (MORead) e conferir carga e multiplicidade."),
        ("This wavefunction IS NOT CONVERGED", ERROR, "Função de onda não convergida", "As propriedades impressas depois deste ponto não são confiáveis."),
        ("The optimization did not converge but reached the maximum", ERROR, "Otimização atingiu o número máximo de ciclos", "Reinicie a partir da última geometria; confira o gráfico de critérios para ver se havia progresso."),
        ("ORCA finished by error termination in", ERROR, "Módulo do ORCA encerrou com erro", ""),
        ("aborting the run", ERROR, "Execução abortada pelo ORCA", ""),
        ("INPUT ERROR", ERROR, "Erro na entrada", "O ORCA não reconheceu parte do arquivo de entrada."),
        ("UNRECOGNIZED OR DUPLICATED KEYWORD", ERROR, "Palavra-chave desconhecida ou duplicada", ""),
        ("multiplicity (", ERROR, "Carga e multiplicidade incompatíveis", "O número de elétrons não permite a multiplicidade informada."),
        ("Out of memory", ERROR, "Memória insuficiente", "Reduza o número de processos ou ajuste %maxcore."),
        ("Not enough memory", ERROR, "Memória insuficiente", "Aumente %maxcore ou use menos processos."),
        ("No space left on device", ERROR, "Disco cheio", ""),
        ("vibrational frequency calculation will be performed on a non-stationary", WARN, "Frequências fora de um ponto estacionário", ""),
        ("Linear dependenc", WARN, "Dependência linear na base", "Comum com funções difusas. Confira o número de funções removidas."),
        ("Your calculation utilizes the pre-6.0", INFO, "Grade no estilo antigo do ORCA", ""),
    ],
    "Gaussian": [
        ("Convergence failure -- run terminated", ERROR, "SCF não convergiu", "Alternativas usuais: SCF=XQC ou SCF=YQC, Guess=Mix em camada aberta, partir de orbitais convergidos (Guess=Read) e conferir carga e multiplicidade."),
        ("Convergence criterion not met", WARN, "Critério do SCF não atingido", ""),
        ("Number of steps exceeded", ERROR, "Otimização atingiu o número máximo de passos", "Reinicie da última geometria (Geom=Check) ou calcule as constantes de força (Opt=CalcFC)."),
        ("Optimization stopped", ERROR, "Otimização interrompida", "A geometria final não é um ponto estacionário."),
        ("Linear angle in Tors", ERROR, "Ângulo linear em coordenada interna", "Reinicie da última geometria; Opt=Cartesian evita o problema."),
        ("FormBX had a problem", ERROR, "Falha nas coordenadas internas", "Reinicie da última geometria com Geom=Check."),
        ("Error in internal coordinate system", ERROR, "Falha nas coordenadas internas", "Reinicie da última geometria com Geom=Check."),
        ("The combination of multiplicity", ERROR, "Carga e multiplicidade incompatíveis", "O número de elétrons não permite a multiplicidade informada."),
        ("Atoms too close", ERROR, "Átomos próximos demais", ""),
        ("Small interatomic distances encountered", ERROR, "Átomos próximos demais", ""),
        ("QPErr", ERROR, "Erro de sintaxe na rota", ""),
        ("Out-of-memory error", ERROR, "Memória insuficiente", "Aumente %Mem."),
        ("could not allocate memory", ERROR, "Memória insuficiente", "Reduza %Mem abaixo da memória física ou use menos processos."),
        ("galloc:", ERROR, "Memória insuficiente", "Reduza %Mem abaixo da memória física ou use menos processos."),
        ("Erroneous write", ERROR, "Erro de escrita em disco", "Confira o espaço livre na pasta de rascunho."),
        ("No space left on device", ERROR, "Disco cheio", ""),
        ("Inaccurate quadrature in CalDSu", ERROR, "Grade de integração insuficiente", "Verifique a geometria; se estiver correta, use uma grade mais fina."),
        ("Wrong number of Negative eigenvalues", WARN, "Número inesperado de autovalores negativos na Hessiana", "Na busca de estado de transição, isso indica que a estrutura está longe da sela procurada."),
        ("Error termination", ERROR, "Término com erro", ""),
        ("imaginary frequencies (negative Signs)", INFO, "O Gaussian apontou frequências imaginárias", ""),
    ],
    "xTB": [
        ("FAILED TO CONVERGE GEOMETRY OPTIMIZATION", ERROR, "Otimização não convergiu", "Aumente --cycles ou reinicie de xtbopt.xyz."),
        ("abnormal termination of xtb", ERROR, "Término com erro", ""),
        ("Self consistent charge iterator did not converge", ERROR, "SCC não convergiu", "Alternativas: --etemp maior, --iterations maior e conferir carga e elétrons desemparelhados."),
        ("significant imaginary frequency", INFO, "O xTB apontou frequência imaginária significativa", ""),
    ],
    "CREST": [("abnormal termination", ERROR, "Término com erro", ""), ("WARNING: Change in topology detected", WARN, "Mudança de topologia no ensemble", "Confira se os confôrmeros ainda são a mesma molécula.")],
}
_KNOWN["PySCF"] = [("SCF not converged", ERROR, "SCF não convergiu", "")]

_CRIT = {"Energy change": "energia", "RMS gradient": "gradiente RMS", "MAX gradient": "gradiente máximo", "RMS step": "passo RMS", "MAX step": "passo máximo", "Maximum Force": "força máxima", "RMS Force": "força RMS",
         "Maximum Displacement": "deslocamento máximo", "RMS Displacement": "deslocamento RMS"}
_TIME = re.compile(r"(\d+(?:\.\d+)?)\s*(days?|hours?|minutes?|seconds?|msec|d|h|min|sec)\b", re.I)
_UNIT = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_GAUSS_LINK = {1: "Entrada", 101: "Leitura da geometria", 103: "Passo de otimização", 202: "Orientação e simetria", 301: "Base", 302: "Integrais de um elétron", 401: "Orbitais iniciais", 502: "SCF",
               508: "SCF quadrático", 601: "Análise de população", 701: "Derivadas de um elétron", 702: "Derivadas de dois elétrons", 703: "Derivadas de dois elétrons", 716: "Frequências e forças",
               801: "Preparação da correlação", 804: "Transformação de integrais", 906: "MP2", 913: "CCSD e MP4", 914: "Estados excitados", 1002: "Equações CPHF", 1101: "Derivadas (1101)", 1102: "Derivadas (1102)",
               1110: "Derivadas (1110)", 9999: "Encerramento", 123: "Passo do IRC", 607: "Análise NBO"}


def seconds(text):
    """Soma durações como '0 days 1 hours 2 minutes 3.4 seconds 500 msec'."""
    out = 0.0
    for v, u in _TIME.findall(text):
        out += float(v) * (0.001 if u.lower() == "msec" else _UNIT[u[0].lower()])
    return out


def _find_messages(L, program, rep):
    known = _KNOWN.get(program, [])
    seen = {}
    if known:
        rx = re.compile("|".join(re.escape(k[0]) for k in known))
        info = {k[0]: k for k in known}
        for i, ln in enumerate(L):
            m = rx.search(ln)
            if m is None:
                continue
            key = m.group()
            if key == "multiplicity (" and "impossible" not in ln:
                continue
            if key in seen:
                seen[key][1] += 1
                continue
            _, sev, title, tip = info[key]
            quote = ln.strip().strip("*").strip()
            msg = Message(sev, title, " ".join(t for t in (f"“{quote[:160]}”.", tip) if t), i + 1)
            seen[key] = [msg, 1]
            rep.messages.append(msg)
    for m, n in seen.values():
        if n > 1:
            m.title += f" ({n} ocorrências)"
    if program == "ORCA":
        for i, ln in enumerate(L):
            if ln.startswith("WARNING"):
                more = " ".join(q.replace("===>", "").strip(" :") for q in L[i + 1:i + 4] if q.strip().startswith("===>"))
                rep.messages.append(Message(INFO, "Aviso do ORCA", f"{ln[8:].strip(' :')}. {more}".strip(), i + 1))
            elif "INPUT FILE" in ln:
                break


def _timings(L, program, rep):
    if program == "ORCA":
        tot = {}
        for i, ln in enumerate(L):
            if ln.startswith("Timings for individual modules"):
                for j in range(i + 1, min(i + 40, len(L))):
                    m = re.match(r"^(\S.*?)\s*\.\.\.\s+(\d+\.\d+) sec", L[j])
                    if m and not m[1].startswith("Sum of"):
                        t = tot.setdefault(m[1].strip(), [0.0, j + 1])
                        t[0] += float(m[2])
                    elif L[j].startswith(("TOTAL RUN", "  ")) and L[j].strip():
                        break
            elif ln.startswith("TOTAL RUN TIME"):
                rep.wall = (rep.wall or 0) + seconds(ln)
            elif "parallel MPI-processes" in ln and rep.cores is None:
                rep.cores = int(re.search(r"with\s+(\d+)", ln)[1])
            elif "maxcore" in ln.lower() and rep.memory is None and (m := re.search(r"maxcore\s+(\d+)", ln, re.I)):
                rep.memory = f"{m[1]} MB por processo"
        rep.timings = [(k, *v) for k, v in tot.items()]
    elif program == "Gaussian":
        tot = {}
        for i, ln in enumerate(L):
            if ln.startswith(" Leave Link") and (m := re.match(r"\s*Leave Link\s+(\d+) at .*?elap:\s*(\d+\.\d*)", ln)):
                k = int(m[1])
                t = tot.setdefault(f"L{k}" + (f" {_GAUSS_LINK[k]}" if k in _GAUSS_LINK else ""), [0.0, i + 1])
                t[0] += float(m[2])
            elif "Job cpu time" in ln:
                rep.cpu = (rep.cpu or 0) + seconds(ln.split(":", 1)[1])
            elif "Elapsed time:" in ln:
                rep.wall = (rep.wall or 0) + seconds(ln.split(":", 1)[1])
            elif "Will use up to" in ln and rep.cores is None:
                rep.cores = int(re.search(r"up to\s+(\d+)", ln)[1])
            elif rep.memory is None and ln.lower().startswith(" %mem="):
                rep.memory = ln.strip()[5:]
        rep.timings = [(k, *v) for k, v in tot.items() if v[0] > 0]
    elif program == "CREST":
        a = next((i for i, ln in enumerate(L) if ln.strip() == "Wall Time Summary"), len(L))
        for i in range(a, min(a + 40, len(L))):
            if m := re.match(r"^ (\S.*?)\s+\.\.\.\s+(.*sec)", L[i]):
                rep.timings.append((m[1], seconds(m[2]), i + 1))
            elif "wall-time:" in L[i]:
                rep.wall = seconds(L[i].split("wall-time:")[1])
            elif "cpu-time:" in L[i]:
                rep.cpu = seconds(L[i].split("cpu-time:")[1])
    elif program == "xTB":
        name = None
        for i, ln in enumerate(L):
            if re.match(r"^ [\w /().-]+:$", ln):
                name = ln.strip(" :")
            elif "wall-time:" in ln and name:
                t = seconds(ln.split("wall-time:")[1])
                if name.lower() == "total":
                    rep.wall = t
                else:
                    rep.timings.append((name, t, i + 1))
            elif "cpu-time:" in ln and name and name.lower() == "total":
                rep.cpu = seconds(ln.split("cpu-time:")[1])
            elif "omp threads" in ln and rep.cores is None:
                rep.cores = int(num(ln.split(":")[1].split()[0]) or 0) or None
    rep.timings.sort(key=lambda t: -t[1])


_RULE = re.compile(r"^\s*([-=*#])\1{6,}\s*$")
_GAUSS_HEADS = ("Input orientation:", "Standard orientation:", "Z-Matrix orientation:", "SCF Done:", "Population analysis", "Mulliken charges", "Item               Value     Threshold", "Optimization completed",
                "Optimized Parameters", "Initial Parameters", "Harmonic frequencies", "- Thermochemistry -", "Excited State   1:", "SCF GIAO Magnetic shielding", "Isotropic Fermi Contact", "Natural Population Analysis",
                "SECOND ORDER PERTURBATION", "Normal termination", "Error termination", "IRC-IRC", "Summary of Optimized", "Summary of the potential surface scan", "Dipole moment", "SCF Polarizability")


def _sections(L, program, rep):
    out = []
    if program == "Gaussian":
        for i, ln in enumerate(L):
            for h in _GAUSS_HEADS:
                if h in ln:
                    out.append(("Ponto do IRC" if h == "IRC-IRC" else re.sub(r"\s+", " ", ln.strip(" !-:"))[:90], i + 1))
                    break
            if ln.startswith(" #") and i and _RULE.match(L[i - 1]):
                out.append(("Rota: " + ln.strip()[:80], i + 1))
    else:
        for i in range(1, len(L) - 1):
            a = L[i].strip().strip("|*").strip()
            if len(a) < 5 or len(a) > 90 or sum(c.isalpha() for c in a) < 0.5 * len(a):
                continue
            if _RULE.match(L[i - 1].strip("| ")) and _RULE.match(L[i + 1].strip("| ")):
                t = re.sub(r"(?<=\b\w) (?=\w\b)", "", a) if re.fullmatch(r"(\w )+\w", a) else a
                out.append((re.sub(r"\s+", " ", t).strip(" -=:"), i + 1))
    # Repetições seguidas (uma por ciclo) recebem numeração para o sumário continuar legível.
    count = {}
    for t, _ in out:
        count[t] = count.get(t, 0) + 1
    seen = {}
    for t, i in out:
        seen[t] = seen.get(t, 0) + 1
        rep.sections.append((f"{t} ({seen[t]} de {count[t]})" if count[t] > 1 else t, i))


def _input(L, program, rep):
    if program == "ORCA":
        a = next((i for i, ln in enumerate(L) if ln.strip() == "INPUT FILE"), None)
        if a is not None:
            out = []
            for ln in L[a:a + 20000]:
                if "****END OF INPUT****" in ln:
                    break
                m = re.match(r"^\|\s*\d+>\s?(.*)$", ln)
                if m:
                    out.append(m[1].rstrip())
            rep.input = "\n".join(out).strip() + "\n" if out else ""
    elif program == "Gaussian":
        out, i = [], 0
        for i, ln in enumerate(L[:3000]):
            if re.match(r"^ %\w+=", ln):
                out.append(ln.strip())
            if ln.startswith(" #") and _RULE.match(L[i - 1]):
                r = ""
                while i < len(L) and not _RULE.match(L[i]):
                    r += L[i][1:].rstrip("\n")
                    i += 1
                rep.input = "\n".join(out + [r.strip()]) + "\n"
                break
    elif program in ("xTB", "CREST"):
        rep.input = next((ln.split(":", 1)[1].strip() + "\n" for ln in L[:400] if ln.strip().startswith("program call")), "")
        if not rep.input:
            rep.input = next((L[i + 1].strip().lstrip("$ ") + "\n" for i, ln in enumerate(L[:400]) if ln.strip().startswith("Command line input")), "")


# Tabelas ------------------------------------------------------------------------------------------------------------

_NBO = re.compile(r"^\s*(\d+)\.\s+(\S+\s*\(\s*\d+\)[A-Za-z0-9\- ]*?)\s{2,}(\d+)\.\s+(\S+\s*\(\s*\d+\)[A-Za-z0-9\- ]*?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_ATOM = re.compile(r"[A-Z][a-z]?\s*(\d+)")


def _nbo_atoms(t):
    return [int(k) - 1 for k in _ATOM.findall(t.split(")", 1)[1])]


def _nbo(L, rep, n):
    e2 = Table("nbo_e2", "NBO: interações doador–aceptor E(2)", ["Doador", "Aceptor", "E(2) (kcal/mol)", "ΔE (Eh)", "F (Eh)"], note="Teoria de perturbação de segunda ordem na base NBO. Em camada aberta há uma lista por spin.")
    npa = None
    i = 0
    spin = 0
    total = sum("SECOND ORDER PERTURBATION THEORY ANALYSIS" in ln for ln in L)
    while i < len(L):
        ln = L[i]
        if "SECOND ORDER PERTURBATION THEORY ANALYSIS" in ln:
            spin += 1
            tag = {1: " α", 2: " β"}.get(spin, "") if total == 2 else ""
            blank = 0
            i += 5
            while i < len(L) and blank < 3 and "NATURAL BOND ORBITALS" not in L[i]:
                m = _NBO.match(L[i])
                if m:
                    a, b = re.sub(r"\s+", " ", m[2]).strip(), re.sub(r"\s+", " ", m[4]).strip()
                    e2.add([a + tag, b + tag, float(m[5]), float(m[6]), float(m[7])], i + 1, dict.fromkeys(_nbo_atoms(m[2]) + _nbo_atoms(m[4])))
                blank = blank + 1 if not L[i].strip() else 0
                i += 1
        elif "Summary of Natural Population Analysis" in ln and npa is None:
            q, sp = [], []
            j = i + 1
            while j < len(L) and not L[j].strip().startswith("-----") or j < i + 5:
                j += 1
            while j < min(len(L), i + 12) and not re.match(r"^\s+[A-Z][a-z]?\s+\d+\s+-?\d+\.\d+", L[j]):
                j += 1
            head = " ".join(L[i:j])
            while j < len(L) and (m := re.match(r"^\s+[A-Z][a-z]?\s+(\d+)\s+(-?\d+\.\d+)((?:\s+-?\d+\.\d+)+)", L[j])):
                q.append(float(m[2]))
                if "Spin" in head:
                    sp.append(float(m[3].split()[-1]))
                j += 1
            if q and (n is None or len(q) == n):
                npa = (np.array(q), np.array(sp) if sp else None, i + 1)
        i += 1
    if e2.rows:
        rep.tables.append(e2)
    return npa


def _couplings(L, rep):
    i = next((k for k, ln in enumerate(L) if "SUMMARY OF ISOTROPIC COUPLING CONSTANTS" in ln), None)
    t = Table("j", "RMN: constantes de acoplamento J", ["Átomo A", "Átomo B", "J (Hz)"], note="Pares com |J| ≥ 0,01 Hz.")
    if i is not None:
        j = i + 2
        cols = []
        while j < len(L):
            f = L[j].split()
            if f and len(f) % 2 == 0 and all(f[k].isdigit() for k in range(0, len(f), 2)) and f[1].isalpha() and "." not in L[j]:
                cols = [int(f[k]) for k in range(0, len(f), 2)]
            elif len(f) == len(cols) + 2 and f and f[0].isdigit():
                a = int(f[0])
                for b, v in zip(cols, f[2:]):
                    if b > a and abs(float(v)) >= 0.01:
                        t.add([a + 1, b + 1, float(v)], j + 1, (a, b))
            elif f:
                break
            j += 1
    for i, ln in enumerate(L):
        if "Total nuclear spin-spin coupling J (Hz):" in ln:
            j, cols = i + 1, []
            while j < len(L):
                f = L[j].split()
                if f and all(x.isdigit() for x in f):
                    cols = [int(x) - 1 for x in f]
                elif len(f) > 1 and f[0].isdigit() and all(num(x) is not None for x in f[1:]):
                    a = int(f[0]) - 1
                    for b, v in zip(cols, f[1:]):
                        if a > b and abs(num(v)) >= 0.01:
                            t.add([b + 1, a + 1, num(v)], j + 1, (b, a))
                else:
                    break
                j += 1
            break
    if t.rows:
        rep.tables.append(t)


def _hyperfine(L, rep):
    i = max((k for k, ln in enumerate(L) if "Isotropic Fermi Contact Couplings" in ln), default=None)
    if i is None:
        return
    t = Table("hfc", "RPE: acoplamento hiperfino isotrópico", ["Átomo", "Isótopo", "ua", "MHz", "Gauss", "10⁻⁴ cm⁻¹"])
    for j in range(i + 2, len(L)):
        m = re.match(r"^\s*(\d+)\s+([A-Z][a-z]?)\((\d+)\)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", L[j])
        if not m:
            break
        t.add([int(m[1]), f"{m[3]}{m[2]}", *(float(m[k]) for k in range(4, 8))], j + 1, (int(m[1]) - 1,))
    if t.rows:
        rep.tables.append(t)


def _internals(L, program, rep):
    if program != "Gaussian":
        return
    i = max((k for k, ln in enumerate(L) if "Optimized Parameters" in ln), default=None)
    final = i is not None
    if i is None:
        i = next((k for k, ln in enumerate(L) if "!    Initial Parameters    !" in ln), None)
    if i is None:
        return
    t = Table("internas", "Coordenadas internas " + ("otimizadas" if final else "iniciais"), ["Nome", "Tipo", "Átomos", "Valor", "Informação"], note="Å e graus. Clique em uma linha para destacar os átomos.")
    kind = {"R": "distância", "A": "ângulo", "D": "diedro", "L": "ângulo linear"}
    for j in range(i + 5, len(L)):
        m = re.match(r"^ !\s+(\S+)\s+([RADL])\(([\d,\-]+)\)\s+(-?\d+\.\d+)\s+(.*?)\s*!$", L[j])
        if not m:
            if L[j].strip().startswith("---") and t.rows:
                break
            continue
        ids = [int(k) - 1 for k in m[3].split(",") if int(k) > 0]
        t.add([m[1], kind[m[2]], "–".join(str(k + 1) for k in ids), float(m[4]), re.sub(r"\s+", " ", m[5])], j + 1, ids)
    if t.rows:
        rep.tables.append(t)


def _energies(L, program, rep):
    t = Table("energia", "Componentes da energia", ["Componente", "Valor (Eh)"], note="Do último SCF impresso.")
    if program == "ORCA":
        i = max((k for k, ln in enumerate(L) if ln.strip() == "TOTAL SCF ENERGY"), default=None)
        names = {"Nuclear Repulsion": "Repulsão nuclear", "Electronic Energy": "Energia eletrônica (sem repulsão nuclear)", "One Electron Energy": "Um elétron", "Two Electron Energy": "Dois elétrons", "Potential Energy": "Potencial",
                 "Kinetic Energy": "Cinética", "E(X)": "Troca (DFT)", "E(C)": "Correlação (DFT)", "E(XC)": "Troca e correlação (DFT)", "Dispersion correction": "Correção de dispersão", "CPCM Dielectric": "Dielétrico (CPCM)",
                 "SMD CDS": "Cavidade, dispersão e estrutura do solvente (SMD)", "Total Energy": "Total"}
        if i is not None:
            for j in range(i, min(i + 60, len(L))):
                a, _, b = L[j].partition(":")
                k = next((v for q, v in names.items() if a.strip().startswith(q)), None)
                if k and (v := FLOAT.search(b)):
                    t.add([k, float(v[0])], j + 1)
                if L[j].strip() == "SCF CONVERGENCE":
                    break
            for j in range(i, len(L)):
                if L[j].startswith("Dispersion correction") and (v := FLOAT.search(L[j][21:])):
                    t.add(["Correção de dispersão", float(v[0])], j + 1)
                    break
    elif program == "xTB":
        names = {"SCC energy": "SCC", "isotropic ES": "Eletrostática isotrópica", "anisotropic ES": "Eletrostática anisotrópica", "anisotropic XC": "Troca e correlação anisotrópica", "dispersion": "Dispersão", "repulsion energy": "Repulsão",
                 "Gsolv": "Solvatação (Gsolv)", "Gborn": "Born", "Gsasa": "Superfície acessível", "Ghb": "Ligação de hidrogênio com o solvente", "Gshift": "Deslocamento do estado padrão", "total energy": "Total"}
        i = max((k for k, ln in enumerate(L) if ":: total energy" in ln), default=None)
        if i is not None:
            for j in range(i, min(i + 25, len(L))):
                s = L[j].strip(" :").replace("->", "").strip()
                k = next((v for q, v in names.items() if s.startswith(q)), None)
                if k and (v := re.search(r"(-?\d+\.\d+)\s+Eh", s)):
                    t.add([k, float(v[1])], j + 1)
                if L[j].strip().startswith(":::") and j > i + 2:
                    break
    elif program == "Gaussian":
        i = max((k for k, ln in enumerate(L) if " KE=" in ln and "PE=" in ln), default=None)
        if i is not None:
            for k, name in (("KE", "Cinética"), ("PE", "Núcleo–elétron"), ("EE", "Dois elétrons")):
                if m := re.search(k + r"=\s*(-?\d*\.\d+D?[-+]?\d*)", L[i]):
                    t.add([name, num(m[1])], i + 1)
            for j in range(i, max(0, i - 400), -1):
                if "nuclear repulsion energy" in L[j]:
                    t.add(["Repulsão nuclear", num(L[j].split()[3])], j + 1)
                    break
    if len(t.rows) > 1:
        rep.tables.append(t)


def _states(L, program, rep):
    """Composição dos estados excitados em pares de orbitais."""
    t = Table("excitacoes", "Estados excitados: composição", ["Estado", "E (eV)", "De", "Para", "Peso (%)", "Coeficiente"], note="Peso = c² (ORCA, normalizado a 1) ou 2c² (Gaussian em camada fechada, normalizado a 1/2). Números de orbitais como no arquivo.")
    st = e = None
    if program == "ORCA":
        for i, ln in enumerate(L):
            if ln.startswith("STATE") and (m := re.match(r"^STATE\s+(\d+):\s+E=\s+\S+ au\s+(\S+) eV", ln)):
                st, e = int(m[1]), float(m[2])
            elif st and (m := re.match(r"^\s+(\d+[ab])\s*->\s*(\d+[ab])\s*:\s+(\d+\.\d+)(?:\s*\(c=\s*(-?\d+\.\d+)\))?", ln)):
                t.add([st, e, m[1], m[2], 100 * float(m[3]), None if m[4] is None else float(m[4])], i + 1)
            elif ln.strip() and not ln.startswith(" "):
                st = None
    elif program == "Gaussian":
        f = 200.0
        for i, ln in enumerate(L):
            if ln.startswith(" Excited State ") and (m := re.match(r"^ Excited State\s+(\d+):\s+(\S+)\s+(\S+) eV", ln)):
                st, e = int(m[1]), float(m[3])
                f = 200.0 if m[2].startswith(("Singlet", "Triplet")) else 100.0
            elif st and (m := re.match(r"^\s+(\d+[AB]?)\s*->\s*(\d+[AB]?)\s+(-?\d+\.\d+)", ln)):
                c = float(m[3])
                t.add([st, e, m[1], m[2], f * c * c, c], i + 1)
            elif not ln.strip():
                st = None
    if t.rows:
        rep.tables.append(t)


def _response(L, i, props):
    """Tensores α e β estáticos do resumo final do Gaussian."""
    from ..science import nlo
    axis = {"x": 0, "y": 1, "z": 2}
    a, b, static = np.full((3, 3), np.nan), np.full((3, 3, 3), np.nan), None
    for ln in L[i + 1:i + 60]:
        s = ln.split()
        if ln.strip().startswith("Beta("):
            static = "a" if ln.strip().startswith("Beta(0;0,0)") else ""
        elif ln.strip().startswith(("Second dipole", "Dipole orientation")) or "(dipole orientation)" in ln:
            break
        elif len(s) == 4 and re.fullmatch("[xyz]{2,3}", s[0]):
            k = tuple(axis[q] for q in s[0])
            if len(k) == 2 and static is None and np.isnan(a[k]):
                a[k] = a[k[::-1]] = num(s[1])
            elif len(k) == 3 and static:
                from itertools import permutations
                for p in permutations(k):
                    b[p] = num(s[1])
    mu = next((np.array([num(L[j + q].split()[1]) for q in (4, 5, 6)]) for j in range(i, max(0, i - 14), -1) if "Electric dipole moment (input orientation)" in L[j] and all(len(L[j + q].split()) == 4 for q in (4, 5, 6))), None)

    if np.isfinite(a).all():
        nlo.describe(_Sink(props), a, -b if np.isfinite(b).all() else None, mu, i + 1, nlo.GAUSSIAN)


class _Sink:
    def __init__(self, props):
        self.props = props

    def add(self, name, value, unit="", line=None, origin="arquivo", note=""):
        self.props[name] = Property(value, unit, line, origin, note)


def _archived_response(L, i, props):
    """O mesmo a partir do bloco de arquivo final, em versões que não imprimem o resumo."""
    from ..science import nlo
    text = ""
    for ln in L[i:i + 5000]:
        text += ln.rstrip("\n")[1:]
        if "@" in ln:
            break

    def read(key, n):
        m = re.search(r"[\\|]" + key + r"=([^\\|]+)", text)
        v = [num(q) for q in m[1].split(",")] if m else []
        return np.array(v) if len(v) == n else None
    a, b, mu = read("Polar", 6), read("HyperPolar", 10), read("Dipole", 3)
    if a is not None:
        nlo.describe(_Sink(props), a[[0, 1, 3, 1, 2, 4, 3, 4, 5]].reshape(3, 3), None if b is None else -nlo.unpack(b), mu, i + 1, nlo.GAUSSIAN)


def _numbers(L, program, props):
    """Diagnósticos numéricos: acrescenta a ``props`` {nome: Property}."""
    def last(key):
        return next((k for k in range(len(L) - 1, -1, -1) if key in L[k]), None)
    if program == "ORCA":
        for key, name, unit in (("Virial Ratio", "Razão virial", ""), ("N(Total)", "Elétrons integrados na grade", "e"), ("Isotropic polarizability :", "Polarizabilidade isotrópica", "bohr³"), ("T1 diagnostic", "Diagnóstico T1", ""),
                                ("Magnitude (Debye)", "Momento dipolar", "D")):
            i = last(key)
            v = None if i is None else FLOAT.findall(L[i].split(":" if ":" in L[i] else "...")[-1])
            if v:
                props.setdefault(name, Property(num(v[0]), unit, i + 1))
        i = last("Rotational constants in MHz")
        if i is not None and len(v := [num(x) for x in FLOAT.findall(L[i].split(":")[1])]) == 3:
            props.setdefault("Constantes rotacionais", Property(np.array(v), "MHz", i + 1))
    elif program == "Gaussian":
        i = last("Isotropic polarizability for W=")
        if i is not None:
            props.setdefault("Polarizabilidade isotrópica", Property(num(L[i].split()[-2]), "bohr³", i + 1))
        i = last("Alpha (input orientation)") or last("Alpha (dipole orientation)")
        if i is not None:
            _response(L, i, props)
        elif (i := last("1\\1\\")) is not None:
            _archived_response(L, i, props)
        i = last("-V/T=")
        if i is not None and (m := re.search(r"-V/T=\s*(\d+\.\d+)", L[i])):
            props.setdefault("Razão virial", Property(float(m[1]), "", i + 1))
        i = last("Rotational constants (GHZ):")
        if i is not None:
            v = [num(x) for x in re.findall(r"\d+\.\d+", L[i])]
            if len(v) == 3:
                props.setdefault("Constantes rotacionais", Property(np.array(v) * 1000, "MHz", i + 1))
        i = last("T1 Diagnostic")
        if i is not None:
            props.setdefault("Diagnóstico T1", Property(num(L[i].split("=")[1].split()[0]), "", i + 1))


def _derived(doc, rep):
    """Verificações sobre os dados já lidos."""
    M = rep.messages
    many = len(doc.calculations) > 1
    for c in doc.calculations:
        pre = f"{c.title}: " if many else ""

        def say(sev, title, detail="", line=None):
            M.append(Message(sev, pre + title, detail, line))
        if c.status == INCOMPLETE:
            say(WARN, "Arquivo sem término normal", "O cálculo ainda está em andamento ou foi interrompido sem mensagem de erro.", c.end_line)
        if c.value("Otimização") == "não convergida":
            miss = [k for k, (_, _, ok) in c.convergence[-1].items() if not ok] if c.convergence else []
            say(WARN, "Otimização não convergida", ("Critérios pendentes no último passo: " + ", ".join(_CRIT.get(m, m) for m in miss) + ".") if miss else "")
        s2, mult = c.value("⟨S²⟩"), c.multiplicity
        if isinstance(s2, float) and mult:
            s = (mult - 1) / 2
            ideal = s * (s + 1)
            if abs(s2 - ideal) > max(0.05, 0.1 * ideal):
                say(WARN, "Contaminação de spin", f"⟨S²⟩ = {s2:.4f}; o valor ideal para multiplicidade {mult} é {ideal:.4f}.".replace(".", ","), c.props["⟨S²⟩"].line)
        n, ne = c.value("Elétrons integrados na grade"), c.value("Número de elétrons")
        if n and ne and abs(n - ne) > 1e-3 * max(1, ne / 50):
            say(WARN, "Grade de integração pouco precisa", f"A densidade integrada dá {n:.5f} elétrons em vez de {ne}.".replace(".", ","), c.props["Elétrons integrados na grade"].line)
        t1 = c.value("Diagnóstico T1")
        if t1 and t1 > 0.02:
            say(WARN, "Diagnóstico T1 acima de 0,02", "Sugere caráter multirreferencial em camada fechada (Lee e Taylor, 1989). Em metais de transição usa-se limite maior.", c.props["Diagnóstico T1"].line)
        from ..science.vibrations import stationary_point
        p = stationary_point(c)
        if p is not None and (p.kind != "mínimo" or p.level == "warn"):
            say(WARN if p.level == "warn" else INFO, p.title, p.text, c.modes.line if c.modes is not None else c.line)
        if c.modes is not None and len(c.modes.freqs):
            low = [f for f in c.modes.freqs if 0 < f < 50]
            if low:
                say(INFO, f"{len(low)} modo(s) abaixo de 50 cm⁻¹", "A entropia harmônica desses modos é incerta; no painel Termoquímica há as correções quase harmônicas.", c.modes.line)
        for k, cyc in enumerate(c.scf_cycles):
            if len(cyc) >= 8:
                d = np.diff([e for _, e in cyc])[-8:]
                if (np.sign(d[1:]) != np.sign(d[:-1])).all() and np.abs(d).min() > 1e-5:
                    say(WARN, f"SCF oscilante no passo {k + 1}", "A energia alterna entre dois valores: tente deslocamento de níveis ou amortecimento.")
                    break
        g = c.orbitals.gap() if c.orbitals is not None else None
        if g is not None and g < 0:
            say(WARN, "LUMO abaixo do HOMO", "A ocupação não segue a ordem de energia (não Aufbau).", c.orbitals.line)
    order = {ERROR: 0, WARN: 1, INFO: 2}
    M.sort(key=lambda m: order[m.severity])


def _name(doc):
    p = doc.program.lower()
    return next((k for k in ("ORCA", "Gaussian", "CREST", "xTB", "PySCF") if k.lower() in p), doc.program)


def scan(lines, program, doc=None):
    """Monta o relatório a partir das linhas já lidas."""
    rep = Report()
    _find_messages(lines, program, rep)
    _timings(lines, program, rep)
    _sections(lines, program, rep)
    _input(lines, program, rep)
    n = next((len(c.frames[-1].numbers) for c in reversed(doc.calculations) if c.frames), None) if doc else None
    npa = _nbo(lines, rep, n)
    _energies(lines, program, rep)
    _states(lines, program, rep)
    _internals(lines, program, rep)
    _couplings(lines, rep)
    _hyperfine(lines, rep)
    if program.startswith(("Psi", "ADF", "AMS")):
        from .decomposition import bonding, sapt
        rep.tables += [t for t in ((sapt(lines) or (None, None))[1], bonding(lines)) if t is not None]
    props = {}
    _numbers(lines, program, props)
    if doc is not None and doc.calculations:
        def owner(line):
            for c in doc.calculations:
                if (c.line or 1) <= line <= (c.end_line or 10 ** 12):
                    return c
            return doc.calculations[-1]
        if npa is not None:
            c = owner(npa[2])
            c.charges.setdefault("NPA (NBO)", Property(npa[0], "e", npa[2]))
            if npa[1] is not None:
                c.spins.setdefault("NPA (NBO)", Property(npa[1], "e", npa[2]))
        for k, p in props.items():
            owner(p.line).props.setdefault(k, p)
        _derived(doc, rep)
    return rep


def attach(doc):
    """Relatório do documento, calculado uma vez. Devolve None quando não há texto original."""
    if getattr(doc, "report", None) is None:
        if doc.path is None or not doc.text or not doc.path.is_file():
            rep = Report()
            _derived(doc, rep)
        else:
            rep = scan(read_lines(doc.path), _name(doc), doc)
        doc.report = rep
    return doc.report


def duration(s):
    """'1 h 02 min', '3 min 20 s' ou '4,2 s'."""
    if s is None:
        return "—"
    if s < 60:
        return f"{s:.1f} s".replace(".", ",")
    m, r = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m} min {r:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h < 24 else f"{h // 24} d {h % 24} h"
