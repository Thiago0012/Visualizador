"""Tabelas e regras dos métodos pós-Hartree–Fock usadas também pela janela, sem depender do PySCF."""
import re

POST = ("MP2", "CCSD", "CCSD(T)")
MULTI = ("CASSCF",)
# (Z máximo, elétrons de caroço)
CORES = ((2, 0), (10, 2), (18, 10), (30, 18), (36, 28), (48, 36), (54, 46), (71, 54), (80, 68), (120, 78))
# base menor → (número cardinal, α do HF, β da correlação)
ALPHA_BETA = {"cc-pvdz": (2, 4.42, 2.46), "cc-pvtz": (3, 5.46, 3.05), "aug-cc-pvdz": (2, 4.30, 2.51), "aug-cc-pvtz": (3, 5.79, 3.05)}
CBS = {"": "não", "same": "o método nas duas bases", "delta": "MP2 nas duas bases + correção na menor"}


def is_post(method):
    return method.upper() in POST


def is_multi(method):
    return method.upper() in MULTI


def larger_basis(basis):
    """Próxima base da série de Dunning."""
    b = basis.lower()
    if b not in ALPHA_BETA:
        raise ValueError("a extrapolação de base exige cc-pVDZ, cc-pVTZ, aug-cc-pVDZ ou aug-cc-pVTZ como base menor")
    return re.sub(r"v([dt])z", lambda m: "v" + {"d": "t", "t": "q"}[m[1]] + "z", b)


def validate(job, elements=()):
    """ValueError com o que impede este cálculo pós-HF, multirreferência ou de acoplamento."""
    o, m = job.options, job.method.upper()
    if o.get("stable") and (job.task != "sp" or is_post(m) or is_multi(m)):
        raise ValueError("a busca da solução SCF estável vale para energia com HF ou DFT")
    if job.task == "j":
        if job.multiplicity < 3:
            raise ValueError("a multiplicidade informada é a do spin alto e precisa ser pelo menos 3")
        if is_post(m) or is_multi(m):
            raise ValueError("o acoplamento por quebra de simetria usa HF ou DFT")
    if not (is_post(m) or is_multi(m)):
        return
    if job.solvent:
        raise ValueError(f"{job.method} com o PySCF está disponível só em fase gasosa")
    if o.get("disp"):
        raise ValueError(f"{job.method} já descreve a dispersão; desligue a correção D3 ou D4")
    if is_post(m):
        if job.task not in ("sp", "inter", "opt", "scan"):
            raise ValueError(f"{job.method} está disponível para energia, energia de interação, otimização e varredura; para as demais tarefas use HF ou DFT")
        if job.task in ("opt", "scan") and m == "CCSD(T)":
            raise ValueError("a otimização está disponível com MP2 e CCSD; use essa geometria para a energia CCSD(T)")
        if job.task in ("opt", "scan") and o.get("cbs"):
            raise ValueError("a extrapolação de base vale para energia em geometria fixa")
        if o.get("cbs"):
            larger_basis(job.basis)
            if o["cbs"] == "delta" and m == "MP2":
                raise ValueError("a correção na base menor exige CCSD ou CCSD(T)")
    else:
        if job.task != "sp":
            raise ValueError("CASSCF está disponível para energia em geometria fixa")
        if "avas" in o:
            labels = [t.strip() for t in o["avas"].split(",") if t.strip()]
            if not labels:
                raise ValueError("informe os orbitais atômicos do espaço ativo, por exemplo C 2pz ou Fe 3d")
            for t in labels:
                g = re.fullmatch(r"(\d*)\s*([A-Z][a-z]?)\s*\d[spdf][a-z0-9^+-]*", t)
                if g is None:
                    raise ValueError(f"orbital atômico não reconhecido: {t}. Escreva o elemento e o orbital, como C 2pz; para um só átomo, escreva antes o número dele, como 1 Fe 3d")
                if g[2] not in elements:
                    raise ValueError(f"não há {g[2]} na estrutura")
        else:
            e, n = o.get("electrons", 0), o.get("orbitals", 0)
            if not 1 <= n <= 14:
                raise ValueError("o espaço ativo deve ter de 1 a 14 orbitais")
            if e < 1 or e > 2 * n or (e - job.multiplicity + 1) % 2 or e < job.multiplicity - 1:
                raise ValueError(f"{e} elétrons em {n} orbitais não formam um espaço ativo com multiplicidade {job.multiplicity}")
            if o.get("active") and len(set(o["active"])) != n:
                raise ValueError(f"a lista de orbitais ativos precisa ter {n} números diferentes")
