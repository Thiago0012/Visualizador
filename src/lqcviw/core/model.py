"""Modelo de dados: documento → cálculos → quadros e propriedades com origem rastreável.

Ausente é sempre ``None``. Nenhum leitor preenche um valor que o arquivo não contém.
Unidades: posições em Å, energias em Eh, frequências em cm⁻¹, massas em u.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .elements import SYMBOLS, formula

# Estados de um cálculo
OK, FAILED, INCOMPLETE, UNKNOWN = "concluído", "falhou", "incompleto", "não informado"


@dataclass
class Bond:
    a: int
    b: int
    order: float = 1.0
    kind: str = "covalent"      # covalent | aromatic | coordination | ionic | metallic | partial | hbond | contact
    source: str = "geometria"   # arquivo | Mayer | Wiberg | geometria | modo imaginário | usuário
    note: str = ""
    shift: tuple = (0, 0, 0)    # translação de célula aplicada ao átomo b

    @property
    def inferred(self):
        return self.source not in ("arquivo", "usuário")


class Bonds(list):
    """Lista de ligações que não muda, com os mesmos dados em vetores. Serve a sistemas grandes, desenhados a cada quadro."""
    __slots__ = ("_data",)

    @property
    def data(self):
        """(átomos (M, 2), translações (M, 3), ordens, tipos)."""
        if getattr(self, "_data", None) is None:
            self._data = (np.array([(q.a, q.b) for q in self], int).reshape(-1, 2), np.array([q.shift for q in self], int).reshape(-1, 3),
                          np.array([q.order for q in self], float), np.array([q.kind for q in self], object))
        return self._data

    def moved(self, k, shift):
        """As mesmas ligações com outras translações: ``shift`` traz todas, e ``k`` diz quais mudaram."""
        out = Bonds(self)
        for i, s in zip(k.tolist(), shift[k].tolist()):
            q = self[i]
            out[i] = Bond(q.a, q.b, q.order, q.kind, q.source, q.note, tuple(s))
        pairs, _, order, kind = self.data
        out._data = pairs, shift, order, kind
        return out


@dataclass(eq=False)
class Frame:
    numbers: np.ndarray
    coords: np.ndarray
    cell: np.ndarray | None = None
    pbc: tuple = (False, False, False)
    energy: float | None = None         # Eh
    label: str = ""
    line: int | None = None             # linha de origem no arquivo (base 1)
    info: dict = field(default_factory=dict)
    bonds: list | None = None           # conectividade explícita do arquivo
    gradient: np.ndarray | None = None  # Eh/bohr
    velocities: np.ndarray | None = None  # Å/ps

    def __post_init__(self):
        self.numbers = np.asarray(self.numbers, dtype=np.int16)
        self.coords = np.asarray(self.coords, dtype=float)
        if self.coords.shape != (len(self.numbers), 3):
            raise ValueError("coordenadas e átomos incompatíveis")
        if not np.isfinite(self.coords).all():
            raise ValueError("coordenadas não finitas")
        if self.cell is not None:
            self.cell = np.asarray(self.cell, float).reshape(3, 3)

    @property
    def symbols(self):
        return [SYMBOLS[z] for z in self.numbers]

    @property
    def formula(self):
        return formula(self.numbers)

    @property
    def periodic(self):
        return self.cell is not None and any(self.pbc)

    def copy(self, **changes):
        data = dict(numbers=self.numbers.copy(), coords=self.coords.copy(),
                    cell=None if self.cell is None else self.cell.copy(), pbc=self.pbc, energy=self.energy,
                    label=self.label, line=self.line, info=dict(self.info),
                    bonds=None if self.bonds is None else [Bond(**vars(b)) for b in self.bonds])
        data.update(changes)
        return Frame(**data)


@dataclass(eq=False)
class Property:
    """Valor extraído ou derivado, com unidade, origem e linha do arquivo."""
    value: object
    unit: str = ""
    line: int | None = None
    origin: str = "arquivo"     # arquivo | derivado
    note: str = ""
    file: Path | None = None    # arquivo da linha, quando o documento reúne vários


@dataclass(eq=False)
class Modes:
    """Modos normais. ``vectors`` são deslocamentos cartesianos normalizados (M, N, 3)."""
    freqs: np.ndarray
    vectors: np.ndarray | None = None
    ir: np.ndarray | None = None          # km/mol
    raman: np.ndarray | None = None       # Å⁴/u
    reduced_mass: np.ndarray | None = None
    symmetry: list | None = None
    frame: Frame | None = None
    line: int | None = None
    origin: str = "arquivo"
    lines: list | None = None
    depolarization: np.ndarray | None = None        # razão de despolarização Raman, luz plano-polarizada
    vcd: np.ndarray | None = None          # força rotatória vibracional, 10⁻⁴⁴ esu² cm²
    phonon: bool = False    # modos de um cristal em um ponto q
    file: Path | None = None
    limit: float = 50.0     # cm⁻¹: abaixo disso, uma frequência imaginária pode ser só ruído de grade, SCF ou geometria

    @property
    def imaginary(self):
        """Índices com autovalor negativo da Hessiana (impressos como números negativos), do maior ao menor módulo."""
        return sorted((i for i, f in enumerate(self.freqs) if f < 0), key=lambda i: self.freqs[i])

    @property
    def significant(self):
        return [i for i in self.imaginary if -self.freqs[i] >= self.limit]

    @property
    def residual(self):
        return [i for i in self.imaginary if -self.freqs[i] < self.limit]


@dataclass(eq=False)
class Orbitals:
    """Energias de orbitais por spin (Eh). Coeficientes ficam em ``science.wavefunction``."""
    alpha: np.ndarray
    occ_alpha: np.ndarray
    beta: np.ndarray | None = None
    occ_beta: np.ndarray | None = None
    line: int | None = None
    sym_alpha: list | None = None
    sym_beta: list | None = None
    file: Path | None = None

    def spin(self, beta=False):
        return (self.beta, self.occ_beta) if beta else (self.alpha, self.occ_alpha)

    @property
    def fractional(self):
        """Orbitais naturais: as ocupações não são inteiras e as energias não definem um gap."""
        return any(o is not None and bool((np.abs(o - np.round(o)) > 1e-3).any()) for o in (np.asarray(q) if q is not None else None for q in (self.occ_alpha, self.occ_beta)))

    def homo(self, beta=False):
        e, occ = self.spin(beta)
        if e is None:
            return None
        occ = np.asarray(occ)
        found = np.flatnonzero(occ > (0.5 * occ.max() if self.fractional else 1e-3)) if len(occ) else ()
        return int(found[-1]) if len(found) else None

    def gap(self, beta=False):
        """E(LUMO) − E(HOMO) em Eh, ou None quando não há virtuais ou ocupações fracionárias."""
        h, e = self.homo(beta), self.spin(beta)[0]
        if h is None or h + 1 >= len(e) or self.fractional:
            return None
        return float(e[h + 1] - e[h])


@dataclass(eq=False)
class Transitions:
    """Estados excitados: energia (cm⁻¹), força do oscilador e força rotatória (10⁻⁴⁰ cgs)."""
    energies: np.ndarray
    osc: np.ndarray | None = None
    rot: np.ndarray | None = None
    labels: list | None = None
    line: int | None = None
    parts: list | None = None           # por estado: [(spin 0 ou 1, ocupado, virtual, peso)], orbitais a partir de 0
    amps: list | None = None            # por estado: [(spin, ocupado, virtual, coeficiente com sinal)]; em camada fechada, a soma dos quadrados inclui os dois spins
    soc: object = None                  # Transitions depois do acoplamento spin–órbita
    mix: list | None = None             # por estado com spin–órbita: [(raiz, spin, Ms, peso)], nos estados sem o acoplamento
    couplings: list | None = None       # [(raiz tripleto, raiz singleto, módulo em cm⁻¹)] de ⟨T|H_SO|S⟩, a partir de 1; singleto 0 é o fundamental
    nto: list | None = None             # por estado: arquivo Molden com os orbitais naturais de transição, ou None
    file: Path | None = None


@dataclass(eq=False)
class Path_:
    """Caminho ordenado de quadros: irc | neb | scan | opt | md | ensemble."""
    kind: str
    frames: list
    x: np.ndarray | None = None
    x_label: str = ""
    energies: np.ndarray | None = None  # Eh
    ts: int | None = None
    note: str = ""
    scan: list | None = None            # [(rótulo, valores)] das coordenadas varridas, uma por dimensão


@dataclass(eq=False)
class Calculation:
    title: str = "Cálculo"
    kind: str = "estrutura"
    frames: list = field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = None
    method: str | None = None
    basis: str | None = None
    solvation: str | None = None
    status: str = UNKNOWN
    line: int | None = None
    end_line: int | None = None
    props: dict = field(default_factory=dict)          # nome → Property
    charges: dict = field(default_factory=dict)        # esquema → Property(array)
    spins: dict = field(default_factory=dict)
    bond_orders: dict = field(default_factory=dict)    # esquema → Property({(i,j): valor})
    modes: Modes | None = None
    orbitals: Orbitals | None = None
    transitions: Transitions | None = None
    shieldings: Property | None = None                 # [(átomo, isotrópica, anisotropia)]
    convergence: list = field(default_factory=list)    # [{critério: (valor, limiar, atingido)}]
    scf_cycles: list = field(default_factory=list)     # [[(ciclo, energia Eh)]]
    path: Path_ | None = None
    wavefunction: object = None
    volume: object = None
    network: object = None
    dos: object = None          # io.periodic.StateDensity
    cohp: object = None         # io.lobster.Bonding
    bands: object = None        # io.periodic.Bands
    warnings: list = field(default_factory=list)
    reactivity: object = None   # science.reactivity.Reactivity
    correlation: dict | None = None     # {"post": …}, {"cas": …} ou {"j": …}, como gravado pelo executor pós-HF do LQCViw
    strain: object = None       # science.strain.Strain
    nocv: object = None         # science.nocv.Channels
    nics: list | None = None    # [(átomos do anel, (NICS(0), NICS(0)zz, NICS(1), NICS(1)zz))] em ppm
    references: dict | None = None      # número atômico → blindagem isotrópica do TMS no mesmo nível, ppm
    sought: str | None = None   # "sela" ou "mínimo", quando a entrada diz o que a otimização procurava
    connects: str | None = None     # de uma sela: os mínimos que o próprio programa afirma que ela liga, e como verificou

    def add(self, name, value, unit="", line=None, origin="arquivo", note=""):
        if value is not None:
            self.props[name] = Property(value, unit, line, origin, note)

    def value(self, name):
        p = self.props.get(name)
        return None if p is None else p.value

    @property
    def energy(self):
        """Última energia eletrônica total impressa (Eh)."""
        v = self.value("Energia eletrônica")
        if v is not None:
            return v
        return next((f.energy for f in reversed(self.frames) if f.energy is not None), None)

    @property
    def level(self):
        parts = [p for p in (self.method, self.basis) if p]
        text = "/".join(parts)
        return f"{text} ({self.solvation})" if text and self.solvation else (text or None)

    @property
    def is_ts(self):
        """Uma única frequência imaginária acima do limite de ruído. Caracteriza a sela, não a conectividade reacional.

        Uma imaginária pequena e isolada só conta como sela quando o cálculo procurava uma: selas de rotação são planas.
        """
        m = self.modes
        if m is None:
            return False
        return len(m.significant) == 1 or not m.significant and len(m.residual) == 1 and self.sought == "sela"

    @property
    def reaction_mode(self):
        """Índice do modo de reação de uma sela de primeira ordem, ou None."""
        return self.modes.imaginary[0] if self.is_ts else None


GENERIC = {"control", "coord", "mos", "alpha", "beta", "basis", "energy", "gradient", "calc", "resultado", "orbitais", "mol", "output", "out", "log", "job", "orca", "xtb", "gaussian", "input", "outcar", "contcar", "poscar", "xdatcar", "vasprun", "chgcar", "network", "opt", "freq", "xtbopt", "crest_conformers"}


def display_name(path):
    """Nome do arquivo, com a pasta quando o nome não o distingue de outros (calc.out, OUTCAR…)."""
    path = Path(path)
    folder = path.absolute().parent.name
    return f"{folder}/{path.name}" if path.name.split(".")[0].lower() in GENERIC and folder else path.name


@dataclass(eq=False)
class Document:
    path: Path | None
    program: str = ""
    version: str = ""
    format: str = ""
    calculations: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    name: str = ""
    text: bool = True      # o arquivo original pode ser exibido como texto
    report: object = None  # ``io.report.Report``, calculado sob demanda
    topology: str | None = None     # arquivo que forneceu os elementos de uma trajetória binária
    bundle: object = None   # io.bundle.Bundle, quando o documento reúne vários arquivos
    main: Calculation | None = None     # cálculo mostrado ao abrir; sem ele, vale a regra de ``first_structure``

    def __post_init__(self):
        if self.path is not None:
            self.path = Path(self.path)
        if not self.name:
            self.name = display_name(self.path) if self.path else "Sem título"

    @property
    def stem(self):
        """Nome curto para novos arquivos: a pasta, quando o arquivo tem nome genérico."""
        return self.name.split("/")[0] if "/" in self.name else Path(self.name).stem

    @property
    def frames(self):
        return [f for c in self.calculations for f in c.frames]

    def origin(self, calc):
        """Documento do arquivo de onde veio um cálculo: o próprio, ou o do arquivo principal dele em um conjunto."""
        return self if self.bundle is None else self.bundle.origins.get(id(calc), self)

    def sources(self):
        """Arquivos lidos: o do documento e, em um conjunto, os que o formam."""
        return [p for p in (self.path, *(self.bundle.files() if self.bundle is not None else ())) if p is not None]

    def first_structure(self):
        """Cálculo e geometria mostrados ao abrir: a rede de rotas, quando existe, ou o último cálculo com geometria."""
        if self.main is not None and self.main.frames:
            return self.main, self.main.frames[-1]
        for c in self.calculations:
            if c.network is not None and c.frames:
                return c, c.frames[-1]
        for c in reversed(self.calculations):
            if c.frames:
                return c, c.frames[-1]
        return None, None


class Cancelled(Exception):
    """A operação foi cancelada pelo usuário."""


class ReadError(ValueError):
    """Arquivo reconhecido, porém ilegível ou sem dados utilizáveis."""
