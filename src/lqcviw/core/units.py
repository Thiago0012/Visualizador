"""Constantes CODATA 2022 e conversões explícitas. Armazenamento interno: Å, Eh, cm⁻¹, u."""
import math

BOHR = 0.529177210544            # Å
HARTREE_EV = 27.211386245981
HARTREE_KJ = 2625.4996394799     # kJ/mol
KCAL = 4.184
HARTREE_KCAL = HARTREE_KJ / KCAL
HARTREE_CM = 219474.63136314
EV_CM = HARTREE_CM / HARTREE_EV
EV_NM = 1239.8419843320026
AU_DEBYE = 2.541746473
KB = 1.380649e-23                # J/K
H = 6.62607015e-34               # J s
C = 299792458.0                  # m/s
NA = 6.02214076e23
R = KB * NA                      # J/(mol K)
AMU = 1.66053906892e-27          # kg
ME_AMU = 1 / 1822.888486209      # u por massa do elétron
ATM = 101325.0

ENERGY = {"Eh": 1.0, "eV": HARTREE_EV, "kcal/mol": HARTREE_KCAL, "kJ/mol": HARTREE_KJ, "cm⁻¹": HARTREE_CM}


def convert(value, source, target):
    """Converte energia entre as unidades de ENERGY."""
    return value / ENERGY[source] * ENERGY[target]


def sci(value, digits=0):
    """Notação científica tipográfica: 1,7·10⁻¹³."""
    if not value or not math.isfinite(value):
        return fmt(value, digits)
    m, e = f"{value:.{digits}e}".split("e")
    return fmt(float(m), digits) + "·10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def fmt(value, digits=2):
    """Número com sinal tipográfico e vírgula decimal (pt-BR)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    t = f"{value:.{digits}f}"
    if float(t) == 0:           # sem "−0,00"
        t = t.lstrip("-")
    return t.replace("-", "−").replace(".", ",")


def many(n, text):
    """'1 sela certificada', '2 selas certificadas'."""
    return f"{n} " + (text if n == 1 else " ".join(w + "s" for w in text.split()))
