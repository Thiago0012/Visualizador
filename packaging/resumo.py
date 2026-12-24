"""Resume tudo o que o programa instalado lê nos exemplos, para comparar versões e sistemas.

Uso: resumo.py PASTA_DO_PROGRAMA [REFERÊNCIA]. Com a referência (resumo-exemplos.txt), termina com erro se algum valor lido for outro.
"""
import os
import re
import sys
from pathlib import Path

BASE = Path(sys.argv[1])
sys.path[:] = [str(BASE / "lib"), *(p for p in sys.path if "dist-packages" not in p and "site-packages" not in p)]
from lqcviw.io.registry import load  # noqa: E402

show = lambda v: "-" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)
sys.stdout.reconfigure(encoding="utf-8", newline="\n")
lines = []


def out(*a):
    lines.append(" ".join(map(str, a)))
    print(lines[-1])


for p in sorted((BASE / "exemplos").rglob("*"), key=lambda p: p.relative_to(BASE).as_posix()):
    if not p.is_file():
        continue
    name = p.relative_to(BASE).as_posix()
    try:
        d = load(p)
    except Exception as exc:
        out(name, "| não lido:", type(exc).__name__)
        continue
    out(name, "|", d.format)
    for c in d.calculations:
        f = c.frames[-1] if c.frames else None
        size = "-" if f is None else f"{f.formula} {len(c.frames)} {abs(f.coords).sum():.4f}"
        modes = "-" if c.modes is None else f"{len(c.modes.freqs)} {sum(c.modes.freqs):.3f}"
        out("   ", c.kind, "|", c.status, "|", size, "|", show(None if c.energy is None else float(c.energy)), "|", modes, "|", ",".join(sorted(c.props)), "|", *(k for k in ("charges", "bond_orders", "orbitals", "transitions", "shieldings", "path", "wavefunction", "volume", "network", "dos", "bands") if getattr(c, k) is not None and getattr(c, k) is not False and not (isinstance(getattr(c, k), dict) and not getattr(c, k))), "|", len(c.warnings))
number = re.compile(r"-?\d+\.\d+")


def same(a, b):
    """Mesmo texto e mesmos números, a menos de duas unidades na última casa mostrada."""
    if number.sub("#", a) != number.sub("#", b):
        return False
    return all(abs(float(x) - float(y)) <= 2.1 * 10.0 ** -len(y.split(".")[1]) for x, y in zip(number.findall(a), number.findall(b), strict=True))


status = 0
if len(sys.argv) > 2:
    ref = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
    bad = [(a, b) for a, b in zip(lines, ref, strict=False) if not same(a, b)]
    for a, b in bad:
        print(f"DIFERENTE\n  aqui:       {a}\n  referência: {b}")
    status = int(bool(bad) or len(lines) != len(ref))
    print(f"Comparação com a referência: {len(lines)} linhas de {len(ref)}, {len(bad)} diferentes, {sum(a == b for a, b in zip(lines, ref, strict=False))} idênticas")
sys.stdout.flush()
os._exit(status)
