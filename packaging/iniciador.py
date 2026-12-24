"""Inicia o LQCViw com o Python e as bibliotecas do pacote, sem depender de nada instalado no sistema."""
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
# Só a biblioteca padrão e o que vem no pacote: um pandas ou SciPy do sistema, feito para outra versão do NumPy, quebraria a leitura.
sys.path[:] = [str(BASE / "lib"), *(p for p in sys.path if "dist-packages" not in p and "site-packages" not in p and Path(p) != BASE)]
os.environ.setdefault("LQCVIW_EXEMPLOS", str(BASE / "exemplos"))
if (BASE / "fontes").is_dir():
    os.environ.setdefault("LQCVIW_FONTES", str(BASE / "fontes"))
os.environ.setdefault("LQCVIW_PROGRAMAS", str(BASE / "python" / "Library" / "bin" if os.name == "nt" else BASE / "programas" / "bin"))
from lqcviw.cli import main  # noqa: E402

raise SystemExit(main())
