"""Localiza arquivos reais: exemplos/, vendor/cclib/data, benchmarks/data e, se definido, LQCVIW_CORPUS. Ausência = teste ignorado."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PLACES = [ROOT / "exemplos", ROOT / "vendor/cclib/data", ROOT / "benchmarks/data", *(Path(p) for p in os.environ.get("LQCVIW_CORPUS", "").split(os.pathsep) if p)]


@pytest.fixture(scope="session")
def arq():
    def find(name):
        for p in PLACES:
            if (p / name).exists():
                return p / name
        pytest.skip(f"arquivo de validação ausente: {name}")
    return find


@pytest.fixture(scope="session")
def abrir(arq):
    from functools import lru_cache

    from lqcviw.io.registry import load
    return lru_cache(24)(lambda name: load(arq(name)))
