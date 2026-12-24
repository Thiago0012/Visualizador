"""Comparação de deslocamentos com o experimento e DP4."""
import numpy as np
import pytest
from scipy.stats import norm

from lqcviw.io.registry import load
from lqcviw.science import assignment as A

Z = np.array([6, 6, 6, 8, 1, 1, 1])


def test_leitura_da_lista():
    r = A.parse("C1 ; 128,5\n# comentário\nC2-3: 30.1 ppm\nH5, H6 H7 ; −0,4\n", Z)
    assert r == [(6, [0], 128.5), (6, [1, 2], 30.1), (1, [4, 5, 6], -0.4)]
    for t, m in (("C5 ; 1", "é H, não C"), ("C9 ; 1", "não tem o átomo 9"), ("C1 ; 1\nC1 ; 2", "duas linhas"), ("C1, H5 ; 2", "mesmo elemento"), ("carbono", "escreva")):
        with pytest.raises(ValueError, match=m):
            A.parse(t, Z)


def test_regressao_remove_erro_sistematico():
    exp = np.array([10.0, 50, 90, 170])
    f = A.fit(1.05 * exp - 3, exp)
    assert np.isclose(f.slope, 1.05) and np.isclose(f.intercept, -3) and f.mae < 1e-9 and np.isclose(f.r2, 1)


def test_dp4_e_o_produto_das_caudas():
    a, b = np.array([1.0, -2.0]), np.array([3.0, 0.5])
    p = A.dp4([{6: a}, {6: b}], {6: 2.0, 1: .2})
    raw = [np.prod(2 * norm.cdf(-np.abs(e) / 2.0)) for e in (a, b)]
    assert np.allclose(p[None], np.array(raw) / sum(raw)) and np.allclose(p[6], p[None])


def test_media_dos_equivalentes():
    d = A.calculated([(0, 100.0, 0), (4, 30.0, 0), (5, 31.0, 0)], [(6, [0], 0), (1, [4, 5], 0)], {6: 190.0, 1: 32.0})
    assert np.allclose(d, [90, 1.5])


def test_crotonaldeido_distingue_os_isomeros(arq):
    """Referência sintética: os deslocamentos calculados do isômero E com escala e ruído conhecidos. O DP4 devolve E, não Z."""
    c = [load(arq(f"crotonaldeido_rmn/{k}/resultado.lqcres")).calculations[-1] for k in "EZ"]
    z = c[0].frames[-1].numbers
    assert (z == c[1].frames[-1].numbers).all()
    rows = [(int(z[a]), [a], 0.0) for a in range(len(z)) if z[a] in (1, 6)]
    d = [A.calculated(q.shieldings.value, rows, q.references) for q in c]
    r = np.random.default_rng(3)
    exp = 0.96 * d[0] + 0.3 + r.normal(0, [1.0 if q[0] == 6 else 0.08 for q in rows])
    e = []
    for v in d:
        e.append({k: A.fit(v[[q[0] == k for q in rows]], exp[[q[0] == k for q in rows]]).errors for k in (6, 1)})
    assert A.dp4(e)[None][0] > 0.95


def test_linhas_sem_valor_nao_contam():
    assert A.parse("C1 ;      # calculado: 20,31\nC2 ; 30", Z) == [(6, [1], 30.0)]
