"""Cargas ajustadas ao potencial e extremos do potencial na superfície molecular."""
from pathlib import Path

import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.units import HARTREE_KCAL
from lqcviw.io.wfn import read_molden
from lqcviw.science import electrostatics as es

pytest.importorskip("pyscf")


def wave(tmp_path, atom, basis="6-31g(d)", charge=0):
    from pyscf import gto, scf
    from pyscf.tools import molden
    mf = scf.RHF(gto.M(atom=atom, basis=basis, charge=charge, verbose=0)).run()
    molden.from_scf(mf, str(tmp_path / "a.molden"))
    c = read_molden(Path(tmp_path / "a.molden"), lambda _: None).calculations[0]
    return c.wavefunction, c.frames[-1], np.linalg.norm(mf.dip_moment(verbose=0))


def test_cargas_da_agua_e_do_metanol(tmp_path):
    """HF/6-31G(d): valores usuais da água, próximos de −0,80 e +0,40; o dipolo das cargas reproduz o da função de onda."""
    w, f, mu = wave(tmp_path, "O 0 0 .1173;H 0 .7572 -.4692;H 0 -.7572 -.4692")
    for s in es.SCHEMES:
        q = es.fit(w, s, 0, f, perceive(f)).value
        assert np.allclose(q, [-0.80, 0.40, 0.40], atol=0.01) and abs(q.sum()) < 1e-9
        assert abs(np.linalg.norm(q @ f.coords) * 4.80320 - mu) < 0.08
    w, f, _ = wave(tmp_path, "C -0.0469 0.6618 0;O -0.0469 -0.7381 0;H -1.0929 0.9691 0;H 0.4380 1.0715 0.8893;H 0.4380 1.0715 -0.8893;H 0.8615 -1.0385 0")
    q = es.fit(w, "RESP", 0, f, perceive(f)).value
    assert np.ptp(q[2:5]) < 1e-9 and abs(q[1] + 0.65) < 0.04 and abs(q[5] - 0.42) < 0.02            # H do CH₃ equivalentes


def test_carga_total_do_ion(tmp_path):
    w, f, _ = wave(tmp_path, "O 0 0 0;H 0 0 .96", "6-31+g(d)", -1)
    assert abs(es.fit(w, "CHELPG", -1, f, []).value.sum() + 1) < 1e-9


def test_sigma_hole_do_cf3br(tmp_path):
    w, f, _ = wave(tmp_path, "C 0 0 0;Br 0 0 1.923;F 1.248 0 -0.455;F -0.624 1.0808 -0.455;F -0.624 -1.0808 -0.455", "def2-svp")
    r = es.surface_potential(w, f)
    p, v, a = r.maxima[0]
    assert a == 1 and 18 < v * HARTREE_KCAL < 32 and np.linalg.norm(p[:2]) < 0.15 and p[2] > 3.5      # no prolongamento da ligação C–Br
    assert {q[2] for q in r.minima[:3]} == {2, 3, 4} and 0 < r.stats["nu"] <= 0.25


def test_persistencia_descarta_ondulacao():
    x = np.linspace(0, 1, 60)
    g = np.array([[i * 60 + j, i * 60 + j + 1, i * 60 + j + 60] for i in range(59) for j in range(59)] + [[i * 60 + j + 1, i * 60 + j + 61, i * 60 + j + 60] for i in range(59) for j in range(59)])
    a, b = np.meshgrid(x, x)
    v = (np.exp(-((a - .25) ** 2 + (b - .5) ** 2) / .01) + .8 * np.exp(-((a - .75) ** 2 + (b - .5) ** 2) / .01) + 1e-3 * np.sin(40 * a) * np.sin(40 * b)).ravel()
    e = es.extrema(v, g, 0.05)
    assert len(e) == 2 and v[e[0]] > v[e[1]]
