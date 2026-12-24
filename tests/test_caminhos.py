"""IRC, NEB, varreduras e otimizações de qualquer programa: leitura e mapa tridimensional."""
import numpy as np
import pytest

from lqcviw.core.elements import SYMBOLS
from lqcviw.core.model import Frame
from lqcviw.io import text_paths
from lqcviw.io.registry import load
from lqcviw.science import pathmap


@pytest.fixture(scope="module")
def irc(abrir):
    """IRC HCN → HNC calculado com o PySCF."""
    return next(c.path for c in abrir("hcn_hnc/irc/resultado.lqcres").calculations if c.path is not None)


def rows(f):
    return [(SYMBOLS[z], *x) for z, x in zip(f.numbers, f.coords)]


def xyz(frames, comment, sep=""):
    return sep.join(f"{len(f.numbers)}\n{comment(f)}\n" + "".join(f"{s:<3}{a:14.8f}{b:14.8f}{c:14.8f}\n" for s, a, b, c in rows(f)) for f in frames)


# Arquivos de caminho gravados à parte -----------------------------------------------------------------

@pytest.mark.parametrize("name, kind", [("calc_MEP_trj.xyz", "neb"), ("calc_IRC_Full_trj.xyz", "irc"), ("calc_IRC_F_trj.xyz", "irc"), ("calc_trj.xyz", "opt"), ("xtbscan.log", "scan"),
                                        ("calc_MEP_ALL_trj.xyz", "md"), ("neb_md.xyz", "md"), ("nebulosa.xyz", "md"), ("quadros.xyz", "md")])
def test_tipo_do_caminho_pelo_nome(tmp_path, irc, name, kind):
    comment = (lambda f: "quadro") if kind == "md" else (lambda f: f"Coordinates from ORCA-job calc E {f.energy:.9f}")
    (tmp_path / name).write_text(xyz(irc.frames[::8], comment))
    p = load(tmp_path / name).calculations[0].path
    assert p.kind == kind and len(p.frames) == len(irc.frames[::8])
    if kind != "md":
        np.testing.assert_allclose(p.energies, irc.energies[::8], atol=1e-8)


def test_allxyz_do_orca(tmp_path, irc):
    (tmp_path / "calc.allxyz").write_text(xyz(irc.frames[::8], lambda f: f"Scan Step 1 E {f.energy:.9f}", ">\n"))
    c = load(tmp_path / "calc.allxyz").calculations[0]
    assert len(c.frames) == len(irc.frames[::8]) and np.allclose([f.energy for f in c.frames], irc.energies[::8])


# Saídas que o cclib não monta --------------------------------------------------------------------------

def test_irc_do_psi4(tmp_path, irc):
    out = ["Psi4"]
    order = sorted(range(len(irc.x)), key=lambda k: abs(irc.x[k]))[:9]         # como no arquivo: da sela para fora
    n = {k: k - irc.ts for k in order}
    for k in order:
        out += ["@IRC", f"@IRC  **** Point {n[k]:2d} on IRC path is optimized ****", f"@IRC    Final energy:            {irc.energies[k]:.13f}", f"@IRC    Arc path distance:         {abs(irc.x[k]):.13f}",
                "@IRC    Linear path distance:      0.0", "@IRC", "@IRC    Cartesian Geometry (in Angstrom)", *(f"@IRC       {s} {a:15.10f} {b:15.10f} {c:15.10f}" for s, a, b, c in rows(irc.frames[k])), "@IRC", "@IRC"]
    (tmp_path / "psi4.out").write_text("\n".join(out) + "\n")
    p = text_paths.find(tmp_path / "psi4.out", "Psi4")
    keep = sorted(order)
    assert p.kind == "irc" and p.x[p.ts] == 0 and p.frames[p.ts].label == "Estado de transição"
    np.testing.assert_allclose(p.x, irc.x[keep] - irc.x[irc.ts], atol=1e-9)
    np.testing.assert_allclose(p.energies, irc.energies[keep], atol=1e-12)
    assert max(np.abs(f.coords - irc.frames[k].coords).max() for f, k in zip(p.frames, keep)) < 1e-9


def qchem(irc, wrong=0.0):
    """Os dois sentidos, cada ponto aceito seguido da tentativa seguinte, como no rpath."""
    out, t = [], irc.ts
    geometry = lambda x: ["             Standard Nuclear Orientation (Angstroms)", "    I     Atom           X                Y                Z", " " + "-" * 64,
                          *(f"    {i + 1}      {s} {a:18.10f}{b:18.10f}{c:18.10f}" for i, (s, a, b, c) in enumerate(x)), " " + "-" * 64]
    for sign in (1, -1):
        for n in range(6):
            k = t + sign * n
            f = irc.frames[k]
            out += geometry([(s, a + 0.3, b, c) for s, a, b, c in rows(f)]) + [" Total energy in the final basis set =     -1.0000000000"]           # tentativa recusada
            out += geometry(rows(f)) + [f" Total energy in the final basis set =     {irc.energies[k] + wrong:.10f}", " Reaction path following.  The coordinates are cartesian              ",
                                        f" Step {n + 1:3d} E=    {irc.energies[k]:.6f} |G|=  0.000088 S_lin= 0.0000 S_tot= {abs(irc.x[k] - irc.x[t]):.4f}"]
            if n == 0:
                out.append(f" In first_irc_step: ISign =           {sign:2d}")
    return "\n".join(out) + "\n"


def test_irc_do_qchem(tmp_path, irc):
    (tmp_path / "q.out").write_text(qchem(irc))
    p = text_paths.find(tmp_path / "q.out", "QChem")
    a = slice(irc.ts - 5, irc.ts + 6)
    assert p.kind == "irc" and p.ts == 5 and [f.label for f in p.frames[4:7]] == ["Ponto −1", "Estado de transição", "Ponto 1"]
    np.testing.assert_allclose(p.x, irc.x[a] - irc.x[irc.ts], atol=1e-4)
    np.testing.assert_allclose(p.energies, irc.energies[a], atol=1e-9)
    assert max(np.abs(f.coords - g.coords).max() for f, g in zip(p.frames, irc.frames[a])) < 1e-9
    (tmp_path / "q.out").write_text(qchem(irc, 1e-3))           # energia do ponto não bate com a da geometria: nada é afirmado
    assert text_paths.find(tmp_path / "q.out", "QChem") is None


@pytest.mark.parametrize("name, n, ts", [("QChem/QChem5.3/ts_30_irc.out", 76, 35), ("Psi4/Psi4-0.5/sample_opt-irc-2.out", 25, 24)])
def test_irc_real(abrir, name, n, ts):
    p = abrir(name).calculations[-1].path
    assert p.kind == "irc" and len(p.frames) == n and p.ts == ts == int(np.argmax(p.energies)) and (np.diff(p.x) > 0).all()
    assert max(np.abs(a.coords - b.coords).max() for a, b in zip(p.frames, p.frames[1:])) < 0.08        # nenhum salto entre vizinhos


# Mapa ---------------------------------------------------------------------------------------------------

def turned(f, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return Frame(f.numbers, f.coords @ (q * np.sign(np.linalg.det(q))).T + seed, energy=f.energy)


def test_mapa_nao_depende_da_orientacao(irc):
    (a,), s = pathmap.lay([irc.frames])
    (b,), t = pathmap.lay([[turned(f, k + 1) for k, f in enumerate(irc.frames)]])
    np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(s, t, atol=1e-9)
    assert 0.9 < sum(s) <= 1 + 1e-12
    (c, d), _ = pathmap.lay([irc.frames, irc.frames[::-1]])      # o mesmo caminho ao contrário cai nos mesmos pontos
    np.testing.assert_allclose(c, d[::-1], atol=1e-12)


def test_mapa_de_caminho_longo_igual_ao_curto(irc):
    """Com muitas geometrias, o plano vem do produto interno; o resultado é o da decomposição direta."""
    many = [f for f in irc.frames for _ in range(7)]
    assert len(many) > 400
    (a,), s = pathmap.lay([irc.frames])
    (b,), t = pathmap.lay([many])
    np.testing.assert_allclose(b[::7], a, atol=1e-7)
    np.testing.assert_allclose(s, t, atol=1e-9)


def test_mapa_de_cristal_sem_saltos_de_borda():
    """Um átomo que atravessa a face da célula continua no lugar: o mapa não vê o salto nem a translação do conjunto."""
    cell, x = np.diag([4.0, 5.0, 6.0]), np.array([[0.1, 0.0, 0.0], [2.0, 2.5, 3.0], [1.0, 1.0, 1.0]])
    move = [np.array([[-0.05 * k, 0, 0], [0, 0, 0], [0, 0.02 * k, 0]]) for k in range(8)]
    plain = [Frame(np.array([3, 9, 1]), x + m, cell, (True,) * 3) for m in move]
    wrapped = [Frame(f.numbers, (f.coords + 0.3 * k) % np.diag(cell), cell, (True,) * 3) for k, f in enumerate(plain)]
    (a,), _ = pathmap.lay([plain])
    (b,), _ = pathmap.lay([wrapped])
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert pathmap.reason(plain) is None


def test_quando_nao_ha_mapa(irc, abrir):
    assert "três geometrias" in pathmap.reason(irc.frames[:2])
    assert "dois átomos" in pathmap.reason(abrir("hf_varredura/resultado.lqcres").calculations[0].frames)
    assert "número de átomos" in pathmap.reason([*irc.frames[:3], Frame(np.array([1, 1]), np.eye(3)[:2])])
    assert "grande demais" in pathmap.reason([Frame(np.ones(6000, int), np.zeros((6000, 3)))] * 4)


def test_varreduras_de_volta_completa_fecham_no_mapa(abrir):
    """Diedro varrido por 360°: o começo e o fim são a mesma forma, seja do ORCA, do Gaussian ou do xTB."""
    for name in ("butano_diedro_xtb/calc.out", "ORCA/basicORCA5.0/dvb_scan.out", "Gaussian/basicGaussian16/dvb_scan_relaxed.log"):
        try:
            p = abrir(name).calculations[-1].path
        except pytest.skip.Exception:
            continue
        (a,), s = pathmap.lay([p.frames])
        span = np.ptp(a, axis=0).max()
        assert p.kind == "scan" and np.linalg.norm(a[0] - a[-1]) < 0.05 * span and sum(s) > 0.9, name
