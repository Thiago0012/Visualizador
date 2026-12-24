"""Dump do LAMMPS sem elementos, sistemas periódicos grandes e ligações ao longo da trajetória."""
from itertools import product

import numpy as np
import pytest

from lqcviw.core.bonding import _cutoff_table, _periodic_neighbors, perceive
from lqcviw.core.model import Frame
from lqcviw.io import lammps
from lqcviw.io.registry import load
from lqcviw.io.trajectory import NeedsTopology
from lqcviw.render import scene
from lqcviw.science import crystal

L = 11.306


def gaas(n=2):
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cell = np.concatenate([np.concatenate([base, base + 0.25]) + s for s in product(range(n), repeat=3)]) / n
    return np.tile([1] * 4 + [2] * 4, n ** 3), cell


def write(path, cols="id type xs ys zs", frames=2, head="", rows=None, box=None):
    t, s = gaas()
    with open(path, "w") as f:
        f.write(head)
        for k in range(frames):
            f.write(f"ITEM: TIMESTEP\n{k * 100}\nITEM: NUMBER OF ATOMS\n{len(t)}\nITEM: BOX BOUNDS pp pp pp\n" + (box or f"1.0 {1 + L}\n" * 3) + f"ITEM: ATOMS {cols}\n")
            for i in np.random.default_rng(k).permutation(len(t)):
                v = {"id": i + 1, "type": t[i], "element": ("Ga", "As")[t[i] - 1], "mass": (69.723, 74.9216)[t[i] - 1]}
                v |= dict(zip(("xs", "ys", "zs"), s[i])) | dict(zip("xyz", 1 + s[i] * L)) | (rows or {})
                f.write(" ".join(str(v[c]) for c in cols.split()) + "\n")
    return path


def symbols(doc):
    return doc.calculations[0].frames[0].symbols


def test_dump_pergunta_os_elementos_e_aceita_a_escolha(tmp_path):
    p = write(tmp_path / "a.lammpstrj")
    with pytest.raises(lammps.NeedsElements) as e:
        load(p)
    assert e.value.types == [1, 2]
    said = lammps.pack({1: "Ga", 2: "As"})
    assert lammps.unpack(said) == {1: "Ga", 2: "As"}
    d = load(p, topology=said)
    c = d.calculations[0]
    assert symbols(d)[:8] == ["Ga"] * 4 + ["As"] * 4 and len(c.frames) == 2 and c.path.x.tolist() == [0, 100]
    assert np.allclose(c.frames[1].coords, gaas()[1] * L) and len(perceive(c.frames[0])) == 128


@pytest.mark.parametrize("name, text", [
    ("sistema.data", "x\n\n64 atoms\n2 atom types\n\nMasses\n\n1 69.723 # Ga\n2 74.9216\n\nAtoms # atomic\n\n1 1 0 0 0\n"),
    ("in.gaas", "units metal\nmass 1 69.72\nmass 2 74.92\nrun 0\n"),
    ("in.gaas", "pair_style tersoff\npair_coeff * * &\n GaAs.tersoff Ga As\n"),
    ("roda.in", "pair_coeff * * GaAs.sw Ga As # comentário\ndump_modify 1 sort id element Ga As every 10\n")])
def test_elementos_dos_vizinhos(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    d = load(write(tmp_path / "a.lammpstrj"))
    assert symbols(d)[0] == "Ga" and symbols(d)[4] == "As" and name in d.format


def test_vizinhos_em_desacordo_ou_incompletos_nao_valem(tmp_path):
    p = write(tmp_path / "a.lammpstrj")
    (tmp_path / "in.um").write_text("mass 1 69.72\n")
    with pytest.raises(lammps.NeedsElements) as e:
        load(p)
    assert e.value.found == {1: "Ga"}
    (tmp_path / "in.dois").write_text("mass 1 69.72\nmass 2 74.92\n")
    (tmp_path / "in.tres").write_text("mass 1 28.08\nmass 2 12.01\n")
    with pytest.raises(lammps.NeedsElements):
        load(p)
    (tmp_path / "a.data").write_text("Masses\n\n1 28.0855\n2 12.011\n\nAtoms\n")      # mesmo nome: é o deste dump
    assert symbols(load(p))[0] == "Si"


def test_colunas_do_dump(tmp_path):
    assert symbols(load(write(tmp_path / "e.lammpstrj", "id element x y z")))[4] == "As"
    d = load(write(tmp_path / "m.lammpstrj", "id type mass x y z"))
    assert symbols(d)[0] == "Ga" and np.allclose(d.calculations[0].frames[0].coords, gaas()[1] * L)
    with pytest.raises(NeedsTopology):
        load(write(tmp_path / "s.lammpstrj", "id x y z"))
    with pytest.raises(Exception, match="posições"):
        load(write(tmp_path / "n.lammpstrj", "id type"))
    p = write(tmp_path / "c.lammpstrj", "id type element x y z", rows={"element": "C"})
    assert any("carbono" in w for w in load(p).warnings)
    d = load(write(tmp_path / "v.lammpstrj", "id element x y z vx vy vz ix iy iz", head="ITEM: UNITS\nmetal\nITEM: TIME\n0.5\n",
                   rows={"vx": 1, "vy": 0, "vz": 0, "ix": 1, "iy": 0, "iz": 0}))
    f = d.calculations[0].frames[0]
    assert f.velocities[0].tolist() == [1, 0, 0] and f.info["tempo_ps"] == 0.5 and np.isclose(f.coords[0, 0], L)


def test_dump_cortado_e_leitura_com_salto(tmp_path, monkeypatch):
    p = write(tmp_path / "a.lammpstrj", "id element x y z", frames=5)
    raw = p.read_bytes()
    (tmp_path / "b.lammpstrj").write_bytes(raw[:-900])
    d = load(tmp_path / "b.lammpstrj")
    assert len(d.calculations[0].frames) == 4 and any("incompleto" in w for w in d.warnings)
    monkeypatch.setattr(lammps, "MAX_BYTES", 64 * 24 * 2.6)
    d = load(p)
    assert d.calculations[0].path.x.tolist() == [0, 200, 400] and any("3 de 5" in w for w in d.warnings)


def test_massas():
    assert [lammps.by_mass(m) for m in (1.008, 2.014, 12.011, 14.007, 15.9994, 196.97)] == [1, 1, 6, 7, 8, 79]
    assert [lammps.by_mass(m) for m in (0.012, 14.027, 15.035, 72.0)] == [0, 0, 0, 0]       # CH₂, CH₃ e grão grosso não são elementos


def test_vizinhos_periodicos_iguais_a_forca_bruta():
    rng = np.random.default_rng(3)
    cell = np.array([[7.0, 0, 0], [1.5, 6.5, 0], [-1, 0.8, 8.0]])
    f = Frame(rng.choice([6, 8, 14, 31], 40), rng.uniform(-0.6, 1.7, (40, 3)) @ cell, cell, (True, True, False))
    t = _cutoff_table(f.numbers)
    got, d = _periodic_neighbors(f, t)
    want = set()
    for i, j in product(range(40), repeat=2):
        for s in product(range(-4, 5), range(-4, 5), (0,)):
            r = np.linalg.norm(f.coords[j] + np.array(s) @ cell - f.coords[i])
            if i < j and 0.4 < r <= t[f.numbers[i], f.numbers[j]]:
                want.add((i, j, s))
    seen = {(i, j, s) if i < j else (j, i, tuple(-v for v in s)) for i, j, s in got if i != j}
    assert seen == want and len(d) == len(got)
    assert np.allclose(d, [np.linalg.norm(f.coords[j] + np.array(s) @ cell - f.coords[i]) for i, j, s in got])


def test_ligacao_acompanha_o_atomo_que_cruza_a_borda():
    t, s = gaas()
    cell = np.eye(3) * L
    a = Frame(np.where(t == 1, 31, 33), s @ cell, cell, (True,) * 3)
    b = perceive(a)
    q = a.copy(coords=((s + 0.6) % 1) @ cell)
    n = crystal.reshift(q, b, a)
    d = [np.linalg.norm(q.coords[k.b] + np.array(k.shift) @ cell - q.coords[k.a]) for k in n]
    assert np.allclose(d, L / 2 * np.sqrt(3) / 4) and sum(k.shift != m.shift for k, m in zip(n, b)) > 10
    assert [k.shift for k in crystal.reshift(a, n, q)] == [k.shift for k in b]


@pytest.mark.parametrize("cor", [True, False])
@pytest.mark.parametrize("rep", ["ballstick", "stick", "wire"])
def test_desenho_em_bloco_igual_ao_individual(cor, rep):
    t, s = gaas(3)
    cell = np.eye(3) * L * 1.5
    f = Frame(np.where(t == 1, 31, 33), s @ cell, cell, (True,) * 3)
    b = perceive(f)
    assert len(b) > 400 and {k.kind for k in b} == {"coordination"}
    for k in b[::3]:
        k.kind = "covalent"
    st = scene.Style()
    st.two_color = cor
    vis, reps = np.ones(len(t), bool), np.array([rep] * len(t))
    rgba = np.random.default_rng(0).random((len(t), 4)).astype("f4")
    whole = scene._bonds(st, f, b, vis, reps, rgba, scene.Scene())
    parts = np.concatenate([scene._bonds(st, f, b[k:k + 300], vis, reps, rgba, scene.Scene()) for k in range(0, len(b), 300)])
    key = lambda q: q[np.lexsort(np.round(q[:, :7], 3).T)]
    assert whole.shape == parts.shape and np.allclose(key(whole), key(parts), atol=1e-4)


DATA = "LAMMPS\n\n3 atoms\n2 atom types\n\n0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\n{}Atoms{}\n\n{}"
MASSES = "Masses\n\n1 15.9994\n2 1.008\n\n"


@pytest.mark.parametrize("style, row, q", [
    (" # atomic", "{i} {t} {x} 0 0", None), ("", "{i} {t} {x} 0 0 0 0 0", None), ("", "{i} {t} -0.8 {x} 0 0", -0.8), (" # charge", "{i} {t} 0 {x} 0 0 0 0 1", 0),
    ("", "{i} 1 {t} {x} 0 0", None), ("", "{i} 1 {t} -0.8 {x} 0 0", -0.8), (" # sphere", "{i} {t} 1.0 2.5 {x} 0 0", None), (" # hybrid", "{i} {t} {x} 0 0 -0.8 1", None),
    (" # electron", "{i} {t} -0.8 0 1.0 {x} 0 0", -0.8), (" # meu comentário", "{i} 1 {t} {x} 0 0", None)])
def test_estilos_do_arquivo_de_dados(tmp_path, style, row, q):
    (tmp_path / "a.data").write_text(DATA.format(MASSES, style, "".join(row.format(i=i, t=t, x=x) + "\n" for i, t, x in ((3, 2, 2.5), (1, 1, 1.5), (2, 2, 0.5)))))
    c = load(tmp_path / "a.data").calculations[0]
    assert c.frames[0].symbols == ["O", "H", "H"] and c.frames[0].coords[:, 0].tolist() == [1.5, 0.5, 2.5]
    assert (c.charges["LAMMPS"].value[0] if c.charges else None) == q


def test_dados_com_rotulos_de_tipo_e_sem_massas(tmp_path):
    rows = "1 OW 1.5 0 0\n2 HW 0.5 0 0\n3 HW 2.5 0 0\n"
    p = tmp_path / "a.data"
    p.write_text(DATA.format("Atom Type Labels\n\n1 OW\n2 HW\n\nMasses\n\nOW 15.9994\nHW 1.008\n\n", " # atomic", rows))
    assert load(p).calculations[0].frames[0].symbols == ["O", "H", "H"]
    p.write_text(DATA.format("", " # atomic", rows.replace("OW", "1").replace("HW", "2")))
    with pytest.raises(lammps.NeedsElements):
        load(p)
    assert load(p, topology="tipos:1=O,2=H").calculations[0].frames[0].symbols == ["O", "H", "H"]


def test_registro_com_colunas_em_outra_ordem(tmp_path):
    import gzip

    from lqcviw.io import columns
    text = "LAMMPS (2 Aug 2023)\nPer MPI rank memory allocation (min/avg/max) = 3 | 3 | 3 Mbytes\n   Time   Temp\n 0 300\n 1 310\n 2 305\nLoop time of 1\n"
    (tmp_path / "log.lammps").write_text(text)
    with gzip.open(tmp_path / "log.lammps.gz", "wt") as f:
        f.write(text)
    for n in ("log.lammps", "log.lammps.gz"):
        t = columns.read(tmp_path / n)
        assert t[0].names == ["Time", "Temp"] and t[0].data.shape == (3, 2)
