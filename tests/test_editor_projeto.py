"""Editor, projetos, sessão e geração de entradas."""
import numpy as np
import pytest

from lqcviw.core.bonding import perceive
from lqcviw.core.geometry import measure
from lqcviw.core.model import Frame
from lqcviw.editor import build
from lqcviw.editor.session import EditSession, from_zmatrix, parse_coordinates, zmatrix, zmatrix_text
from lqcviw.engines import inputs
from lqcviw.engines.base import Job


@pytest.fixture
def aspirina(abrir):
    f = abrir("moleculas/aspirina.xyz").first_structure()[1]
    return EditSession(f, perceive(f))


def test_desfazer_refazer_todas_as_operacoes(aspirina):
    e = aspirina
    ref = e.state
    ops = [lambda: e.set_element([0], 7), lambda: e.delete([1, 2]), lambda: e.add_atom(8, [9, 9, 9]), lambda: e.mirror(), lambda: e.align_axes(), lambda: e.center(),
           lambda: e.duplicate([0, 1, 2]), lambda: e.move([0, 1], [1, 0, 0]), lambda: e.rotate([0, 1, 2], [0, 0, 1], 30), lambda: e.remove_hydrogens(), lambda: e.add_hydrogens(),
           lambda: e.freeze([1]), lambda: e.constrain((0, 1), 1.5), lambda: e.set_charge(1, 2), lambda: e.set_bond(0, 5, 2.0), lambda: e.reperceive()]
    for op in ops:
        op()
    n = len(e.undo_stack)
    last = e.state
    while e.undo():
        pass
    assert e.state is ref and len(e.redo_stack) == n
    while e.redo():
        pass
    assert e.state is last


def test_hidrogenios_ida_e_volta(aspirina):
    f0 = aspirina.frame.formula
    n = aspirina.remove_hydrogens()
    assert n == 8
    assert aspirina.add_hydrogens() == n and aspirina.frame.formula == f0
    x = aspirina.frame.coords
    d = np.linalg.norm(x[:, None] - x, axis=2) + np.eye(len(x)) * 9
    assert d.min() > 0.9


def test_todos_os_fragmentos():
    lib = build.library()
    assert len(lib) >= 20
    for name in lib:
        e = EditSession(Frame([6, 1, 1, 1, 1], np.vstack([[0, 0, 0], np.array(build.GEOMETRIES["tetraédrica"][1]) * 1.09])))
        if name == "Dióxido de carbono":        # sem hidrogênio: só pode ser inserido solto
            with pytest.raises(ValueError):
                e.attach_fragment(name, 4)
            continue
        e.attach_fragment(name, 4)
        x = e.frame.coords
        d = np.linalg.norm(x[:, None] - x, axis=2) + np.eye(len(x)) * 9
        assert d.min() > 0.7, name
        from lqcviw.core.bonding import molecules
        assert len({tuple(m) for m in molecules(len(x), e.bonds)}) == 1, name


@pytest.mark.parametrize("geo", list(build.GEOMETRIES))
def test_complexos(geo):
    n = len(build.GEOMETRIES[geo][1])
    lig = next((k for k in build.library() if "aqua" in k.lower()), None)
    if lig is None:
        pytest.skip("sem ligante aqua")
    z, x, b = build.complex_(26, geo, [lig] * n)
    assert z[0] == 26 and list(z).count(8) == n
    d = np.linalg.norm(np.array(x)[1:] - x[0], axis=1)
    assert (d > 1.5).all()


def test_coordenadas_internas(aspirina):
    e = aspirina
    rot = None
    from lqcviw.engines.forcefield import rotatable
    try:
        rot = rotatable(e.frame, e.bonds)
    except ImportError:
        pytest.skip("RDKit ausente")
    ids = tuple(rot[0]) if len(rot[0]) == 4 else tuple(rot[0][0])
    before = e.frame.coords.copy()
    e.set_internal(ids, 77.0)
    assert np.isclose(measure(e.frame.coords, ids), 77, atol=1e-6)
    bonds = [(b.a, b.b) for b in e.bonds]
    assert np.allclose([measure(e.frame.coords, q) for q in bonds], [measure(before, q) for q in bonds])
    e.set_internal(bonds[-1], 1.234)
    assert np.isclose(measure(e.frame.coords, bonds[-1]), 1.234)


def test_anel_nao_e_rompido():
    from lqcviw.engines.forcefield import from_smiles
    f, b, *_ = from_smiles("C1CCCCC1")
    e = EditSession(f, b)
    with pytest.raises(ValueError, match="anel"):
        e.set_internal((0, 1), 1.9)


def test_matriz_z(aspirina):
    f = aspirina.frame
    z, x = from_zmatrix(zmatrix_text(zmatrix(f, aspirina.bonds)))
    from lqcviw.core.geometry import kabsch
    assert (z == f.numbers).all() and kabsch(x, f.coords)[2] < 1e-4
    with pytest.raises(ValueError):
        from_zmatrix("C\nH 5 1.0")
    z, x = parse_coordinates("2\n\nH 0 0 0\nCl 0 0 1,27\n")
    assert list(z) == [1, 17] and x[1, 2] == 1.27


def test_espelho_gera_enantiomero():
    pytest.importorskip("rdkit")
    from lqcviw.engines.forcefield import from_smiles
    f, b, *_ = from_smiles("C[C@H](N)C(=O)O")
    e = EditSession(f, b)
    def chir(x):
        c = next(i for i in range(len(f.numbers)) if f.numbers[i] == 6 and sorted(f.numbers[j] for q in b for j in ((q.b,) if q.a == i else (q.a,) if q.b == i else ())) == [1, 6, 6, 7])
        n = sorted((j for q in b for j in ((q.b,) if q.a == c else (q.a,) if q.b == c else ())), key=lambda j: (f.numbers[j], j))
        return np.sign(np.linalg.det(x[n[1:]] - x[c]))
    s = chir(f.coords)
    e.mirror()
    assert chir(e.frame.coords) == -s


def test_carga_e_spin():
    e = EditSession(Frame([8, 1], [[0, 0, 0], [0, 0, .97]]), charge=0, multiplicity=2)
    assert e.spin_consistent
    e.set_charge(-1, 1)
    assert e.spin_consistent
    e.set_charge(0, 1)
    assert not e.spin_consistent


def test_projeto_e_sessao(arq, abrir, tmp_path):
    from lqcviw.project.store import Project, Session, pack_edit, unpack_edit
    p = Project(name="Teste")
    p.add(abrir("etilenoglicol_xtb/calc.out"), "xTB")
    p.add(abrir("hcn_hnc/ts/resultado.lqcres"), "HCN")
    p.notes = "observações com acentuação"
    p.save(tmp_path / "t.lqcproj")
    q = Project.load(tmp_path / "t.lqcproj")
    assert len(q.entries) == 2 and q.notes == p.notes and set(q.groups()) >= {"xTB", "HCN"}
    assert not q.changed() and len(q.search("hcn")) >= 1
    s = Session(tmp_path / "s.json")
    f = abrir("cristais/nacl.vasp").first_structure()[1]
    e = EditSession(f, [])
    e.freeze([1])
    e.constrain((0, 4), 2.8)
    s.write({"edits": [pack_edit(e)]})
    d = s.read()
    g = unpack_edit(d["edits"][0])
    assert np.allclose(g.frame.coords, f.coords) and np.allclose(g.frame.cell, f.cell)
    assert g.state.frozen == {1} and g.state.constraints == (((0, 4), 2.8),)
    (tmp_path / "s.json").write_text("{corrompido")
    assert s.read() is None


def test_projeto_detecta_original_alterado(tmp_path):
    from lqcviw.io.registry import load
    from lqcviw.project.store import Project
    f = tmp_path / "a.xyz"
    f.write_text("1\n\nHe 0 0 0\n")
    p = Project(name="x")
    p.add(load(f))
    assert not p.changed()
    f.write_text("1\n\nNe 0 0 0\n")
    assert p.changed()


W = Frame([8, 1, 1], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]])


@pytest.mark.parametrize("eng,task", [(e, t) for e in ("orca", "gaussian") for t in ("sp", "opt", "freq", "optfreq", "ts", "scan")])
def test_entradas(eng, task, tmp_path):
    from lqcviw.io.registry import load
    d = measure(W.coords, (0, 1))
    j = Job(eng, task, "B3LYP", "def2-SVP", charge=0, cores=4, scan=((0, 1), d, 1.4, 5) if task == "scan" else None, solvent="water", title="água")
    name, text = inputs.input_for(j, W)
    (tmp_path / name).write_text(text)
    f = load(tmp_path / name).first_structure()[1]
    assert f.formula == "H2O" and np.allclose(f.coords, W.coords, atol=1e-6)
    key = {"sp": "", "opt": "opt", "freq": "freq", "optfreq": "freq", "ts": "ts", "scan": "opt" if eng == "gaussian" else "scan"}[task]
    assert key in text.lower()


def test_estado_eletronico_impossivel():
    with pytest.raises(ValueError):
        inputs.input_for(Job("orca", "sp", "HF", "sto-3g", multiplicity=2), W)


def test_slurm_sem_injecao():
    j = Job("xtb", "opt", "GFN2-xTB", cores=8, title="x; rm -rf ~")
    t = inputs.slurm(j, partition="a b;c", account="$(id)", modules=("xtb; ls",))
    assert "; rm" not in t and "$(id)" not in t and "xtb; ls" not in t
    import os
    import subprocess
    bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else "bash"          # no Windows, "bash" é o do WSL
    assert subprocess.run([bash, "-n"], input=t, text=True).returncode == 0


def test_adts(abrir):
    d = abrir("rede_adts/synthetic.network.json")
    n = d.calculations[0].network
    assert len(n.nodes) == 3 and len(n.edges) == 2 and n.routes
    r = n.profile(n.routes[0])
    assert len(r) == 2 * len(n.routes[0]["edges"]) + 1
    assert {e.status for e in n.edges} <= {"certificado", "candidato", "inconclusivo", "rejeitado"}
