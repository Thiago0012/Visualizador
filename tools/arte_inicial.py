"""Ilustração da tela inicial: uma superfície de energia potencial com o caminho da reação de Diels–Alder.

As três estruturas (butadieno + eteno, estado de transição e ciclo-hexeno) vêm do IRC em exemplos/diels_alder, calculado com
GFN2-xTB. O relevo é um modelo analítico, desenhado para ilustrar: não é a superfície calculada.
Uso: python tools/arte_inicial.py pasta
"""
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lqcviw.core.bonding import perceive  # noqa: E402
from lqcviw.core.geometry import kabsch, principal_axes, rotation  # noqa: E402
from lqcviw.core.model import Bond, Frame  # noqa: E402
from lqcviw.io.registry import load  # noqa: E402
from lqcviw.render import scene as sc  # noqa: E402
from lqcviw.render.camera import Camera  # noqa: E402
from lqcviw.ui.app import prepare  # noqa: E402
from lqcviw.ui.viewer import Viewer  # noqa: E402

X, Y = 15.0, 9.0
THEMES = {
    # relevo do fundo do vale ao topo, linhas de nível, caminho
    "claro": (((0.13, 0.30, 0.58), (0.29, 0.52, 0.80), (0.62, 0.78, 0.93), (0.88, 0.94, 0.985)), (0.08, 0.22, 0.47), (0.93, 0.42, 0.16, 1.0)),
    "escuro": (((0.08, 0.17, 0.36), (0.15, 0.33, 0.62), (0.30, 0.54, 0.84), (0.62, 0.80, 0.97)), (0.70, 0.86, 1.0), (1.0, 0.58, 0.28, 1.0)),
}


def valley(x):
    return 1.7 * np.sin(x / 4.4)


def height(x, y):
    """Dois vales ligados por um passo entre montanhas."""
    g = lambda a, b, h, s, t: h * np.exp(-((x - a) / s) ** 2 - ((y - b) / t) ** 2)
    z = 0.030 * (y - valley(x)) ** 2 * (1 + 0.15 * np.cos(x / 3))
    z = z + g(0, 0, 1.9, 3.6, 5.0) + g(-0.6, 6.4, 3.8, 3.4, 2.7) + g(1.0, -6.6, 1.5, 3.4, 2.4)
    z = z - g(-8.2, valley(-8.2), 1.5, 3.6, 3.0) - g(8.2, valley(8.2), 3.0, 3.9, 3.2)
    return z + g(-14, 5, 1.7, 4, 4) + g(14, 6.5, 2.4, 4, 4) + g(-12.5, -7, 0.9, 4, 3)


def relief(ramp, ink, n=1100, levels=22):
    m = int(n * Y / X)
    x, y = np.meshgrid(np.linspace(-X, X, n), np.linspace(-Y, Y, m))
    z = height(x, y)
    gy, gx = np.gradient(z, y[:, 0], x[0])
    nrm = np.stack([-gx, -gy, np.ones_like(z)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    t = np.clip((z - z.min()) / (np.quantile(z, 0.985) - z.min()), 0, 1)
    c = np.stack([np.interp(t, np.linspace(0, 1, len(ramp)), [q[k] for q in ramp]) for k in range(3)], -1)
    # As linhas de nível são pintadas no próprio relevo, com espessura constante no espaço.
    step = (np.quantile(z, 0.99) - z.min()) / levels
    d = np.abs((z - z.min()) / step - np.round((z - z.min()) / step)) * step / np.maximum(np.hypot(gx, gy), 0.02)
    k = 0.55 * np.clip(1.6 - d / 0.022, 0, 1)[..., None] * (z > z.min() + step / 2)[..., None]
    c = c * (1 - k) + np.asarray(ink) * k
    # A borda some aos poucos: a figura não termina em um retângulo.
    r = np.sqrt((x / X) ** 2 + (y / Y) ** 2)
    a = np.clip((1.0 - r) / 0.34, 0, 1)
    a = a * a * (3 - 2 * a)
    i = np.arange(n * m).reshape(m, n)
    see = a.ravel() > 0.004
    q = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
    q = q[see[q].all(1)]
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    return sc.Mesh(v.astype("f4"), nrm.reshape(-1, 3).astype("f4"), np.column_stack([c.reshape(-1, 3), 0.96 * a.ravel()]).astype("f4"), q.astype("i4"))


def species():
    """[(números, coordenadas centradas, ligações)] de reagentes, sela e produto, na mesma orientação."""
    c = load(ROOT / "exemplos/diels_alder/resultado.lqcres").calculations[-1]
    e = np.array([f.energy for f in c.path.frames])
    ends = [c.path.frames[0], c.path.frames[-1]]
    a, b = (ends if e[0] > e[-1] else ends[::-1])
    ts = c.path.frames[c.path.ts]
    com, _, axes = principal_axes(ts.coords, np.maximum(ts.numbers, 1).astype(float))
    ref = (ts.coords - com) @ axes.T
    out = []
    for f in (a, ts, b):
        r, t, _ = kabsch(f.coords, ref)
        x = f.coords @ r.T + t
        x = x - x.mean(0)
        g = Frame(f.numbers, x)
        bonds = perceive(g)
        out.append((f.numbers, x, bonds))
    return out


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or prepare(["arte"])
    z, x, bonds, base = [], [], [], 0
    cam = Camera(np.array([0, 0.4, 1.35]), scale=7.3, radius=22.0, fov=26.0)
    cam.rotate([1, 0, 0], np.radians(-52))
    # Face do anel voltada para a câmera, inclinada o bastante para ter volume.
    turn = cam.matrix.T @ rotation([1, 0, 0], -38) @ rotation([0, 1, 0], 16)
    for (n, p, b), (cx, up) in zip(species(), ((-8.2, 4.9), (0.0, 3.7), (8.2, 3.7))):
        p = p @ turn.T + np.array([cx, valley(cx), height(cx, valley(cx)) + up])
        x.append(p)
        z.append(n)
        bonds += [Bond(k.a + base, k.b + base, k.order, k.kind, k.source) for k in b if k.kind not in ("contact", "hbond")]
        if cx == 0:
            bonds += [Bond(base + i, base + j, 0.5, "partial", "usuário") for i, j in ((2, 3), (4, 5))]
        base += len(n)
    f = Frame(np.concatenate(z), np.vstack(x))
    v = Viewer()
    v.resize(1000, 520)
    v.show()
    v.set_structure(f, bonds)
    v.style_.show_axes = False
    v.style_.atom_scale = 0.27
    v.style_.fog = 0.0

    def go():
        for name, (ramp, line, way) in THEMES.items():
            mesh = relief(ramp, line)
            v.planes = [mesh]
            s = np.linspace(-8.2, 8.2, 160)
            p = np.column_stack([s, valley(s), height(s, valley(s)) + 0.10])
            v.tubes = [(p, 0.085, way)]
            v.spheres = [(q, 0.30, way) for q in (p[0], p[80], p[-1])]
            v.camera = cam
            v.refresh()
            v.image(2000, 980, True, 3, False).save(str(folder / f"inicio-{name}.png"))
        v.close()
        app.quit()
    QTimer.singleShot(400, go)
    app.exec()


if __name__ == "__main__":
    main(sys.argv[1])
