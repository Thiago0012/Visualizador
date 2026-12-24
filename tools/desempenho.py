"""Mede abertura, percepção de ligações, montagem da cena, quadros por segundo e memória. Uso: python tools/desempenho.py [saida.json]

Cada caso roda em um processo próprio, para que o pico de memória seja só dele.
"""
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def water_box(n):
    """Água em rede cúbica com orientação aleatória: n átomos, distâncias realistas."""
    import numpy as np
    m = n // 3
    k = int(np.ceil(m ** (1 / 3)))
    g = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)[:m] * 3.1
    r = np.random.default_rng(0)
    q = np.linalg.qr(r.normal(size=(m, 3, 3)))[0]
    w = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    return np.tile([8, 1, 1], m), (g[:, None] + w @ q).reshape(-1, 3)


def write(path, n, frames=1):
    import numpy as np
    z, x = water_box(n)
    s = np.where(z == 8, "O", "H")
    r = np.random.default_rng(1)
    with open(path, "w") as f:
        for k in range(frames):
            y = x + r.normal(scale=0.05, size=x.shape) * (k > 0)
            f.write(f"{len(z)}\nquadro {k}\n" + "".join(f"{a} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n" for a, p in zip(s, y)))


def case(name):
    kind, _, arg = name.partition(":")
    out = {"caso": name}
    base = rss()
    if kind == "abrir":
        from lqcviw.io.registry import load
        p = ROOT / arg
        t = time.perf_counter()
        d = load(p)
        out.update(tamanho_mb=round(p.stat().st_size / 1e6, 3), abrir_s=round(time.perf_counter() - t, 3), quadros=sum(len(c.frames) for c in d.calculations))
    elif kind == "trajetoria":
        from lqcviw.io.registry import load
        n, m = map(int, arg.split("x"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.xyz"
            write(p, n, m)
            t = time.perf_counter()
            d = load(p)
            out.update(tamanho_mb=round(p.stat().st_size / 1e6, 1), abrir_s=round(time.perf_counter() - t, 3), quadros=sum(len(c.path.frames if c.path else c.frames) for c in d.calculations))
    elif kind == "cena":
        from lqcviw.core.bonding import perceive
        from lqcviw.core.model import Frame
        from lqcviw.render.camera import Camera
        from lqcviw.render.renderer import Renderer
        from lqcviw.render.scene import Style, build
        f = Frame(*water_box(int(arg)))
        t = time.perf_counter()
        b = perceive(f)
        t1 = time.perf_counter()
        s = Style()
        sc = build(f, b, s)
        t2 = time.perf_counter()
        r, cam = Renderer(), Camera()
        r.upload(sc)
        cam.fit(f.coords, 0.7, 1280 / 800, True)
        r.image(1280, 800, cam, s, 1, False)
        t3 = time.perf_counter()
        k = 0
        while time.perf_counter() - t3 < 3:
            cam.rotate([0, 1, 0], 0.05)
            r.image(1280, 800, cam, s, 1, False)
            k += 1
        out.update(atomos=len(f.numbers), ligacoes=len(b), perceber_s=round(t1 - t, 3), montar_s=round(t2 - t1, 3), quadro_ms=round((time.perf_counter() - t3) / k * 1000, 1), gl=r.ctx.info["GL_RENDERER"])
    elif kind == "campo":
        from lqcviw.io.registry import load
        from lqcviw.science import fields
        w = load(ROOT / "exemplos/formaldeido_b3lyp/resultado.lqcres").calculations[-1].wavefunction
        t = time.perf_counter()
        v = fields.compute(w, arg, (0, 7) if arg == "orbital" else None, None)
        out.update(funcoes=w.nbf, pontos=int(v.values.size), calcular_s=round(time.perf_counter() - t, 3))
        t = time.perf_counter()
        fields.isosurface(v, 0.05)
        out["isosuperficie_s"] = round(time.perf_counter() - t, 3)
    elif kind == "inicio":
        t = time.perf_counter()
        from lqcviw.ui.app import prepare
        app = prepare(["x"])
        from lqcviw.ui.main import MainWindow
        w = MainWindow()
        w.show()
        app.processEvents()
        out["janela_s"] = round(time.perf_counter() - t, 3)
    out["memoria_mb"], out["memoria_base_mb"] = round(rss()), round(base)
    print("@" + json.dumps(out, ensure_ascii=False))


CASES = ["inicio", "abrir:exemplos/programas/orca/dvb_ir.out.gz", "abrir:exemplos/programas/gaussian/dvb_ir.log.gz", "abrir:exemplos/butano_diedro_xtb/calc.out", "abrir:exemplos/formaldeido_b3lyp/resultado.lqcres",
         "trajetoria:3000x100", "trajetoria:300x5000", "trajetoria:30000x100", "cena:300", "cena:3000", "cena:30000", "cena:99999", "campo:orbital", "campo:densidade", "campo:elf", "campo:potencial"]


def main():
    env = {**os.environ, "XDG_CONFIG_HOME": tempfile.mkdtemp(), "XDG_DATA_HOME": tempfile.mkdtemp()}
    cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), platform.processor())
    res = {"processador": cpu, "nucleos": os.cpu_count(), "python": platform.python_version(), "casos": []}
    for c in CASES:
        p = subprocess.run([sys.executable, __file__, "--caso", c], capture_output=True, text=True, env=env)
        ln = next((x[1:] for x in p.stdout.splitlines() if x.startswith("@")), None)
        res["casos"].append(json.loads(ln) if ln else {"caso": c, "erro": p.stderr.strip().splitlines()[-1:]})
        print(ln or f"{c}: {p.stderr[-400:]}", flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    case(sys.argv[2]) if sys.argv[1:2] == ["--caso"] else main()
