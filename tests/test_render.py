"""Motor 3D: imagem com os átomos no lugar e memória estável ao exportar muitos quadros."""
import numpy as np
import pytest

from lqcviw.core.bonding import perceive


@pytest.fixture(scope="module")
def motor():
    pytest.importorskip("moderngl")
    from lqcviw.render.renderer import Renderer
    try:
        return Renderer()
    except Exception as exc:
        pytest.skip(f"sem OpenGL 3.3: {exc}")


def _prepare(r, abrir, name="moleculas/cafeina.mol"):
    from lqcviw.render.camera import Camera
    from lqcviw.render.scene import Style, build
    f = abrir(name).first_structure()[1]
    s, cam = Style(), Camera()
    r.upload(build(f, perceive(f), s))
    cam.fit(f.coords, 0.7, 4 / 3, True)
    return f, s, cam


def test_imagem(motor, abrir):
    f, s, cam = _prepare(motor, abrir)
    a = motor.image(640, 480, cam, s, 1, True)
    p = cam.project(f.coords, 640, 480)
    assert all(a[int(y), int(x), 3] > 250 for x, y in p[:, :2]) and a[2, 2, 3] == 0        # átomos opacos, fundo transparente


def test_memoria_estavel(motor, abrir):
    _, s, cam = _prepare(motor, abrir)

    def rss():
        return int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e6
    for _ in range(5):
        motor.image(1280, 800, cam, s, 1, False)
    a = rss()
    for _ in range(40):
        assert np.any(motor.image(1280, 800, cam, s, 1, False))
    assert rss() - a < 40       # MB; cada quadro ocupa 8 MB
