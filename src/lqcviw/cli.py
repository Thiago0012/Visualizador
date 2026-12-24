"""Linha de comando: abre a interface, resume, converte e gera imagens sem tela."""
import argparse
import sys
from pathlib import Path

from . import __version__


def _info(args):
    from .core.model import ReadError
    from .core.units import fmt
    from .io.registry import load
    bad = 0
    for p in ["conjunto"] if args.juntos else args.arquivos:
        try:
            if args.juntos:
                from .io.bundle import read
                d = read([Path(a).resolve() for a in args.arquivos])
                p = d.bundle.name
            else:
                d = load(p)
        except (ReadError, OSError) as exc:
            print(f"{p}: {exc}", file=sys.stderr)
            bad = 1
            continue
        print(f"{p}: {d.format} {d.version if d.bundle is None else ''}".rstrip())
        for c in d.calculations:
            f = c.frames[-1].formula if c.frames else "sem geometria"
            print(f"  {c.title} [{c.status}] {f}, {len(c.frames)} geometria(s)" + (f", {c.level}" if c.level else "") + (f", E = {fmt(c.energy, 8)} Eh" if c.energy is not None else ""))
            if c.modes is not None:
                print(f"    {len(c.modes.freqs)} frequências, {len(c.modes.imaginary)} imaginária(s)")
        for q in d.bundle.parts if d.bundle else ():
            print(f"  {q.name}: {q.state}" + (f"; {q.text[0].lower() + q.text[1:]}" if q.text else ""))
        for w in [*d.warnings, *(w for c in d.calculations for w in c.warnings)]:
            print(f"  aviso: {w}")
    return bad


def _convert(args):
    from .core.bonding import perceive
    from .io.registry import load
    from .io.writers import export
    d = load(args.entrada)
    c, f = d.first_structure()
    if c is None:
        raise ValueError("o arquivo não contém geometria")
    fr = (c.path.frames if c.path is not None and c.path.frames else c.frames) if args.todas else [f]
    if Path(args.saida).resolve() == Path(args.entrada).resolve():
        raise ValueError("a saída não pode sobrescrever a entrada")
    export(args.saida, fr, [perceive(q, charge=c.charge) for q in fr])
    print(f"{len(fr)} geometria(s) em {args.saida}")
    return 0


def _formula(a, cam, f, bonds, style, overrides):
    """Desenha a fórmula 2D sobre a imagem RGBA; o Qt é usado sem janela."""
    import os

    import numpy as np
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication, QImage, QPainter

    from .ui import overlay
    app = QGuiApplication.instance() or QGuiApplication([])
    h, w = a.shape[:2]
    img = QImage(a.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888_Premultiplied).copy()
    q = QPainter(img)
    q.setRenderHint(QPainter.Antialiasing)
    overlay.draw_formula(q, w, h, cam, f, bonds, {}, style, [style.representation] * len(f.numbers), overlay.formula_colors(style, f, None, overrides), h / 900)
    q.end()
    del app
    return np.frombuffer(img.constBits(), np.uint8).reshape(h, w, 4).copy()


def _image(args):
    from PIL import Image

    from .core.bonding import hydrogen_bonds, perceive
    from .io.registry import load
    from .render.camera import Camera
    from .render.renderer import Renderer
    from .render.scene import AtomOverrides, build, scheme
    c, f = load(args.entrada).first_structure()
    b = perceive(f, charge=c.charge, bond_orders=c.bond_orders)
    s = scheme(args.estilo)
    if args.modelo:
        s.representation = args.modelo
    cam = Camera()
    cam.fit(f.coords, 0.7, args.largura / args.altura, True)
    r = Renderer()
    r.upload(build(f, b + hydrogen_bonds(f, b), s))
    a = r.image(args.largura, args.altura, cam, s, 3, args.transparente)
    if s.representation == "formula":
        a = _formula(a, cam, f, b, s, AtomOverrides())
    a = a.astype(float)
    if args.transparente:
        al = a[..., 3:] / 255
        a[..., :3] = a[..., :3] / al.clip(1e-6)
        Image.fromarray(a.clip(0, 255).astype("uint8")).save(args.saida)
    else:
        Image.fromarray(a[..., :3].astype("uint8")).save(args.saida)
    print(args.saida)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    commands = {"info", "converter", "imagem", "diagnostico"}
    if not argv or argv[0] not in commands and not argv[0].startswith("-"):
        from .ui.app import main as gui
        return gui([Path(a).resolve() for a in argv])
    p = argparse.ArgumentParser(prog="lqcviw", description="Visualização, edição e análise molecular. Sem comando, abre a interface com os arquivos indicados.")
    p.add_argument("--version", action="version", version=f"LQCViw {__version__}")
    s = p.add_subparsers(dest="comando", required=True)
    q = s.add_parser("info", help="resume arquivos de cálculo")
    q.add_argument("arquivos", nargs="+")
    q.add_argument("--juntos", action="store_true", help="lê todos os arquivos e pastas como um cálculo só")
    q.set_defaults(fn=_info)
    q = s.add_parser("converter", help="converte estruturas (.xyz .mol .sdf .pdb .cif .vasp .coord)")
    q.add_argument("entrada")
    q.add_argument("saida")
    q.add_argument("--todas", action="store_true", help="todas as geometrias, não só a última")
    q.set_defaults(fn=_convert)
    q = s.add_parser("imagem", help="gera um PNG sem abrir a interface")
    q.add_argument("entrada")
    q.add_argument("saida")
    q.add_argument("--largura", type=int, default=1600)
    q.add_argument("--altura", type=int, default=1200)
    q.add_argument("--modelo", choices=("ballstick", "stick", "wire", "cpk", "spheres", "formula"), default=None, help="substitui o modelo do estilo")
    from .render.scene import PRESETS
    q.add_argument("--estilo", choices=list(PRESETS), default="LQC padrão")
    q.add_argument("--transparente", action="store_true")
    q.set_defaults(fn=_image)
    q = s.add_parser("diagnostico", help="mostra programas e bibliotecas disponíveis")
    q.set_defaults(fn=lambda a: _diagnostics())
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, OSError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1


def _diagnostics():
    from .engines.base import availability
    print(f"LQCViw {__version__}, Python {sys.version.split()[0]}")
    for _, t, ok, d in availability():
        print(f"  {t}: {'disponível' if ok else 'ausente'} ({d})")
    return 0
