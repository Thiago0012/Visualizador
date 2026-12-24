#!/bin/sh
# Constrói o pacote .deb do LQCViw para Ubuntu 24.04 ou mais novo (x86_64). Uso: packaging/ubuntu/construir-deb.sh [destino]
# Requer uv e dpkg-deb. O pacote leva o Python e as bibliotecas em /opt/lqcviw.
set -eu
cd "$(dirname "$0")/../.."
OUT=$(mkdir -p "${1:-dist}" && cd "${1:-dist}" && pwd)
V=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/lqcviw/__init__.py)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
R="$T/raiz"; L="$R/opt/lqcviw/lib"
mkdir -p "$L" "$R/opt/lqcviw/exemplos" "$R/usr/bin" "$R/usr/share/applications" "$R/usr/share/icons/hicolor/scalable/apps" "$R/usr/share/mime/packages" "$R/usr/share/doc/lqcviw" "$R/DEBIAN"

sh packaging/preparar-lib.sh "$L"
rm -rf "$L"/imageio_ffmpeg/binaries/ffmpeg*          # GPL; usa-se o do sistema

# Python próprio (python-build-standalone): o mesmo pacote serve para qualquer Ubuntu a partir do 24.04, seja qual for o Python do sistema.
uv python install -q --no-bin --install-dir "$T/py" "cpython-$(sed -n 's/^# python==//p' packaging/requisitos.txt)-linux-x86_64-gnu"
rm -f "$T"/py/cpython-3.12-*; mv "$T"/py/cpython-* "$R/opt/lqcviw/python"
P="$R/opt/lqcviw/python"
sed -i "s|$T/py/[^/'\" ]*|/opt/lqcviw/python|g" "$P"/lib/python3.12/_sysconfigdata_*.py          # sem o caminho da máquina que construiu
rm -rf "$P"/include "$P"/share "$P"/lib/python3.12/test "$P"/lib/python3.12/idlelib "$P"/lib/python3.12/ensurepip "$P"/lib/python3.12/site-packages/* "$P"/lib/python3.12/config-* "$P"/lib/pkgconfig "$P"/lib/tcl* "$P"/lib/tk* "$P"/lib/itcl* "$P"/lib/thread* "$P"/lib/libtcl* "$P"/lib/libtk* "$P"/lib/python3.12/tkinter "$P"/lib/python3.12/lib-dynload/_tkinter* "$P"/bin/pip* "$P"/bin/idle* "$P"/bin/pydoc* "$P"/bin/2to3*
find "$P" -type d -name __pycache__ -prune -exec rm -rf {} +

# xTB próprio: o do Ubuntu 26.04 (6.7.1-3) para em toda otimização de geometria, com um erro do próprio programa.
uv run -q --no-project --with zstandard==0.25.0 python packaging/programas.py packaging/ubuntu/programas.txt "$R/opt/lqcviw/programas"
ln -s libgomp.so.1.0.0 "$R/opt/lqcviw/programas/lib/libgomp.so.1"

cp -r exemplos/. "$R/opt/lqcviw/exemplos/"
{ echo '#!/opt/lqcviw/python/bin/python3.12 -I'; cat packaging/iniciador.py; } > "$R/opt/lqcviw/lqcviw"
chmod 755 "$R/opt/lqcviw/lqcviw"
ln -s /opt/lqcviw/lqcviw "$R/usr/bin/lqcviw"
cp src/lqcviw/data/icones/lqcviw.svg "$R/usr/share/icons/hicolor/scalable/apps/lqcviw.svg"
cp packaging/ubuntu/lqcviw.desktop "$R/usr/share/applications/"
cp packaging/ubuntu/lqcviw.xml "$R/usr/share/mime/packages/"
cp THIRD_PARTY_NOTICES.md "$R/usr/share/doc/lqcviw/copyright"
cp LICENSE "$R/usr/share/doc/lqcviw/LICENSE"
cat > "$R/DEBIAN/control" <<F
Package: lqcviw
Version: $(echo "$V" | sed 's/\([0-9]\)\(a\|b\|rc\)\([0-9]\)/\1~\2\3/')
Architecture: amd64
Maintainer: Laboratório de Química Computacional <lqc@localhost.localdomain>
Installed-Size: $(du -sk "$R" | cut -f1)
Section: science
Priority: optional
Depends: libc6 (>= 2.39), libgl1, libegl1, libopengl0, libglib2.0-0t64, libdbus-1-3, libfontconfig1, libfreetype6, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-render-util0, libxcb-shape0, libxcb-xinerama0, libxcb-randr0, libxcb-sync1, libxcb-xfixes0, libxcb-xkb1, libx11-xcb1, libsm6, libgomp1
Recommends: ffmpeg, fonts-inter, libgl1-mesa-dri
Description: Visualização, edição e análise molecular
 Abre resultados de ORCA, Gaussian, xTB, CREST, PySCF, VASP, Quantum ESPRESSO
 e outros programas; mostra estruturas, vibrações, orbitais, superfícies,
 espectros, caminhos de reação, cristais e trajetórias. Funciona localmente,
 sem telemetria.
F
cat > "$R/DEBIAN/prerm" <<'F'
#!/bin/sh
find /opt/lqcviw/lib /opt/lqcviw/python -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
F
chmod 755 "$R/DEBIAN/prerm"
cat > "$R/DEBIAN/postinst" <<'F'
#!/bin/sh
set -e
/opt/lqcviw/python/bin/python3.12 -I -m compileall -q /opt/lqcviw/lib/lqcviw || true
F
chmod 755 "$R/DEBIAN/postinst"
find "$R" -type d -exec chmod 755 {} +
chmod -R go-w "$R"
D="$OUT/lqcviw_${V}_amd64.deb"
sh packaging/conteudo.sh "$R"
dpkg-deb --root-owner-group -Zxz -z6 --build "$R" "$D"
(cd "$OUT" && sha256sum "$(basename "$D")" > "$(basename "$D").sha256")
du -h "$D"
