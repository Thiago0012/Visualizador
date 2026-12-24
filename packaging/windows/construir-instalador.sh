#!/bin/sh
# Constrói, no Linux, o instalador do LQCViw para Windows 10 e 11 (x86_64). Uso: packaging/windows/construir-instalador.sh [destino]
# Requer uv, makensis (nsis), x86_64-w64-mingw32-gcc e as fontes Inter e DejaVu Sans Mono (fonts-inter, fonts-dejavu-core).
set -eu
cd "$(dirname "$0")/../.."
OUT=$(mkdir -p "${1:-dist}" && cd "${1:-dist}" && pwd)
V=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/lqcviw/__init__.py)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
R="$T/LQCViw"; L="$R/lib"; P="$R/python"; W=packaging/windows
mkdir -p "$L" "$R/fontes"
sh packaging/preparar-lib.sh "$L" x86_64-pc-windows-msvc

uv python install -q --no-bin --install-dir "$T/py" "cpython-$(sed -n 's/^# python==//p' packaging/requisitos.txt)-windows-x86_64-none"
rm -f "$T"/py/cpython-3.12-*; mv "$T"/py/cpython-*windows* "$P"
rm -rf "$P"/include "$P"/libs "$P"/tcl "$P"/Scripts "$P"/Lib/test "$P"/Lib/idlelib "$P"/Lib/tkinter "$P"/Lib/ensurepip "$P"/Lib/site-packages/* "$P"/DLLs/_tkinter.pyd "$P"/DLLs/tcl*.dll "$P"/DLLs/tk*.dll "$P"/DLLs/_test*.pyd
find "$P" -name '*.pdb' -delete

# xTB e as bibliotecas de dispersão. O pyscf-dispersion não tem versão para Windows: usa-se o código Python dele com as DLLs dos mesmos programas.
uv run -q --no-project --python 3.12 --with zstandard==0.25.0 python packaging/programas.py "$W/programas.txt" "$P/Library"
B="$P/Library/bin"
cp "$B/libs-dftd3-1.dll" "$B/libs-dftd3.dll"; cp "$B/libdftd4-4.dll" "$B/libdftd4.dll"
awk '/^[a-zA-Z]/ { ok = /^pyscf-dispersion==/ } ok' packaging/requisitos-sha256.txt > "$T/disp.txt"
uv pip install -q --python 3.12 --python-version 3.12 --target "$T/disp" --no-deps --require-hashes -r "$T/disp.txt"
cp -r "$T/disp/pyscf/dispersion" "$L/pyscf/"; cp -r "$T"/disp/pyscf_dispersion-*.dist-info "$L/"
rm -rf "$L"/pyscf/dispersion/tests
# Mesa atual no lugar da de 2016 que vem com o Qt, que só chega ao OpenGL 3.0 e deixaria sem 3D quem não tem placa compatível.
G="$P/Library/opengl"; Q="$L/PySide6"
mv "$G/opengl32.dll" "$Q/opengl32sw.dll"
for f in libgallium_wgl SPIRV-Tools zlib zstd; do mv "$G/$f.dll" "$Q/"; done
rm -r "$G"

cp -r exemplos "$R/exemplos"
cp packaging/iniciador.py "$R/lqcviw.py"
cp "$W/lqcviw.ico" "$R/"
cp THIRD_PARTY_NOTICES.md "$R/LICENCAS.md"
cp LICENSE "$R/LICENSE.txt"
for f in Regular Italic Medium SemiBold Bold BoldItalic; do cp "/usr/share/fonts/opentype/inter/Inter-$f.otf" "$R/fontes/"; done
cp /usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf /usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf "$R/fontes/"
cp /usr/share/doc/fonts-inter/copyright "$R/fontes/Inter-licenca.txt"; cp /usr/share/doc/fonts-dejavu-core/copyright "$R/fontes/DejaVu-licenca.txt"
find "$R" -type d -name __pycache__ -prune -exec rm -rf {} +
uv run -q --no-project --python "$(sed -n 's/^# python==//p' packaging/requisitos.txt)" python -m compileall -q -j 0 --invalidation-mode unchecked-hash -s "$R" "$L" "$P/Lib" > /dev/null || true          # alguns pacotes trazem modelos que não são Python válido

N=$(echo "$V" | sed 's/\([0-9]*\.[0-9]*\.[0-9]*\).*[a-z]\([0-9]*\)$/\1.\2/')
printf '#include <winver.h>\n1 ICON "%s"\nVS_VERSION_INFO VERSIONINFO\nFILEVERSION %s\nBEGIN\nBLOCK "StringFileInfo"\nBEGIN\nBLOCK "041604B0"\nBEGIN\nVALUE "ProductName", "LQCViw"\nVALUE "FileDescription", "LQCViw"\nVALUE "ProductVersion", "%s"\nEND\nEND\nBLOCK "VarFileInfo"\nBEGIN\nVALUE "Translation", 0x416, 1200\nEND\nEND\n' "$PWD/$W/lqcviw.ico" "$(echo "$N" | tr . ,)" "$V" > "$T/r.rc"
x86_64-w64-mingw32-windres "$T/r.rc" "$T/r.o"
x86_64-w64-mingw32-gcc -Os -s -Wall -Wl,--no-insert-timestamp -mwindows "$W/lancador.c" "$T/r.o" -o "$R/LQCViw.exe"
x86_64-w64-mingw32-gcc -Os -s -Wall -Wl,--no-insert-timestamp -mconsole -DTERMINAL "$W/lancador.c" "$T/r.o" -o "$R/lqcviw-cli.exe"

sh packaging/conteudo.sh "$R"
I="$OUT/LQCViw-$V-windows.exe"
makensis -V2 ${RAPIDO:+-DRAPIDO} -INPUTCHARSET UTF8 -DVERSAO="$V" -DNUMERO="$N" -DORIGEM="$R" -DSAIDA="$I" -DTAMANHO="$(du -sk "$R" | cut -f1)" "$W/instalador.nsi"
(cd "$OUT" && sha256sum "$(basename "$I")" > "$(basename "$I").sha256")
du -h "$I"
