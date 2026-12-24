#!/bin/sh
# Instala as bibliotecas Python do pacote em uma pasta. Uso: preparar-lib.sh DESTINO [plataforma do uv]. Roda da raiz do repositório.
set -eu
L="$1"; P="${2:-}"
piP() { uv pip install -q --python 3.12 ${P:+--python-platform "$P"} --python-version 3.12 --target "$L" --no-deps "$@"; }
# Cada arquivo baixado precisa ter o SHA-256 registrado em requisitos-sha256.txt; os que têm código-fonte próprio são compilados dele.
FONTE='geometric|pyscf-properties'; FORA='pyscf-dispersion'          # sem versão para Windows: ver construir-instalador.sh
[ -n "$P" ] || FORA='-'
parte() { awk -v re="^($1)==" -v quer="$2" '/^[a-zA-Z]/ { ok = ($0 ~ re) == quer } ok' "$3"; }
parte "$FORA" 0 packaging/requisitos-sha256.txt > "$L.todos"
parte "$FONTE" 0 "$L.todos" > "$L.prontos"; parte "$FONTE" 1 "$L.todos" > "$L.fonte"
piP --require-hashes --only-binary :all: -r "$L.prontos"
piP --require-hashes --no-binary :all: -r "$L.fonte"
rm "$L.todos" "$L.prontos" "$L.fonte"
piP .
# Fora do pacote: módulos Qt não utilizados, testes e cabeçalhos.
rm -f "$L"/*.dist-info/direct_url.json "$L"/*.dist-info/uv_*.json          # caminhos e datas da máquina que construiu
rm -rf "$L"/.lock "$L"/bin "$L"/Scripts "$L"/share
Q="$L/PySide6"
rm -rf "$Q"/Qt/qml "$Q"/Qt/libexec "$Q"/Qt/metatypes "$Q"/qml "$Q"/metatypes "$Q"/include "$Q"/typesystems "$Q"/doc "$Q"/scripts "$Q"/glue "$Q"/lupdate* "$Q"/lrelease* "$Q"/linguist* "$Q"/designer* "$Q"/assistant* "$Q"/qmlls* "$Q"/qmlformat* "$Q"/qmllint* "$Q"/balsam* "$Q"/svgtoqml* "$Q"/qsb* "$Q"/qmlimportscanner* "$Q"/qmltyperegistrar* "$Q"/qmlcachegen*
for m in Qml Quick QuickControls2 QuickWidgets QuickTest Designer Help Sql UiTools Concurrent; do rm -f "$Q"/Qt$m.abi3.so "$Q"/Qt$m.pyd "$Q"/Qt$m.pyi; done
find "$Q" -name 'libQt6*' -o -name 'Qt6*.dll' | grep -E 'Qml|Quick|Designer|Sql|QuickTest|UiTools|Labs|ShaderTools|Help|Concurrent' | xargs -r rm -f
for d in "$Q/Qt/plugins" "$Q/plugins"; do
  [ -d "$d" ] && find "$d" -mindepth 1 -maxdepth 1 -type d | grep -E 'designer|sqldrivers|qmltooling|qmllint|qmlls' | xargs -r rm -rf
done
find "$Q" -path '*translations*' -type f ! -name '*pt_BR*' -delete
find "$L" -type d \( -name tests -o -name test -o -name __pycache__ -o -name include \) -prune -exec rm -rf {} +
find "$L" -name '*.pyi' ! -path '*/skimage/*' -delete          # o scikit-image lê os .pyi ao ser importado
