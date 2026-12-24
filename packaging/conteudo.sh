#!/bin/sh
# Um SHA-256 de todo o conteúdo de um pacote, fora os .pyc e as listas do instalador do Python (RECORD), que citam a pasta da construção: duas construções iguais mostram o mesmo número. Uso: conteudo.sh PASTA
cd "$1"
find . -type f ! -name '*.pyc' ! -path '*.dist-info/RECORD' ! -path './DEBIAN/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "${TMPDIR:-/tmp}/conteudo.txt"
echo "Conteúdo: $(sha256sum < "${TMPDIR:-/tmp}/conteudo.txt" | cut -d' ' -f1), $(wc -l < "${TMPDIR:-/tmp}/conteudo.txt") arquivos"
for d in $(cut -d/ -f2 "${TMPDIR:-/tmp}/conteudo.txt" | sort -u); do echo "  $d: $(grep -F "  ./$d" "${TMPDIR:-/tmp}/conteudo.txt" | sha256sum | cut -c1-16)"; done
