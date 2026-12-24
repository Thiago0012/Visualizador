#!/bin/sh
# Instala o .deb em um Ubuntu limpo (contêiner descartável), usa os comandos e abre a janela em tela virtual.
set -eu
export DEBIAN_FRONTEND=noninteractive LIBGL_ALWAYS_SOFTWARE=1
apt-get update -qq
apt-get install -y -qq /dist/lqcviw_*_amd64.deb xvfb xauth xtb weston strace > /tmp/apt.log 2>&1 || { tail -40 /tmp/apt.log; exit 1; }
useradd -m pesquisa
ruins=$(find /opt/lqcviw \( -perm /6000 -o -perm -0002 ! -type l -o ! -user root \) -print | head)
test -z "$ruins" || { echo "permissões inseguras: $ruins"; exit 1; }
cp "$(dirname "$0")/../fumaca.py" "$(dirname "$0")/../resumo.py" "$(dirname "$0")/../resumo-exemplos.txt" /tmp/
cat > /tmp/uso.sh <<'F'
set -eu
cd ~
lqcviw --version
if command -v python3.12 > /dev/null; then echo "Python 3.12 do sistema presente"; else echo "Sem Python 3.12 no sistema"; fi
lqcviw diagnostico
lqcviw info /opt/lqcviw/exemplos/programas/orca/dvb_ir.out.gz /opt/lqcviw/exemplos/formaldeido_b3lyp/resultado.lqcres
/opt/lqcviw/python/bin/python3.12 -I -W ignore /tmp/resumo.py /opt/lqcviw /tmp/resumo-exemplos.txt 2> /dev/null > resumo.txt || { grep -A2 DIFERENTE resumo.txt; tail -1 resumo.txt; exit 1; }
tail -1 resumo.txt
lqcviw converter /opt/lqcviw/exemplos/formaldeido_b3lyp/resultado.lqcres final.mol
xvfb-run -a -s "-screen 0 1600x1000x24" lqcviw imagem /opt/lqcviw/exemplos/ferroceno_xtb/calc.out f.png
xvfb-run -a -s "-screen 0 1600x1000x24" /opt/lqcviw/python/bin/python3.12 -I /tmp/fumaca.py
# Sem conexões de rede: o strace mostra todo connect a um endereço IPv4 ou IPv6.
xvfb-run -a -s "-screen 0 1600x1000x24" strace -f -qq -e trace=connect -o rede.txt /opt/lqcviw/python/bin/python3.12 -I /tmp/fumaca.py modelos
if grep -E 'AF_INET' rede.txt; then echo "o programa tentou usar a rede"; exit 1; else echo "Nenhuma conexão de rede."; fi
# Wayland é a sessão padrão do Ubuntu 24.04.
export XDG_RUNTIME_DIR="$(mktemp -d)"; chmod 700 "$XDG_RUNTIME_DIR"
weston --backend=headless --renderer=gl --width=1600 --height=1000 --socket=teste --idle-time=0 > weston.log 2>&1 & w=$!
sleep 3
WAYLAND_DISPLAY=teste QT_QPA_PLATFORM=wayland /opt/lqcviw/python/bin/python3.12 -I /tmp/fumaca.py modelos
kill $w
F
runuser -u pesquisa -- sh /tmp/uso.sh
apt-get remove -y -qq lqcviw > /dev/null
test ! -e /opt/lqcviw/lib/lqcviw && test ! -e /opt/lqcviw/python || { echo "restos após a remoção"; find /opt/lqcviw | head; exit 1; }
echo "Pacote aprovado."
