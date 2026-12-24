#!/bin/sh
# Executa os testes da janela em partes simultâneas, cada uma em sua própria tela virtual. Saída em $1 (padrão: /tmp).
# Com $2 = wayland usa o Weston no lugar do X11: é o modo padrão do Ubuntu 24.04, com contextos OpenGL por EGL.
cd "$(dirname "$0")/.." || exit 1
D="${1:-/tmp}"; r=0; n=0; pids=""; w=""
if [ "$2" = wayland ]; then
  export XDG_RUNTIME_DIR="$(mktemp -d)"; chmod 700 "$XDG_RUNTIME_DIR"
  weston --backend=headless --renderer=gl --width=1920 --height=1200 --socket=lqcviw-teste --idle-time=0 > "$D/weston.log" 2>&1 & w=$!
  i=0
  while [ ! -S "$XDG_RUNTIME_DIR/lqcviw-teste" ]; do
    i=$((i + 1)); [ $i -gt 30 ] && { echo "O Weston não iniciou:"; cat "$D/weston.log"; exit 1; }
    sleep 1
  done
  export WAYLAND_DISPLAY=lqcviw-teste QT_QPA_PLATFORM=wayland
fi
tela() { if [ -n "$w" ]; then "$@"; else xvfb-run -a -s "-screen 0 1600x1000x24" "$@"; fi; }
A="edicao or medidas or matriz or teoria or largura or idioma or recuperacao or sela or setas or esquemas or camera or trajetoria or abrir or varios"
# a última parte é o que as outras não cobrem: um teste novo nunca fica de fora
for k in "menus" "$A" "paineis and (programas or NBO or per)" "paineis and (xtb or b3lyp or uhf)" "paineis and not (menus or largura or programas or NBO or per or xtb or b3lyp or uhf)" "not (menus or paineis or $A)"; do
  n=$((n + 1))
  tela python -m pytest -q --tb=short tests/test_interface.py -k "$k" > "$D/interface$n.log" 2>&1 & pids="$pids $!"
  sleep 1
done
for p in $pids; do wait "$p" || r=1; done
[ -n "$w" ] && kill "$w"
grep -hE "passed|failed" "$D"/interface?.log
exit $r
