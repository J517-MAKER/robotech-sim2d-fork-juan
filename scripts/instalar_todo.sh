#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#  instalar_todo.sh — deja una laptop VACÍA lista para jugar con RoboTech
#
#  Ubuntu 20.04 / 22.04 / 24.04, nativo o dentro de WSL (Windows).
#  Instala, en este orden (cada paso se salta si ya está hecho):
#    1. Paquetes del sistema (compilador, cmake, boost, Qt5 para el monitor…)
#    2. rcssserver   (servidor)            → ~/rc/tools/bin
#    3. rcssmonitor  (monitor de la cancha) → ~/rc/tools/bin
#    4. librcsc + los 3 métodos del denoiser → ~/rc/tools
#    5. RoboTech (nuestro fork) compilado   → ~/rc/robotech-fork-juan
#    6. Alineaciones (bandas, msn, contraataque)
#    7. HELIOS-base como rival              → ~/rc/teams/base_teams/
#    8. (opcional --rivales) Docker + los 14 equipos de RoboCup 2026
#    9. Atajos en ~/.bashrc  y  partido de prueba de 1 minuto
#
#  Uso (una sola línea en la laptop nueva):
#    curl -fsSL https://raw.githubusercontent.com/J517-MAKER/robotech-sim2d-fork-juan/main/scripts/instalar_todo.sh | bash
#  o, con el archivo ya descargado:
#    bash instalar_todo.sh [opciones]
#
#  Opciones:
#    --rivales        también Docker + rivales de RoboCup 2026 (~1-2 GB)
#    --sin-monitor    no compila el monitor (servidor sin pantalla)
#    --sin-prueba     no juega el partido de prueba al final
#    --rama NOMBRE    rama del fork (default: main)
#    --repo URL       otro fork (default: J517-MAKER/robotech-sim2d-fork-juan)
#    --limpio         borra lo compilado antes y rehace todo
#
#  Bitácora completa: ~/rc/instalacion.log
# ════════════════════════════════════════════════════════════════════════════
set -uo pipefail

REPO_URL="https://github.com/J517-MAKER/robotech-sim2d-fork-juan.git"
RAMA="main"
RIVALES=0; MONITOR=1; PRUEBA=1; LIMPIO=0
while [ $# -gt 0 ]; do
  case "$1" in
    --rivales) RIVALES=1;;
    --sin-monitor) MONITOR=0;;
    --sin-prueba) PRUEBA=0;;
    --rama) RAMA="$2"; shift;;
    --repo) REPO_URL="$2"; shift;;
    --limpio) LIMPIO=1;;
    -h|--help) echo "Ver la cabecera de scripts/instalar_todo.sh"; exit 0;;
    *) echo "Opción desconocida: $1 (usa --help)"; exit 1;;
  esac
  shift
done

RC="$HOME/rc"
TOOLS="$RC/tools"
SRCDIR="$RC/fuentes"
TEAM="$RC/robotech-fork-juan"
BT="$RC/teams/base_teams"
LOG="$RC/instalacion.log"
JOBS="$(nproc 2>/dev/null || echo 2)"
mkdir -p "$RC" "$TOOLS" "$SRCDIR" "$BT"
: > "$LOG"

if [ -t 1 ]; then G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; B=$'\e[1m'; N=$'\e[0m'; else G=; R=; Y=; B=; N=; fi
paso()  { echo; echo "${B}━━ $* ━━${N}"; echo "━━ $* ━━" >> "$LOG"; }
ok()    { echo "  ${G}✔${N} $*"; }
aviso() { echo "  ${Y}!${N} $*"; }
falla() { echo "  ${R}✘ $*${N}"; echo "  Revisa las últimas líneas de $LOG:"; tail -n 25 "$LOG" | sed 's/^/    /'; exit 1; }
corre() { echo "\$ $*" >> "$LOG"; "$@" >> "$LOG" 2>&1; }   # ejecuta con salida a la bitácora

export PATH="$TOOLS/bin:$PATH"
export LD_LIBRARY_PATH="$TOOLS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$TOOLS/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

# ── 0. Comprobaciones ───────────────────────────────────────────────────────
paso "0/9 Comprobando el sistema"
[ "$(id -u)" = 0 ] && [ -z "${ROBOTECH_PERMITIR_ROOT:-}" ] && falla "No lo corras como root ni con sudo: córrelo como tu usuario (pedirá la contraseña cuando haga falta)."
. /etc/os-release 2>/dev/null || true
case "${ID:-}" in ubuntu|debian|linuxmint|pop) ok "Sistema: ${PRETTY_NAME:-$ID}";;
  *) aviso "Sistema no probado (${PRETTY_NAME:-desconocido}); sigo como si fuera Ubuntu.";; esac
EN_WSL=0; grep -qi microsoft /proc/version 2>/dev/null && EN_WSL=1 && ok "Dentro de WSL"
command -v sudo >/dev/null || falla "Falta sudo."
echo "  Te pedirá tu contraseña de Linux una vez (para instalar paquetes)."
sudo -v || falla "Sin permisos de sudo."
# mantener sudo vivo mientras dure la instalación
( while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) >/dev/null 2>&1 &
SUDO_VIVO=$!
trap 'kill "$SUDO_VIVO" 2>/dev/null' EXIT
LIBRE=$(df -Pk "$HOME" | awk 'NR==2{print int($4/1048576)}')
[ "${LIBRE:-99}" -lt 4 ] && aviso "Solo hay ${LIBRE} GB libres; se recomiendan 4 GB (8 con --rivales)."

# ── 1. Paquetes ─────────────────────────────────────────────────────────────
paso "1/9 Paquetes del sistema (tarda varios minutos la primera vez)"
PKGS="build-essential cmake git curl wget ca-certificates pkg-config autoconf automake libtool
      flex bison libboost-all-dev zlib1g-dev libeigen3-dev python3 python3-pip python3-venv
      procps psmisc tar gzip xz-utils unzip"
[ $MONITOR = 1 ] && PKGS="$PKGS qtbase5-dev qt5-qmake qtbase5-dev-tools libfontconfig1-dev
      libxft-dev libxt-dev libxi-dev libxrender-dev libglib2.0-dev"
corre sudo apt-get update || falla "apt-get update falló (¿hay internet?)"
# shellcheck disable=SC2086
corre sudo DEBIAN_FRONTEND=noninteractive apt-get install -y $PKGS || falla "No se pudieron instalar los paquetes"
ok "Paquetes listos"

# ── utilidades de compilación ───────────────────────────────────────────────
# clona $1 probando, en orden, las ramas/tags de $3… (vacío = rama por defecto)
clonar() {
  local url="$1" dest="$2"; shift 2
  if [ -d "$dest/.git" ]; then ok "$(basename "$dest") ya descargado"; return 0; fi
  rm -rf "$dest"
  for ref in "$@"; do
    if [ -z "$ref" ]; then corre git clone --depth 1 "$url" "$dest" && { ok "$(basename "$dest") (rama por defecto)"; return 0; }
    else corre git clone --depth 1 -b "$ref" "$url" "$dest" && { ok "$(basename "$dest") ($ref)"; return 0; }; fi
    rm -rf "$dest"
  done
  return 1
}
# compilar DIR MODO "OPCIONES_CONFIGURE" "OPCIONES_CMAKE"
#   MODO=instalar → instala en $TOOLS;  MODO=arbol → compila en su carpeta sin instalar
#   (arbol prefiere autotools, que deja los binarios en src/ como espera jugar.sh)
compilar() {
  local dir="$1" modo="${2:-instalar}" conf="${3:-}" cmk="${4:-}"
  local hay_auto=0
  cd "$dir" || return 1
  { [ -f configure.ac ] || [ -f configure.in ] || [ -x configure ]; } && hay_auto=1
  auto() {
    [ -x configure ] || { if [ -x bootstrap ]; then corre ./bootstrap; else corre autoreconf -fi; fi; } || return 1
    # shellcheck disable=SC2086
    if [ "$modo" = arbol ]; then corre ./configure $conf && corre make -j"$JOBS"
    else corre ./configure --prefix="$TOOLS" $conf && corre make -j"$JOBS" && corre make install; fi
  }
  if [ "$modo" = arbol ] && [ $hay_auto = 1 ]; then auto; return; fi
  if [ -f CMakeLists.txt ]; then
    mkdir -p build && cd build || return 1
    # shellcheck disable=SC2086
    corre cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$TOOLS" \
          -DCMAKE_PREFIX_PATH="$TOOLS" $cmk && corre make -j"$JOBS" \
      && { [ "$modo" = arbol ] || corre make install; }
    return
  fi
  [ $hay_auto = 1 ] && auto
}

# ── 2. rcssserver ───────────────────────────────────────────────────────────
paso "2/9 Servidor rcssserver"
if command -v rcssserver >/dev/null && [ $LIMPIO = 0 ]; then
  ok "rcssserver ya instalado: $(command -v rcssserver)"
else
  clonar https://github.com/rcsoccersim/rcssserver.git "$SRCDIR/rcssserver" \
         rcssserver-19.0.0 rcssserver-18.1.3 "" || falla "No pude descargar rcssserver"
  compilar "$SRCDIR/rcssserver" instalar || falla "No compiló rcssserver"
  command -v rcssserver >/dev/null || falla "rcssserver no quedó en $TOOLS/bin"
  ok "rcssserver instalado"
fi

# ── 3. rcssmonitor ──────────────────────────────────────────────────────────
paso "3/9 Monitor rcssmonitor"
if [ $MONITOR = 0 ]; then aviso "Saltado (--sin-monitor)"
elif command -v rcssmonitor >/dev/null && [ $LIMPIO = 0 ]; then ok "rcssmonitor ya instalado"
else
  clonar https://github.com/rcsoccersim/rcssmonitor.git "$SRCDIR/rcssmonitor" \
         rcssmonitor-19.0.1 rcssmonitor-19.0.0 rcssmonitor-18.0.0 "" || falla "No pude descargar rcssmonitor"
  compilar "$SRCDIR/rcssmonitor" instalar || falla "No compiló rcssmonitor"
  command -v rcssmonitor >/dev/null && ok "rcssmonitor instalado" || falla "rcssmonitor no quedó instalado"
fi

# ── 4. librcsc ──────────────────────────────────────────────────────────────
paso "4/9 Librería librcsc (la que usa el equipo)"
if [ -f "$TOOLS/include/rcsc/player/player_agent.h" ] && ls "$TOOLS"/lib/librcsc.so* >/dev/null 2>&1 && [ $LIMPIO = 0 ]; then
  ok "librcsc ya instalada en $TOOLS"
else
  LR="$SRCDIR/librcsc"
  # 1º la rama support-v18 (la de la máquina principal); si no existe, el commit del README
  if ! clonar https://github.com/helios-base/librcsc.git "$LR" support-v18; then
    corre git clone https://github.com/helios-base/librcsc.git "$LR" || falla "No pude descargar librcsc"
    ( cd "$LR" && corre git checkout 19175f339dcb5c3f61b56a8c1bff5345109f22ef ) \
      && ok "librcsc (commit del README)" || aviso "Uso librcsc master"
  fi
  compilar "$LR" instalar || falla "No compiló librcsc"
  ls "$TOOLS"/lib/librcsc.so* >/dev/null 2>&1 || falla "librcsc no quedó en $TOOLS/lib"
  ok "librcsc instalada"
fi

# ── 5. RoboTech ─────────────────────────────────────────────────────────────
paso "5/9 RoboTech (fork) — rama $RAMA"
if [ -d "$TEAM/.git" ]; then
  ( cd "$TEAM" && corre git fetch origin && corre git checkout "$RAMA" && corre git pull --ff-only origin "$RAMA" ) \
    && ok "Repo actualizado" || aviso "No pude actualizar (¿cambios locales?); compilo lo que hay"
else
  corre git clone -b "$RAMA" "$REPO_URL" "$TEAM" || falla "No pude clonar $REPO_URL (rama $RAMA). Si el repo es privado, git te pedirá usuario y token."
  ok "Repo clonado en $TEAM"
fi
cd "$TEAM" || falla "No existe $TEAM"
corre python3 scripts/parchar_librcsc.py "$TOOLS/include" || falla "No pude agregar los métodos del denoiser a librcsc"
ok "librcsc parchada (denoiser)"
[ $LIMPIO = 1 ] && rm -rf build
mkdir -p build && cd build || exit 1
rm -f CMakeCache.txt
corre cmake .. -DCMAKE_BUILD_TYPE=Release -DLIBRCSC_INSTALL_DIR="$TOOLS" || falla "cmake del equipo falló"
echo "  Compilando el equipo con $JOBS núcleos (5-15 min)…"
corre make -j"$JOBS" || falla "El equipo no compiló"
[ -x bin/start.sh ] || falla "Falta build/bin/start.sh"
ok "RoboTech compilado → $TEAM/build/bin"
cd "$TEAM"

# ── 6. Alineaciones ─────────────────────────────────────────────────────────
paso "6/9 Alineaciones (bandas, Tridente MSN, contraataque)"
if [ -f scripts/generar_alineaciones.py ]; then
  corre python3 scripts/generar_alineaciones.py && ok "Alineaciones generadas" || aviso "No se generaron (el equipo funciona igual con la oficial)"
else aviso "Esta rama no trae generar_alineaciones.py"; fi

# ── 7. HELIOS-base ──────────────────────────────────────────────────────────
paso "7/9 Rival HELIOS-base"
HB="$BT/helios-base-support-v18"
if [ -x "$HB/src/start.sh" ] && [ $LIMPIO = 0 ]; then ok "HELIOS-base ya compilado"
else
  clonar https://github.com/helios-base/helios-base.git "$HB" support-v18 "" || falla "No pude descargar helios-base"
  compilar "$HB" arbol "--with-librcsc=$TOOLS" "-DLIBRCSC_INSTALL_DIR=$TOOLS" || falla "No compiló HELIOS-base"
  # con cmake los binarios quedan en build/bin: los enlazamos donde los busca jugar.sh (src/)
  if [ ! -x "$HB/src/start.sh" ] && [ -x "$HB/build/bin/start.sh" ]; then
    for f in "$HB"/build/bin/*; do ln -sf "$f" "$HB/src/$(basename "$f")"; done
  fi
  [ -x "$HB/src/start.sh" ] && ok "HELIOS-base listo" || aviso "HELIOS-base compiló pero no encuentro src/start.sh"
fi

# ── 8. Rivales RoboCup 2026 (opcional) ──────────────────────────────────────
paso "8/9 Rivales de RoboCup 2026"
if [ $RIVALES = 0 ]; then
  aviso "Saltado. Para tenerlos después:  bash $TEAM/scripts/instalar_todo.sh --rivales --sin-prueba"
else
  if ! command -v docker >/dev/null; then
    corre sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io || aviso "No pude instalar Docker"
  fi
  if command -v docker >/dev/null; then
    corre sudo usermod -aG docker "$USER" || true
    if ! sudo docker info >/dev/null 2>&1; then
      if [ -d /run/systemd/system ]; then corre sudo systemctl enable --now docker
      else corre sudo service docker start || ( sudo dockerd >> "$LOG" 2>&1 & sleep 6 ); fi
    fi
    sudo docker info >/dev/null 2>&1 && ok "Docker funcionando" || aviso "Docker instalado pero no arrancó (en WSL: activa systemd o abre Docker Desktop)"
  fi
  cd "$TEAM"
  if [ -f scripts/rc26/descargar.sh ]; then
    corre bash scripts/rc26/descargar.sh base && ok "Equipos RC26 descargados" || aviso "Falló la descarga de equipos RC26"
    corre python3 scripts/rc26/inventario.py && ok "Inventario de rivales hecho" || aviso "Falló el inventario"
    [ -f scripts/rc26/recientes.py ] && corre python3 scripts/rc26/recientes.py --solo-rc26 && ok "Solo versiones RC26"
    echo "  (los logs del torneo para el análisis:  bash scripts/rc26/descargar.sh logs)"
  else aviso "Esta rama no trae scripts/rc26"; fi
fi

# ── 9. Atajos y prueba ──────────────────────────────────────────────────────
paso "9/9 Atajos y partido de prueba"
MARCA="# >>> RoboTech (instalar_todo.sh) >>>"
if ! grep -qF "$MARCA" "$HOME/.bashrc" 2>/dev/null; then
  cat >> "$HOME/.bashrc" <<EOF

$MARCA
export PATH="\$HOME/rc/tools/bin:\$HOME/.local/bin:\$PATH"
export LD_LIBRARY_PATH="\$HOME/rc/tools/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export LIBRCSC_DIR="\$HOME/rc/tools"
# <<< RoboTech <<<
EOF
  ok "Rutas de ~/rc/tools agregadas a ~/.bashrc"
else ok "Rutas ya estaban en ~/.bashrc"; fi
# Comandos cortos: los del equipo (scripts/instalar_comandos.sh) si existen
CORTOS=0
if [ -f "$TEAM/scripts/instalar_comandos.sh" ]; then
  if ROBOTECH_REPO="$TEAM" corre bash "$TEAM/scripts/instalar_comandos.sh"; then
    CORTOS=1; ok "Comandos instalados: robotech (lista), jugar, propuestas, revisar-robotech…"
  else aviso "instalar_comandos.sh falló (ver bitácora)"; fi
else
  mkdir -p "$HOME/.local/bin"
  printf '#!/bin/bash\ncd "%s" && exec bash scripts/jugar.sh "$@"\n' "$TEAM" > "$HOME/.local/bin/jugar"
  printf '#!/bin/bash\ncd "%s" && exec bash scripts/propuestas.sh "$@"\n' "$TEAM" > "$HOME/.local/bin/propuestas"
  chmod +x "$HOME/.local/bin/jugar" "$HOME/.local/bin/propuestas"
  ok "Comandos instalados: jugar, propuestas"
fi

if [ $PRUEBA = 1 ] && [ -f "$TEAM/scripts/rc26/tanda.py" ] && [ -x "$HB/src/start.sh" ]; then
  echo "  Jugando 1 partido corto RoboTech vs HELIOS-base, sin pantalla (~1-2 min)…"
  pkill -x rcssserver 2>/dev/null; sleep 1
  cd "$TEAM"
  if python3 scripts/rc26/tanda.py --rival helios-base --partidos 1 --half 300 \
        --etiqueta prueba_instalacion >> "$LOG" 2>&1 \
     && grep -q "partido 1" "$LOG"; then
    ok "Partido de prueba: $(grep -o 'RoboTech [0-9]* - [0-9]* [A-Za-z_-]*' "$LOG" | tail -1)"
  else
    aviso "El partido de prueba no salió bien; revisa $LOG (puedes probar a mano con: robotech → a)"
  fi
else
  aviso "Partido de prueba saltado"
fi

echo
echo "${G}${B}════════════ LISTO ════════════${N}"
echo "  Cierra y abre la terminal (o:  source ~/.bashrc ), y luego:"
echo "    ${B}jugar${N}        menú para jugar y ver partidos (monitor)"
echo "    ${B}propuestas${N}   aplicar/revertir parches y compilar"
[ $CORTOS = 1 ] && echo "    ${B}robotech${N}     lista de comandos  ·  ${B}revisar-robotech${N}  revisa la instalación"
echo "    python3 scripts/rc26/tanda.py --listar   tandas de partidos medidas"
[ $EN_WSL = 1 ] && [ $MONITOR = 1 ] && echo "  WSL: el monitor necesita Windows 11 (WSLg) para abrir la ventana."
[ $RIVALES = 1 ] && echo "  Docker: si es la primera vez, cierra sesión y entra de nuevo para usarlo sin sudo."
echo "  Bitácora: $LOG"
