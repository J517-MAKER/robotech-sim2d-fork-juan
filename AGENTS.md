# AGENTS.md — contexto para cualquier IA que trabaje en este repo

> Léelo completo antes de tocar código. Resume dónde está el proyecto, cómo se
> compila y prueba, qué reglas seguimos y qué sigue. Si algo de aquí contradice
> al código, **manda el código**: avísalo y corrige este archivo.
> Última actualización: 2026-12-09.

## Qué es

RoboTech (ByteMe, ITNL): equipo de **RoboCup Soccer Simulation 2D** en C++.
Fork de Cyrus2D Base / HELIOS Base / Gliders2D. Repo:
`J517-MAKER/robotech-sim2d-fork-juan`, rama de trabajo **`main`**.
Idioma del equipo y de la documentación: **español**.

## Mapa del repo (lo que importa)

| Ruta | Qué hay |
|---|---|
| `src/player/` | Lógica de los jugadores (la mayoría de los cambios van aquí) |
| `src/player/strategy.cpp` | Situación (ataque/defensa), posiciones de formación y `applyDynamicFormationShifts` (bloque, línea, F523) |
| `src/player/bhv_basic_move.cpp` | Movimiento sin balón: empuje de la línea, carreras al frente, apoyos |
| `src/player/bhv_defensive_move.cpp` | Movimiento al defender |
| `src/player/sample_field_evaluator.cpp`, `planner/` | Evaluación y búsqueda de pases, regates y remates |
| `src/player/live_tactics.*` | Tácticas en vivo que publica `scripts/analizar_patrones_defensivos.py` |
| `src/formations-dt/` | Formación oficial (Delaunay; `defense-formation.conf`, `normal-formation.conf`…) |
| `src/formations-alineaciones/{bandas,msn,contraataque}` | Alineaciones alternativas, **generadas** por `scripts/generar_alineaciones.py` |
| `docs/propuestas_jugadas/` | **Documento principal**: `README.md` (todo lo hecho y por qué), parches `P01…P13.patch`, PDF de la presentación |
| `docs/PARCHES_LIBRCSC.md` | Los 3 métodos que hay que agregar a librcsc para compilar |
| `docs/ROADMAP_MEJORAS.md` | Roadmap previo (jul-2026) y la regla de "un cambio por tanda" |
| `docs/propuestas_jugadas/ANALIZADOR_MSN_EN_VIVO.md` | Analizador táctico en vivo (Tridente MSN) |
| `scripts/` | Herramientas (ver abajo). **Ojo**: `.gitignore` ignora `scripts/*` |
| `tests/` | Pruebas de Python (`python3 -m pytest tests`) |

## Entorno y compilación

Linux (Ubuntu 20.04–24.04, nativo o WSL). Todo vive en `~/rc/`:

- `~/rc/tools` — rcssserver, rcssmonitor y **librcsc** (lib + headers)
- `~/rc/robotech-fork-juan` — este repo (en Linux)
- `~/rc/teams/base_teams/helios-base-support-v18/src` — rival HELIOS-base
- `~/rc/teams/rc26/` — rivales de RoboCup 2026, su inventario (`rivales_rc26.conf`), logs y análisis
- `~/rc/logs/` — partidos (`partidos/`), tandas (`tandas/<etiqueta>/`), entrenamiento

Instalación desde cero (todo automático):
`bash scripts/instalar_todo.sh` (Linux/WSL) o `scripts/instalar_windows.ps1` (Windows).
Comandos cortos del equipo: `bash scripts/instalar_comandos.sh` → `robotech` (lista), `jugar`,
`propuestas`, `revisar-robotech` (revisa la instalación), `actualizar-robotech` (git pull de main), etc.

Compilar a mano:
```bash
python3 scripts/parchar_librcsc.py ~/rc/tools/include   # una vez; idempotente
mkdir -p build && cd build
cmake .. -DLIBRCSC_INSTALL_DIR=$HOME/rc/tools && make -j$(nproc)
```
Si falla con `world_not_const`, `mutableTeammatesFromSelf` o `denoiserOverridePos`,
falta el parche de librcsc. El cerebro del equipo queda en `build/bin/start.sh`.

## Cómo se usa

- `bash scripts/jugar.sh` — menú de partidos con monitor:
  - a: vs rival · b: vs RoboTech · c–g: servidor, monitor y replays
  - h: compilar · i: opciones · k: alineación · l: entrenar MSN · j: detener todo
- `bash scripts/propuestas.sh` — aplica, revierte y compila los parches `P01…P13`.
  Detecta el estado de cada uno con `git apply --check`.
- `python3 scripts/rc26/tanda.py` — **la forma de medir un cambio**:
  - `--rival helios2026 --partidos 10 --etiqueta X` juega N partidos y mide a RoboTech con las métricas del torneo.
  - `--comparar A B` pone dos tandas lado a lado.
  - `--listar` muestra los rivales.
  - `--sin-bloque` / `--dist` apagan o ajustan P13 sin recompilar.
- `python3 scripts/rc26/analizar_equipos.py` — analiza los 144 partidos de RC26 → `~/rc/teams/rc26/analisis/reporte.md`.
  Con `--dir X` escribe en `analisis/<X>/` y no pisa el del torneo.
- `python3 scripts/entrenar_alineacion.py` — búsqueda aleatoria de parámetros del Tridente MSN → `msn.params.json`.

## Estado de los parches (2026-12-02)

| Parche | Qué | Estado en `src/` |
|---|---|---|
| P01–P07 | bugs (saque inicial, tiro libre indirecto, Voronoi, offside O1, marcaje en balón parado) + córner ensayado + saque de banda rápido | **aplicados** (commit f5b225d) |
| P08, P09, P11 | caché de Voronoi, medios respetan O1, planificador 350 evaluaciones | **aplicados** |
| P12 | bloque compacto suave | solo como `.patch` (no aplicado) |
| P13 | **bloque alto y compacto** (línea a 10 m del balón, bloque ~22 m, interruptor `ROBOTECH_BLOQUE=0` / `ROBOTECH_BLOQUE_DIST`) | solo como `.patch`; **pendiente de medir** |

**P12 y P13 son excluyentes** (tocan el mismo bloque de `strategy.cpp`).
Después de esta tabla llegaron más propuestas por pull request (p. ej. P16 saque de puerta corto, P17 córner
en contra): revisa `git log` y los PR del fork para el estado real, y actualiza esta tabla.

**Ramas**: `main` del fork es la de referencia (lo integrado). Las ramas de trabajo (`analisis/...`,
`propuestas-jugadas`) se ponen al día con `git merge origin/main` y vuelven a `main` por pull request.

## Reglas del equipo (no negociables)

1. **Un cambio por tanda.** Define antes qué métrica debe moverse y cuánto. Si no mejora o empeora, se revierte.
2. Un cambio nuevo entra **como parche** en `docs/propuestas_jugadas/PNN_nombre.patch`, generado contra `HEAD` con
   `git diff`. Se agrega a `scripts/propuestas.sh` (descripción) y al `README.md` (diagnóstico, qué cambia, riesgo).
   Pasa a `src/` en un commit solo **después** de medirlo con `tanda.py`.
3. Los parches deben aplicar limpio sobre `HEAD` con `git apply --check`. Indica si alguno choca con otro.
4. Prefiere piezas autocontenidas a trasplantar sistemas completos de otros equipos: los trasplantes de la defensa
   de Cyrus fallaron (0 goles en 30 partidos).
5. Si un cambio se puede apagar con una variable de entorno, mejor: se compara con el mismo binario.
6. Muestras pequeñas engañan: 6 partidos es ruido; para decidir, 10–20 por tanda.

## Trampas conocidas

- **`.gitignore` ignora `scripts/*`**: cada script nuevo se sube con `git add -f scripts/...`.
- **Saltos de línea**: la copia de Windows del repo está en CRLF. Un `.sh` con CRLF no corre en Linux. No hagas
  `git add .` desde Windows. Para comparar, usa `git diff --ignore-cr-at-eol`.
- **librcsc** necesita los 3 métodos de `docs/PARCHES_LIBRCSC.md` (`scripts/parchar_librcsc.py`).
  Si librcsc está en `/usr/local`, el parcheador necesita `sudo`.
- **Formato de los equipos de RC26 (SS2DTR)**: `./start IP RUTA N`, un jugador por llamada, N=1..12 (12 es el coach).
  Los logs del torneo vienen como un `*_log.tar.gz` por partido.
- **Índices en `M_positions`**: `M_positions[i]` corresponde al rol `i+1`:
  - 0 portero · 1–2 centrales · 3–4 laterales · 5 medio defensivo
  - 6–7 medios ofensivos · 8–9 extremos · 10 centro delantero
- **No mates procesos con `pkill -f` y patrones amplios**: usa `pgrep -x` y `pkill -x`, o grupos de proceso (`setsid`).

## Lo que enseñó RoboCup 2026 (144 partidos; RoboTech 10.º de 13)

| Métrica | Top 4 | RoboTech |
|---|---|---|
| Goles a favor / en contra por partido | — | 1.05 / 3.33 |
| Altura de la línea defensiva (x) | −17.2 | −21.9 |
| Largo del bloque | 23.6 m | 31.3 m |
| Pases por posesión | ~10 | 3.5 |
| Precisión de pase | ~93 % | 79.6 % |
| Ataque por el centro | 27 % | 18 % |
| Posesión en el tercio rival | 43 % | 34 % |
| Remates por partido | 5.2 | 2.9 |
| Goles de balón parado | 17.5 % | 50 % |

Diagnóstico: defensa hundida y estirada → muchos goles en contra; se pierde el balón muy rápido; el ataque se
carga a las bandas y depende del balón parado.

## Qué sigue (en orden)

1. **Medir P13**:
   - `tanda.py --etiqueta p13_off --sin-bloque` y `--etiqueta p13_on` contra un rival RC26 (p. ej. `helios2026`), 10 partidos cada una, luego `--comparar`.
   - Validar en vivo con `jugar.sh`.
   - Si suben los goles en contra por balones a la espalda, probar `--dist 12–14` antes de descartar.
2. **P14 — retención y apoyos**: más pases por posesión y mejor precisión (los compañeros se ofrecen cerca del portador; umbrales del generador de pases).
3. **P15 — juego por el centro**: malus de banda en el evaluador (punto 2 del roadmap); tener en cuenta que choca con las líneas de P08.
4. Entrenar el Tridente MSN contra rivales de RC26 (no solo HELIOS-base) para no sobreajustar.
