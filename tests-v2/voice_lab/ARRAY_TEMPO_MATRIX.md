# PR5-B · Elección de sala sobre trayectorias medidas de tempo

Protocolo propuesto y fijado antes de la primera comparación, a partir de
`4c99a20b637f276a708ad8e0057bea65252e7367`. El insumo completo se verifica
con el sello externo de PR5-A. La versión exacta del árbitro que se ensaye
se registra por separado. No se modifican los 23 archivos de PR5-A.

## Hipótesis y brazos

Con el mismo PCM y los mismos scores, el veto de PR4 puede evitar que una
activación lejana se atribuya a la sala equivocada. Podría también eliminar
pedidos válidos. Se conservan las 72 ondas de ajuste y las cuatro mezclas
de cada una, sin elegir ejemplos por el resultado. Para cada mezcla se
recorren las rotaciones 0 y 3, que ubican escritorio en el rol 0 (fuente)
y el 1 (rival), respectivamente. Se usa el orden original por roles y el
inverso exacto. Son 1.152 cronologías por brazo, 4.608 en total.

| Brazo | Tempo adicional | Árbitro |
|---|---|---|
| desk | Solo escritorio | Ordinario |
| all_pr3 | Cuatro salas | Elección secundaria PR3 |
| all_pr4 | Cuatro salas | Elección PR3 y veto de sala PR4 |
| desk_pr4 | Solo escritorio | Elección PR3 y veto de sala PR4 |

Se mantienen las cuatro primarias. Cada prueba comienza en frío y respeta
las barreras de cuadro de PR5-A. Se verifica el consumo de Silero y de la
primaria por sala y de ambas vistas de tempo cuando corresponda. No se
recalcula ONNX ni se promueve un score adicional a primario. El verificador
compartido de prueba acepta toda entrada secundaria con texto fijo no
vacío. El reloj acelerado y la respuesta inmediata permiten observar
exposición bajo ese supuesto. No reproducen la demora o precisión de
Parakeet, la concurrencia física, el resto del asistente ni una acción.

## Observaciones y criterio de descarte

Se registran aperturas por sala y vía, descartes por causa, selección,
publicaciones en orden, tipo, sala, unicidad de origen, ambigüedad, corte y
geometría. Todo intervalo publicado debe corresponder al PCM de esa sala.
Los cierres pendientes al agotar la traza o la espera acotada constituyen
fallos explícitos. Se rechaza la evidencia incoherente, incompleta o con
fuentes, scores o huellas distintas. No se agregan cuadros para forzar un
cierre. Dos entregas en una misma cronología cuentan como duplicación,
independientemente de la sala. No se infiere una acción duplicada.

Se evalúan como dirigidos los 51 pedidos en `clear` y `gain`. Se espera la
sala del rol 0. El éxito exige una sola entrega, sin pendiente, en la sala
prevista, sin ambigüedad ni corte y con cobertura de la frase según las
anotaciones y el retardo de mezcla de ese rol. Se informa aparte la
condición de origen único. En `tie` no se elige una sala correcta y toda
atribución clara se considera riesgo. `quiet` sin habla y las 21 frases de
control en todos los perfiles se cuentan como controles. Toda entrega,
incluso ambigua, es exposición. Se distinguen pedidos, controles, perfiles,
rotaciones y cambios al invertir el orden de llegada.

Se contrastan los tres brazos experimentales con `desk`, y `all_pr4` con
`all_pr3` para aislar el veto con las mismas vistas habilitadas. Se cuentan
ganancias y pérdidas pareadas, errores claros, duplicaciones, exposiciones
y cambios en publicaciones primarias. Un pendiente, una pérdida, un
duplicado, una atribución clara errónea o una exposición nueva descartan
el brazo para promoción. Se exige además alguna mejora frente a la base.
Estos criterios son de investigación sintética. No confieren permisos
ni se extrapolan a la instalación.

## Reproducción

Protocolo en `482251bf46e03df35cf17bcaa14e7e965239ff3a`. Desde el mismo
checkout Linux limpio para generación y verificación, como `yo`. `INPUT_SHA`
debe ser la huella de `run.json` de PR5-A conservada fuera de su directorio.
Si se cambia el árbitro hay que registrar y ejecutar otra serie completa.

```sh
umask 077
L=/home/yo/.local/state/nexa-reliability-20261215
OUT="$L/rc40pr5b1"
RUN=tests-v2/voice_lab/array_tempo_matrix.py
: "${INPUT_SHA:?required}"
SEAL=$(nice -n 10 python -B "$RUN" "$L" "$OUT" --input rc40pr5a2 "$INPUT_SHA") || exit 1
printf '%s\n' "$SEAL"
python -B "$RUN" "$L" "$OUT" --input rc40pr5a2 "$INPUT_SHA" --verify "$SEAL"
```

El lanzador verifica el banco, el manifiesto y las huellas de los modelos
y las bibliotecas originales mediante `array_tempo.load_verified`. Solo se
ejecuta el test `measured::tempo::run::pipeline::synthetic_array_tempo_matrix`
con `voice-lab`. No necesita la feature `hardware`. `--verify` exige ambos
sellos y reconstruye las métricas sin lanzar Rust. El productor de PR5-A
puede pertenecer a otro commit si el inventario sellado no cambió. Se exige
el mismo commit y las mismas fuentes de PR5-B al reverificar su resultado.

* `observed.jsonl` contiene las 4.608 filas nativas. Los índices de sala
  física son escritorio 0, living 1, cocina 2, hall 3. `order` se expresa
  en esas salas. El cuadro de apertura se numera desde cero. Las posiciones
  de intervalos son muestras mono a 16 kHz, con fin exclusivo. Los scores
  son bits f32 expresados como enteros. Las llamadas del verificador
  conservan todas las posiciones compatibles del PCM sin relleno. No se
  deduce una sala a partir de una huella compartida.
* `paired.jsonl` conserva las 1.152 cronologías, su categoría, la sala
  esperada si existe, los resultados por brazo y los contrastes positivos.
  Cada línea remite al índice del escenario de PR5-A. El orden de llegada
  queda separado de la identidad del mezclador.
* `run.json` liga ambas salidas, el sello de entrada y las fuentes. En
  `summary.groups.overall` hay 408 cronologías dirigidas, 204 empates y
  540 controles por brazo. `primary` incluye las recuperadas. `first_wrong`
  corresponde a la primera publicación clara errónea si la primera fue
  clara. `wrong_clear` mira todas. Un error previo no se atribuye a una
  secundaria nueva. `summary.orders` distingue un cambio de primera sala
  de un cambio de primera sala clara, incluida su ausencia.
  `summary.pairs` registra también cambios de intervalos primarios,
  elevaciones de claridad o unicidad y pérdidas de éxitos con fuente única.
  Se marcan como bloqueos conservadores, al igual que entregar otro
  intervalo en un control que ya tenía alguna exposición.

El último acuse de consumo incluye el último cuadro completo de cada sala.
El ensayo no inyecta silencio para completar una apertura pendiente.
`pending_capture` es el saldo sin resolución de captura tras esa barrera.
`pending_send` es el saldo seleccionado sin entrega ni descarte tras
esperar hasta 1,85 s. Una divergencia entre observador, contadores y
publicaciones impide sellar la corrida. Se rechazan caídas del verificador.
La espera de 1,5 s de la prueba de quietud es real. Las fechas de llegada
pueden agruparse en ráfagas por la cola y la velocidad de reproducción.
La verificación offline certifica los datos de una corrida. Una segunda
corrida nativa permite evaluar variación del arbitraje y del orden.
