# Salud observada de la cadena de voz

## Uso

`voice_health.py` procesa una sesión JSONL de la sonda pasiva con Python 3.10+
y la biblioteca estándar. No abre dispositivos, sockets, modelos ni servicios.
Para recoger una sesión usar el procedimiento operativo de KZA. Reservar
`FILE` como archivo privado nuevo fuera del repositorio. La sonda se ejecuta
en el entorno autorizado de Nexa. El lector puede trabajar sin conexión.

```sh
(
umask 077
set -C
exec 3>"$FILE" || exit 2
rc=0
bash deploy/nexa/watch-audiod-arch.sh --samples 121 --interval 10 >&3 || rc=$?
exec 3>&-
case "$rc" in 0|1|3) ;; *) exit "$rc" ;; esac
test "$(wc -l < "$FILE")" -eq 121 || exit 2
python3 -B tests-v2/voice_lab/voice_health.py "$FILE" --max-gap-ms 15000 || exit 2
exit "$rc"
)
```

Usar `-` para leer la entrada estándar. Una ejecución válida emite un único
JSON agregado `nexa-voice-health-summary-v1`. El código 2 indica archivo
inaccesible, formato o argumentos inválidos. No se emite un informe parcial
ni se imprime contenido de entrada en los errores. Incluso una sesión de
sondeos fallidos puede ser válida. Revisar siempre `polls.ok`, duración,
cobertura y tamaño de las muestras antes de interpretar porcentajes.

## Contrato de entrada

Una sesión contiene de 1 a 8.641 líneas UTF-8, de hasta 16 KiB por línea.
Cada objeto tiene `v=1` y `ms` desde el inicio de la sesión al comenzar el
sondeo, estrictamente creciente. La marca inicial admite cero. Un fallo de la
sonda añade `error=true` y admite un campo opcional `cause`. Sus únicos valores
son `audio_rpc`, `microphones_rpc`, `brain_rpc`, `payload`, `restart` y `transport`.
`polls.error_causes` cuenta cada categoría y agrupa los fallos sin causa
de las series anteriores en `unspecified`. Todos dejan indeterminada la salud
de los micrófonos. La sonda puede terminar con código 0 para una serie completa,
3 para una parcial o 1 si fallaron todos los sondeos. El lector devuelve 0
para cualquiera de las tres series válidas.

El ejemplo devuelve al llamador el resultado de la sonda. Ejecutarlo en un
script con un archivo nuevo y un directorio privado. Confirmar que
`polls.total` coincide con la cantidad solicitada. Una interrupción de SSH
puede dejar una serie válida pero truncada. El JSONL revela actividad por
sala aunque no contenga audio. Conservarlo solo durante la validación local,
fuera de Git y del índice. Para comparar ensayos guardar únicamente agregados.

Un éxito exige todos los campos definidos
en `SUCCESS`, `AUDIO` y `BRAIN` del lector. `rooms` admite cualquier subconjunto
de escritorio, living, cocina y hall. Cada sala exige `ROOM_KEYS` completo.
El único campo opcional en la sala es `guard`, descrito a continuación.
No se admiten campos extra, claves duplicadas, marcas repetidas ni números
decimales. Los enteros son uint64 salvo `listeners` uint32, estados de salud
0 a 3 y estado de captura 0 a 5. `age_ms` admite nulo. `connected`, `signal`,
`stale`, `bad` y `error` son booleanos estrictos.

Los contratos de origen están en
[audio.proto](../../crates/nexa-proto/proto/nexa/v1/audio.proto#L32),
[common.proto](../../crates/nexa-proto/proto/nexa/v1/common.proto#L58),
[la instantánea de captura](../../crates/nexa-audiod/src/grpc.rs#L546) y
[el estado del consumidor](../../crates/nexa-brain/src/control/home.rs#L9).
`audio_ms` y `brain_ms` representan tiempo de actividad de los procesos.
No concatenar sesiones. El formato carece de identificador de arranque.
El resumen excluye las líneas originales, tiempos absolutos, puertos,
detalles libres, interlocutores, audio y texto.

## Exposición a las protecciones de ruido

El observador local consulta los campos 11 a 20 de `WakeCounters`.
Si aún no recibió una trama procesada, o si el servicio es anterior,
omite el bloque `guard`. El resumen sin cobertura da `null`. Un cero de un
contador opcional antiguo no prueba ausencia de protección.

Cada trama de 80 ms procesada pertenece a un único estado, según el
temporizador al decidir (`normal`, `strict` o `cooldown`). Las exposiciones
incluyen reproducción y captura activa. Los bloqueos sólo incluyen cruces
del detector primario elegibles antes de disparar. Un cruce bloqueado se
contabiliza de inmediato y los demás pueden demorar una trama. Al cerrar
o desconectar se incorpora el último pendiente. La suma saturada de los
dos contadores de bloqueo debe coincidir con `guard_frames`.

El lector sólo acumula diferencias entre dos extremos válidos con cobertura
de la sala y con el bloque completo en ambos. Una regresión o saturación
interrumpe ese cálculo. `intervals` y `observed_ms` indican la cobertura
temporal de la medición. `frames` es el denominador de `pct` por estado.
La fracción `voice_pct` usa como denominador todas las tramas con VAD de
al menos 0,5 después de enmascarar el eco. Sin denominador la fracción
queda en nulo. `blocked_voice_frames` es la intersección de voz y bloqueo
en la misma trama. Se exige consistencia de los subconjuntos y de su unión
tanto en las lecturas como en sus diferencias.

Varias tramas pueden corresponder a una sola palabra. La actividad de voz
puede ser televisor o conversación. Estos contadores no miden por sí solos
pedidos perdidos, no identifican al hablante y no habilitan acciones.

## Continuidad

- `polls.elapsed_ms` abarca del primer sondeo al último. `gaps_ms` describe
  los intervalos entre inicios, incluidos errores. `long_gaps_ms` cuenta los
  superiores al máximo elegido. El valor por defecto de 15 s deja 5 s de
  margen al período nominal de 10 s. Adaptarlo explícitamente a otras cadencias.
- `intervals.ms` reparte cada intervalo una sola vez. Un sondeo fallido corta
  ambos lados. También cortan los huecos excesivos, una caída del tiempo
  activo de cualquiera de los procesos, un tiempo activo menor que el intervalo
  y una regresión de contador global, en ese orden. Un tiempo activo corto
  constituye una sospecha. El inicio de la consulta puede diferir del momento
  de medición. `breaks` desglosa señales concurrentes en pares de éxitos.
- Cada sala agrega cortes por ausencia, pausa confirmada en estado 4, borde
  de pausa y regresión de contador local. `covered_ms`, `mute_excluded_ms`
  y `unobserved_ms` suman la duración de la sesión. Los dos últimos quedan
  fuera del denominador de avance. `unobserved_gaps_ms` agrupa huecos seguidos
  hasta otra muestra elegible o una pausa. Los mapas de motivos omiten ceros.
- `audio.deltas` y `brain.deltas` suman incrementos solo sobre intervalos
  globales cubiertos. Cada `rooms.<sala>.deltas` usa la cobertura de su sala.
  Nunca se acredita el valor inicial del contador. `recoveries` es el contador
  del servicio. `recovered` se refiere a selecciones de voz recuperadas.
  Los contadores de anomalía de señal de Audio son globales. No atribuirlos a
  una sala por coincidencia temporal.

## Fallos digitales por sala

Cuando ambos extremos informan `signal_faults`, el resumen procesa las
diferencias por sala desde el último sondeo comparable. Una fuente anterior
puede omitir el bloque. En ese caso se desconoce el resultado y se conserva
el formato del informe histórico si el campo falta en toda la serie.

Los tres contadores se incrementan desde el cuadro 75 consecutivo de 80 ms
inclusive, sin sumar retroactivamente los 74 anteriores. `clipping` registra
al menos 1 % de muestras a 0,99 o más en valor absoluto. `near_zero`
registra cuadros íntegros dentro de un paso de cuantización S16 de cero.
`frozen` registra cuadros idénticos. Puede coincidir con cualquiera de los
otros dos. No sumar los tres porcentajes. Cada cuenta se divide por los
cuadros recibidos en intervalos comparables. Un contador regresivo o
saturado impide dar crédito a ese intervalo.

`flagged_intervals_ms` suma una vez cada intervalo donde creció alguna
cuenta. Un solo cuadro marcado puede afectar un sondeo completo.
`fresh_signal_without_flag_ms` exige avance, frescura y señal positiva
en ambos extremos sin nuevos cuadros marcados. Su porcentaje usa el
tiempo observado con contadores comparables, incluidos los intervalos
sin avance. Informar también la cobertura y las ausencias. Ni el avance
ni la ausencia de marcas acreditan voz inteligible. Las marcas son
informativas y no inician una recuperación.

## Disponibilidad y restablecimiento

En cada sala `polls.eligible` excluye errores, ausencias y pausa confirmada.
`fresh_pct` exige estado receptor, edad conocida, contador de tramas positivo y
ausencia de `stale`. `fresh_signal_path_pct` añade RMS finito positivo, al menos
un suscriptor y conexión de Brain. `path` distingue falta de suscriptor,
suscriptores múltiples y falta de conexión con alguna sala presente sin pausa.
El último estado incluye conexión en curso. Un suscriptor puede ser ajeno a
Brain. Las observaciones de los procesos no son atómicas.

Informar también `verified_path_pct_excluding_mute`. Divide los sondeos
con señal fresca, suscriptor y conexión por **todos** los sondeos salvo la
pausa observada. Con 90 errores y 10 lecturas buenas, la fracción verificada
es 10 % y la calculada sobre lecturas elegibles es 100 %. Los errores y las
salas ausentes siguen siendo desconocidos. Una sala siempre ausente da 0 %
verificado y una siempre en pausa da nulo. Ninguna cifra mide por sí sola
el tiempo disponible ni permite atribuir el corte al micrófono.

`no_advance_ms` suma intervalos cubiertos donde no cambió el contador.
`advancing_ms` acepta cualquier incremento. `fresh_advancing_ms` exige además
frescura en ambos extremos y `fresh_signal_advancing_ms` pide señal positiva
en ambos. `advanced_fresh_null_signal_intervals` señala tramas que avanzan
con señal nula o no finita al final. Las edades conocidas de las muestras
elegibles se agrupan en `age_ms`. `fresh_age_ms` usa solo las frescas.

`not_fresh`, `no_advance` y `fresh_null_signal` separan episodios por causa.
La pérdida de frescura interrumpe la evaluación de señal. Un corte censura
el episodio pendiente y `cuts.end` cuenta los abiertos al terminar. Un
episodio puede estar censurado a la izquierda y a la derecha. `restored`
exige una observación buena continua posterior. Entre los episodios cerrados,
el tiempo desde la detección hasta el restablecimiento queda entre
`first_bad_to_last_bad_ms` y `first_bad_to_good_ms`. La anchura de esa ventana
es `last_bad_to_good_ms`. Con evidencia buena anterior y posterior se informa
también `bounded_duration_lower_ms` y `bounded_duration_upper_ms`. El mínimo
abarca las observaciones malas, incluyendo el primer intervalo completo si
no avanzaron las tramas. El máximo abarca ambos extremos buenos.

Las distribuciones muestran mediana aritmética, p50, p95 y p99 por rango
superior y máximo. Sin datos devuelven `n=0` y valores nulos. Los porcentajes
sin denominador también son nulos. Son resúmenes de extremos muestreados.
Puede haber cambios entre sondeos. Estas métricas no validan inteligibilidad,
detección de pedidos, WER, falsos positivos por hora ni ejecución doméstica.
