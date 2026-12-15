# Arbitraje con cuatro micrófonos y detección primaria en CPU

## Protocolo previo al ensayo

Estado propuesto. Punto de partida `2436a58e898e1cdcf96ce67c36cfdad22ae25ba3`.
Se mantienen las mezclas de `array_lab.py` y `tests/array_lab.rs`, el mismo
`RoomPipeline` y el árbitro compartido. No hay grabaciones de la casa,
actuación, transcripción, detector secundario ni inferencia de permisos. El
experimento sólo evalúa atribución sobre el banco sintético `tune` congelado.

Por cada ensayo se ejecutan tres brazos pareados en este orden.

1. `forced` usa un disparo programado por rol y las etiquetas binarias de energía
   de fuente del laboratorio anterior.
2. `silero` conserva ese único disparo y emplea las probabilidades de Silero.
3. `primary` emplea las mismas probabilidades y todos los puntajes de la cabeza
   primaria OpenWakeWord con el umbral operativo 0,40, sin fabricar cruces.

El primer cambio aísla el VAD. El segundo aísla la cabeza primaria a VAD
constante. Ambos pasan los valores crudos de cada cuadro a la tubería sin
consultar etiquetas de resultado. Se conservan todas las ausencias de cruce
y los cruces repetidos. Un cruce es el primer cuadro sobre el umbral o la
transición de debajo a igual o superior. Se informa latencia acústica desde
el inicio anotado, con fin del primer bloque de cruce y resolución de 80 ms.
Puede ser negativa. Se distingue el origen global del inicio local desplazado.
No es latencia de cómputo o de servicio.

Misma semilla 20261215. El modo rápido usa los 3 casos de la matriz anterior
y el completo los 51 pedidos `near`. Cada uno se cruza con ocho perfiles,
cuatro rotaciones y los dos órdenes inversos de entrega. Son 192 o 3264
ensayos por brazo. Son réplicas correlacionadas. En `early_far` sólo cambian
los tiempos y puntajes forzados respecto a `clear`. Las mezclas y las trazas
deben ser idénticas en esos perfiles, así como la elección primaria a igual
orden y rotación. Una discrepancia obliga a investigar reproducibilidad.
Los retardos, ganancias y ruido son artificiales. El golpe y la desconexión
se mantienen en sus cuadros programados, aunque la detección real se anticipe,
llegue después o nunca ocurra.

Los pesos del frontal y clasificador se fijan con `rebind_reads.PRIMARY`.
Se requieren SHA-256 externos de Silero y la biblioteca ORT, junto con la
huella congelada del manifiesto y de cada WAV. El proceso emplea los
adaptadores de CPU y reinicia ambos modelos antes de cada mezcla distinta.
La caché sólo vive en memoria durante ese proceso. Se identifica por los
bytes f32le de la mezcla completa, preservando longitud y orden. El trabajo
de los modelos queda fuera de la carrera de cuatro salas. La barrera
sincroniza la entrega de cuadros sin esperar 80 ms de reloj real entre ellos.
El árbitro usa reloj de pared. Se conserva el límite de 1,5 segundos para
la entrega acelerada de cada ensayo. No caracteriza pausas de una conversación
continua ni concurrencia real bajo presión de CPU.

## Criterios de interpretación y refutación

* Los perfiles con origen inequívoco mantienen todos sus ensayos en el
  denominador. Se distinguen ausencia de cruce, ausencia de detección de la
  tubería, pérdidas tras detección, publicaciones únicas correctas o
  incorrectas con marca clara o ambigua y duplicados. Se cuentan además
  cesiones, recuperaciones y cambios al invertir el orden. Los contadores
  de detección y cesión no son publicaciones.
* Por separado se miden el relevo tras desconexión, empate y ruido sin voz.
  El relevo no acredita que la persona se encuentre en esa sala. Se miden
  emisiones de ruido y empates sin veto. Las cifras de acierto no se calculan
  sobre una selección favorable de micrófonos activados.
* Una pérdida de un pedido antes acertado, una publicación duplicada, un
  error de sala claro, una emisión sobre ruido o un empate sin veto refutan
  una sustitución directa en este ensayo. Las pérdidas y ganancias se
  contabilizan por separado en ambos cambios. Superar estos controles no
  prueba fiabilidad física ni autorización para ninguna acción.

## Reproducción

El protocolo se fijó en `ffd8da7c`. La ruta anterior de [ARRAY.md](ARRAY.md)
sigue disponible al omitir `--onnx`. En Linux, como `yo`, usar un checkout
limpio, Cargo offline, `TUNE` congelado y salidas nuevas fuera de Git.
`MODELS` contiene `wakeword/nexa.onnx`, `wakeword/melspectrogram.onnx`,
`wakeword/embedding_model.onnx` y `vad/silero_vad.onnx`. `ORT` apunta al
archivo local de la biblioteca CPU compatible. Obtener `VAD_SHA` y `ORT_SHA`
de las huellas externas verificadas de esos dos archivos.

```sh
umask 077
python tests-v2/voice_lab/array_lab.py "$TUNE" "$REPORT" \
  --onnx "$MODELS" "$ORT" "$VAD_SHA" "$ORT_SHA"

python tests-v2/voice_lab/array_lab.py "$TUNE" "$FULL_REPORT" \
  --onnx "$MODELS" "$ORT" "$VAD_SHA" "$ORT_SHA" --full
```

Para explorar la recuperación grupal en los tres brazos agregar
`--group-recovery` y elegir otro archivo de salida. Se mantiene el mismo
`plan_sha256` a igual tamaño de matriz. Una medición completa devuelve 0
aunque existan pérdidas. Entradas inválidas o errores de ejecución devuelven
2. El lanzador selecciona `synthetic_array_onnx` en `array_lab.rs` con la
característica `hardware` para acceder a los adaptadores CPU en Linux.
Las entradas siguen siendo fuentes de prueba en memoria. No se abren
dispositivos físicos ni conexiones a servicios.

### Controles de integridad

* Se comprueba el banco íntegro con `experiment.validate_bank` y se coteja el
  manifiesto de `tune` con `rebind_reads.BANKS`. Las huellas del checkout,
  modelo, frontal, VAD, biblioteca y banco se verifican antes y después de la
  ejecución. La ruta modelo se resuelve localmente. El informe conserva
  huellas y rutas relativas de código, sin rutas de insumos.
* El ejecutor Rust verifica los SHA y formatos de los WAV, calcula el SHA-256
  de los bytes mono f32le de cada mezcla y reutiliza sólo trazas del mismo
  contenido en ese proceso. Los puntajes se trasladan sin redondeo, con
  enteros que codifican los bits f32. En la barrera de cada micrófono se
  compara cada muestra recibida con los bits originales de su mezcla.
  El analizador valida longitudes, rango, procedencia por perfil, rotación,
  orden y que todas las trazas estén utilizadas. No se generan WAV nuevos.
* Para que el último cuadro decida antes de retirar un micrófono en el
  ensayo nuevo, se registra una notificación de escritura pendiente con una
  única muestra adicional en la cola. Sólo confirma que el consumidor ya
  solicitó la siguiente lectura. Esa fracción jamás se completa ni alcanza
  VAD, detector o árbitro. Se exige exactamente el número de cuadros de
  entrada. Los marcadores de prueba cubren el disparo en el último cuadro
  antes de la desconexión y antes del cierre normal.
* La sincronización se apoya en la cola actual y en que el productor y
  consumidor se sondean en la misma tarea de sala. Si cambia este contrato
  se deben repetir las pruebas de último cuadro. Una espera excesiva aborta
  el ensayo. El control antiguo conserva su regla de liberación anterior.

### Lectura del JSON

`by_kind.source` agrupa únicamente las salas con objetivo inequívoco.
`fallback`, `tie` y `quiet` tienen sus propios denominadores. `by_profile` y
`by_source` conservan los perfiles y rotaciones. `overall` incluye también
relevos en `selection` y no debe leerse como exactitud de localización.

* En cada grupo, `arms.forced`, `arms.silero` y `arms.primary` comparten
  las mismas posiciones. `selection` incluye todos los casos con destino.
  `outcomes` desglosa publicaciones únicas y pérdidas. `no_mic_crossed`
  cuenta ensayos sin ningún cuadro sobre umbral. `no_mic_detected` cuenta
  ensayos sin detecciones de la tubería. `rooms_detected` es el histograma
  del número de micrófonos que efectivamente detectaron. `source_not_first`
  y `distant_only` separan el adelanto estricto del caso en que el origen
  nunca cruzó. `yielded_trials` cuenta ensayos con alguna cesión y
  `endpoints.yielded` las cesiones individuales.
* `crossing_ms` usa rango más próximo. `first_ms` es el primer cruce entre
  canales y `source_ms` el del canal de origen, ambos relativos al inicio
  general. `winner_local_ms` se calcula sólo para una publicación única,
  descontando el desfase del canal correspondiente. No se atribuye un inicio
  de voz a `quiet`. Cada distribución conserva su propio `n`. En los dos
  brazos forzados son tiempos programados.
* `changes` separa ganancias y pérdidas por comparación pareada.
  `order_changed_including_flags` cuenta también cambios de ambigüedad,
  recuperación o elección en solitario. `counterexamples` reúne las
  refutaciones de la sustitución directa. `substitution_refuted=false` no
  certifica calidad en la instalación.
* `results[i]` corresponde a `plan.trials[i]`. `pcm_sha256` sigue el orden
  relativo de roles, sin rotación. `reference_levels` conserva sólo las
  etiquetas del generador con el disparo programado y energía de la fuente.
  Las observaciones reales están en `trace_summary.observations` por SHA de
  mezcla. `primary_frames` cuenta cuadros desde umbral inclusive y `crossings`
  las entradas a ese estado. `first_frame` empieza en cero. `vad_frames` usa
  0,5 como diagnóstico. El endpoint recibió las probabilidades completas.
  `scores_sha256` concatena pares little-endian de bits f32 de VAD y detector.
  Se descartan las trazas completas y el plan temporal al terminar.
