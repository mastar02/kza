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

## Protocolo previo de competencia hipotética con P12

Extensión exploratoria posterior al primer ensayo de la cabeza primaria.
Se fija antes de medir este contraste. El caso de comparación queda anclado
a una salida completa de `3e69c93c919e014b6b3c7dc72d7d06999c0a7abd`,
fijada por SHA externo. Mismos tres casos rápidos o los 51 completos, sin
elegir por acierto, con idénticas muestras, perfiles y árbitro que esa salida.

**Es una simulación de competencia con prioridad local simultánea.**
En servicio, `SecondaryWake` no reclama la sala y su recorrido pasa por
verificación y controles propios. Aquí se estudia el riesgo de que una
segunda cabeza pudiera competir directamente en el árbitro. No corresponde
a la política del servicio, no estima órdenes ejecutadas y no se utiliza para
promover, desplegar ni autorizar ningún cambio.

Se ejecutan tres brazos sobre idénticas trazas de Silero, primaria y P12.
En `primary` sólo se ofrece la primaria. `desk_p12` equipa exclusivamente
la sala escritorio por identidad después de rotar los roles. `all_p12`
equipa las cuatro salas por igual. En cada cuadro local de una sala
equipada, si la primaria alcanza 0,40 se conserva exactamente su puntaje,
incluido cuando P12 lo supera. Sólo si la primaria queda por debajo y P12
alcanza 0,90 se usa en su lugar el puntaje de P12. En los demás cuadros se
mantiene la primaria. Se usan comparaciones f32 en ambos casos. Un aporte
anterior puede adelantar una captura. Uno posterior puede intervenir en
otra decisión. No se usa información futura para evitar estas colisiones.

No se modifica el conjunto de modelos de la primera medición. La sonda
independiente y sus dos archivos de frontal se verifican por
`rebind_reads.PROBE`. Se recalculan los puntajes porque el informe de
referencia sólo conserva huellas y resúmenes. Se reutilizan entre rotaciones,
órdenes y brazos. Se exige que vuelvan a coincidir huellas de señales y
puntajes previos, contadores y publicaciones de `primary`, sin depender del
orden de llegada de los mensajes al informar una elección. Si no coinciden,
se rechaza la comparación.

Separar siempre la cobertura acústica por sala de las elecciones resultantes.
Por cada sala equipada distinguir si sólo cruzó una cabeza, si cruzaron en el
mismo primer cuadro o si una se adelantó a la otra. Contar los cuadros de
coincidencia y aportes de P12 posteriores a un cruce primario. Sobre el total
de casos con destino inequívoco informar también los desenlaces de todas
las omisiones iniciales, ganancias o pérdidas de aciertos claros, nuevas
atribuciones equivocadas claras o ambiguas, y las desviaciones a escritorio
cuando el origen es otro. Mantener ruido, relevo, empates, orden inverso y
duplicados como pruebas separadas. Los dos perfiles con PCM idéntico deben
seguir coincidiendo. Cualquier pérdida de acierto claro, error claro,
duplicado, publicación en ruido, empate sin veto o discrepancia a señal
idéntica impide proponer sustitución incluso con ganancia neta. No se
estiman falsos positivos por hora, conversación, visitas ni cobertura en la
casa real.

### Uso del contraste P12

El protocolo específico se fijó en `31b1a703`. Generar primero el informe
de referencia con `3e69c93c` y su SHA externo. Usar la misma grilla rápida
o completa y mantener la misma opción de recuperación para las dos corridas.
`PROBE` es el archivo ONNX de P12 con `melspectrogram.onnx` y
`embedding_model.onnx` en su directorio.

```sh
umask 077
python tests-v2/voice_lab/array_lab.py "$TUNE" "$REPORT_P12" \
  --onnx "$MODELS" "$ORT" "$VAD_SHA" "$ORT_SHA" \
  --p12 "$PROBE" --reference "$REPORT_3E69" "$REPORT_SHA"
```

Se exige que `reference_git` sea la revisión anterior y que la reconstrucción
de `primary` coincida caso por caso. Los puntajes ofrecidos en cada brazo
se cotejan por una huella de los pares VAD y detector calculada por separado
en Rust y Python. Una diferencia en una sola sala invalida el análisis.

El informe emplea un esquema de simulación independiente y
`rollout_eligible=false`. Los cruces no son admisiones. Los resultados del
árbitro en competencia hipotética no describen la política secundaria
del servicio.

* `acoustic_coverage` se indexa por sala física. `primary` y `raw_p12`
  cuentan los ensayos en que cruzó cada cabeza. `desk_p12` y `all_p12`
  cuentan los ensayos con algún cruce ofrecido en cada simulación.
  `n` incluye todos los perfiles. Los prefijos `local_` y `distant_`
  restringen las cuentas a perfiles con objetivo inequívoco, al micrófono
  de origen o a otro micrófono, respectivamente. Por sala hay 30 y 90
  ensayos de esos tipos en la grilla rápida. Los controles sin voz,
  empates y pérdidas de dispositivo quedan fuera de estos dos desgloses.
* `first_relation` en la traza y las seis categorías por sala comparan
  el primer cruce de cada cabeza sin importar si P12 está habilitada en
  esa sala. `simultaneous_frames` contabiliza todos los cuadros en que
  ambas alcanzaron el umbral. `later_probe_contributions` suma cuadros
  posteriores al primer cruce local de primaria en los que sólo P12
  alcanzó su umbral. Una contribución posterior puede no iniciar una
  captura si el flujo de esa sala está ocupado.
* En `overall.source_risk` y los restantes grupos, cada alternativa se
  compara con `primary` sobre perfiles de origen inequívoco.
  `initial_no_crossing_to` desglosa los resultados de los ensayos en que
  antes no cruzaba ningún micrófono. `new_single_desk_clear` cuenta
  entradas nuevas al estado de una única elección clara de escritorio
  cuando el origen era otra sala. `new_wrong_clear` y `new_wrong_ambiguous`
  cuentan entradas en cada categoría, incluso cambios de ambigüedad.
  No se suman como si fueran nuevas órdenes.
* `counterexamples` conserva cada motivo de refutación por brazo.
  `substitution_refuted` compara las alternativas por separado. Las
  ganancias y pérdidas en los ensayos repetidos no deben extrapolarse a
  una tasa de uso doméstico.
