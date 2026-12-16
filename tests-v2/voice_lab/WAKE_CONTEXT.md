# HF7 · Activaciones y contexto de voz observado

Propuesta de medición sobre `8b8b0fc6`. Una invocación de
`wake_context.summarize(stream, *, include_legacy=False)` consume un único
prefijo JSONL binario de `watch_audio` v1, previamente delimitado por el
responsable del ensayo. Sin acceso a servicios ni salida por acontecimiento.
No concatenar sondeos, sumar prefijos solapados ni inferir lo ocurrido tras
el último sondeo. El prefijo carece de identificador de arranque.

## Protocolo previo

Aplicar el lector estricto de [salud](VOICE_HEALTH.md), incluidos límites,
claves únicas, tiempo creciente y consistencia de contadores individuales y
sus deltas observables. Una fila mal formada invalida el informe. Los errores
válidos de la sonda cortan ambos lados. Cada delta de dos filas consecutivas
es comparable para **las cuatro salas juntas** si cumple todo lo siguiente.

- Separación de 9.000 a 11.000 ms inclusive entre inicios de consulta,
  continuidad de ambos procesos según `voice_health._edge`, avance de cada
  tiempo activo dentro de ±1 s de la separación. Sin regresión de totales
  ni saturación, pérdida de suscripción, fallo de alta de oyente, atraso del
  receptor, desbordes de captura o reinicios del vigilante. No filtrar por
  descartes de órdenes, que incluyen resultados del verificador.
- Ambos servicios OK, conexión y un solo oyente en ambos extremos. En las
  cuatro salas recepción activa, cuadros presentes, edad conocida menor de
  2 s, señal instantánea positiva, sin `stale` ni `bad`, sin nuevas
  recuperaciones ni fallos del dispositivo. En `strict`, los contadores
  `signal_faults` deben existir en todos los extremos y permanecer constantes.
  Sólo con `include_legacy=True` se mide por separado `legacy` cuando faltan
  en **todos** los extremos. Ahí se desconocen esos fallos. Ningún cruce
  entre ambos estratos ni crédito para una mezcla parcial.
- `guard` completo en las cuatro salas. Los avances tanto de captura como
  de la suma de `normal`, `strict` y `cooldown` deben diferir como máximo
  320 ms del tiempo entre sondeos al multiplicarlos por 80 ms. Son unos
  125 cuadros en 10 s, con tolerancia de cuatro cuadros para el sondeo.
  Entre ambos avances se admite un cuadro por la publicación diferida
  (`grpc/microphone_frames.rs:75–106`). `guard_frames` sólo cuenta bloqueos.
  Sumar los tres contadores `*_voice` de estado. VAD significa probabilidad
  en [0,50, 1] después de enmascarar el eco (`runtime.rs:2320–2350`).

## Agregación y límites

`comparable` usa cada delta válido una vez. `windows` exige además que los
deltas anterior y posterior sean válidos en el mismo estrato. Sumar sólo
tiempo y acontecimientos **centrales**. Para cada sala, `no_vad_local`
suma las detecciones centrales si faltan positivos VAD locales durante los
tres deltas. `no_vad_any` es el subconjunto sin positivos en ninguna de las
cuatro salas. En `comparable` ambos contrastes usan sólo el propio delta.
Incluir ms sin positivos, cuadros observados y cuadros con VAD. Un cuadro
ausente no equivale a VAD cero. `no_playback_block` restringe las ventanas
a aquellas sin incrementos de `playback_frames` en ninguna sala. Sólo
acredita ausencia de bloqueos registrados, pues el contador se incrementa
ante un cruce vetado (`runtime.rs:2513`). Puede haber reproducción.

Exponer en cada grupo intervalos, ms, totales por sala y tasas por hora
sobre sus ms centrales compartidos. Con duración nula, tasa nula en JSON.
`detected` incluye primarias y secundarias. `silent` y `published` son deltas
independientes. Un final de captura puede caer en otro intervalo. Ni la
coincidencia ni la ausencia de VAD atribuyen un pedido, una orden ejecutada
o un falso positivo. Los cuatro micrófonos pueden contar una misma emisión.

Exigir conservación de tiempo e intervalos entre comparables y excluidos
por un único motivo. Dentro de cada estrato, conservar también detecciones
entre ventanas y pérdida de contexto por borde del prefijo o corte interior.
Priorizar borde si coincide con corte y contar un delta único una sola vez.
Exigir con series inventadas que una actividad de cualquier estado o sala en
un vecino impida el crédito global, que reinicios, cadencia anómala y huecos
no se interpreten como silencio y que los grupos no se mezclen. Verificar
el rechazo de entradas contradictorias, las tasas y la ausencia de marcas
individuales. Sin ajuste por resultados ni cambio en detección o permisos.
