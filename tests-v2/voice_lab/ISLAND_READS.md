# Comparación de transcripciones en pares sintéticos

## Protocolo previo a la medición

Estado propuesto. Sólo para el banco de 360 pares de `FLOW_PAIRS.md`. Origen
`cf3eaf1ec88ecd3bb10e363d9faa4918ba91a86e`. Comparamos `current`, `h90`,
`subordinate`, `speech` y `named` en los mismos 72 pares repetidos a cinco
márgenes. Son 480 posiciones de pedido y 240 controles. La repetición no
constituye una nueva voz independiente. No se ejecutan modelos, intérpretes,
servicios ni acciones. Una transcripción correcta no acredita activación,
admisión, destino, permisos ni efecto.

Se congela el análisis antes de ver las salidas de Turbo.

* Se reconstruyen las zonas y los recortes con `speech_islands.execute` y los
  insumos de `SPEECH_ISLANDS.md`. Se exige el SHA externo del informe de islas,
  las huellas internas de sus tres JSONL y coincidencia de la reconstrucción.
* Un JSONL y su `.meta.json` por método, cada archivo con SHA externo. Misma
  revisión que las islas, mismo `recognize.py` y mismas versiones de las cinco
  dependencias declaradas. Sólo Turbo neutro en CUDA, float16, beam 5, dos
  hilos, `--frozen` sin texto sugerido, padding, VAD ni segunda lectura.
  Comprobación de manifiesto, captura, orden, cantidad, índices, coordenadas,
  longitud, onda y bytes f32le de cada recorte contra el S16 original.
  Una lectura sin texto es una observación válida. Una lectura faltante,
  sobrante o sustituida que incumpla estas comprobaciones invalida la corrida.
* El metadato de `recognize.py` no certifica qué pesos ni qué módulo
  `whisper_slot.py` cargó. Sus huellas operativas se comprueban por separado.
  Los SHA externos vinculan los archivos entregados. No prueban por sí solos
  que un modelo haya producido un texto concreto.
* Para cada posición cuenta sólo el único recorte que contiene todo el cuerpo
  y no toca el otro cuerpo. Ausencia, duplicado de contacto, recorte parcial y
  mezcla se distinguen según `speech_islands_report.position`. En pedidos,
  cualquiera de estos cuatro casos imputa borrado de toda la referencia para
  el WER global y falla las coincidencias. Ningún recorte compite por acertar.
  Se publican por separado los mismos resultados condicionados a integridad.
  El WER suma ediciones y divide por palabras de referencia, con `measure.words`
  y `measure.edits`. Nombre significa primer token exacto `nexa` tras normalizar.
* En `on`, `off`, `room_on` y `room_off` se separan dirección, verbo y objeto.
  Se exige un solo verbo de los inventarios `rate_views.ON/OFF` y ausencia de
  `rate_views.NEGATIONS` para otorgar crédito. Se distinguen dirección opuesta,
  ambas direcciones, repetición, negación, verbo ausente y falta de cobertura.
  Verbo exacto exige la misma palabra. Objeto exacto exige el mismo sufijo
  completo después del verbo, incluidos artículo y sala. La coincidencia
  conjunta con nombre exige toda la frase exacta. No se expanden sinónimos.
* En controles se cuenta por posición si algún recorte tocado contiene verbo
  de encendido o apagado, o vocabulario adicional de riesgo (`pone`, `activa`,
  `conecta`, `abri`), incluso en citas y negaciones. Se distingue nombre inicial
  sobre referencia sin nombre inicial, pérdida de negación junto a verbo,
  y coincidencia con una frase completa de cambio del catálogo `tune`.
  Se desglosan contactos e íntegros. En mezcla el verbo puede proceder del
  pedido vecino. Es exposición léxica, nunca una atribución de acción.
* Se informa por margen, posición y total. Se comparan ganancias y pérdidas
  pareadas frente a `current` y ambas posiciones exactas en los pares de dos
  pedidos. Las discrepancias de texto normalizado a recorte idéntico se
  reportan por separado. No se exportan textos ni datos de los servicios.

Contratos de origen en `cf3eaf1e` del directorio `tests-v2/voice_lab`.
`speech_islands.py` define segmentación y exportación, `flow_pairs_inputs.py`
verifica origen y geometría, `recognize.py` congela las lecturas y
`experiment.verify_crops` verifica lo recibido por el decodificador.

## Reproducción

El protocolo se fijó en `b46530df`. Usar las rutas y los SHA externos de
[SPEECH_ISLANDS.md](SPEECH_ISLANDS.md) y el SHA de `$DEST/run.json`. Producir
las cinco lecturas en la revisión de origen, en procesos separados, con
`CUDA_VISIBLE_DEVICES=0`, los mismos pesos verificados localmente y
`PYTHONPATH` apuntando a `workers/nexa-ml/src` del mismo checkout. Usar en
`--capture` cada una de las tres trazas nativas y `$DEST/speech.jsonl` y
`$DEST/named.jsonl`. Registrar el SHA de cada salida y el del metadato
asociado. Para `lectura.jsonl` se requiere `lectura.meta.json`.

```sh
umask 077
python tests-v2/voice_lab/recognize.py "$OUT" "$ASSETS" "$READS" \
  --capture "$CAPTURE" --engine turbo --precision float16 --beam 5 \
  --cpu-threads 2 --device cuda --frozen
```

Ejecutar el postanálisis en un checkout limpio con esta ampliación sobre el
origen. Se comparan todas las dependencias registradas en el informe anterior
incluido el código nativo. `RESULTS` debe ser un directorio nuevo fuera de Git.
El postanálisis no usa CUDA, pesos ni servicios.

```sh
umask 077
python tests-v2/voice_lab/island_reads.py "$RESULTS" \
  --tune "$TUNE" --guard "$GUARD" --bank "$OUT" "$RUN_SHA" \
  --cache "$CACHE" "$CACHE_SHA" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDE_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDE_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDE_SHA" \
  --islands "$DEST" "$ISLANDS_RUN_SHA" \
  --reads-current "$CUR_READS" "$CUR_READS_SHA" "$CUR_META_SHA" \
  --reads-h90 "$H90_READS" "$H90_READS_SHA" "$H90_META_SHA" \
  --reads-subordinate "$SUB_READS" "$SUB_READS_SHA" "$SUB_META_SHA" \
  --reads-speech "$SPEECH_READS" "$SPEECH_READS_SHA" "$SPEECH_META_SHA" \
  --reads-named "$NAMED_READS" "$NAMED_READS_SHA" "$NAMED_META_SHA"
```

## Lectura de resultados

`run.json` incluye el origen, bibliotecas, huellas y el resumen en
`result.overall` y `result.by_gap`. `cases.jsonl` guarda el desglose por
onda sin texto de referencia ni hipótesis. Código 0 indica informe completo.
Código 2 indica entradas inválidas o destino no disponible.

* `methods.<método>.first`, `second` y `total` dividen `requests` y `controls`.
  `coverage` cuenta las cinco categorías mutuamente excluyentes.
  `requests.all` y `requests.whole_only` informan aciertos de `name` y `exact`
  sobre `n` y WER en porcentaje sobre `words`, con `null` si no hay palabras.
  `switch.n` es el denominador de los campos de verbo y objeto. Una dirección
  opuesta con objeto correcto suma en `object_exact` y falla en
  `direction_object_exact`. `verb_object_exact` requiere la palabra verbal
  esperada. `named_verb_object_exact` requiere además la frase completa.
* `controls.any_contact` divide por `controls.n` y
  `controls.whole_only` tiene su propio `n`. Los indicadores pueden coincidir
  en una posición. `named_risk` requiere que nombre inicial y verbo estén en
  la misma lectura. `lost_negation_with_risk` compara presencia de negación en
  la referencia con ausencia en una lectura que contiene un verbo de riesgo.
* `versus_current` informa ganancias y pérdidas, incluso si el saldo es cero.
  `both_exact` usa `two_requests` como denominador. `identical_crops` compara
  cada par de métodos sobre intervalos idénticos de la misma onda, una vez por
  aparición. `changed` cuenta lecturas que difieren tras normalizar palabras.
  Una discrepancia requiere investigar la inferencia antes de atribuir una
  diferencia a la segmentación.

## Experimento secundario con vocabulario

El protocolo principal de `b46530df` permanece neutro. Para explorar las
sugerencias fijas de `recognize.py`, generar otro lote completo usando
`--hints` en las cinco ejecuciones del lector y un destino distinto. Pasar
los nuevos archivos y huellas al mismo comando de postanálisis, agregando
`--hints` y eligiendo una carpeta de resultados nueva. Se rechaza cualquier
mezcla de lotes o vocabulario libre. La bandera comprueba los metadatos y
no modifica los textos.

`protocol.secondary_exploratory` identifica esta extensión. Se conserva la
huella SHA-256 del vocabulario fijo en UTF-8 y se cita el protocolo de
puntuación utilizado, sin atribuir a la extensión el prerregistro del lote
neutral. Revisar también nombres añadidos y frases de riesgo en controles.
Las sugerencias incluyen el nombre, verbos y objetos evaluados. Esta prueba
no autoriza su uso para controlar la casa.
