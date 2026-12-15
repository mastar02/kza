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
