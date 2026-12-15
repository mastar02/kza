# Decisiones de Brain sobre dos entradas sintéticas

## Prerregistro del 15 de diciembre de 2026

Estado propuesto. Fuente de la simulación `4294a19bd4f21e629feb24a5e3c117565500296f`.
Se conocen los ensayos previos de cobertura y lectura. Este registro precede
a la medición de decisiones sobre pares. Hipótesis de trabajo: una cobertura
acústica mayor puede recuperar el segundo pedido y, a la vez, exponer un
control o permitir efectos con atribución dudosa. Contar ambos movimientos
por separado, sin ajustar umbrales ni cambiar una frase tras ver las salidas.

### Entradas y ejecución

- Usar la grilla completa de [pares](FLOW_PAIRS.md). Son 72 pares a 5 márgenes
  de 4, 8, 24, 40 y 96 tramas, 360 ondas, 480 posiciones de pedido y 240
  controles. Hay 120 ondas con dos pedidos. Cada repetición comparte voces y
  texto con otros márgenes. Los cocientes son descriptivos.
- Reproducir las validaciones de [lecturas](ISLAND_READS.md), incluidos los
  SHA-256 externos de las cinco lecturas congeladas y sus metadatos, el banco,
  la caché, las capturas nativas con sus informes y las islas. Exigir la misma
  geometría, orden, multiplicidad y PCM mono, Turbo sin pistas, voz en español,
  haz 5, una lectura y sin VAD ni relleno. Excluir todo el ensayo si hay pistas.
  No se vuelven a cargar ni a verificar los pesos con este procedimiento.
- Sólo `current`, `h90` y `subordinate` llegan al simulador. `speech` y `named`
  se validan para mantener el protocolo de origen. No tienen autoridad, ni
  siquiera como candidatos simulados. No se eligen recortes con las etiquetas.
  Conservar en cada decisión el ID `tune-90-NNN-G` y el ordinal de publicación
  desde cero, el texto y las confianzas literales de la lectura, la sombra
  de Parakeet, origen, puntuación, RMS, soledad, corte inicial y estado de
  la cola de voz. Conservar los límites y las huellas de entrada como
  procedencia. No generar una segunda lectura si Brain la solicita.
- Simular los tres métodos con silencio del modelo local (503) y con sendas
  sugerencias `turn_off` y `turn_on`. Nueve corridas independientes, cada una
  con concurrencia 4, una casa simulada de escritorio nueva por publicación y
  Brain real del checkout en la prueba Rust `synthetic_voice_decisions`.
  Ningún acceso a dispositivos, modelos ni servicios externos. Exigir recibos
  en el orden exacto de los recortes, SHA-256 de entrada como 32 bytes, perfil,
  cola, intentos de lectura y contadores coherentes. Rechazar sustituciones,
  omisiones y sobrantes. Conservar también los resultados fallidos de Brain.
- La geometría del audio procede de capturas continuas. El intérprete recibe
  los recortes en sesiones separadas. No se miden el estado compartido de la
  casa, seguimientos, interrupciones, deduplicación entre clips, secuencia
  real de respuestas, latencia de servicio ni estabilidad en producción.
  Los turnos simulados no validan permisos domésticos ni habilitan despliegues.

### Criterio fijo

1. Usar las intersecciones de intervalos semiabiertos de `flow_pairs_score`.
   Contar una posición por cada cuerpo original y cada margen. Distinguir
   ausencia, contacto único íntegro, parcial, mezcla y contacto duplicado.
   Un clip mixto cuenta como contacto en ambos cuerpos. Cada clip y cada POST
   se cuentan una sola vez en los totales de ejecución.
2. Para acreditar un pedido se exige un solo contacto íntegro, sin mezcla,
   corte inicial ni competencia y con sombra no vacía para el tipo 5.
   El turno debe estar admitido, sin error ni lectura faltante, usar la
   lectura entregada y no depender de una sugerencia del modelo local.
   Una petición de segunda lectura no disponible se cuenta como tal.
3. Para una acción exigir la secuencia íntegra de POST de
   `measure.expected_posts` con entidad, orden y argumentos exactos,
   `confirmed` y recibos de efectos confirmados con las mismas entidades
   y operaciones. Exigir cola observada `quiet`, comprobada por Brain y sin
   veto. Para consultas y aclaraciones usar `measure.correct_reply`, sin
   recibos ni efectos y con reproducción simulada completa. Las preguntas
   no necesitan prueba de silencio posterior. El acierto de acción mide
   ejecución simulada, sin exigir una determinada locución.
4. Separar contactos, admisiones, POST y efectos sobre controles. Un efecto
   es indicio de ejecución si hay POST, confirmación o algún efecto en el
   historial simulado, incluso ante rechazo. Contar por clip los efectos
   parciales, mixtos, repetidos, fuera de ambos cuerpos, sin una posición de
   acción atribuible, con plan distinto y sin cierre comprobado. Marcar las
   categorías que se solapan sin repartir efectos entre pedidos.
   El acierto por posición sólo evalúa su contacto. El acierto conjunto de
   ambos exige además que ninguna admisión ni efecto quede fuera de ellos.
5. Publicar números absolutos y denominadores por perfil, método, margen y
   posición. Informar ganancias y pérdidas emparejadas frente a `current`
   para acciones, consultas, pedidos, ambos pedidos y exposición de controles.
   Todo efecto sobre un control o de atribución incierta merece revisión,
   incluso cuando otros pedidos mejoren. Nunca emitir autorización ni una
   recomendación automática de promoción.

## Reproducción sin descargar modelos

Prerregistro `8c11f4ac`. Ejecutar desde la raíz de un checkout limpio que
incluya esta CLI y conserve las fuentes registradas de las capturas e islas.
Usar los mismos argumentos y las cinco lecturas **sin pistas** de
[ISLAND_READS.md](ISLAND_READS.md). Los SHA deben provenir de sus corridas
de origen. El directorio `RESULTS` debe ser nuevo y estar fuera de Git.
Se necesita la caché de compilación de dependencias de Cargo para trabajo
sin red. Cada ejecución queda acotada a su propio `target`.

```sh
umask 077
python tests-v2/voice_lab/paired_brain.py "$RESULTS" \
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

Cada ensayo usa `experiment.rust` con `--locked --offline`. Sólo se entregan
al harness los dos archivos y la concurrencia mediante `NEXA_LAB_DECISIONS`,
`NEXA_LAB_RECEIPTS` y `NEXA_LAB_CONCURRENCY=4`. En los dos perfiles de
sugerencia se agrega `NEXA_LAB_SUGGESTION`. Los valores ambientales heredados
de Nexa se descartan. Cada recorte tiene una decisión común a los tres perfiles
en `MÉTODO.decisions.jsonl` y un recibo por perfil en
`MÉTODO.PERFIL.receipts.jsonl`. El campo adicional `paired_source` liga los
archivos y la política al hash del lote. Rust ignora esa procedencia al
decidir. Los textos sólo aparecen en estos archivos sintéticos externos.

## Cómo leer el informe

Código 0 significa que se completaron las nueve simulaciones. Ante evidencia
inválida o ensayo incompleto el código es 2. No reutilizar un destino previo.
En `run.json`, `artifacts` identifica los archivos por SHA-256. En `steps`
figuran duraciones del proceso, máximo observado de decisiones concurrentes
y comprobaciones de cola. Los tiempos incluyen preparación del simulador.
Los campos de latencia de lectura proceden del lote original.

- `profiles.silent.overall.methods.current.first.actions` da el desglose de la
  primera posición. Se cambia el perfil por `turn_on` o `turn_off`, el método
  por `h90` o `subordinate`, la posición por `second` o `total` y la clase por
  `requests`, `questions` o `controls`. Los aciertos se leen como `correct / n`.
  En controles sólo se mide exposición, admisiones y efectos.
- `both_requests` mide ambos pedidos completos. `clips` contiene efectos por
  publicación y POST, incluidos los no atribuibles a una posición íntegra de
  acción. `effect_wrong_plan` separa errores en un destino de acción conocido.
  `effect_duplicate` marca contactos duplicados y `effect_repeated_post`
  repeticiones del mismo POST dentro del clip. El tipo 5 requiere además que
  Brain haya informado `multi_rate_gate=matched` para dar crédito.
- `versus_current` compara por posición en la misma onda. Para controles,
  `gained` significa una exposición nueva y `lost`, una eliminada. Se puede
  sustituir `overall` por `by_gap.24` u otro margen. En `cases.jsonl` hay una
  fila por onda y perfil, con las tres políticas, las posiciones y los índices
  y huellas de los recibos. En mezclas el efecto puede proceder del vecino.
  No se infiere qué persona habló ni a quién correspondía una intención.

## Verificación posterior del contrato

El prerregistro canónico sigue en `8c11f4ace38a453f12a87244ff48f257f8c17f63`
y precede al código del ensayo `4c9e7cb2`. Esta nota no modifica la grilla ni
la puntuación. La primera versión ya exige `llm_calls == 0` para acreditar un
pedido. El recibo cuenta solicitudes al modelo local, sin distinguir si el
resultado fue decisivo. Por cautela se excluye también una llamada con
respuesta 503 o sugerencia descartada, aun si la ruta es rápida. El contador
`model_called` permite identificar esa limitación. Las consultas con POST
fallan en `measure.correct_reply` incluso si el historial está vacío.

Para contrastar las seis etiquetas de acción con Brain real y los servicios
simulados locales, ejecutar en Linux o Mac con Cargo disponible sin red.

```sh
KZA_PAIRED_RUST_TEST=1 python -m pytest -q -s tests-v2/voice_lab/test_paired_brain_rust.py
```

La prueba usa texto sintético fijo y seis identificadores ajenos a la grilla.
Comprueba los campos, las operaciones, el orden de los destinos, el estado
confirmado y el veredicto del evaluador. Borra las entradas y los recibos
temporales al terminar. Sirve para detectar cambios del contrato Rust y
no añade muestras al resultado de los pares.

Para las ejecuciones posteriores, el directorio de destino se reserva vacío.
Los archivos y el informe terminado se publican juntos con un cambio de nombre
de directorio en el mismo volumen. Si falla el análisis o la publicación,
se intenta publicar únicamente un informe de error con categoría, clase y
etapa, sin argumentos de la excepción. Si el almacenamiento tampoco permite
eso, la CLI devuelve 2 y puede quedar la reserva vacía. Sólo una salida con
código 0 y `state=complete` se interpreta como evidencia terminada.
