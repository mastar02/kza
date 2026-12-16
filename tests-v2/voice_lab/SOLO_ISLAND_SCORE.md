# SI1 · Segmentación por voz sobre ondas sintéticas individuales

## Prerregistro del 16 de diciembre de 2026 UTC

La pregunta es si separar primero los tramos de voz permite recuperar
pedidos completos, en especial apagados, y a qué costo en audio enviado al
reconocedor, exposiciones de controles y fragmentos adicionales. Se conserva
la regla causal de `SPEECH_ISLANDS.md` y la puntuación léxica de
`SHERPA_SCORE.md`. Solo cambia el conjunto de recortes de una misma onda.
No se eligen cortes con el texto esperado ni con la transcripción. Ninguna
medida concede autorización, simula acciones o propone cambiar permisos.

### Contrato en memoria

`solo_island_score.summarize(cases, runs, decisions, reads)` recibe una
única grilla completa, en el orden de manifiesto de `corpus.py`. Solo se
admiten los bancos sintéticos tune (348 ondas), guard (576) y holdout
(280). No se usa el banco ciego.

- `cases[id]` es la fila completa del manifiesto.
- `runs["cur"]` y `runs["h90"]` tienen `.events[id]` y `.reads[id, i]`
  del lector de `light_losses_inputs.py`. Se conserva la multiplicidad y
  el orden cronológico de publicación de cada onda.
- `decisions[id]` contiene todas las decisiones de `speech_islands.segment`
  en orden de cierre. Una lista vacía representa una onda sin corte.
- `reads[id, i]` contiene una fila de `recognize.py --frozen` por decisión.
  Verificar ID, ordinal, huella de onda, tipo, longitud y coordenadas
  exactas en muestras, incluyendo el formato del SHA-256 del PCM. Las
  fronteras de la decisión son cuadros enteros semiabiertos de 80 ms.
  El índice de decisión es exclusivo. Validar límites y orden, prefijo,
  cierre y congruencia de motivo y cruce acústico.

Corresponde al lanzador autenticar los archivos, ondas, trazas y PCM,
regenerar decisiones con la misma caché, verificar las versiones y
configuración neutra de Turbo en cada brazo y rechazar duplicados antes
de indexar. El resumen comprueba las identidades disponibles en memoria.
No puede certificar el contenido de una onda mediante su longitud ni
recuperar una clave sobrescrita en un diccionario.

### Cuatro mediciones

1. Comparar las publicaciones de `cur` y `h90` con `speech` (todas las
   islas) y `named` (solo las que tienen `reason == "initial"`). La última
   usa los mismos recortes, ordinales originales y lecturas de `speech`.
   No volver a reconocer, combinar, completar ni reconstruir frases.
2. Por onda tomar únicamente el primer recorte de cada método y
   `reads[0].text`, aunque esté vacío, fuera de la frase o incompleto.
   Nunca escoger el mejor recorte. Puntuar con `measure.transcripts` sobre
   pedidos, con WER condicional y WER fijo que carga cada pedido ausente
   como borrados. Medir la presencia inicial de Nexa, la exactitud y la
   inserción inicial sin invocación. En las cuatro clases de interruptor
   medir nombre inicial con un solo verbo normalizado igual al de la
   referencia y sin negación. Contar también dirección correcta con el
   mismo criterio, inversión y ausencia del verbo. Separar `off` de
   `room_off`. Estos indicadores omiten la comprobación del objeto.
3. Distinguir publicación, contacto con la frase anotada y cobertura
   íntegra del primer recorte. Diagnosticar por separado si cualquier
   recorte la cubría, contactos múltiples y material fuera del cuerpo
   esperado. En pedidos y controles contabilizar todos los recortes,
   extras, más de un nombre inicial, repetición de palabras normalizadas
   no vacías y exposiciones repetidas. Un acierto posterior nunca da
   crédito al primer recorte. Varios recortes no demuestran duplicación
   de una acción.
4. Sobre **cualquier** recorte de controles, incluso si queda fuera de la
   anotación, contar inserción inicial sin invocación, invención del
   nombre, verbos y exposición léxica SM1 (Nexa inicial y algún verbo de
   interruptor sin negación). Añadir los indicadores de riesgo más amplios
   de `island_reads_score.markers`. Separar controles en conjunto, con y
   sin invocación según el manifiesto, con y sin el nombre en cualquier
   posición, vocativos, citas y negaciones. Son estratos superpuestos.
   Conservar riesgos presentes únicamente en cortes secundarios.
5. En islas medir en tiempo de señal la diferencia firmada entre la
   decisión del primer corte y el final anotado del pedido, también
   sobre el subconjunto íntegro. Las publicaciones nativas carecen de
   esa marca. El fin del audio seleccionado se compara por separado.
   Mostrar p50, p95 y p99. No imputar latencias a ondas sin corte.
6. Acumular segundos y muestras entregadas a ASR por todos los recortes,
   incluyendo repeticiones. Dividir por la duración total de las ondas,
   incluidos los silencios y casos ausentes. Conservar tiempos de CPU y
   reconocimiento de todos los cortes separados del tiempo de señal.
   La carga es una estimación sobre este banco y no mide servicio en vivo.

Comparar `speech` y `named` contra cada nativo y `named` contra `speech`.
Listar ID con ganancias y pérdidas y también riesgos nuevos o retirados.
Una pérdida de pedidos, nueva exposición o multiplicidad obliga a revisar
el contraejemplo aunque mejore el total. No seleccionar una alternativa
por estas cifras. La salida JSON finita contiene solo categorías fijas,
números e identificadores sintéticos. Ninguna ruta, huella ni texto.
