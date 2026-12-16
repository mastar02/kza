# EA2-D · Decisiones después del pulso simulado

## Prerregistro del 16 de diciembre de 2026

Evaluar cada condición de cierre y cada sugerencia por separado sobre las
mismas 1296 ondas sintéticas de EA2-B. La pregunta es cuántos pedidos llegan
a buen término al primer intento y qué ocurre cuando una pausa deja fuera
una corrección. La comparación es descriptiva. El pulso se impuso incluso
en los controles. Este ensayo no estima falsas activaciones por hora, ni
demuestra inteligibilidad, causalidad o seguridad doméstica.

## Unidad, fuente y vinculación

`boundary_decisions.summarize(cases, native, reads, receipts, suggestion)`
recibe cuatro listas en memoria y una sugerencia `None`, `turn_on` o
`turn_off`. En el recibo de Rust la primera se serializa como `null`.
El perfil sin sugerencia también puede intentar llamar al modelo simulado.

1. Verificar la grilla completa, las huellas, la geometría y el ensayo sin
   pulso con el contrato de `boundary_score`. Una sola entrega por onda.
   Sin entrega corresponde exactamente cero lecturas y cero recibos.
2. Por cada publicación, en orden, exigir una fila de `recognize.py` y un
   recibo de `crates/nexa-brain/tests/voice_lab.rs` para el mismo caso y
   ordinal entero cero. Verificar SHA del WAV, longitud, pulso primario
   individual con puntuación 0,95 en f32, RMS válido, sombra vacía de 0 ms,
   corte y cola observados, las dos lecturas de Turbo y relleno adicional
   de 320 ms sólo en la segunda. No elegir la mejor.
3. Verificar la cola en el recibo, los contadores de lecturas pedidas,
   usadas y faltantes, esquema, perfil y máximo concurrente. El indicador
   de segunda vía debe estar presente y nulo. Reconstruir la confirmación
   del banco a partir de admisión, llamadas y estados de destinos finales,
   incluyendo multiplicidades. Un indicador incoherente invalida la entrada.
   Requerir un mismo SHA de entrada de 32 bytes en todos los recibos.
   El ejecutor autentica los ficheros y sus bytes, incluido el SHA de las
   lecturas efectivamente entregadas a Rust y su vínculo con el PCM.
4. Rechazar faltantes, repeticiones o discrepancias con un motivo fijo.
   Conservar en las métricas un intento válido que obtuvo una negativa, una
   llamada fallida, una lectura solicitada pero no disponible o un resultado
   sin confirmar. Las dos lecturas precalculadas no prueban dos usos.

## Resultados por onda

Las 648 solicitudes comprenden 432 órdenes y 216 consultas. Los 648
controles incluyen 324 correcciones. El denominador de primer intento
incluye todas las ondas de su población. Cada solicitud ocupa exactamente
una fase en este orden.

1. Sin entrega.
2. Entrega no admitida.
3. Admisión sin éxito funcional.
4. Orden confirmada o consulta correcta, según corresponda.

Las omisiones son la suma de las tres primeras fases. Los indicadores de
riesgo, admisión, TTS, uso de lecturas y cola pueden solaparse. La salida
separa respuesta hablada completa (texto no vacío y reproducción completada)
de admisión y de confirmación. Una negativa hablada sigue siendo negativa.

* Un éxito funcional exige admisión, lectura utilizada, ausencia de lectura
  faltante, fallo, corte de prefijo o veto. Para acciones se exige además
  cola consultada y tranquila, todos los POST de `measure.expected_posts`
  en orden, sin variaciones de argumento, y una única raíz confirmada con
  todas las operaciones y destinos confirmados. La raíz es el grupo de luz
  del escritorio o la sala virtual al pedir el escritorio entero. Dos
  destinos diferentes de ese plan forman una sola orden. El estado inicial
  de la luz ya es apagado. Verificarlo después del POST no prueba transición
  de estado ni ejecución física.
* Una respuesta de hora o estado debe satisfacer `measure.correct_reply`
  sin historial de acciones. Una consulta local no exige comprobar la cola
  como una acción. Una reproducción incompleta no acredita la respuesta.
* Informar aparte el éxito con ambos tramos íntegros y el subconjunto sin
  llamada al modelo. Un acierto funcional sobre un envío que no alcanza
  el fin directo sigue visible junto a su falta de cobertura. El apagado
  local es el ítem 0. El 2 incluye destino explícito.
* Se cuenta un intento de efecto por onda si existe POST, efecto en el
  historial o confirmación, aun con admisión negativa. Se informan también
  las cantidades de POST, recibos raíz y efectos. Un historial sin efecto
  sigue siendo observable. Son duplicados los destinos reiterados dentro
  de los POST o dentro de los efectos, o varias raíces para el único turno.
  Nunca sumar el POST y su correspondiente efecto como dos intentos.
* En correcciones medir por separado cierres antes del segundo tramo
  (hasta su primer índice excluido), durante él y desde su fin, además de
  la primera parte íntegra con segunda incompleta y su subconjunto tranquilo.
  Desglosar admisiones, respuestas, modelos e intentos de efecto. El recorte
  es una observación en tiempo de señal. El arnés no demuestra el instante
  físico de la decisión frente a una rectificación posterior.

## Texto y diagnóstico

La referencia es la unión con un espacio de las dos primeras columnas de
`boundary_bank.ITEMS[item]`. Usar `measure.words` y distancia de edición por
palabras. Informar WER de las publicaciones y WER de toda la población
contando cada ausencia como las palabras de referencia eliminadas una vez.
Separar texto exacto normalizado, nombre inicial, sólo nombre, sentido del
verbo, inversión, pérdida de negación y exposición léxica según
`sherpa_score._flags`. En controles el verbo no negado con nombre inicial es
una señal léxica, nunca una ejecución. Medir primera lectura y segunda
disponible por separado, y distinguir las realmente utilizadas.

La salida `nexa-boundary-decisions-v1` contiene sólo agregados. Publicar
`overall`, `by_item`, `by_category`, `by_voice`, `by_pause_ms`, `by_profile` y
`by_cap`. Este último es diagnóstico. Separa `within` de `beyond` en el
límite inclusivo de 80000 muestras tras el pulso sin eliminar casos.

## Vetos por condición

Acumular razones aunque el resto de la condición mejore. Señalar cualquier
admisión, respuesta completada, llamada al modelo o acción en control,
acción en consulta, duplicado, plan incorrecto o parcial, acción sin
confirmación exacta, acción sin evidencia de cola o en audio incompleto,
y lectura pedida ausente. Una negativa hablada en un control se registra
como exposición de respuesta, sin confundirla con una acción.
Indicar aparte como límite de utilidad si ningún apagado local se confirma
con audio íntegro y sin modelo. No se seleccionan condiciones por el
resultado. El diagnóstico no cambia modelos, permisos ni rutas, y
`production_authorized_by_report` permanece falso con o sin vetos.

## Aclaración de QA del 16 de diciembre de 2026

`blocked=false` sólo indica que no se activó ningún veto prerregistrado.
**No acredita cobertura suficiente ni aprueba una condición.** Un único
apagado local correcto, íntegro y sin modelo puede quitar el veto de
utilidad aun con 647 omisiones entre 648 solicitudes. Leer siempre
`overall.requests.omissions`, las tasas con su denominador y la separación
entre acciones y consultas. El contrato y los umbrales se mantienen.

`effect` cuenta ondas con intentos. Según `paired_brain_score.observed`,
basta un POST a la casa simulada aunque el turno fuera rechazado y no haya
recibo ni efecto final. Un destino erróneo activa `wrong_plan` en órdenes,
y un intento en consultas o controles activa `query_effect` o
`control_effect`. Las hojas y la confirmación se cuentan por separado.

Una admisión con `PATH_TYPE_REJECTED` o con el motivo `missing_name`
(que pertenece al diagnóstico de otra vía) es evidencia contradictoria.
Una ruta resuelta sí puede terminar sin admisión por un veto posterior.
Una consulta sin acción puede responderse sin comprobar la cola. Se
mantienen las exigencias de respuesta local completada y ausencia de POST,
historial y llamadas al modelo.
