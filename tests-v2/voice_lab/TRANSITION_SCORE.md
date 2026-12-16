# TR1-S v1 · Verificación del estado observado de la casa simulada

`transition_score.summarize(manifest, capture, reads, receipts, *, initial, profile)`
evalúa una condición [TR1](TRANSITIONS.md). Recibe los cuatro diccionarios
ordenados de [KS2](SPEAKER_SCORE.md) con `transition` en cada recibo.
`initial` es uno de `off_off`, `off_on`, `on_off` y `on_on`, en orden
lámpara y Cosmos. `profile` es `(4, None)`, `(4, "turn_on")` o
`(4, "turn_off")`. Cada invocación conserva las 216 señales sintéticas.

## Integridad y oráculo

El llamador verifica archivos, sellos, código, WAV y SHA del JSONL de
lecturas contra cada recibo como en `speaker_report._matrix`. Se reutiliza
`speaker_score._validate` sobre una copia sin `transition`, incluida la
comprobación del protocolo estático KS1. La función no abre artefactos
ni escribe resultados. Rechaza evidencia inválida con
`ValueError("invalid_tr1_evidence")`. Exige objetos cerrados, booleanos,
brillo y RGB en bytes, y el estado inicial exacto en cada publicación.

Para cada recorte se calcula el destino desde el pedido verificado y el
estado inicial. La lámpara empieza azul al máximo. Un encendido o apagado
de lámpara conserva Cosmos, RGB y brillo. El de habitación fija ambos
interruptores y conserva los atributos. Amarillo enciende y fija RGB en
`[255,255,0]`. El 40 % enciende y fija el brillo en 102. Se conservan
los demás atributos en cada caso. Consultas y controles deben dejar la
casa intacta. Las publicaciones de una onda tienen casas independientes.

El acierto exige las condiciones locales de KS2 y el estado final completo.
Las acciones requieren además cola comprobada, POST exactos en orden y
confirmación del plan, su raíz y cada hoja. Una discrepancia de estado
con un recibo coherente queda como riesgo medible. Un bit de confirmación
incompatible con los propios comprobantes invalida la entrada.

La consulta de luz usa el estado anterior. Apagada sigue el oráculo de
`measure.correct_reply`. Encendida exige «La luz está encendida al 100 por
ciento.» según `measure.words`, ruta de estado, admisión y lectura válida,
fuente única, verificación cuando corresponde, reproducción completada y
ausencia de errores, llamada al modelo, envíos e historial. Otro brillo o
una respuesta sin nivel pueden exponer información sin dar acierto.

## Informe `tr1-score-v1`

`overall.requests` y `overall.controls` contienen 108 ondas por lado.
`actions` contiene 90 y `queries` 18. `by_pair` y `by_expected` agrupan
cada pedido con su control. Por ejemplo,
`by_expected.off.requests.counts.first_full_transition` cubre apagados
de lámpara sobre 36 señales. `by_expected.room_off.requests.n` es 9.

* `cases[id]` conserva booleanos por ID sintético y una lista ordenada
  de riesgos en `flags`. Cada grupo suma los booleanos en `counts` sobre
  `n` ondas. `needs_change` compara el destino solicitado con el estado
  inicial, incluso sin publicación. Una omisión nunca recibe acierto.
* `effect` mantiene la definición de KS2, que incluye el mero POST.
  `changed` exige una diferencia entre observaciones. `verified_plan`
  exige comprobantes exactos y puede coexistir con un estado incorrecto.
* Los indicadores sin prefijo como `transition` cuentan cualquier
  publicación que los cumpla. `clips` cuenta cada publicación, incluso
  repeticiones. `first_*` considera sólo el ordinal cero. `first_full_*`
  exige que ese mismo intervalo cubra de `onset` a `end`. Un intento o
  cambio posterior anula el acierto inicial sin borrar lo observado.
  `first_full_hit` suma tres resultados excluyentes, `first_full_transition`
  si hubo cambio correcto, `first_full_idempotent` si la acción correcta
  ya estaba cumplida y `first_full_reply` para consultas correctas.
* `risks` cuenta ondas por riesgo, `clip_risks` todas las publicaciones y
  `first_full_risks` los riesgos del ordinal cero íntegro. Los riesgos
  pueden solaparse. Además de los de KS2 se señalan cambios sin envío,
  admisión, confirmación o plan estricto, cambios de atributos que debían
  conservarse, estado final incorrecto o en conflicto con la confirmación,
  cambios en controles o consultas y respuestas de estado erróneas.
  `additional_effect` sólo se cuenta por onda. Incluye duplicados e intentos
  o cambios posteriores a un primer acierto.

Los estados iniciales y las sugerencias reutilizan las mismas señales.
Las observaciones de extremos pueden ocultar cambios intermedios. Conservar
la auditoría de envíos y duplicados. No se infiere ejecución física ni se
otorga autorización.
