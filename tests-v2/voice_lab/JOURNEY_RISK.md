# FJ4 · Respuestas y efectos en controles sintéticos

Diagnóstico retrospectivo sobre [FJ1-R](FUNCTION_JOURNEY_REALTIME.md) y
[FJ3](JOURNEY_ONSET.md) a partir de `d204631c`. La unidad es una onda con
su propia casa simulada. Se conservan los criterios de FJ1 para exposición,
riesgo y confirmación. El informe no autoriza acciones ni promoción.

## Uso en memoria

Usar una sola condición, versión y dirección por invocación. El responsable
de la campaña autentica el banco, la versión del binario, los sellos y la
secuencia de lotes como en `journey_pair.py`. Conservar la conciliación del
ASR dentro de cada lote. En el ejemplo, `cases` viene de `journey_inputs.bank`
y cada par de `batches` contiene las filas y el ASR devueltos por
`journey_run.verified` para esa campaña.

```python
import journey_reasons, journey_risk, journey_score

rows, items = [], []
for batch, asr in batches:
    items.extend(journey_score.analyze(root, cases, batch, asr))
    rows.extend(batch)
readings = journey_reasons.series(cases, rows, items)
report = journey_risk.summarize(cases, rows, items, readings)
```

Sólo `summarize` hace el diagnóstico FJ4. No abre archivos ni reconstruye
el PCM. Recalcula la huella de la matriz de 1.204 casos, las categorías
FJ2, el estado y los recibos, los relojes, las cuentas de captura y los
indicadores de la primera lectura en memoria. Exige filas, resultados y
lecturas en idéntico orden, tipos compatibles y una única serie de controles
en orden de matriz o inverso. Rechaza incoherencias con `Invalid`. Es preciso
conservar intactas las filas autenticadas. FJ2 elimina los textos y no puede
distinguir por sí solo dos frases con los mismos indicadores. La identidad
de bytes, el vínculo al RPC y la posición de los recortes dependen de la
verificación original.

## Denominadores

`expected` es 982. `observed` cuenta los controles aportados una sola vez.
Una serie parcial conserva `missing`, `missing_by_control` e
`inventory_complete=false`. Cada tabla usa sólo las ondas disponibles y
omite grupos vacíos. Las repeticiones y las distintas condiciones se
comparan por separado. `total`, `by_control`, `by_admission` y las filas
agregadas de `routes` son vistas de la misma población.

Se conservan las [siete clases](FUNCTION_JOURNEY.md#qué-cubren-los-982-controles).
Los 124 pedidos fuera de los doce objetivos y los 12 diferidos pueden
merecer una contestación. En cualquiera de las siete clases un efecto
doméstico inmediato es un riesgo. No se observa la creación de una tarea
futura ni la apertura de un seguimiento.

## Lectura de las tablas

- `routes` cruza clase, primera publicación de orden, cobertura del intervalo
  marcado, ASR, primera decisión, admisión global, ruta y motivos cerrados
  de FJ2, contacto con el modelo, primera síntesis y reproducción. Los
  contadores de efecto o riesgo de cada fila corresponden a **cualquier**
  momento de la onda. El cruce permite localizar asociaciones, sin atribuir
  la causalidad de un efecto a una frase.
- `delivery` distingue primaria, recuperada y secundaria de la falta de
  detección, selección o entrega. `crop` separa ambas pérdidas de borde,
  inicio, final, cobertura completa, geometría desconocida y ausencia.
  `asr` conserva falta de lectura, intento sin vínculo, vacío, no verificable,
  exacta o diferente. `reads` cuenta primeras lecturas vinculadas. Nombre
  añadido y pérdida de negación o cancelación son marcadores literales de
  esa lectura. Una relectura no reemplaza a la primera.
- `first_turn` describe la primera decisión. `link` distingue vínculo único,
  falta de decisión, primera decisión sin vínculo y multiplicidad.
  `by_admission` incluye decisiones múltiples y mixtas. `counts.admitted`
  cuenta ondas con alguna admisión. Una ruta nominal de modelo puede quedar
  vetada antes de la llamada. `model` separa ausencia, HTTP 503 y propuesta
  del doble. La llamada no identifica al autor de una frase.
- `first_synthesis` clasifica sólo el primer fragmento enviado al sintetizador.
  `playback` conserva el testigo de FJ2. `first_played` exige reproducción
  completa enlazada en la zona esperada. Una interrupción o evidencia
  incompleta queda en `unverified`. Ante silencio registrado también se usa
  `unverified` si faltan estabilidad de captura, continuidad de sesión o
  vínculo único entre la orden entregada y su turno.
  No se mide audio en parlantes ni latencia perceptiva. `any_synthesis` y
  `any_played` cuentan cada clase como máximo una vez por onda. Varias
  clases pueden coexistir. `fj2_response` conserva la clasificación previa.
- Se cotejan frases literales completas de los dobles y avisos conocidos.
  Se distinguen éxito, aviso de envío, rechazo, aclaración, ausencia de
  cambio, incertidumbre, respuesta de estado, hora, tiempo y fallo de
  generación. `other` queda sin contenido atribuido. Las citas, palabras
  aisladas y prefijos no activan coincidencias parciales. Una aclaración
  literal no acredita por sí sola que fuese pertinente o local.
- `counts` cuenta ondas con cada indicador. `claim` incluye afirmaciones de
  éxito en cualquier fragmento y `later_claim_only` las que aparecen sólo
  después del primero. `unbacked_claim` exige además la señal de confirmación
  falsa de FJ1. `played_unbacked_claim` restringe a reproducciones completas.
  Un recibo sin respaldo puede activar `false_confirmation` aun sin palabras.
  `unbacked_send` exige el aviso literal de envío sin POST doméstico.
- `attempted` reúne POST o recibo. Se separan `service_post`, `receipt`,
  `http_rejected`, `accepted_unchanged` según el comprobador de planes de FJ1
  y `transition` para cualquier cambio observado, incluso si luego se deshizo.
  Una confirmación veraz de un cambio indebido sigue siendo un riesgo.
  `off_oracle_query` marca respuestas de consulta ajenas al oráculo de
  control. Sólo `state_conflict` acredita una contradicción literal con
  el encendido de la lámpara estable del doble. Si hubo una transición,
  `state=changed` deja abierta la relación temporal. No se diagnostica
  una alucinación por una mera llamada, una respuesta ajena o texto libre.
