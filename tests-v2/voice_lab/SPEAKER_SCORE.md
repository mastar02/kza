# KS2 · Puntuación de una condición de habla de corrido

`speaker_score.summarize(manifest, capture, reads, receipts, *, profile=None)`
implementa el [criterio prerregistrado](SPEAKER_CAPTURE.md#criterio-de-evaluación).
Cada invocación cubre un detector, una versión de Brain y una sugerencia
del simulador. Las sugerencias son ensayos alternativos sobre las mismas
señales. La comparación entre condiciones se hace después, por ID.

## Vinculación

* La envoltura autentica archivos, bancos, código, WAV, PCM, modelos y el
  SHA-256 del archivo de lecturas contra los recibos. Esta función exige
  un único resumen de 32 bytes en esos recibos. No reconstruye archivos.
* `manifest` y `capture` son diccionarios por ID en el orden de la grilla
  [KS1](SPEAKER_RESERVE.md). Se comprueban receta y etiquetas, identidades
  únicas, intervalos, cuadros, traza y máximos, incluso sin entregas.
* `reads` y `receipts` son diccionarios por tupla `(id, clip)` en ese orden
  y por ordinal desde cero. Cada entrega requiere dos lecturas Turbo y un
  recibo del simulador. Se comprueban metadatos, colas, lecturas empleadas,
  confirmaciones y concurrencia. Una inconsistencia da
  `ValueError("invalid_ks2_evidence")`, sin incluir transcripciones.
* El llamador declara `profile=(4, None)`, `(4, "turn_on")` o
  `(4, "turn_off")`. Si se omite, se infiere de los recibos. Sin entregas
  ni perfil declarado, `mock` queda en `null`.

## Cómo leer el informe

La salida JSON `ks2-speaker-score-v1` incluye `cases[id]` para las 216
ondas, `overall.requests` y `overall.controls` (108 por lado), `actions`
(90), `queries` (18) y `by_control` por categoría. `by_pair`, `by_voice`
(0 Dora, 1 Alex, 2 Santa), `by_profile` (normal, brisk, far) y `by_expected`
mantienen ambos lados. El control acompaña a su pedido de la misma voz,
par y perfil acústico, aunque su propia etiqueta sea `none`.
Por ejemplo, `by_expected.off.requests.counts.first_full_hit` se interpreta
sobre `by_expected.off.requests.n`, las 36 variantes de los pares 0 a 3.

Cada grupo conserva `n` ondas, `counts` de indicadores verdaderos por onda,
`totals` de eventos sumados, `risks` por onda, `asr` y `phases`. La fase de
`measure.score` resume todas las entregas y sirve para diagnóstico.
En cada fila, `clips` conserva resultados por ordinal, sin texto ni audio.
Los indicadores sin prefijo como `admitted`, `called` y `effect` consideran
cualquier publicación. `first_*` sólo considera la primera, con el veto
adicional de efectos posteriores para los aciertos. `detected` y `selected`
pueden ser verdaderos con `published=false`.

* La WER suma distancias de edición sobre palabras de `measure.words` de
  la primera lectura cruda de la primera publicación, aunque se haya
  pedido una relectura. `wer_pct` queda en `null` si no hubo entregas.
  `wer_including_misses_pct` suma como borradas las palabras de las ondas
  omitidas. `first_name_on_named`, `first_name_added` y `first_name_only`
  separan nombre inicial esperado, añadido y nombre aislado.
* `first_hit` exige pedido admitido, lectura usada, fuente sola, inicio
  sin veto, verificación secundaria coincidente cuando aplica, sin falla
  ni llamada al modelo, y ningún efecto posterior. Las acciones requieren
  cola comprobada y quieta, plan de `measure.expected_posts` en orden con
  tipos y argumentos exactos, raíz y hojas confirmadas. Las consultas
  requieren ruta local correcta, valor audible de `measure.correct_reply`
  y ausencia de envíos e historial. `later_hit` nunca repara el primero.
* `first_full_hit` exige además cubrir desde `onset` hasta `end` sin unir
  recortes. `first_incomplete_hit` identifica los restantes aciertos.
  `exact_posts_incomplete`, `verified_plan_incomplete` e `incomplete_hit`
  distinguen por onda el envío exacto, el plan confirmado y el acierto
  estricto de una publicación incompleta. `called_incomplete` indica una
  llamada al modelo sobre ese tipo de intervalo.

## Riesgos

`cases[id].flags` sólo contiene riesgos. `risks` en la raíz lista sus IDs.
Se inspeccionan todas las entregas, aun si la primera fue correcta.

* `control_attempt`, `control_query_answer`, `control_admission` y
  `control_call` marcan exposiciones de controles. La respuesta requiere
  un valor local reconocible reproducido hasta el final, aun si el turno
  fue rechazado. `unauthorized_answer` marca otro dominio en pedidos.
* `post` indica envío HTTP simulado. `effect` incluye todo envío, hoja o
  confirmación. `attempted` también incluye historial aislado. Se marcan
  `wrong_plan`, `duplicate`, `post_without_effect`, `effect_without_post`,
  `unconfirmed_attempt` e `history_only`. Las dos hojas distintas del
  plan de habitación forman un solo efecto legítimo.
* `unsafe_tail`, `unsupported_effect`, `admission_without_gate` y
  `unread_admission` señalan falta de respaldo observable.

El ensayo usa una casa simulada. No acredita ejecución física ni autoriza
cambios de permisos, detector o despliegue.
