# TR1-D · Comparación de cambios en la casa simulada

`transition_diff.compare(reports)` compara en memoria las 48 fichas
[TR1-S v1](TRANSITION_SCORE.md) de una misma campaña sintética.
Se aplica el [criterio de KS2](SPEAKER_CAPTURE.md) a cada condición.
No ejecuta inferencias, simulaciones ni acciones.

## Contrato

`reports[version][arm][initial][mode]` contiene una salida completa de
`transition_score.summarize`. Se exigen ambos valores de `version`
(`before`, `after`), ambos brazos (`cur`, `h90`), los cuatro estados de
`transition_score.INITIALS` y los tres modos de `boundary_proof.MODES`.
El estado indica primero la lámpara y luego Cosmos. Cada modo conserva
la concurrencia cuatro y su sugerencia exacta.

Se consulta una vez la grilla estática de `speaker_reserve.grid()`.
Cada ficha debe incluir exactamente los mismos 216 identificadores,
con su rol, necesidad de cambio según el estado inicial, indicadores
booleanos y riesgos enumerados. Se comprueban los totales de ondas
en `counts` y `risks` de `overall.requests` y `overall.controls`, y la coherencia entre
indicadores de cualquier publicación, primera y primera íntegra.
Dentro de un brazo se exige igual publicación, multiplicidad y cobertura
inicial por señal en las 24 condiciones, sin exigir igualdad entre brazos.
Una incoherencia detectada produce `ValueError("invalid_tr1_comparison")`.

El llamador autentica las ondas, versiones, lecturas y recibos antes de
puntuar. El contraste usa los indicadores de `cases`. No reconstruye los
recortes, los argumentos HTTP ni los agregados auxiliares del evaluador.

## Lectura de tr1-diff-v1

* `before_to_after[arm]` aísla el cambio de Brain. `cur_to_h90[version]`
  contrasta los detectores manteniendo Brain. En cada contraste se lee
  `initials[initial].modes[mode]`. `per_condition` conserva 108 pedidos
  y 108 controles. Los estados y las sugerencias reutilizan las ondas.
  No sumar sus denominadores ni tomar el mejor resultado de cada señal.
* `requests` conserva cantidades de referencia y candidata, y los ID
  sintéticos ganados y perdidos para `first_hit`, `first_full_hit`,
  `first_full_transition`, `first_full_idempotent` y `first_full_reply`.
  Los últimos tres descomponen los aciertos íntegros. Las transiciones
  requieren que el objetivo difiera del estado inicial. `needs_change`
  incluye también las señales sin publicación. Una confirmación correcta
  de un estado ya alcanzado es idempotente.
* `focus` conserva por grupo el tamaño, cuántos necesitan un cambio y
  dos pares de conteos en orden [referencia, candidata]. `off_literal`
  aísla las nueve señales del par 0 dentro de `off_here` (pares 0 a 2).
  No sumar ambos. `off_escritorio` cubre el par 3, sólo lámpara.
  `room_off` y `room_on` incluyen Cosmos, pares 6 y 7. Las demás acciones
  son los pares 4, 5, 8 y 9. Las consultas corresponden a 10 y 11.
* `controls` compara exposiciones sobre cualquier publicación.
  `risks` compara los riesgos de los dos grupos. Cada campo observado
  contiene las claves nuevas, persistentes y resueltas. Se omiten campos
  vacíos. Las admisiones, respuestas de consulta y llamadas al modelo en
  controles se comparan como exposiciones relativas. Un intento o cambio
  en un control sigue siendo un riesgo aunque ya existiera. Se conserva
  `change_without_confirmation` del evaluador por recorte, incluso si
  otro recorte de esa onda sí tenía confirmación.
* `suggestion_effects[version][arm][initial]` incluye sólo señales con
  diferencias entre propuestas. Por indicador informa los modos en los
  que fue verdadero. Compara intentos, envíos, comprobación, cambios de
  cada atributo, repeticiones y discrepancias de estado. Distingue la
  primera publicación del conjunto. Una diferencia no demuestra que el
  modelo la haya causado. Dos operaciones distintas pueden generar los
  mismos indicadores y los extremos no revelan cambios intermedios.

`blocked_by` conserva toda pérdida por ID, nueva exposición de control
por tipo y riesgo presente en la candidata, aunque persista. Los casos
resueltos siguen visibles. Una ganancia jamás compensa una pérdida.
Un estado se marca `rejected` si se bloquea algún modo o si la candidata
presenta variación de efectos entre sugerencias (`candidate_sensitive`).
El contraste queda rechazado si lo está cualquiera de sus estados.
La ausencia de bloqueos no autoriza producción ni acredita cambios físicos.
