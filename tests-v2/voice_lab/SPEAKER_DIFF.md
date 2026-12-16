# KS2 · Comparación por señal sintética

`speaker_diff.compare(reports)` aplica el [criterio de KS2](SPEAKER_CAPTURE.md)
a doce informes ya validados. La procedencia del audio y los intervalos,
la identidad de la entrada a Brain, la corrección de cada respuesta y la
confirmación de efectos corresponden al productor de esos informes. Este
paso no accede al audio ni al reconocedor.

## Entradas

`reports[version][arm][mode]["cases"]` debe cubrir exactamente las 216
claves de `speaker_reserve.grid()`. Se comprueban los dos valores de
`version` (`before`, `after`), los dos de `arm` (`cur`, `h90`) y los tres
de `mode` (`silent`, `turn_on`, `turn_off`). El orden de las claves es libre.
Para el mismo detector, las seis simulaciones deben coincidir en qué
señales publicaron algún recorte.

Cada fila lleva los booleanos `request`, `published`, `first_hit`,
`first_full_hit`, `admitted`, `called`, `control_query_answer`, `effect` y
`duplicate`, además de `flags`, una lista de códigos de riesgo no vacíos.
Se ignoran campos adicionales. El tipo de pedido se toma de la reserva.
`request` debe coincidir con ella. Cada acierto íntegro implica acierto y
sólo un pedido puede acertar. Sin publicación se conserva el caso con
indicadores de resultado en falso y sin alertas. Las entradas inválidas
producen `experiment.Invalid` con código fijo.

## Interpretación de `ks2-diff-v1`

* `before_to_after[arm]` mantiene el detector y cambia Brain.
  `cur_to_h90[version]` mantiene Brain y cambia el detector. En cada
  contraste, `modes[mode]` conserva la propuesta del doble. Un bloqueo
  en cualquier modo basta para `rejected=true`. Las tres propuestas
  reutilizan las mismas ondas y sus tasas no se suman.
* `requests` conserva los 108 pedidos. Para `first_hit` y
  `first_full_hit` se indican cantidades de referencia y candidata e
  identificadores sintéticos ganados y perdidos. Sólo cuenta la primera
  publicación. Pasar de íntegra a incompleta puede conservar el primer
  acierto y perder el segundo. Se informa el desglose por intención,
  par, voz y perfil. `by_expected.off` reúne los cuatro apagados de
  lámpara (36 casos, pares 0 a 3). `by_expected.room_off` separa los
  nueve del grupo con Cosmos. `published` distingue pedidos y controles.
* `controls` cubre los 108 controles. Cada exposición compara conjuntos
  de identificadores (`reference`, `candidate`, `new`, `resolved`) sobre
  todas las publicaciones. Las marcas `control_admission`, `control_call`
  y `control_query_answer` se unen al indicador correspondiente. Se
  distingue `control_attempt`, que incluye intentos visibles sólo en el
  historial, de `effect`, que incluye despachos y efectos confirmados.
* `risks` conserva esos mismos cuatro conjuntos por riesgo observado,
  incluso si sólo apareció en la referencia. Los duplicados se recogen
  del indicador o de la marca. Un efecto en un control siempre genera
  `control_effect`. Las marcas desconocidas se agrupan por señal en
  `other_risk` sin copiar texto de entrada.
* `blocked_by` registra cada criterio incumplido. Rechaza cualquier
  pérdida de acierto o de acierto íntegro, toda exposición nueva por
  señal y tipo en controles, y cualquier riesgo general en el candidato,
  aunque persista. Una publicación adicional por sí sola no lo bloquea.
  Los aciertos ganados nunca compensan pérdidas en otras señales.

Un contraste sin bloqueos sólo describe estos casos sintéticos. No
selecciona versiones ni habilita permisos, acciones o despliegues.
