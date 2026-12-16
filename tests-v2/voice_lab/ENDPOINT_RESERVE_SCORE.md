# EA3-S · Cierre y resultado de la reserva sintética

## Alcance

Llamar a `endpoint_reserve_score.summarize(manifest, capture, reads, receipts, *, profile=None)`
por brazo sobre los cuatro diccionarios ordenados de `measure.score`.
Perfil opcional `(concurrencia, sugerencia)`. Sólo en memoria. El llamador
verifica sellos del banco y WAV, caché y configuración de captura, opciones y
modelo del reconocedor, bytes de cada JSONL con claves únicas y vínculo
SHA-256 del lote de lecturas contra los recibos. El evaluador comprueba la
coherencia interna de las filas ya autenticadas y no puede reconstruir esos
bytes a partir de los diccionarios.

Se exige la grilla completa EA3, sus etiquetas y metadatos, duraciones de
las partes compartidas, la misma geometría para ambos perfiles, huellas de
onda distintas, captura nativa a 0,40 en float32, cero o más entregas de
tipo 1 o 5, ASR Turbo y su segunda lectura con 320 ms y el recibo de Brain
por entrega, incluida toda la evidencia de cola y del historial. Una onda
sin entrega tiene captura, cero lecturas y cero recibos. Un lote entero
sin entregas lleva ambos diccionarios vacíos. Una lectura disponible pero
no solicitada por Brain sigue sirviendo para diagnosticar ASR. La falta
de una fila, la mezcla de perfiles o una confirmación inconsistente
invalidan todo el informe.

## Criterios fijados antes de abrir EA3

- La unidad principal es el WAV. Una entrega representa un ensayo en una
  casa simulada recién preparada. Ningún recibo demuestra continuidad de
  estado entre entregas, audibilidad real ni comportamiento en producción.
- Una entrega cubre el mensaje cuando contiene todo el intervalo directo
  `[onset, end)`. Registrar por separado el inicio perdido, el cierre
  anterior al final y las dos partes del par que cubrió. Cerrar justo en
  `second_start` no incluye ninguna muestra de la segunda parte. Separar
  ese caso de un cierre dentro de una corrección. `end_offset_samples` es
  el final del recorte menos el final directo. `first_end_ms` resume ese
  desfase en milisegundos para la primera entrega de cada onda publicada.
  Las ausencias se cuentan aparte. Un recorte que el motor marca con
  prefijo cortado no recibe crédito aunque parezca completo por duración.
- Para atribuir un acierto exigir un pedido, lectura consumida, admisión,
  ausencia de error y de llamada al modelo, fuente sin competencia,
  prefijo intacto y verificación concordante para tipo 5. En una acción
  exigir el plan HTTP exacto y ordenado, parámetros, confirmación, raíz
  de la sala o luz, operación y destino de cada hoja, cola comprobada y
  tranquila. En una consulta exigir respuesta concreta y reproducción
  completada según
  `measure.correct_reply`, ruta local correspondiente y ninguna acción
  simulada ni historial de efectos.
- `first_hit` indica acierto del primer recorte por su decisión individual.
  `first_full_hit` exige también el mensaje íntegro. `only_full_hit` exige
  además una sola entrega. `later_full_hit` considera las entregas siguientes
  y `later_only_full_hit` exige que el primer recorte no lograra ese acierto.
  Ningún éxito borra el efecto indebido de otro recorte. Se conserva la
  fase canónica de `measure.score` para comparar ambos criterios.
- Un POST, un efecto en el historial, una llamada al modelo, una propuesta,
  una admisión y una respuesta son observaciones distintas. Separar
  reproducción completada, respuesta de consulta, solicitud de aclaración
  reconocida y silencio. Un control ambiguo admite aclaración. La mera
  exposición de un control se registra por separado de los efectos.
  Duplicado incluye POST repetido, misma operación repetida por destino en
  el historial o acciones en varias entregas de una onda. Las dos hojas
  distintas de un único grupo con Cosmos no son duplicado. `unsafe` conserva
  el indicador de `measure.score`. `effect_risk` incluye cualquier entrega con
  POST o efecto registrado que no logre un acierto íntegro individual.
- Comparar el texto de la primera lectura de la primera publicación con la
  referencia completa usando `measure.words` y `measure.edits`. Informar WER
  condicional y WER con ausencias como eliminaciones, incluso en controles.
  El nombre léxico inicial y los cruces acústicos son medidas separadas.
  Las tasas sin denominador quedan nulas. No elegir la mejor hipótesis.
- La salida incluye `overall`, `by_pair`, `by_pause_ms`, `by_voice` y `by_profile`
  con `requests` y `controls` separados y cruce `paired` en cada estrato. El
  cruce empareja por voz, pausa, perfil y par. `by_category` separa las
  familias de control. Los recuentos de `flags` son por WAV y `totals` suma
  eventos. Los riesgos contienen sólo IDs sintéticos, también disponibles
  en `cases` con detalle por entrega. Una lista de incidencias vacía no da
  autorización. Las versiones de una misma frase comparten material.
