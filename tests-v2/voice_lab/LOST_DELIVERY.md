# WK334 · Controles y pedidos perdidos en una casa simulada

Protocolo del 22 de diciembre de 2026, previo a observar las acciones. El
[veto de WK314](LOST_READINGS.md) sigue vigente aunque se obtuvieran 25
aciertos. La exposición léxica no permite saber qué haría el cerebro.
Interesa en particular distinguir una palabra omitida de un efecto real
en el doble de la casa. El experimento no conecta micrófonos ni servicios.

## Población fija

Partir del inventario WK314 y de sus seis lecturas cerradas antes de este
protocolo. Revalidar los sellos, la procedencia sintética, los recortes
y sus longitudes contra las posiciones de la matriz FJ1. Comparar los
mismos 131 cierres de BA1 en ambos sentidos. Hay 25 referencias (dos
F02), 32 variantes y 60 controles en los 117 cierres adicionales. Los
otros 14 son controles cuyo cierre se canceló. Someter también estos
últimos a prueba de esfuerzo, separados de los 117. Nunca premiar una
cancelación, un recorte o una entrega tardía como rescate a tiempo.
Conservar el origen y la partición de ajuste, reserva y guardia.

| Evidencia | SHA-256 |
| --- | --- |
| Inventario y PCM WK314 | `b540b71cbefbe22f759d4d869f2048821da049cfe9d43193386474afb16438f8` |
| Solapes verificados | `b9fe6092291e91e285f8cf3bc3602f45ba4b381ceefa542ba4bc99e48b0ee51b` |
| Informe y huellas de las seis lecturas | `9d81d07cce0f3db27211308d0f63a728f1259a1d0568bad1290e71fd2be0dd0b` |
| Prueba FT63 de 2.5.60 | `3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd` |
| Prueba FT63 de 2.5.81 | `d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9` |

## Intervención y controles

Aplicar por separado la prueba aislada `echo63::synthetic_echo` en los dos
árboles fijados, con el modelo conversacional mudo y dispositivos
simulados. FT63 crea una casa nueva por caso, recibe ceros de la longitud
del recorte y consume sólo las lecturas programadas cuando el cerebro
las solicita. Conservar estado inicial de FJ1, magnitud RMS del recorte
y las tres métricas de confianza de cada lectura. Suponer entrega
primaria en solitario, nombre puntuado en 0,8, edad de 240 ms, sin
ambigüedad ni aviso de inicio cortado, y cola quieta. Son condiciones
hipotéticas deliberadamente favorables. El resultado no mide la
detección, el tiempo completo, la tipificación del hablante ni la tasa
de accidentes en casa.

1. Probar una lectura por vez de Turbo, WLA1 y WLA2. Si se pide otra, se
   agota el guion y se cuenta la falta.
2. Probar Turbo seguido de cada adaptación y el orden inverso de los
   lectores. Nunca obligar al cerebro a consultar al segundo, ni
   seleccionar la lectura en función de la referencia.
3. Como control del intérprete, usar el texto de referencia de cada
   onda con la confianza de Turbo. No cuenta como reconocimiento. En
   controles negativos se conserva también el texto completo.
4. Repetir cada condición con la segunda adquisición en orden de
   posiciones y condiciones inverso. Una fila por posición y condición.
   Vincular cada respuesta a su entrada exacta, al orden, al motor y a
   la revisión. Admitir una comparación sólo con los dos pases completos.

## Medición y decisión

Informar por separado aciertos y respuestas completas según FT63,
transiciones de iluminación, destino y operación erróneos, duplicados,
confirmaciones falsas, acciones en controles y efectos en consultas.
Mantener la excepción de la hora de FJ1. La forma de la respuesta no
prueba la hora local. Medir cuántas segundas lecturas se solicitan,
cuántas faltan y en qué casos discrepan. Exigir coincidencia de las
decisiones en ambos órdenes para contar un acierto estable. Contar
incidentes de cualquiera de los dos órdenes una sola vez por posición y
condición. Separar operaciones y consultas. Comparar en particular los
dos apagados F02, que no forman una validación independiente.

Un efecto en un control o consulta, un accidente, un duplicado, una
confirmación falsa, una pérdida de negación compartida o una deriva
obligan a mantener el veto. Aun sin incidentes, la única conclusión
permitida es priorizar otro experimento con datos disjuntos. No habilitar
el uso de conversaciones como órdenes ni relajar las reglas domésticas.
Los informes compartidos incluyen solamente agregados y huellas.
