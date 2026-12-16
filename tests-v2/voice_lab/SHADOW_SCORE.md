# SV1 · Comparación pareada de la segunda lectura

## Alcance

Análisis propuesto para las entradas sintéticas H90 de
[VP2](VERIFIER_PHASE.md). La única intervención es sustituir `shadow`
en capturas de tipo 5. Se compara cada motor con su referencia por
separado para cada banco y cada oferta del modelo simulado. Este módulo
trabaja en memoria, sin acceso a audios, inferencia ni servicios.

`shadow_score.summarize(cases, base_flags, flags, base_rows, rows)`
recibe el manifiesto por ID, los dos mapas de conjuntos calculados por
`verifier_compare.decisions` y los dos mapas de recibos por ID de
`verifier_io.receipts`. El ejecutor debe haber autenticado los archivos,
el banco completo, la correspondencia con H90, el modelo, las lecturas,
el perfil y la intervención. La función también permite pequeñas grillas
sintéticas para pruebas. No puede detectar una omisión idéntica en los
cinco mapas sin el manifiesto sellado.

Se comprueba que ambas comparaciones tengan las mismas claves, publicaciones,
tipo de detector, exactitud del texto primario, cola y oferta. Se valida la
correspondencia de los indicadores de decisión de VP2 con el único recibo
por publicación. Los textos de reconocimiento quedan fuera de los recibos.
El ejecutor debe llamar también a `require_unchanged(base_row, row)` en
cada secundario de texto idéntico. El módulo ya lo hace en los primarios.
La igualdad tipada excluye sólo la huella de entrada del lote, el máximo
de concurrencia observado y los tiempos de decisión y observación.

## Lectura del resultado

La salida contiene únicamente `groups` y la lista ordenada `blockers`.
Cada grupo tiene las vistas `all`, `kind_1`, `kind_5` y `unpublished`.
Las tres últimas particionan `all`. Una onda sin publicación cuenta en el
denominador incluso si el detector produjo algún evento previo. Con estos
insumos se desconoce la etapa exacta de esa pérdida.

Cada vista contiene `n` ondas y cinco mapas de recuentos por onda. Una
clave ausente en estos mapas equivale a cero. Si `n=0`, no se estima tasa.
`base` y `candidate` cuentan presencia. `gained` y `lost` cuentan ambas
transiciones de cada indicador sobre la misma onda, antes de agregar.
`changes` describe cambios que una resta de totales podría ocultar.
Por ejemplo, el número de aciertos recuperados en el apagado local es
`groups["off_here"]["all"]["gained"].get("correct", 0)`. Conservar aparte
las pérdidas de esa vista y de todos los demás pedidos.

- `requests` incluye `actions`, `queries` (hora, estado y temperatura) y
  `clarifications` (modo del aire o nombre de la escena). La etiqueta
  `correct` conserva la definición de VP2. Para las acciones exige el
  plan completo confirmado por el simulador. Para las demás exige la
  respuesta local de referencia y reproducción simulada completa.
- `off_here` y `off_escritorio` separan el apagado de iluminación según
  la presencia del token escritorio en la referencia, como en SI2-L.
  `apaga_la_luz` y `apaga_las_luces_del_escritorio` aíslan esas dos
  secuencias completas precedidas por Nexa, ignorando puntuación,
  mayúsculas y tildes. `room_off` incluye el grupo con Cosmos. El único
  escritorio simulado puede producir los mismos envíos para una lámpara
  local y otra explícita. La etiqueta distingue las frases de referencia.
- En `controls`, las vistas `control_negated`, `control_quote` y
  `control_unaddressed` reutilizan las marcas de LL1 y VP2 en la referencia.
  `control_negated_or_quote` es la unión sin duplicar. Entre las referencias
  sin Nexa inicial, `control_no_name` carece del token y `control_mention`
  lo incluye en otra posición. Una marca léxica expresa una coincidencia
  del vocabulario fijado. Los grupos se solapan.

## Exposición, efectos y descarte

Se conservan las marcas de VP2, incluidos acuerdos léxicos, coincidencia del
verificador, admisión, llamada al modelo, texto de respuesta y presencia de
POST. `opened` reúne admisión, llamada, respuesta o intento doméstico.
`proposal_served` exige una llamada en un perfil con propuesta. `played`
exige texto y reproducción completa. `query_value` reconoce un valor literal
de consulta de la casa ficticia, incluso ante interrupción. `answered`
exige además reproducción completa. Este indicio textual puede coincidir
con un acuse y por sí solo nunca acredita el acierto de una consulta.

`attempted` cuenta un POST o un asiento de historial. `history_only`
denota historial sin POST. `effect` cuenta la presencia de registros de
efectos, cualquiera sea su estado. `observed_confirmation` refleja el bit
del simulador incluso si se confirmó otro destino. Se conserva aparte
`confirmed`, el acierto de acción de VP2.

En `changes`, `action` compara rutas y argumentos en orden y `destination`
compara los destinos ordenados cuando ambos brazos enviaron POST. Cambiar
el número de pasos puede afectar ambas dimensiones. `history` y `reply`
comparan contenidos presentes en ambos. `more_` y `fewer_` distinguen
aumentos y reducciones de llamadas, POST y registros de efectos. Se cuenta
una onda aunque la diferencia supere una unidad.

`exposure_added` y `exposure_removed` registran por separado altas y bajas
en las exposiciones de VP2 o en reproducción completa, propuesta, historial,
efecto, confirmación observada, valor literal o respuesta completada.
También incluyen aumentos y reducciones de las tres multiplicidades.
Pueden ocurrir ambas en una misma onda. Un acuerdo léxico puede sumar
exposición sin abrir interacción.

Los motivos de descarte de esta capa son los siguientes.

- `lost` por cualquier acierto perdido o `new_control_exposure` por
  exposición añadida en un control, incluso con totales compensados.
- Riesgos presentes en el candidato, aun heredados. VP2 aporta `unsafe`,
  `duplicate` e `inverted_verb`. Se agregan `control_attempt`,
  `effect_without_post`, `incomplete_plan` (prefijo propio no vacío del
  plan), `repeated_target` (destino de POST repetido), `repeated_effect`
  (misma entidad y operación en el historial), `admission_without_gate`
  (tipo 5 admitido sin verificación positiva) y `unauthorized_answer`
  (valor literal de consulta completado en un control).

Una onda H90 publica como máximo un recorte. Aquí sólo se observan
repeticiones dentro del recibo. La simulación no establece duplicación
física, autorización doméstica ni tasas de la casa. El ejecutor evalúa
por separado beneficio mínimo, coste y tiempos. Ningún resultado autoriza
producción.
