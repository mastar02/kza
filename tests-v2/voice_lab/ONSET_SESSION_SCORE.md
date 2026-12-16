# LP5-S · Dos fragmentos de una misma onda en sesión simulada

## Prerregistro del 16 de diciembre de 2026

Sobre LP4 en `f5483df8bf638e03884db476223111bfff40b7aa`, medir si una
segunda entrega nativa puede producir otra admisión, respuesta o efecto,
si alguna entrega acierta sobre una frase incompleta y qué cambia al
repetir el mismo paquete. Se cuentan **todas** las sesiones previstas,
sin elegir por resultado. Un efecto extra en un control, una repetición
activa o un acierto sólo en un recorte requieren revisión. Una coincidencia
con el plan del pedido jamás basta para admitir el fragmento.

## Alcance de cada llamada

`summarize(cases, decisions, main, replays)` recibe en memoria una sola
combinación del ensayo. El integrador verifica la procedencia de LP4, las
ondas, los recortes y su transcripción, carga los recibos mediante
`session_receipts.load` y compara las nueve combinaciones por separado.

* Se fijan 37 sesiones por orden global, `guard-94-000` a `guard-94-017`
  y `holdout-94-018` a `holdout-94-036`. Los valores de `cases` son las
  filas originales del manifiesto. Hay 30 ondas distintas, 8 sesiones
  de acción, 4 de consulta y 25 controles. Se comprueban etiquetas de
  corpus, identidad entre repeticiones y huellas SHA-256.
* Dos decisiones en orden por sesión, con claves (sesión, ordinal 0 o 1),
  una lectura Turbo y origen `onset` común a ambos ordinales. Se fija el
  índice global, ID original, pulso positivo, recorrido 1 a 6 y SHA-256
  del PCM de cada fragmento. Pulso y recorrido son únicos por onda.
  El mismo intervalo de la misma onda debe conservar su huella. No se
  pueden autenticar bytes ausentes sólo a partir de sus huellas.
* El SHA-256 sobre todas las decisiones en orden con `verifier_io.encode`
  vincula originales y reentregas al mismo recorrido. Se conserva la
  verificación de paquete, turno, reloj y estados consecutivos del
  simulador. Se acepta `replays={}` o un segundo recibo por cada ordinal.
  Un paquete repetido nunca aumenta el denominador de pedidos.

## Lectura de los resultados

El resumen devuelve sólo conteos y categorías fijas. Cada sesión tiene
dos originales. Para cada señal por fragmento se informa ninguno, sólo
primero, sólo segundo o ambos. Se distinguen admisión, respuesta y
reproducción completa, solicitud de lectura y lectura faltante, consulta
de cola y cola en silencio verificada, llamadas al modelo, POST, efecto,
confirmación y acierto. Se cuentan además los totales por entrega.
Los efectos y riesgos acumulados incluyen las reentregas, que también
tienen su propio desglose con `session_score.replay_flags`. Se separan dos
entregas con efecto, un POST idéntico en ambos ordinales y un efecto al
repetir el mismo paquete. Una acción de sala puede tener dos POST en un
único efecto. Un POST sin cambio de estado sigue contando.

La anotación de voz es el intervalo semiabierto del manifiesto desplazado
60 cuadros de 1.280 muestras. Se mide cada contacto entero, parcial o
exterior, inicio y fin faltantes, y si la unión deja muestras sin cubrir.
La marca `leading_speech_cut` se conserva aparte. La coincidencia de las
palabras normalizadas de la lectura con la referencia completa es otro
diagnóstico. Una diferencia textual por sí sola no prueba un corte.

* En acciones, se separan destino en orden, operación y argumentos,
  plan exacto de `measure.expected_posts` y confirmación de ese plan
  según `paired_brain_score.confirmed`. No se concatenan POST de
  fragmentos distintos para dar crédito. Se registra el plan confirmado
  incluso si otro turno lo repite o si se logró sobre frase incompleta.
* En consultas, se exige la respuesta completa del simulador. Para hora
  y estado se usa `session_score.live_answer` con el reloj y la casa
  anteriores al turno. Para las demás se reutiliza `measure.correct_reply`.
  El diagnóstico sobre recortes separa el contenido de la respuesta de
  las restricciones de soporte del fragmento.
* El acierto íntegro exige un solo original correcto sobre la frase
  completa, sin marca de corte ni competencia, con las comprobaciones de
  lectura, admisión, cola para acciones y confirmación del banco previo.
  Se excluyen llamadas al modelo, otra admisión, respuesta o efecto,
  evidencia de estado incoherente, múltiples consultas de cola por turno
  y reentrega distinta del descarte limpio. Se cuentan aparte los
  efectos sin pedido de acción, con plan incorrecto o cola sin verificar.
  Los controles nunca suman aciertos de pedido.

Se publican `overall`, `by_group` (acciones, consultas, controles),
`by_split`, `by_gap` (35 contiguos y dos huecos de 33.280 muestras en
guard), `by_distance` (cuadros del pulso al cuadro de inicio anotado,
menos de 31, 31, 32, 33–34, 35 o más de 35), `by_cut` y `by_geometry`.
La distancia observada no permite recuperar la referencia causal de LP4.
En `unique_waves` cada onda cuenta una sola vez. Los riesgos se acumulan
si ocurren en algún recorrido y los aciertos se distinguen entre alguna
y todas sus sesiones. No se suman subgrupos superpuestos. No se infieren
frecuencias en casa, causalidad, acciones físicas ni cambios de permisos.
