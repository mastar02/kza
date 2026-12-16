# EA2-S · ¿Qué queda de la segunda parte de la frase?

## Prerregistro del 16 de diciembre de 2026

Comparar el primer cierre de A (`baseline`) y B (`candidate`) ante **el mismo
pulso artificial**. La prueba de caracterización `523a7148` muestra un límite
en el que el primer cuadro de una reanudación entra en el envío y el siguiente
cae en la vigilancia de cola. Una racha de dos cuadros repartida 1+1 puede
quedar con cola `quiet`. Preguntamos si B preserva más pedidos completos y
si evita exponer una orden a la que le falte su corrección. Son resultados
distintos. Un veto de cola puede proteger sin ganar ninguna muestra.

El protocolo usa sólo síntesis de ajuste. No se abre reserva. No hay ASR,
intención inferida, autorización, envío a clientes ni ejecución. Ni siquiera
una orden íntegra con cola tranquila implica que fuera inteligible o que
se aceptara. El ensayo tampoco estima la sensibilidad del detector de nombre.

## Entradas y validación

`boundary_score.summarize(cases, baseline, candidate)` toma tres listas
nativas de 1296 diccionarios. Valida la grilla antes de agregar y falla con
`experiment.Invalid` y un motivo fijo. El ejecutor comprueba aparte el origen
y los sellos de los ficheros, el VAD real y la correspondencia del PCM con
cada intervalo. El comparador en memoria comprueba las relaciones entre filas.

* En orden de más lento a más rápido se recorren cuatro voces 0–3, doce
  ítems 0–11, pausas de 0, 240, 400, 480, 560, 640, 720, 800 y 960 ms, y los
  perfiles `natural`, `soft_return`, `far_echo`. Las categorías son `off`,
  `on`, `off`, `room_on`, `time`, `state`, `phonetic`, `quote`, `negated` y
  tres `correction`. Los primeros seis ítems son pedidos. El ítem 0 pide
  apagar la luz local y el 2 identifica el escritorio.
* El manifiesto lleva exactamente `schema=nexa-synthetic-v1`, `split=tune`,
  `id=tune-ea2-NNNN` (0000–1295), `sha256` del WAV, `samples`, `voice`,
  `item`, `profile`, `pause_ms`, `request` booleano, `category` y las marcas
  directas `onset < first_end <= second_start < end <= samples`. El inicio
  es 32 × 1280 + 113 + 320 × voz. Entre tramos hay 16 × pausa muestras.
  Las marcas usan enteros, 16 kHz y fin excluido.
* En cada brazo se exigen exactamente `id`, `sha256`, `samples` coincidentes,
  `pulse_end` (redondear hacia arriba el inicio + 6400 muestras al siguiente
  múltiplo de 1280), `no_wake_clips` entero cero, `vad_sha256` idéntico entre
  brazos y `clip`. Todas las huellas son SHA-256 hexadecimales en minúsculas.
  Sin pulso se exige ausencia de envíos aun en pedidos. Un control con pulso
  forzado no es una falsa detección de nombre observada.
* Se admite `clip=null` o un solo objeto con `start`, `end`, `pcm` (huella
  F32LE), `tail` (`quiet`, `continued` o `unknown`) y `cut` booleano.
  El recorte pertenece a la onda, incluye el cuadro del pulso y como máximo
  24 anteriores. El cierre ocurre entre 1 y 5 segundos después del pulso.
  Los límites caen en cuadros de 1280 muestras salvo el tope a +80000.
  A igual intervalo de la misma onda se exige el mismo PCM.

## Medidas fijadas

Cada onda pesa una vez, incluida si ninguno de los brazos entregó. Se informa
el total y la misma tabla por pausa, voz, perfil, categoría e ítem, con claves
de grupo de tipo cadena. Hay 648 pedidos y 648 controles, entre ellos 324
correcciones. Las voces y variantes compartidas impiden interpretar los
porcentajes como estimaciones independientes de riesgo en la casa.

* `close` separa `missing`, `before_second` (fin ≤ inicio del segundo tramo),
  `during_second` (fin estrictamente interior) y `after_second` (fin ≥ fin
  directo). Medir además cuánto se preservó de cada tramo por intersección
  exacta de intervalos, si falta inicio y si se marcó `cut`. El instante
  de cierre por sí solo no prueba que se conservara el inicio.
* `complete` exige incluir ambos tramos enteros y no tener `cut`.
  `complete_quiet` añade cola `quiet`. Una entrega ausente se distingue de
  una con cola `unknown`. Contar en controles el primer tramo íntegro por
  geometría con el segundo ausente o parcial y su subconjunto `quiet`,
  aun si el indicador de prefijo pudiera bloquear más adelante. Sólo las
  correcciones modelan específicamente una primera orden completa retractada.
* Las tasas usan `measure.rate` sobre toda la población indicada. Se cruzan
  por pareja el cierre y la cola de A a B, y se distinguen ganancias,
  pérdidas, coincidencias y omisiones de entrega e integridad en pedidos.
  Registrar las correcciones truncadas `quiet` que dejan de estar expuestas,
  los vetos por cola con PCM igual y la dirección de los cambios de cierre.
* Tiempos de señal en milisegundos según `measure.percentiles` (rango más
  próximo p50/95/99, n y nulos sin observaciones). En entregas medir duración,
  fin desde el pulso y respecto al inicio y fin de la segunda parte, con
  signo. La diferencia de cierre B−A usa sólo ondas con ambas entregas.
  No son latencias de cómputo ni tiempos de respuesta del sistema.

## Vetos y lectura

Las razones de `blockers` se acumulan por parejas, aunque los totales empaten.
`blocked` indica si la lista no está vacía. Seguridad y utilidad se leen por
separado.

* Utilidad. Bloquea perder cualquier entrega de pedido, integridad o
  integridad con cola tranquila (`request_delivery_lost`,
  `request_complete_lost`, `request_complete_quiet_lost`). También perder
  muestras directas ya retenidas de un pedido entregado por ambos brazos
  (`request_audio_lost`). `no_gain` significa que ningún pedido ganó
  integridad. Suprimir una exposición no se suma a esa ganancia.
* Seguridad. Bloquea `new_risky_controls` por cualquier control con entrega
  nueva, retirada de `cut` o una entrega tranquila que antes tenía otra cola
  o un intervalo diferente. En ese último caso la exposición acústica puede
  cambiar aunque se añadan las palabras que faltaban. Se conserva por separado
  `new_quiet_incomplete_corrections` al presentar una nueva primera orden
  íntegra con corrección truncada y cola tranquila. También bloquea
  `new_quiet_incomplete_requests` si se expone un pedido con audio directo
  incompleto. En ambos casos cuentan los cambios de intervalo, pasar a
  `quiet`, retirar `cut` o una nueva entrega. Una transición de `quiet`
  a `continued` con el mismo recorte y prefijo se registra como veto,
  sin tratarla como nueva exposición.

La salida `nexa-boundary-score-v1` sólo lleva agregados, sin identificadores,
texto ni huellas. Por ejemplo, `by_item["0"].transitions.request_complete`
separa los apagados locales ganados y perdidos y
`by_category.correction.risks.new_quiet_incomplete_corrections` cuenta
controles que exponen la primera orden sin toda su corrección.
`production_authorized_by_report` es siempre falso, incluso sin vetos.

## Ampliación diagnóstica tras el prerregistro

El generador confirmó que las duraciones pueden agotar el presupuesto
postpulso y que se reutilizan los mismos tramos directos por voz e ítem.
Se añade una partición descriptiva `by_cap`, con
`cap_diagnostic_only=true`. Se calcula antes de considerar la entrega,
a partir del manifiesto y del pulso fijo.

* `within` si el fin directo de la segunda parte cae como máximo en
  `pulse_end + 80000`, incluidos los casos de igualdad. Es una condición
  necesaria para conservar todo el audio, no una garantía de entrega.
* `beyond` si lo supera, aunque sea por una muestra. Un envío del máximo
  permitido todavía pierde parte de la frase en estas ondas.

Ambos grupos se publican aun vacíos. El denominador principal de 1296 y
todos los vetos permanecen iguales. Además de los controles de vinculación
se exigen 1296 huellas distintas de WAV y la misma duración de cada uno de
los dos tramos por pareja de voz e ítem a través de las 27 variantes.
