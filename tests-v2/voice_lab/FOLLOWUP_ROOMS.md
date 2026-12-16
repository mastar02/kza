# OF5-S · Continuación local en cuatro salas

Protocolo fijado el 16 de diciembre de 2026, previo a correr el banco.
Comparar la base `afa2d1ce` (2.5.41) y el cambio `b8beb2f0` con idéntica
prueba. Hipótesis: repetir «Nexa» en una continuación nativa puede impedir
un cambio autorizado que sí funciona al omitirlo. El permiso debe seguir siendo
local, de un solo uso y menor a ocho segundos desde el fin de la respuesta.
Rige el contrato de la sección «Segunda orden de luz en la misma sala» del
[manual](../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md).

## Entradas fijas

Cada fila tiene un Brain nuevo en modo privado, reloj controlado, cuatro luces
independientes de identificadores opacos, Home Assistant, STT y reproducción
simulados. Los servicios del modelo apuntan al mismo doble local sin respuesta
generativa. Se usa la suscripción de voz y el enrutamiento normal. El banco
mide texto completo en el simulador y no mide audición, habla ni aparatos reales.

Cruzar cocina, hall, escritorio y living con apagar o prender, sin reentrega o
con una reentrega exacta, y las 22 variantes siguientes. Son **352 filas**
de las cuales 96 son pedidos y 256 controles. Los pares con reentrega no son
observaciones independientes. En todos los casos la orden inicial directa
«Nexa, prendé la luz» o «Nexa, apagá la luz» cambia la lámpara en sentido
opuesto al objetivo, excepto donde se omite. Exigir POST, recibo y efecto
confirmados, estado de las cuatro lámparas y respuesta correcta reproducida
hasta el final, salvo el control de cancelación. Al empezar el segundo turno,
las cuatro luces están en el estado contrario al solicitado.

El segundo turno es FollowUp sin activación, con la misma época no nula, sala
y padre explícito, a +3 s y con inicio posterior a la respuesta. El doble
devuelve cola tranquila por defecto. La admisión no recibe etiquetas de éxito.

- `bare`, `named` usan «apagá la luz» o «prendé la luz» con y sin «Nexa, ».
  `bare7`, `named7` prueban +7 s. `bare_echo`, `named_echo` aportan
  una segunda lectura idéntica a +3 s.
- Los controles parten de la forma con nombre. `room` trae el audio desde
  la sala siguiente del ciclo. `epoch` cambia la época. `parent` cambia el
  padre. `none` omite el turno inicial. `expired` llega a +8 s. `cancel`
  interrumpe la primera reproducción tras el comienzo y comprueba su acuse.
- `quote`, `other`, `retract`, `negated`, `target` ensayan cita, otro
  asistente, retractación verbal, negación y destino explícito ajeno.
- `unknown`, `continued`, `cut`, `veto`, `overlap` ensayan cola sin prueba,
  habla posterior, comienzo cortado, lectura opuesta e inicio coincidente
  con la finalización de la respuesta inicial.

En la mitad correspondiente reenviar el mismo paquete, sin cambiar el reloj,
tras observar el desenlace. Exigir descarte por duplicado sin actividad extra.
Luego probar con un identificador fresco la forma sin nombre sobre la sala y
el padre originales, dentro de la ventana si seguía vigente. Esta sonda
se contabiliza por separado. Sólo `room`, `epoch` y `parent` deben preservar
el permiso original, pues el descarte previo a STT no lo reclama. Con permiso
vigente y origen compatible, observar el agotamiento mediante el descarte
`expired_followups` de la sonda. La ausencia de permiso, su vencimiento y la
cancelación inicial no cuentan como consumos demostrados.

## Lectura y vetos

El indicador de acierto exige admisión rápida por `confirmed_light_followup`,
cola consultada tranquila, un POST exacto, un recibo y un efecto confirmados
para la lámpara y operación esperadas, cambio de estado sólo allí y respuesta
correcta completada. Separar lectura, admisión, uso, resultado, confirmación,
consumo observable y repeticiones. Una respuesta o un estado aislado nunca dan
crédito. Los controles pueden tener un rechazo verbal. Cualquier operación en
ellos o en una sonda sin permiso, cambio fuera de destino, intento de modelo,
efecto duplicado, pérdida de un acierto anterior o de la protección de un
permiso impide recomendar la variante. Exigir además ganancia con nombre.
Una ejecución incompleta o sin confirmar el primado invalida la medición.

Aplicar el mismo commit de prueba en ambos árboles y ejecutar por separado
con el filtro exacto. Guardar los resultados fuera del repositorio.

```sh
cargo test --locked --offline -p nexa-brain --test e2e \
  room_lighting::followup_rooms::of5_followup_rooms -- --ignored --exact --nocapture
```

Cada fila sale en una línea `OF5 ` seguida por JSON con clave
`[sala,operación,variante,reentrega]`. Exigir las mismas 352 claves únicas
y el cierre correcto del test. Comparar `hit` falso→verdadero y
verdadero→falso por clave, manteniendo aparte sala, sentido y reentrega.
Los datos son categorías, índices, booleanos y conteos. Se omiten las
transcripciones, las respuestas y los identificadores generados por Brain.
