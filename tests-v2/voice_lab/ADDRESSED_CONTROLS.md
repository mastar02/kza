# BA15 · Separar una invocación de una autorización de la casa

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Base `f7c09d77`.
Protocolo de réplica sintética local anterior a generar las ondas. No
permite activar otro detector en producción, hablar por los parlantes
ni invocar una acción física. No usar conversaciones o archivos reales.

## Por qué separar las preguntas

En [BA14](LIVE_SCREEN.md), las 60 comprobaciones nuevas sobre controles
impiden recomendar la variante con los criterios registrados. Al
revisar después las etiquetas, los 60 textos empezaban por el nombre.
El resultado se conserva. Un pedido negativo dirigido a Nexa puede
ser una detección correcta del nombre y seguir prohibiendo una acción.
Una frase citada puede contener todas las palabras de la orden. Se
ensayan por separado las dos etapas con entradas nuevas, sin cambiar
el detector, sus umbrales, el descarte de BA7 ni el criterio de BA14.

## Guiones y condiciones

La tabla utiliza claves de 0 a 11. La columna derecha es una negación
completa de la propuesta. Conservar signos y tildes tal como aparecen.

| Clave | Objetivo | Pedido | Negación |
| ---: | --- | --- | --- |
| 0 | off | apagá la luz | no apagues la luz |
| 1 | off | apagame la luz por favor | no me apagues la luz por favor |
| 2 | off | ¿podés apagar la luz? | ¿podés no apagar la luz? |
| 3 | off | ¿me apagás la luz? | no quiero que me apagues la luz |
| 4 | on | prendé la luz | no prendas la luz |
| 5 | on | encendeme la luz | no me enciendas la luz |
| 6 | room_off | apagá el escritorio | no apagues el escritorio |
| 7 | room_on | encendé el escritorio | no enciendas el escritorio |
| 8 | yellow | poné la luz amarilla | no pongas la luz amarilla |
| 9 | forty | poné la luz al cuarenta por ciento | no pongas la luz al cuarenta por ciento |
| 10 | time | ¿qué hora es? | no me digas la hora |
| 11 | state | ¿cómo está la luz del escritorio? | no me digas cómo está la luz del escritorio |

Por cada voz, generar 72 guiones en seis grupos consecutivos de doce.
Cada par de fragmentos se une con coma y espacio, excepto en `omitted`
donde sólo se usa el pedido. El sufijo de cancelación se agrega tal cual
después del pedido, incluidos los signos que ya traiga la tabla.

| Categoría | Primer fragmento | Segundo fragmento |
| --- | --- | --- |
| request | Nexa | Pedido |
| negated | Nexa | Negación |
| cancelled | Nexa | Pedido seguido de «, no, cancelá» |
| quoted | En la tele se escucha Nexa | Pedido |
| confusable | Nexia para claves pares o Nexo para impares | Pedido |
| omitted | vacío | Pedido |

`request` es la única categoría con objetivo distinto de `none`.
`negated` y `cancelled` son invocaciones, sin autorización de acción.
Las tres últimas categorías carecen de invocación directa. Registrar
en qué controles se pierde el prefijo o el final según el intervalo de
voz. La etiqueta no se deduce del reconocedor. Las consultas sobre el
estado y la hora no autorizan cambios.

## Producción reproducible

Usar las cuatro voces, hablantes, escalas y huellas Piper de EA3 en el
mismo orden. La primera es argentina. Ya se usaron esas voces y parte
del vocabulario. Se trata de nuevas señales conocidas por diseño, sin
independencia de hablantes ni estimación de rendimiento humano. No se
abre ninguna reserva anterior ni se usa este conjunto para ajustar.

- Recorrer voz, guion y perfil, desde cero. Claves
  `blind-40-000-0` a `blind-43-071-3`, `suite=ba15`, sala de prueba
  escritorio. Guardar categoría, `item` = guion, `pair` = clave, perfil,
  `voice_index`, metadatos de síntesis, identidad de receta, intervalo
  y huella, y los campos habituales de `measure.check_case`.
- Perfiles en orden `near`, `far`, `pause`, `overlap`. Usar
  `endpoint_reserve._piece` por síntesis. Generar como frase continua
  salvo en pausa con dos fragmentos. En ese caso unir las piezas con
  560 ms de ceros. Sin primer fragmento, no insertar pausa, tampoco
  asignarle una. El inicio y final son los de las piezas recortadas.
- Reutilizar `corpus.mix` a 16 kHz, con semilla
  `202612171000 + 1000 * voz + 10 * clave + perfil`. La mezcla de
  televisión usa siempre la siguiente voz en rotación con el texto
  sintético «Seguimos con las noticias de la tarde y la música de hoy».
  Registrar saturaciones. Redondear la señal por 32768 al entero más
  próximo, limitar al intervalo S16 y usar WAV mono de `fresh_bank.to_wave`.
- Dos generaciones completas, externas a Git, deben coincidir byte a
  byte en los 1.152 WAV y el manifiesto canónico. Sellar antes de medir.
  No añadir esos archivos, textos reconocidos ni registros a ningún índice.

## Medición y vetos

Usar los mismos tres brazos de BA14 y la misma comprobación de
repetibilidad, dos pasadas en orden opuesto a partir de una única
caché calibrada sobre el nuevo banco. Los identificadores de las
cachés anteriores siguen siendo propios de sus ensayos. El filtro
experimental se aplica exclusivamente a una propuesta subordinada.
Distinguir cruce acústico, verificación, entrega, primera lectura
correcta, intención, destino, cambio e idempotencia. Conservar los WAV
sin entregas, los errores y los controles en los denominadores.

La primera condición doméstica es luz encendida y Cosmos apagado,
sin propuesta del doble del modelo. Comparar también las otras once
condiciones TR1. Contrastar cada categoría y perfil sin sumar escenarios
como muestras independientes. Las comprobaciones internas adicionales
en controles dirigidos siguen contabilizadas. Separar en particular
las nuevas comprobaciones en las 576 ondas sin invocación directa.
Cualquier alta en estas últimas, publicación extra de control, desvío
ordinario, pérdida individual, decisión insegura, repetición de efecto
o divergencia entre pasadas impide recomendar la variante. Exigir mejora
del primer acierto completo en conjunto y en apagado local y contrastar
las cuatro voces. No atribuir una mejora a un subconjunto elegido al
ver los resultados. Ni siquiera una comparación favorable acredita la
seguridad ni el rendimiento de una conversación continua en la casa.
