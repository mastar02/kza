# AG350 · Nivel por cuadro antes de la activación

Protocolo de laboratorio propuesto el 22 de diciembre de 2026 UTC.
La normalización [al pico de toda la señal](WAKE_SIGNAL.md) fue vetada.
Tampoco se puede conocer ese máximo antes de recibir una orden.
[MIC_LEVELS](MIC_LEVELS.md) midió cambios uniformes de nivel en mezclas.
Aquí se quiere saber qué pasa si el propio capturador observa una entrada
débil y puede cambiar de escala con cada cuadro ya recibido. En particular
se distinguen un cruce del umbral, una detección aceptada por el capturador,
una publicación y una publicación íntegra con cierre quieto.

## Muestra

Usar las 1.204 ondas sintéticas completas de BA1 en el orden de FJ1 y en
el orden inverso. Conservar sus marcas originales, las 80 referencias,
142 variantes y 982 controles. Separar ajuste, reserva y guardia, las
cuatro condiciones de síntesis, la familia F02 y el apagado literal.
No abrir una reserva ciega. Este banco es conocido y sólo sirve para
regresión. Cada repetición tiene una observación por posición, con
historial y modelos reiniciados por onda. No mezclar dos voces nuevas.
Las visitas, las conversaciones y el audio doméstico quedan fuera.

- Matriz FJ1 `51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d`.
- Capturador `synthetic_capture` de `nexa-audiod` en
  `6f5b40bb0336b8fb02f9acfe421ee48e657244c2`. Características `hardware,voice-lab`,
  entrada sintética, Silero, OpenWakeWord a tres velocidades y Parakeet.
  Usar CPU y umbral primario 0,40. Sin caché, espera adicional, P12 ni
  publicación a servicios externos. Verificar activos con FJ1.
- Ejecutable Linux SHA-256
  `5c18bffaa7847edf72a04abb16b783ab1c40678d9f38594fa4f08e698cf5b898`.

## Perfiles registrados antes de comparar

Usar PCM mono S16LE a 16 kHz. En el primer nivel (`native`) conservar
las muestras originales. En el segundo (`weak`) dividirlas por ocho.
Redondear cada división al entero más próximo, con empates a par.
Aplicar a cada nivel los tres perfiles siguientes sobre la onda completa
en orden temporal. Conservar exactamente el número de muestras y cuadros.

1. `plain` conserva la señal de ese nivel.
2. `local` elige la ganancia con el máximo absoluto del cuadro presente
   y los seis anteriores disponibles. Son 1.280 muestras por cuadro,
   la unidad de entrada del capturador. Emitir un cuadro por vez sin
   leer ningún cuadro futuro. Elegir el factor racional
   `max(1, min(4, 24576 / máximo))`, usando cuatro si el máximo es cero.
   Redondear el resultado una vez, con empates a par. Ninguna muestra
   fuera del rango S16 y ningún pico nuevo a partir de 32.441.
3. `global` aplica la misma regla al máximo de toda la onda. Es sólo
   un diagnóstico que conoce el futuro. A diferencia de la normalización
   de RC3 no atenúa la señal fuerte.

Orden de ida por nivel y perfil en el orden descrito. Invertir las
seis condiciones y las posiciones para la vuelta. Reiniciar el historial
también al cambiar de nivel. Verificar la señal y los eventos íntegros
en ambos sentidos. Sólo se excluyen al comparar las medidas de tiempo
`max_wake_ms`, `trace[*][2]` y `clips[*].shadow_ms`.

## Decisión

Se compara cada perfil con `plain` al mismo nivel, con cambios en ambos
sentidos, sin elegir por frase. Medir número de entradas amplificadas,
cuadros y muestras modificados, saturación, cruce por vía, detección,
selección, rechazo, publicación inicial, repeticiones, inicio y final,
corte indicado y cola. Registrar pérdidas y ganancias individuales por
grupo. El primer recorte debe contener el intervalo de referencia entero,
sin bandera de inicio cortado y con cola quieta. Se conserva aun si otra
publicación posterior saldría mejor.

Vetar si alguna pasada pierde un pedido publicado, íntegro o íntegro y
quieto, agrega publicaciones en controles, crea entregas múltiples,
añade muestras al límite o si se altera una observación al invertir el
orden. Para justificar otro ensayo exigir mejora en pedidos íntegros y
quietos de ajuste y reserva débil, sin empeorar el nivel original.
El ensayo no mide voz reproducida, ASR de Brain, acciones ni origen de
sala. Ni una ganancia sin veto autoriza modificar el firmware o ejecutar.
