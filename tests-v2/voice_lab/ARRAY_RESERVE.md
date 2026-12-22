# AR231 · Objeción con dos voces, otros ambientes y cuatro posiciones

Protocolo del 22 de diciembre de 2026 UTC. En [AR228](ARRAY_OBJECTION.md)
el contraste de nivel relativo objetó 15 de 16 errores acústicos y el
conjunto de nivel absoluto y relativo objetó 12. En ambos casos se
conservaron las 50 elecciones correctas de ajuste. Esas cifras sólo
corresponden a las entregas claras en el estudio sintético. Se conserva
cada umbral sin ajuste. La hipótesis no elige destino ni transcripción.

## Conjunto y orden

Se utilizarán los 280 WAV de la primera reserva `holdout` completa,
identificada en [ctc_crops.py](ctc_crops.py) por la huella de su manifiesto.
Contiene dos voces de síntesis y por voz 15 pedidos y 20 controles con
cuatro ambientes de procedencia, `near`, `far`, `pause` y `overlap`.
Ningún archivo de voz Piper coincide con el de las tres voces de ajuste
de AR226. Es una reserva para esta hipótesis. Se han realizado otras
investigaciones con este banco.

1. Ordenar por identificador. Por cada fuente usar los cinco perfiles de
   mezcla indicados abajo, en ese orden. Conservar `array_lab.fixed(id)`
   como semilla en todos. No alterar el volumen de la fuente.
2. En cada mezcla, aplicar las rotaciones 0 a 3. El rol 0 es la fuente
   física nominal, la sala es `ROOMS[(rotation + role) % 4]`. Pasar
   primero por los roles en orden ascendente de `fixed(id + "/" + role)`,
   luego en orden inverso. Conservar el orden por rol al rotar las salas.
   El procesamiento se hace por cuadros sincronizados del simulador.
3. Son 11.200 cronologías, con cuatro posiciones y dos sentidos por
   mezcla y WAV. El cálculo de tasas usa primariamente el giro cero y el
   sentido inicial. Informar por separado los cambios de sala, de señal y
   de objeción de los otros siete. Son repeticiones relacionadas. No
   sumar como personas ni pedidos independientes las mezclas, ambientes,
   rotaciones o sentidos.

## Señales sintéticas y detector

Usar la atenuación y amplificación de `gain` de AR226 en los cinco casos.
Conservar la secuencia de ruido por rol y comprobar independientemente
las huellas de las cuatro pistas F32LE, sus trayectorias VAD y primaria,
y la posición unívoca en la elegida de los intervalos entregados. Ningún
archivo guarda PCM de una mezcla. El único banco aquí es sintético.

- `gain` aplica los mismos factores a la voz y al ruido de cada sala.
- `equal` y `opposite` igualan el nivel de ruido tras la ganancia o
  intercambian los multiplicadores de ruido de los dos primeros roles
  como en [PR7](ARRAY_NOISE.md).
- `echo` y `skew` usan las demoras en muestras, dos reflexiones y
  ganancias exactas de [PR8](ARRAY_ARRIVAL.md). Para cobertura completa
  exigir la onda directa y la reflexión tardía. La referencia temporal
  directa y las reflexiones se han programado. No representan mediciones
  físicas de micrófonos, acústica o distancia en KZA.

Misma versión del código de producción de AR226, primaria y Silero,
contexto silencioso, sin vía secundaria ni ajuste del árbitro. Los campos
programados de `signals` se conservan como en `gain` para validar la
simulación. No deciden el instante de un cruce. Cotejar los cruces de la
primaria a 0,40 con las detecciones. Cuando falte una detección que
corresponda al cruce, haya repetición de una detección en una sala o el
instante no sea identificable, conservar y señalar el caso, sin inferir
una objeción. No alterar permisos, duración de contexto, reproducción,
destino ni emisiones. No transcribir en este ensayo.

## Resultado y descarte

Aplicar sin variantes los criterios relativo y conjunto de AR228. Contar
por clase y mezcla los no detectados, detectados, entregados, múltiples,
ambiguos, protegidos, desacuerdos de reloj y claros locales o de otra
sala. Contar cobertura y objeciones dentro de los claros, con el subgrupo
de una única sala activada. Desglosar por ambiente y por voz sintética.
Por separado, verificar si la regla habría objetado una atribución
correcta en alguno de los órdenes o rotaciones. Cualquier acierto local
objetado, señal alterada o entrega nueva impide proponer la variante
como regla general. No usar una objeción en un control como prueba de
seguridad de una acción. El banco no estima falsos positivos por hora,
admisión, acciones ni rendimiento de los micrófonos instalados.
