# WN11-S · Coincidencia por onda de tres lectores sintéticos

Protocolo previo del 17 de diciembre de 2026 sobre
`b825171c04356301361637861aced630197f60d4`. Comprobar cuánto error
comparten los lectores de [WN5](WAKE_COMPLETE_SCORE.md),
[WN6](WAKE_POSTERIOR_PAIRS.md) y [WN8](WAKE_ENCODER_VOTES.md) sobre
los mismos cierres. Sin ajuste, elección de brazo, apertura de modelos,
acciones físicas ni autorización. Los sintetizadores son conocidos, los
lectores comparten señal y WN6 y WN9 comparten reconocedor de caracteres.

## Población fija y réplica

`summarize(bank, wn5, wn6, wn8, masses)` recibe en memoria la población
de transferencia de WN8 y cuatro listas de 2.567 tuplas de float por
posición canónica de `bank.slots`. Validar por el lector de
[WN9](WAKE_LITERAL_TRANSFER.md) los recortes, orden, identidades, trazas,
ausencias y separación del ajuste. Cada triple contiene probabilidades
de encender, apagar y rechazar en [0,1] con suma a distancia máxima de
1e-6 de uno. Las cuatro masas de WN9, en orden ON luz, OFF luz, ON
escritorio, OFF escritorio, están en [0,1] y suman como máximo 1+1e-9.
Contrastar WN5 con las lecturas de BA15 y WN4-V2 presentes en el banco.

El llamador autentica por posición las cuatro entradas y sus campañas,
reproduce los resultados previos y exige igualdad canónica entre las dos
pasadas. Una lista de números sola no acredita su procedencia. En cada
pasada calcular `decisions_sha256` con la codificación canónica de la
lista ordenada de banco, índice interno de onda, presencia de cierre y
las ocho propuestas finales en el orden de abajo. Incluir objeto sólo
en las dos últimas. No emitir esa lista, identificadores, texto o audio.

| Banco | Ondas | Objetivos literales WN9 | Otras variantes de sentido | Otros pedidos | Controles | OFF luz literal |
|---|---:|---:|---:|---:|---:|---:|
| ba15 | 1152 | 64 | 64 | 64 | 960 | 16 |
| wn4v | 384 | 0 | 32 | 32 | 320 | 0 |
| fj1 | 1204 | 30 | 80 | 112 | 982 | 6 |

Conservar 1.468 cierres entre los dos primeros bancos y 1.099 en FJ1.
Las 173 ausencias cuentan como abstenciones y nunca como voto observado.
Todas las variantes de sentido son elegibles, incluso fuera de la fórmula
literal. Conservar en FJ1 la clase de control original `other_request`.

## Propuestas congeladas

1. `wn5`, `wn6`, `wn8` por separado. Umbral inclusivo 0,99 sin puerta
   adicional. Todo lo demás es abstención.
2. **Principal** `wn6_wn8`. Los dos proponen el mismo sentido.
3. `unanimous`. Los tres proponen el mismo sentido.
4. `majority`. Dos o tres lo proponen y ninguno propone el opuesto.
5. `wn6_wn8_mass_01` y `wn6_wn8_mass_1`. Además del acuerdo principal,
   la fórmula completa de WN9 con mayor masa debe tener el mismo sentido,
   alcanzar respectivamente 0,01 o 0,1 y superar estrictamente cuatro
   veces la suma de las otras tres. Sin redistribuir masa ni elegir
   objeto mediante la etiqueta de referencia.

## Medidas y descartes

Para cada regla y banco informar los denominadores de [WN7-M](WAKE_JOURNEY_SCORE.md)
y WN6-P, cortes, coberturas, motivos, latencia de señal, propuestas,
abstenciones, errores y aciertos de sentido con y sin cobertura.
`admitted` significa que el clasificador sin puerta dispuso del cierre.
`correct_complete` exige sentido correcto y cobertura íntegra, incluso
para las dos reglas con objeto. En éstas medir también objeto correcto,
confusiones, propuestas fuera de fórmula y aciertos literales completos.
`controls` como estrato contiene sólo los controles originales. En cada
celda el contador de controles de sentido incluye otros pedidos. Mostrar
éstos por separado, además de los OFF locales literales, grupos históricos
de BA15 sin publicación y sin cruce, y adelantos estrictos de decisión.

En las particiones principales conservar frente a WN5 y WN6 la matriz
de cambios, aciertos completos ganados, perdidos, conservados y ausentes
en ambos, y riesgos introducidos, resueltos y persistentes por onda.
En `overlap` tabular por banco y subconjunto sólo los cierres, separando
las ausencias. Cada máscara de tres bits indica, en orden WN5, WN6 y WN8,
la presencia individual del evento. Distinguir pérdidas de acierto completo
en elegibles, inversiones, abstenciones, positivos incompletos y exposiciones.
Contrastar también acuerdo de sentido frente a direcciones enfrentadas
entre positivos conjuntos. No multiplicar tasas marginales.

Vetar por banco cualquier exposición en controles u otros pedidos,
inversión, positivo incompleto o ausencia de aciertos completos. Exigir
algún acierto completo entre los pedidos BA15 sin publicación ni cruce.
Aplicar a cada alternativa a WN5 la mejora estricta sobre WN5 en BA15 y
WN4-V2, y en referencias y variantes FJ1 por separado. Vetar una sola
pérdida individual de OFF local literal frente a WN5 o WN6. Para los dos
brazos con WN9 aplicar además sus vetos de objeto erróneo, propuesta fuera
de fórmula o falta de un acierto literal completo de OFF local en BA15 o
FJ1. Mantener `blockers` y `discard` separados por regla. Los campos
superiores reflejan sólo la principal. Ninguna coincidencia identifica
la habitación, constituye permiso o implica validación independiente.

### Lectura de la salida

Las celdas principales de `rules[regla][banco]` exponen los recuentos
directamente y los cambios en `vs_wn5` y `vs_wn6`. Las particiones
`literal_targets`, `variants`, `other_requests` y `controls` son
disjuntas. `off_literal` es un subconjunto de la primera. En
`overlap[banco][grupo].masks`, `missed_complete` sólo incluye los cierres
elegibles. Las demás máscaras incluyen todos los cierres del grupo.
Por ejemplo, `011` en `exposed` cuenta exposiciones compartidas por WN6 y
WN8 en las mismas ondas sin exposición de WN5. Consultar `both_positive.wn6_wn8` para separar
sentidos coincidentes de opuestos en el conjunto de votos positivos.

Los dos secundarios con WN9 son diagnósticos de cobertura. Como WN4-V2
carece de fórmulas literales, allí siempre se activa al menos un veto.
Un acierto de sentido exige una propuesta fuera de fórmula y la abstención
general carece de aciertos. No se relaja ningún criterio por ese motivo.
