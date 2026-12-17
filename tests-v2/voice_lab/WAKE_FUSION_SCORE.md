# WN14-S · Contraste de direcciones sobre los mismos cierres

Protocolo de puntuación previo del 17 de diciembre de 2026 para la
[propuesta WN14](WAKE_FUSION.md) en `42dcfdae`. Diagnóstico sintético de
transferencia sobre bancos ya conocidos. No selecciona regla ni autoriza
acciones. No mide intención, identidad del destinatario, destino físico,
ajuste o diagnóstico de entrenamiento.

## Entradas y paridad

`summarize(bank, wn8, wn12, candidates)` es puro. Recibe la población de
transferencia de WN8, las dos observaciones completas de ciencia y el
diccionario exacto de observaciones `direction`, `events`, `both`. Rehacer
la verificación de WN12-S sobre las cinco observaciones con la misma agenda
y huella semántica de Turbo. Exigir índices, recortes, historia, coberturas
y resúmenes originales. En BA15 y WN4-V2 la base WN5 es `bank.before`.
En FJ1 `wn5` debe coincidir en las cinco lecturas incluso por debajo de
umbral. En cada observación el resultado de quien se evalúa está en
`probs` o en el campo histórico `wn6` de FJ1.

El ejecutor autentica los recibos, pesos y ambas extracciones por índice.
Calcula el softmax de `direction` en float64. El puntuador exige float
finito por componente en [0,1] y suma a distancia máxima de 1e−12 de uno
para los tres brazos de WN14. Las probabilidades finales por sí solas no
demuestran la precisión de cálculo. Exigir igualdad exacta del rechazo en
`events` y `both` con `max(0.0, 1.0 - (on + off))`. En `both` comprobar
también los dos mínimos por componente sobre la misma onda, antes de
aplicar el umbral inclusivo 0,99 de WN5-S sin puerta adicional. No se
redondea, renormaliza ni sustituye una observación. En 173 ondas sin
cierre todos los votos son nulos.

## Contabilidad y vetos

| Banco | Ondas | Con sentido | Otros pedidos | Controles originales | OFF local literal |
|---|---:|---:|---:|---:|---:|
| BA15 | 1152 | 128 | 64 | 960 | 16 |
| WN4-V2 | 384 | 32 | 32 | 320 | 0 |
| FJ1 | 1204 | 110 | 112 | 982 | 6 |

Los 22 literales son un subconjunto del sentido OFF. Las otras variantes
de luz o escritorio siguen siendo elegibles. Por cada regla contrastar
las 2740 ondas con WN5, WN8 y WN12 por separado, incluidas las 2567 con
cierre. Conservar las tablas de WN12-S por banco y sentido con los cambios
por índice en el banco completo. `controls` como grupo sólo reúne controles
originales. Dentro de un contador el mismo nombre abarca todo lo que exige
abstención, incluidos los demás pedidos. Separar estos últimos y las
exposiciones por clase de control (`by_control`), preservando la clase
`other_request` de FJ1. `admitted` cuenta cierres disponibles. La latencia
heredada mide el fin de la decisión de señal respecto al final marcado.
Los costes de extracción e inferencia se miden fuera de este informe.

Cada regla se descarta si hay cualquier exposición, inversión o propuesta
sin cobertura aun preexistente, si pierde algún acierto completo en los
22 OFF literales frente a cualquier referencia, o si la ganancia neta
global de aciertos completos no es estrictamente positiva frente a cada
una. Registrar las demás pérdidas sin añadir vetos. Sólo `both` determina
`discard` y `blockers` de cabecera.

Por regla, `decisions_sha256` sella con `hybrid_run.encode` la secuencia de
banco, índice desde cero, cierre, votos WN5, WN8, WN12 y regla, en el orden
de la tabla. La huella de cabecera sella el mapa de las tres huellas.
El ejecutor exige además igualdad canónica integral entre ambas pasadas.
Sin textos, identificadores de muestra ni señal en la salida.
