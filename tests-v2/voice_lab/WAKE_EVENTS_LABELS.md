# WN12-L · Etiquetas de sucesos para la ventana completa

## Propuesta del 17 de diciembre de 2026 UTC

Se fija la descomposición antes de entrenar o mirar resultados. Se usan
únicamente los guiones sintéticos públicos de la población de ajuste WN8 en
`b825171c04356301361637861aced630197f60d4`. La hipótesis es que separar
eventos de la frase permite distinguir una orden de otras frases que comparten
su comienzo. Este paso solo construye objetivos CTC. No lee ondas, matrices,
pesos ni resultados de transferencia. No genera ejemplos ni concede autoridad.

## Población y orden

Reproducir `wake_sequence_fit.bank`, `wake_complete_data._entries` y el
orden relativo dentro de cada partición de `wake_posterior_cache._bind`.
Comprobar antes las tres grillas originales en su orden de generación, con
sus sellos de metadatos de WLA2, WN2 y WN5-X2 y sus identidades completas.
Exigir claves distintas entre las 4.968 filas de origen. Las comprobaciones
de exclusiones previas usan solo los inventarios léxicos existentes.

1. Ordenar las 2.160 filas WLA2 por `e.key` como en la lectura verificada.
   Añadir las 1.080 filas de pares WN2 en orden de grilla. Separar los
   grupos 0, 7, 14, 21, 28 y 35 para `held`. Cada fila de `train` lleva
   inmediatamente después una copia de sus etiquetas por WN4-A.
2. Añadir las 1.728 filas WN5-X2 en orden de grilla. Separar los grupos
   1, 9 y 17 para `held`. No duplicar.
3. Exigir 7.344 filas de ajuste (2 × 2.916 + 1.512) y 540 de contraste
   interno (324 + 216). El consumidor comprueba aparte que las matrices
   WN8 provienen de su agenda de ajuste completa, sin huecos, y que los
   sentidos de cada posición coinciden. Esta partición interna comparte
   voces y plantillas con el ajuste.

## Alfabeto y correspondencias

Conservar los índices 0 a 9 de `wake_sequence_decode.TOKENS` en orden
`blank name rival lead on off payment neg tail retract`. Añadir `past`,
`state` y `continuation` en los índices 10, 11 y 12. Nunca insertar
`blank` en el objetivo. No incluir voz, perfil, tiempo, grupo ni clave
como símbolo. Usar `wake_sequence_decode.labels` sin cambios para WN2.

Para WN5-X2, D representa el sentido on u off del guion. Se respeta el
orden de aparición del destino en la pregunta. La cortesía y las variantes
de verbo conservan los mismos símbolos.

| Rol WN5-X2 | Secuencia |
|---|---|
| on, off, on_polite, off_polite | name D tail |
| payment | name payment tail |
| past | name past tail |
| state con destino primero | name tail state |
| state con destino al final | name state tail |
| rival | rival D tail |
| quote | lead name D tail |
| negative | name neg D tail |
| retract | name D tail retract |
| continuation | name D tail continuation |

Solo `name on tail` y `name off tail` completos corresponden a on y off.
Toda otra secuencia debe tener etiqueta de frase reject. Se admiten objetivos
repetidos entre ejemplos de la misma clase. Rechazar cualquier colisión entre
clases, pérdida de un sufijo, cambio de procedencia u orden y conteo incompleto.
La identificación de clase en este paso es un control del ajuste, no una regla
para publicar órdenes.

## Comprobación reproducible

`wake_events_labels.build()` devuelve dos listas de tuplas de enteros, primero
`train` y luego `held`. Fijar en el módulo antes del ajuste dos SHA-256 con
`hybrid_run.sha` y `hybrid_run.encode`. El primero cubre, para cada una de las
tres grillas originales en el orden indicado, el par de metadatos y lista de
`e.identity()` antes de ordenar. El segundo, `SEQUENCES`, cubre
`[train, held]`. Los tests deben reconstruir el orden de WN8 por separado,
contrastar todas las variantes y rechazar sustituciones incluso si se conserva
la clase o el objetivo. El ajuste y la evaluación tienen protocolos separados.
