# HF8 · Activaciones cerca de una señal casi nula

Propuesta sobre `f895082f`. El objetivo es medir coincidencias a resolución
de sondeo. `floor_context.summarize(stream)` recibe un único prefijo JSONL
binario de `watch_audio` v1 y devuelve sólo agregados. No combinar ficheros.
Sin audio, motores, servicios ni decisiones de voz.

## Contraste fijado antes de implementar

Aplicar [HF7](WAKE_CONTEXT.md) estricto a los deltas **originales**.
Sin estrato antiguo. Única excepción posible para un `device_fault` si
están presentes y son comparables los contadores `signal_faults` en las
cuatro salas, crece `near_zero` y no crecen `clipping` ni `frozen` en ninguna.
Comprobar también los subconjuntos y sus deltas en crudo. Sólo entonces
repetir el filtro de HF7 en una copia del extremo final sin el incremento de
`near_zero`. Conservar el incremento real para el análisis. Se mantienen
todos los demás vetos, incluidos los globales, una señal instantánea igual
a cero, un oyente ausente o adicional y los saltos de reloj o de cuadros.
Ningún cambio en la fuente ni en HF7.

Un centro elegible exige tres deltas consecutivos comparables de 9 a 11 s,
con los mismos límites de cadencia de captura y de VAD que HF7. Cada sala
asigna ese centro **una vez**, según el incremento positivo de `near_zero`.

1. `center` si hay marca local central, aunque también exista en otro lugar.
2. Sin marca local central, `before` o `after` si hay marca en ese único
   vecino local, `both` si hay en ambos. Se conserva esta prioridad si otra
   sala también presenta marcas.
3. Sin marca local en los tres deltas, `remote` si alguna otra sala tiene
   una marca en cualquiera de ellos, `none` en caso contrario.

## Medición y límites

Conservar los agregados de cobertura, cortes y bordes de HF7. Para cada
sala y grupo sumar únicamente del centro los intervalos, ms, cuadros de
captura y de guardia, cuadros con VAD, cuadros `near_zero` y sus ms (80 por
cuadro), `detected`, `silent` y `published`. Contar también las detecciones
centrales sin VAD local y el subconjunto sin VAD en ninguna sala durante
los tres deltas. Las tasas por hora usan los ms de observación del grupo.
Sin denominador se devuelve nulo. Los ms sin VAD corresponden a centros
cuyas ventanas cumplen la ausencia de actividad según ese detector.

En `signal_watchdog.rs:138–182` la marca empieza en el cuadro 75 consecutivo
con todas sus muestras a lo sumo a un paso S16 del cero. No recupera los
74 previos. Un incremento de un cuadro no representa diez segundos de caída.
La coincidencia por intervalo no ubica la activación dentro de la caída.
`none` tampoco prueba señal sana. Una caída breve, un fallo excluido o la
ausencia de VAD no acreditan presencia o ausencia de un pedido. Los finales
y las publicaciones no se emparejan con una detección concreta.

Rechazar la medición si los seis grupos no conservan las ventanas de cada
sala, si `none` no reproduce los campos de las ventanas originales HF7, si
se pierde un veto ajeno a `near_zero` o si hay detalles por sondeo. Probar
las combinaciones con series inventadas, intervalos irregulares, regresiones,
ausencias y reinicios. Sin ajustar las reglas con resultados de la casa.
