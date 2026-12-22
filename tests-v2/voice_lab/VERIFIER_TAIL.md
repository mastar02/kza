# WT456 · ¿Vuelve a observarse el final de los 35 pedidos secundarios?

Propuesta del 22 de diciembre de 2026 UTC. Extensión diagnóstica de
[WT453](VERIFIER_REPLAY.md) sobre ondas sintéticas conocidas. Mantener
separadas las dos pruebas. El plazo del verificador, lo observado por
el consumidor original y la observación de esta prueba son mediciones
distintas.

## Hipótesis y límites

En las 222 posiciones originales se publicaron 35 pedidos de tipo 5.
En varias posiciones el lector no necesitó consultar el final de la
orden. Una lectura distinta podría necesitarlo. Queremos saber si se
puede observar un final estable al repetir por completo esas ondas.
Conservar los casos perdidos, ambiguos, con errores o con publicación
distinta. Una repetición no demuestra el resultado de una consulta
histórica ni permite sustituirla. Nunca transferir un silencio al
informe de WT453. No consultar la casa, el consumidor, el modelo de
conversación ni el reconocedor primario.

## Protocolo previo a las repeticiones

Usar el inventario WT453 con SHA-256
`c751dca220a3cb45e94298d3878970696d2256421aa3c2361f14ef42530c360d`
y la misma compilación de la captura de WT307 en
`333d5f0a5717e9d6aa9ab5ec0d34d7139f698f3c`,
binario SHA-256
`dda5bf0bdd80700de476bd4fd3ad0d0daac85ba5e889c94052c3b9e5baf90419`.
Ejecutar `journey::live_synthetic_tails` en un entorno aislado de FT68.
Usar todas las publicaciones secundarias en orden de BA1 y después en
orden inverso, una consulta por publicación. Leer la onda completa
con el detector original, solo escritorio, con las mismas condiciones.
Conservar tanto el orden de entrada como el de cada recibo y sellar las
dos series con su coste. No elegir la mejor pasada.

Medir número de comandos, pérdidas, duplicados, rechazos, avisos de
captura, banderas acústicas y resultado de la consulta en ambas pasadas.
Exigir una única publicación por pasada para contar estabilidad. Comparar
identidad de sala, clase, muestras y huella, RMS, puntaje del detector,
huella del segundo texto, cortes, competencia y presencia de sellos con
las seis publicaciones históricas correspondientes, según FT68.
No exigir los mismos UUID, latencias ni sellos absolutos.

Contar por separado los silencios repetidos y los elegibles para un
eventual ensayo independiente. Para esto último exigir además igualdad
de publicación, ausencia de cortes, ambigüedad y advertencias, y ninguna
observación histórica negativa. Desglosar F02, F04, las demás posiciones,
referencias y variantes. Si una pasada falla, no completar con la otra.
Los resultados son exploratorios y no miden ejecución ni autorizan
cambios en la instalación.
