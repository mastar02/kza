# WN8-V · Votos de transferencia en memoria

Contrato experimental del 17 de diciembre de 2026, fijado sobre
`f9cabeeea947fa771cbeaf87297b4ebdb02eeb9c`. Complementa
[WN8](WAKE_ENCODER.md) sin cambiar población, parámetros, umbral ni permisos.
El evaluador no consulta archivos, servicios, reservas o audio real.

## Entrada y fidelidad

`evaluate(torch, bank, values, models, *, reverse)` recibe la población de
transferencia y la lista de matrices cargadas por `wake_encoder_cache.verified`,
más el par de modelos WN5 y WN8 verificados, cada uno como `(net, params)`.
El responsable del recibo autentica versiones, inventarios, pesos y réplicas.

Conservar las 1.152 ondas BA15 y las 384 WN4-V con los valores de nombre
y la referencia WN5 congelados en `bank.before`. Para FJ1 conservar el orden
y las 1.204 ondas de WN7. Exigir 1.468 y 1.099 cierres respectivamente.
Cruzar los cierres con los slots exactos en orden de banco e índice original,
incluyendo huecos por abstención. Exigir el sello del recorte, la longitud de
su traza y cuatro pasos de 1.280 canales por cuadro. Cada matriz debe ser C
contigua, finita en float32 y recuperable sin pérdida desde F16LE.

Reconstruir `semantic_sha256` con las mismas filas de la caché, incluidos
los bytes F16LE por posición. **El llamador debe comparar este sello con
el tercer valor de `verified` para cada réplica**. La función no recibe el
sello esperado. Una permutación de matrices de igual forma sólo puede
descartarse con la referencia externa.

## Recorridos y resultados

Procesar los cierres en orden directo o inverso. Sólo en FJ1 calcular
también WN5 mediante `wake_journey_run._baseline`, antes de WN8 en la
primera pasada y después en la segunda. WN8 recibe únicamente la matriz
del cierre. Las abstenciones se conservan con probabilidades ausentes.
Mantener el orden canónico de salida y el umbral inclusivo de 0,99.

La función devuelve `(science, performance)`. El primer diccionario contiene
`semantic_sha256`, `ready` por banco, `observations` de BA15 y WN4-V,
`journey_rows` de FJ1 y los informes íntegros `pairs` de WN6-P y `journey`
de WN7-M. El campo histórico `wn6` de FJ1 y el nuevo `probs` de los otros
bancos contienen la salida WN8. Mantener las identidades explícitas en los
recibos. Exigir igualdad de `encode(science)` completo entre réplicas,
aunque cambie una probabilidad sin cruzar el umbral. Los vetos de ambas
mediciones quedan vigentes. Un resultado válido puede descartar la hipótesis.
Nada de lo aquí evaluado autoriza producción.

`check_cost(performance)` verifica recuentos y percentiles p50, p95 y p99
en milisegundos. Las series `mel` y `baseline` cubren las 1.099 lecturas WN5
de FJ1. `complete` cubre las 2.567 clasificaciones WN8 sobre matrices ya
extraídas. No mezclar estos costos con la codificación Turbo, E/S, réplicas,
recuperación de datos, latencia de captura o ejecución de órdenes.
