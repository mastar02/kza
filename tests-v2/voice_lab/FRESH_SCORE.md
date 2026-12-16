# HF2 · Comparación pareada de primeros cierres

## Prerregistro del 16 de diciembre de 2026 UTC

Evaluación sintética independiente sobre la [grilla HF2](FRESH_WAKE.md)
de `cf36f57c`. Fijar P12 como referencia y `supplement` como único candidato.
LM1 queda como diagnóstico. Validar los cinco índices de
`hybrid_wake.scan` con sus parámetros originales. No ajustar umbrales,
probar otro candidato ni abrir otras reservas según los resultados.

### Unidad y tiempo

Por cada uno de los 512 ID comparar los primeros cierres sobre la misma
onda. Hay 192 pedidos, 192 rivales fonéticos, 64 menciones y 64 vocativos
sin orden. El primer cierre es el final de un bloque desde el inicio de la
onda, contando los once bloques de historia. Para un índice `first` desde
uno, el intervalo observado hasta ese cierre es `[0, 1280 × first)` en
muestras de 16 kHz. Nunca sustituirlo por un pico posterior.

- `missing` significa que no hubo cruce. Los demás cuentan como cruces
  acústicos, incluso si ocurrieron demasiado pronto o tarde.
- `premature` si el cierre coincide con `onset` o lo precede. El fondo de
  televisión, si aparece antes, tampoco habilita una invocación.
- `in_window` si supera `onset` y llega a más tardar en `end + 12.800`
  muestras (800 ms). `end` es el límite excluido del objetivo limpio.
  Después es `late`. Sólo en `request` cuenta la ventana como acierto.
- Separar además la relación con el nombre. Un cierre que no supera
  `name_onset` queda antes. Si lo supera y hay `name_end`, cuenta durante
  hasta ese fin inclusive, y después si lo supera. En habla corrida sin
  marca final registrar inicio superado y fin desconocido. En rivales
  fonéticos no hay intervalo del nombre. No inferirlo del fin del objetivo.

### Criterio por ID

Conservar todos los motivos de bloqueo aunque mejoren los totales.

1. Cualquier pedido oportuno de P12 que deje de serlo.
2. Un cierre nuevo o adelantado frente a P12 que no supera el inicio del
   objetivo en cualquier grupo. Aplicar también al inicio del nombre en
   menciones. Incluye adelantar un cierre que ya era prematuro.
3. Un cruce adicional en un rival fonético, una mención o un vocativo
   sin orden (`named_nonorder`), independientemente de su tiempo. Mostrar
   cada grupo por separado. Una mención puede contener el nombre real.
4. Ningún pedido oportuno nuevo donde P12 carecía de todo cruce. Una
   transición de tardío a oportuno se informa aparte y por sí sola no basta.

### Contrato y lectura

`fresh_score.summarize(cases, rows)` opera en memoria. Exigir los dos
diccionarios completos en orden de `fresh_wake.grid()`, metadatos exactos
de `render`, huellas PCM distintas y filas de `scan` con longitudes
compatibles. Rechazar datos inválidos antes de emitir estadísticas. La
verificación de formas, tiempos, etiquetas y relaciones causales entre los
cinco cierres no puede autenticar una onda ni distinguir dos índices
intercambiados de igual geometría. El lanzador verifica las huellas y la
repetición de ambas inferencias en el mismo orden.

El informe `nexa-fresh-score-v1` incluye `summary`, `by_group`, `by_voice`,
`by_profile`, `by_intent` y `by_id`. Separar por brazo los cruces,
la ventana de pedidos, los tiempos y la relación con el nombre. Exponer
cambios pareados y las claves de las filas bloqueantes en `blocked_ids`,
con los motivos activos en `blockers`. Contrastar cada pedido también con
su rival de igual voz, perfil y fase. Las tasas de Wilson y los percentiles
de cierre describen el lote sintético. Se repiten voces, textos y ruidos.
El momento de cierre carece de información sobre el tiempo de cómputo o
la palabra que lo causó.

El informe omite textos, audio y series. Mide cruces acústicos. No observa
órdenes admitidas, acciones, falsos positivos por hora ni resultados de una
casa real. Aun sin bloqueos mantiene `opens_reserve=false` y
`production_authorized_by_report=false`.
