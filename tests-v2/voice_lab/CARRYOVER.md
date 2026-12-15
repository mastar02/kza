# Rearmado acústico de P12 entre entradas sintéticas

## Prerregistro del 15 de diciembre de 2026

Medir si una puerta de rearmado puede volver a reservar la sonda subordinada
sin pisar el episodio anterior. La hipótesis se puede refutar con trazas de
cuadros ya inferidos. Sigue pendiente la prueba con inferencia continua.
Este ensayo no emite recortes, permisos, textos ni acciones.

### Datos y comparación

- Usar exclusivamente `tune` y `guard` de la prueba
  [nativa](BRIDGE_PROOF.md) terminada sin alertas. Anclar cada `run.json`
  por SHA-256 externo. Revalidar las filas, las tres capturas y sus informes,
  el banco registrado y los cuadros de su caché H90 con la misma clave de
  inferencia salvo el manifiesto. La referencia por entrada es `verified_extra`,
  un recorte adicional aislado, aunque sea de un control. Comprobar también
  su cierre y cola con [la reconstrucción acústica](CAUSAL_COVER.md).
- En dos órdenes fijos, `tune` primero o `guard` primero, alternar estrictamente
  los dos bancos. Ordenar cada uno por SHA-256 de `carryover-v1/ORDEN/ID`
  en UTF-8. Ciclar el más corto hasta cubrir el más largo. Contar ocurrencias
  y dar los denominadores únicos. Los recorridos comparten muestras y no
  ofrecen observaciones estadísticamente independientes.
- Para cada orden conservar primero todas las trazas. Repetir con un objetivo
  de 0, 8, 23, 24 o 40 cuadros de pausa entre cuerpos. Conservar el cuerpo
  completo de cada entrada, desde `onset` hasta `end`, redondeado hacia afuera.
  Sólo se pueden quitar cuadros contiguos válidos de silencio desde los
  extremos. Preservar cruces, voz, fondo alto y ceros digitales. Distribuir
  el margen entre ambas piezas, el impar a la izquierda de la junta y
  compensar faltantes con el otro extremo. Conservar siempre el arranque
  inicial y el final de la sesión. Informar el objetivo y la separación
  efectiva. No rellenar pausas, empalmar PCM ni escribir ondas.

### Regla única, cuadro a cuadro

1. La puerta recibe sólo valores acústicos actuales, sin cortes de WAV,
   etiquetas, cierres, duración, datos de verificación ni sufijos. Empezar
   bloqueada. Armar después de **24 cuadros consecutivos** de 80 ms sin
   cruces, VAD menor que 0,35 y RMS mayor que cero y menor que 0,002. Exigir
   que ambos indicadores sean bajos durante la duración de la cola habitual.
   Un cero digital bloquea y reinicia el cómputo. Datos faltantes o inválidos
   invalidan el ensayo. Una pausa insuficiente nunca acredita silencio.
2. Un cruce primario de 0,40 o del banco de 0,55 tiene prioridad incluso
   simultáneamente y bloquea la sonda. Usar comparaciones nativas `f32`.
   Un cruce P12 de 0,90 consume la oportunidad aun sin VAD previo. Sólo
   reservar si la puerta estaba armada y hay evidencia VAD en los 24 cuadros
   anteriores. Mantener la espera original de 3 a 10 cuadros. No reintentar,
   reprogramar ni elevar puntuación dentro del episodio. Se requiere una
   nueva prueba de silencio para otra reserva.
3. Auditar después del recorrido. Sólo contrastar una reserva hecha en el
   primer cruce de una oportunidad nativa y con la misma espera, prefijo
   y cuerpo íntegros. Exigir 24 cuadros completos posteriores al cierre.
   Vetar dos cuadros de voz consecutivos, voz final, ceros digitales y
   competencia habitual hasta el último cuadro inclusive. Separar las colas
   que cruzan una junta. Un cruce habitual posterior durante otros 24 cuadros
   se registra como riesgo de competencia tardía, sin alterar el pasado.
   Esa ventana acotada no estima cuánto tardó la verificación.
4. Medir rearmados anteriores al cierre más 24 cuadros, reservas que pisan
   esa ventana, reintentos en la misma entrada, propuestas posteriores a la
   prioridad habitual en la misma entrada y reservas sin referencia nativa.
   Comparar con ventanas publicadas tanto habituales como adicionales. Si se
   pierde el cierre al recortar, marcar incertidumbre. Nunca inventar un
   cierre o traducir una reserva a una publicación. Informar pérdidas por
   motivo, esperas de rearmado y demoras acústicas, sin latencia de servicio.

### Criterio previo

Un rearmado prematuro, una reserva solapada o repetida o un intento tras una
prioridad habitual dentro de la misma entrada refutan la separación segura
por silencio solo. Una pérdida de oportunidad con márgenes completos refuta
la conservación del rendimiento aislado. Con márgenes reducidos medir el
coste de abstenerse, sin cambiar umbrales. Aun si no hay contraejemplos, se
requiere una prueba nativa con estados recurrentes continuos, épocas, colas,
retenciones, descartes, reproducción y tiempos de verificación reales.
Concatenar inferencias reiniciadas por WAV no conserva esos estados. Los
márgenes del generador y las ventanas de referencia pertenecen al montaje
o a la auditoría posterior. No están disponibles para decidir en vivo.

## Ejecución

Desde un checkout limpio y con los dos SHA-256 de `run.json` tomados de un
inventario confiable, ejecutar en un destino nuevo fuera de Git. `CUR`,
`H90` y `SUB` son los tres JSONL de captura y `CACHE` es el archivo de
inferencia H90, en cada caso del banco correspondiente. Se necesitan sus
`.cache.json` adyacentes y el `cases.jsonl` de cada prueba nativa. Se
comprueban los mismos archivos de ejecución que en la prueba nativa aunque
el commit de esta herramienta sea posterior.

```sh
python tests-v2/voice_lab/carryover.py "$OUT_NEW" \
  --tune "$TUNE" "$PROOF_TUNE/run.json" "$PROOF_TUNE_SHA" \
    "$CUR_TUNE" "$H90_TUNE" "$SUB_TUNE" "$CACHE_TUNE" \
  --guard "$GUARD" "$PROOF_GUARD/run.json" "$PROOF_GUARD_SHA" \
    "$CUR_GUARD" "$H90_GUARD" "$SUB_GUARD" "$CACHE_GUARD"
```

El código de salida 2 indica insumos inválidos o destino no disponible.
El código 0 indica que se terminó la medición. Consultar `counterexample`
en `run.json`, incluso con `state=complete`. `cases.jsonl` conserva las
observaciones de cada ocurrencia en cada recorrido, sin texto ni audio.
Para repetir las pruebas sintéticas pequeñas usar
`python -m pytest -q tests-v2/voice_lab/test_carryover*.py`.

## Lectura de los resultados

- `isolated` cuenta las referencias únicas por banco. Cada perfil identifica
  el banco inicial en `first` y el margen solicitado en `target`. El valor
  `null` conserva todos los márgenes. `gap_frames` mide la distancia entre
  cuerpos redondeados. Puede contener fondo activo y no garantiza silencio.
  `gap_mismatches` indica en cuántas juntas se obtuvo otro margen.
- `crossings` clasifica cuadros donde el cruce de P12 es visible en H90.
  Un banco mayor que la sonda puede ocultarla y tiene prioridad de todos
  modos. `reservations` cuenta propuestas, `unmatched_reservations` las que
  no coinciden con el primer cruce de un aporte nativo. `prior_to_ordinary`
  cuenta entradas en las que se reservó antes del primer cruce habitual.
- `requests` y `controls` tienen como base las ocurrencias de aportes
  nativos aislados. `reserved` exige reservar justo en el primer cruce.
  `trace_ready` exige además evidencia acústica íntegra. Se excluyen
  solapamientos en ambos sentidos, incluso cuando el nuevo recorte tiene
  una cola válida. `ready_across_join` distingue las colas reconstruidas
  con cuadros de la siguiente entrada. `lost` cuenta pérdidas una vez.
  `loss_flags` permite varios motivos por pérdida. `late_ordinary` y
  `partial_late_horizon` describen las oportunidades con evidencia íntegra
  y conservan la competencia posterior separada del veto.
- `checks` informa los contraejemplos. Para observar ventanas habituales
  se toma el primer cruce hasta el cierre publicado más 24 cuadros. Es
  una protección de referencia, sin inferir que el servicio estuvo ocupado.
  `early_extra` cuenta los rearmados tempranos frente a todas las ventanas
  adicionales de referencia. `early_reserved_extra` se limita a aquellas
  que se reservaron en el primer cruce. Con cierre recortado se marca
  `missing_closes` y sólo se contrasta el prefijo disponible.
- Los índices empiezan en cero y `stop` es exclusivo. Las esperas se miden
  en cuadros de 80 ms, por rango más próximo. `arm_wait_frames` va del
  bloqueo al primer armado posterior, incluido el arranque en frío. Omite
  bloqueos que no terminan. `through_tail_frames` mide del primer cruce al
  último cuadro de cola para oportunidades acústicamente íntegras. Los
  tiempos de verificación y la validez del permiso posterior quedan abiertos.

Una miniatura de regresión muestra el límite de la hipótesis. Si el detector
de fin de frase espera diez cuadros silenciosos antes de cerrar, al armar
tras 24 cuadros desde la última voz aún faltan diez observaciones de cola.
Otra prueba introduce una reserva dentro de la cola habitual anterior. La
evidencia a favor de un recorte aislado no resuelve ese solapamiento.
