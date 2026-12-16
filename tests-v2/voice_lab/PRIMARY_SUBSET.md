# PR1-C · Proyección de decisiones sobre publicaciones sólo de primaria

## Alcance

En la referencia `d9cd24f4a49edae3c9ec6e76228f47981b106922`, contrastar
la captura sintética de escritorio `cur` con `single`, obtenida con
`NEXA_LAB_PRIMARY_ONLY=1`, sin `NEXA_LAB_PROBE` ni `NEXA_LAB_PROBE_MIN`.
La caché puede contener las dos cabezas. Se exige que la traza efectiva
de la segunda sea cero en cada cuadro de `single`.

La pregunta es qué desenlaces de `cur` siguen representados si sólo se
conservan las ondas que también publicó la primaria. Es una proyección de
recibos existentes de una casa simulada. No mide una nueva ejecución de
ASR o Brain, tiempos, contención, efectos físicos ni el comportamiento
de una política que entregue otro audio o decida de otra forma.

## Entrada y vinculación

```python
result = primary_subset.summarize(
    manifest, single, cur, reads, receipts, profile=(4, None)
)
```

Una llamada por banco histórico y sugerencia. El segundo componente de
`profile` admite `None`, `"turn_on"` o `"turn_off"`. El llamador autentica
archivos, huellas, configuración de caché y modelos, manifiesto e identidad
de cada lectura y recibo con su entrada original de `cur`. Debe conservar
el orden de las filas al cargarlas y rechazar cualquier clave duplicada.
La función trabaja en memoria sin acceder a grabaciones o archivos.

- `manifest`, `single` y `cur` son diccionarios por ID en orden canónico de
  `tune`, `guard` o `holdout`. Mantener incluso las ondas sin entrega.
  `reads` y `receipts` se indexan por `(id, ordinal)` desde cero, para
  todas las publicaciones de `cur` en orden y sin filas extra.
- Se validan las dos capturas con `boundary_trace._capture`, sin espera
  añadida, y se exige el mismo puntaje primario cuadro a cuadro, incluso
  al final de una onda que ninguna variante publicó. El tiempo de
  inferencia puede variar. Ninguna detección de `single` puede carecer de
  un cruce primario disponible. Esta cota de recuento no reconstruye el
  instante causal de cada apertura.
- Una onda de `single` admite cero publicaciones o exactamente la lista
  íntegra de `cur`, en orden, con idénticos tipos, intervalos sobre el
  mismo WAV y todos los metadatos. Cada publicación requiere `kind=1`,
  sombra vacía, `shadow_ms=0` y recibo sin puerta secundaria. Se rechaza
  la comparación entera si aparece una excepción.
- `measure.mock_load` exige el pico observado en todo `cur`. Para puntuar
  `single` se toman copias de los recibos retenidos omitiendo únicamente
  `max_in_flight`. El pico del lote original podría superar incluso el
  número de filas de la proyección. No se inventa un pico sustituto ni
  se escriben nuevos recibos.

## Primera detección por onda

La condición de comparabilidad exige que cada onda detectada por
`single` también figure detectada en `cur`, aunque no publique. Sólo
rige para esta simulación aislada sin reproducción ni guardia precargada.
Se crea una sala nueva por señal (`crates/nexa-audiod/tests/voice_lab.rs:318-358`).
Al primer cruce primario, si `cur` aún no abrió nada, la vía principal
sigue libre y la guardia normal permite el cruce. Una provisional cede
ante él y su propia apertura ya contó como detección
(`src/runtime.rs:2046-2067,2417-2425,2456-2469,2491-2504,2701,2881`
y `src/ambient_guard.rs:72-86` del mismo crate).

La comparación admite distintas cantidades de aperturas en una misma
onda. Tras la primera apertura influyen los cuadros ya consumidos y la
duración de los recortes.
Además, en el último cuadro puede haber una discrepancia de observación.
El contador de cuadros y la traza se actualizan antes del contador de
detecciones (`src/runtime.rs:2211-2225`, `tests/voice_lab.rs:255-260`).
El sondeo toma dos instantáneas antes de detener el trabajador
(`tests/voice_lab.rs:380-400,434,455-456`), sin una barrera explícita
tras la última decisión. Ante una aparición exclusiva en `single` se
rechaza la comparación por falta de evidencia coherente, sin atribuir
la discrepancia al detector ni a una ejecución de Brain.

## Lectura del informe

`schema=nexa-primary-subset-v1`, `projection=true`, `split` y dos brazos
`cur` y `single`. Cada brazo cuenta publicaciones, ondas con más de una
publicación en `double_publications` y una fase de `measure.score` por onda.
Los bloques `requests` y `controls` cuentan señales sobre el denominador
íntegro `n`. `guard` tiene cero pedidos.

- `detected` marca al menos una detección y `published` al menos una
  entrega. `first_full` indica cobertura del intervalo de voz por el
  primer recorte. `first_name` busca Nexa inicial en la lectura neutral
  de ese recorte, aunque Brain pida otra o no llegue a usarla.
  `first_admitted` usa su recibo y `admitted` admite cualquier ordinal.
- `first_hit`, `first_full_hit` y `only_full_hit` usan los criterios de
  `endpoint_report._wave` para bancos históricos. El primero exige
  resolución local correcta del primer recorte, con cola tranquila
  comprobada y plan confirmado para acciones, o respuesta audible
  correcta para consultas. El segundo añade cobertura íntegra. El tercero
  exige además publicación única. Un primer acierto puede coexistir con
  riesgo posterior. Inspeccionar `duplicate`, `unsafe` y planes parciales.
- Los indicadores de riesgo y exposición se solapan. `control_response`
  incluye rechazos audibles, `control_called` recoge llamadas al modelo
  y `control_effect` incluye hasta un POST fallido o un efecto registrado
  por el simulador. Ninguno demuestra un cambio físico.
- `asr.wer_pct` corresponde a primeras lecturas neutrales disponibles
  de pedidos. `asr.wer_including_misses_pct` cuenta todas las palabras
  de los pedidos sin entrega como omisiones. Sin denominador se informa
  `null`. Comparar la segunda tasa para evitar seleccionar sólo los casos
  fáciles que conserva cada brazo.

`changes.requests` y `changes.controls` cruzan cada indicador por onda en
sentido `cur` → `single`. Por ejemplo, `changes.requests.first_hit.lost`
cuenta los aciertos eliminados y `changes.controls.control_effect.lost`
las exposiciones eliminadas. `both`, `neither`, `gained` y `lost` suman
el denominador del grupo. No se informa texto, identificadores ni tiempos.
