# PC4-A · Tramos observados en la suscripción ambiental sintética

Protocolo previo del 16 de diciembre de 2026 sobre `cc56aac2`.
Interesa localizar exactamente qué PCM entrega la vía ambiental al
suscribirse en el laboratorio. Separar esta nueva adquisición de las
publicaciones ordinarias de [PC3](PROBE_LINKS.md). Nunca sustituir las
ausencias por recortes de referencia. Es una simulación sin permisos de
uso doméstico, salidas de voz, acciones ni acceso a conversaciones.

## Entradas y reloj

Usar únicamente las 360 ondas de [flow-pairs](FLOW_PAIRS.md) en orden
de manifiesto y la [caché](INFERENCE_CACHE.md) completa. Se fijan las siguientes huellas SHA-256.

| Insumo | SHA-256 |
| --- | --- |
| `manifest.jsonl` | `5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb` |
| `scores.json` de PC3 | `5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c` |
| `scores.json` nuevo de PC4-A | `8d3c6d722fb28a0cbff61ab7c48af5078a4dff10f26a8e16cc813a24dc4d89bb` |
| `zones.jsonl` para el análisis posterior | `c1293dcf5475c0d15cd4d586874ca9485a8a7d3fae0ae2b96c3fed1000b23d53` |

Cada proceso valida las 360 ondas y consume sus cursores de VAD y wake
sellados en lectura. Política `current`, primaria 0,40 y banco multivelocidad,
sin P12 activo, RA1, demoras, saturación inyectada ni asentamiento extra.
En cada onda del lote, crear sala y servicio en memoria nuevos, suscripción
`include_ambient=true` antes de iniciar `RoomPipeline` y reloj de fuente real
con primer plazo a 80 ms. El verificador convencional Parakeet corre sólo
localmente cuando corresponde. Los tramos ambientales no pasan por él.
Conservar en la evidencia externa Git, huellas del ejecutable, de Parakeet
y de los dos archivos de salida. La caché valida ONNX Runtime, VAD,
detectores y adaptadores, y sólo declara Parakeet activo.

Un lote `i/n` observa los índices `j` con `(j * n) // 360 == i`, numerados
desde cero, `1 ≤ n ≤ 360`. Por defecto `0/1`. Las demás ondas sólo validan
la identidad y secuencia de las entradas en caché, sin instanciar una
sala ni avanzar un reloj. Unir los `n` lotes completos con igual revisión,
insumos, política y tamaño de partición. Exigir cada índice de lote una
sola vez y exactamente una observación de cada onda. No comparar tiempos
de pared entre distribuciones como si fueran latencias del servicio.

## Corrección de compatibilidad del 16 de diciembre

El intento de usar la caché de PC3 falló en la clave de inferencia antes
de la primera onda. No se sustituyeron las huellas en la caché. Con
`7202b03c` se repitió la inferencia sobre el mismo banco, con el mismo
motor y los mismos modelos. El primer contraste no admitía el cambio en
el tercer adaptador. En `9b87b778..7202b03c` cambian `hw/onnx/mod.rs`,
`hw/onnx/wake.rs` y `wake_bank.rs`, este último para delegar la observación
privada en la primaria. Se exigen las seis huellas de código exactas en
el [análisis complementario](AMBIENT_CONTRAST.md).

Las 69.284 tramas de las 360 ondas conservaron muestras, VAD, detector
principal, banco y sonda bit a bit. Los tiempos de inferencia cambiaron
en todas. Sumaron 342.531,815 ms en PC3 y 357.316,230 ms en la nueva
adquisición. Verificar por separado el tiempo de cada banco. Esta
comprobación no acredita un comportamiento idéntico del servicio
completo. PC4-A comprueba la huella de los mismos bytes ya decodificados
por el lector y solo acepta el segundo archivo para las doce tandas.

## Ejecución en Linux

Entorno privado de laboratorio fuera de Git, sin otras variables
`NEXA_LAB_*`. Conservar el entorno ONNX de PC3. `D` es una carpeta
externa nueva con modo 0700 y `L` la raíz absoluta de los insumos.
Ejemplo para uno de doce lotes. Repetir con `i` de 0 a 11.

```sh
set -eu
umask 077
i=0
export NEXA_LAB_BANK="$L/rc27pairs1"
export NEXA_LAB_MODELS="$L/assets/models"
export NEXA_LAB_CACHE_READ="$L/rc44pc4cache1/scores.json"
export ORT_DYLIB_PATH="$lib"
export NEXA_LAB_CAPTURE="$D/$(printf '%02d' "$i").jsonl"
export NEXA_LAB_AMBIENT_BATCH="$i/12"
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test voice_lab -- --ignored --exact ambient::synthetic_ambient --nocapture
sha256sum "$NEXA_LAB_CAPTURE" "$NEXA_LAB_CAPTURE.cache.json"
```

Los 130–334 cuadros por onda requieren 10,4–26,72 s más preparación y
drenaje. Cada proceso carga sus propios modelos. No asumir que la caché
elimina ese coste o el de las verificaciones. Conservar todos los atrasos
y contrastar también el orden y los intervalos ordinarios con PC3.

## Contrato cerrado de salida

JSONL con 360 líneas y salto final. `<salida>.cache.json` usa sin extensiones
`Cache::finish` en modo `read`, `requested` igual a `stored` salvo `probe=null`
en lo solicitado. Verificar `cache_sha256`, `capture_sha256`, claves,
`cases=360`, `frames` de toda la serie y `policy` de `current`. El reloj de
las observaciones figura abajo. No hay `source_clock`, `follow_report` ni
`probe_rearm_report` en el informe general. Las sumas de tiempos y tramas
incluyen los cursores de entrada comprobados fuera del lote.

- Cada fila contiene `schema="nexa-synthetic-ambient-v1"`, `index`, `batch`,
  `batches`, `id` sintético, `sha256` del WAV, `frames` y `observation`.
  Enteros naturales para índices y recuentos. Exigir `observation=null`
  exclusivamente fuera del lote.
- Una observación contiene `period_us=80000`, `late_us` con un entero por
  trama respecto de los plazos absolutos, `wall_us` del ensayo de sala,
  `detected`, `selected`, `dropped`, `no_speech`, `incomplete`, `guard`
  del monitor habitual al cierre y `clips`. La lista vacía significa
  cero entregas observadas. Ningún contador global identifica una frase.
- Cada elemento de `clips` contiene `ordinal` en la suscripción desde cero,
  `kind` (1 comando, 2 ambiente, 3 seguimiento, 4 recuperado, 5 despertar
  secundario), `has_parent` booleano y `parent` ordinal del comando previo
  si se observó o `null`. `after_snapshot` es verdadero sólo al leer una
  publicación durante el drenaje final tras detener la sala. No inferir
  orden causal entre buses por la mezcla del suscriptor.
- También contiene `start`, `end`, `samples`, `pcm_sha256` y `clipped_samples`.
  Exigir una coincidencia única en el WAV en límites de 1.280 muestras
  mono, 16 kHz, `[start,end)`, `samples=end-start>0` y SHA-256 de
  los bytes exactos f32le (`S16/32768`). Contar muestras con `abs(S16)≥32441`.
  La proximidad al límite no prueba saturación.
- Completan el objeto `continues_segment`, `leading_speech_cut`,
  `ambiguous_source` y `uncontested_wake` booleanos del mensaje. Exigir
  `interrupted=null` y `capped=null` porque el mensaje no ofrece esas
  evidencias. No reinterpretar `continues_segment` como permiso o interrupción.

El productor no sella una captura con pérdida de la suscripción, error
de mapeo, identidad dudosa, recuperación inesperada o reloj incompleto.
Un cierre puede cancelar una grabación aún abierta. Sólo cuentan las
publicaciones recibidas, sin silencio extra al final. Registrar aparte
las tardías y los cortes y contactos con ambas zonas. Mantener las
refutaciones y controles aunque no haya una sola llegada ambiental.
Nunca persistir audio, texto, UUID o marcas de hora absoluta.
