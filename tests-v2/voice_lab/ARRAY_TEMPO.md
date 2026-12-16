# PR5-A · Trayectorias nativas de tempo en cuatro salas

Protocolo propuesto sobre `21a875a5a5a08bbb445bef46395fccf1cbd65b4c`,
antes de ejecutar los modelos. Alcance exclusivo de laboratorio sintético.
Sin datos domésticos, servicios de casa, ASR, decisiones ni acciones.

## Pregunta

¿Cuántas mezclas presentan cruces primarios, cruces adicionales exclusivos,
ambos o ninguno en el reloj fuente? En particular, ¿cuántas veces coinciden
en un mismo escenario varias salas con cruce adicional y ninguna primaria?
PR2 y PR3 usan puntajes programados. El ensayo anterior de P12 convierte
un cruce hipotético en puntaje primario y no mide estas trayectorias.

## Plan cerrado

Se usa exclusivamente el `tune` de `rebind_reads.BANKS` con sus 348 WAV
verificados. Por cada una de sus tres voces se toman los perfiles `near`
de índices 0–18 y 53–57, sin consultar resultados. Son los 17 pedidos,
las dos primeras órdenes sin nombre, las tres menciones de Nexa en medio
de una conversación y dos negados. Las otras particiones quedan fuera.
A las 72 ondas se aplican `clear`, `gain`, `tie` y `quiet` de `array_lab.py`,
con la misma función de mezcla de `tests/array_lab.rs` y semilla por ID.
Se obtienen 288 escenarios y 1152 canales. Se conserva el orden por rol
de origen, con rotación cero para comprobar el consumo. El orden del
plan depende de ID y perfil. Los cuatro roles comparten índices de cuadro,
incluidos los retardos sintéticos existentes. Las marcas de cruce y los
scores programados de otros ensayos no alimentan el detector.

Silero opera sobre el original. Tres instancias independientes de
`OpenWakeWord` con los mismos pesos alimentan el `WakeBank` de producto.
La primaria recibe el original a 16 kHz. Las vistas 11/10 y 12/10 reciben
la interpolación causal real. Se reinician VAD, tres modelos y remuestreo
entre mezclas distintas. La clave de reutilización es SHA-256 del PCM
completo f32le, sin etiquetas de sala o de éxito.

Se guardan bits f32 de la VAD, primaria, ambas vistas completas por cursor
y el máximo adicional real por cuadro fuente. El cuadro fuente `n`
produce los índices `[floor(n*r/10), floor((n+1)*r/10))` en la vista de
razón `r/10`, incluso si son dos. No se rellena una fracción final.
Se comprueba ese máximo frente a sus dos vistas. Cada entrada de modelo
queda ligada a la secuencia de SHA-256 de sus cuadros completos de 1280
muestras f32le, mediante SHA-256 de los hexadecimales ASCII concatenados.
No se escriben muestras de audio.

## Control de consumo y límites de interpretación

Se reproduce el material guardado sobre las mismas cuatro `RoomPipeline`,
con el mismo PCM, `WakeBank`, barreras por cuadro y drenaje final de
`array_lab/measured.rs`. Los modelos se sustituyen por cursores de las
lecturas ya calculadas. Se exigen las mismas llamadas y huellas de señal
y scores por vista, incluidos los consumos del último cuadro. Cualquier
divergencia, hueco, reinicio, valor no finito, pérdida de una vista,
marca ajena, cambio de fuente de inferencia o insumo inválido anula la
corrida. El reloj de entrega es acelerado, con límite de 1,5 s por escena.
No se duermen 80 ms por cuadro.

El verificador de laboratorio devuelve **siempre texto vacío**. La
reproducción termina tras demostrar el consumo de las entradas. No se
espera ninguna autorización de publicación. La simulación no comprueba
Parakeet ni califica la elección de sala. Un cruce de score se mide antes
de las condiciones de VAD, apertura, competencia y veto de producción.
El puntaje primario solo se contrasta con 0,40 f32. El adicional tiene
límite 0,55 f32 y jamás reemplaza a la primaria, aun cuando coincidan.
El primer cuadro alto o un paso de bajo a alto inicia un cruce. Un canal
con ambos incluye cualquiera de los dos órdenes y también la simultaneidad.
La ausencia de cruces se conserva, sin imputar un éxito. Se presentan
conteos completos por perfil, pedidos y controles. Las mezclas y los roles
son correlacionados. No representan frecuencias, permisos o latencias reales.

## Hacia PR5-B

La etapa posterior puede reutilizar la misma clave PCM y los mismos
cursores en los brazos de primaria, tempo en escritorio y tempo en cuatro
salas. Debe rotar la correspondencia física y contrastar ambos órdenes de
llegada sin volver a calcular scores. Hay que distinguir un verificador
controlado de una lectura independiente de Parakeet, conservar todas las
ausencias y esperar la resolución completa antes de medir vetos, entregas
o duplicados. Cambiar el árbitro no habilita a cambiar mezclas o inferencia.
Ninguna métrica de esta etapa abre una ruta de control doméstico.

## Reproducción después del prerregistro

El protocolo se fijó en `1eb6c4ea`. Desde el checkout limpio en Linux como
`yo`, usar una salida nueva directamente bajo la raíz privada de laboratorio.
Se necesitan `tune/manifest.jsonl`, los WAV de esa grilla,
`assets/models/wakeword/{nexa,melspectrogram,embedding_model}.onnx`,
`assets/models/vad/silero_vad.onnx` y `assets/lib/libonnxruntime.so`.
El lanzador coteja las huellas del banco, de los modelos y de ORT con
`array_onnx.verify`, `array_validation_plan` y `rebind_reads`.

```sh
umask 077
L=/home/yo/.local/state/nexa-reliability-20261215
OUT="$L/rc40pr5a1"
SEAL=$(nice -n 10 python -B tests-v2/voice_lab/array_tempo.py "$L" "$OUT") || exit 1
printf '%s\n' "$SEAL"
python -B tests-v2/voice_lab/array_tempo.py "$L" "$OUT" --verify "$SEAL"
nice -n 10 python -B tests-v2/voice_lab/array_tempo.py "$L" "$OUT" --replay "$SEAL"
```

La creación invoca `measured::tempo::run::synthetic_array_tempo` en
`--test array_lab --features hardware,voice-lab`. Primero ejecuta los
adaptadores CPU sobre cada mezcla distinta. Luego relee los archivos y
comprueba una vez las 288 escenas de cuatro salas en memoria. Se habilita
tempo en las cuatro para comprobar ambos cursores incluso donde después
solo se habilitará la primaria. No se esperan las verificaciones de texto.
Se exige salida cero de Cargo y prueba positiva de consumo. El sello
externo es el SHA-256 de `run.json` y debe conservarse por separado.

- `--verify` comprueba el sello, el inventario cerrado, las fuentes, los
  insumos y la reconstrucción del informe en Python. No arranca Cargo.
- `--replay` agrega el consumo en Rust con `--features voice-lab`, sin
  inferencia. Se recalculan las mezclas, los bloques interpolados y sus
  huellas. La prueba de consumo debe ser idéntica byte a byte. Solo usa
  un directorio temporal propio para esa prueba y deja intacta la corrida.
- `plan.json` registra las muestras y perfiles. `links.jsonl` liga el índice
  del ensayo con cuatro SHA de PCM por rol. `trace.jsonl` registra una fila
  por SHA en orden de primera aparición, con campos `pcm_sha256`, `vad`,
  `primary`, `tempo11`, `tempo12` y `extra`. Cada una de las tres cabezas
  contiene `frames_sha256` y `scores`. `proof.json` certifica los conteos de
  consumo y las huellas del plan, de los enlaces y de las trayectorias.
  El informe no contiene el texto de las frases ni copias del audio.
- `array_tempo.load_verified(root, out, seal)` devuelve el plan, los tiempos
  y conteos por clave PCM, los enlaces ordenados y el informe. Los índices
  de `primary` y `extra` están en cuadros fuente. Los de `tempo11` y
  `tempo12` siguen el reloj de cada vista. Los grupos `scene_both` incluyen
  cruces en distintas salas. `channel_both` exige ambas vías en un canal.
  `multi_tempo_no_primary` cuenta escenarios con al menos dos salas con
  cruce de tempo y ninguna primaria, sin exigir simultaneidad.
- Para PR5-B se pueden añadir consumidores en
  `tests/array_lab/measured/tempo/run/pipeline.rs`. Al leer una revisión
  distinta se conserva `source.git` del productor y se cotejan los mismos
  archivos de inferencia y análisis. El ensayo de selección debe sellar
  su propio código, árbitro, versión y configuración. Reutilizar
  `Matrix::channels`, `Motion::bind`, `Motion::playback` y `Audit::verify`
  en los canales con tempo. Donde solo corresponde primaria se conserva
  el `TimedWake` con la trayectoria medida y sin vistas adicionales.
  Revalidar en todos los casos la unión exacta entre enlaces, PCM y filas.
