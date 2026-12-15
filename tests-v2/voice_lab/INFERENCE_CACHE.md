# Barridos sintéticos de captura

`synthetic_capture` admite una caché opcional sólo en la prueba de Linux con
`hardware,voice-lab`. Sirve para variar umbrales, elegir un subconjunto de
detectores y comparar políticas de fin de frase sobre el mismo PCM. Está
limitada a las huellas registradas de `tune`, `guard` y `holdout`. El modo
habitual de `experiment.py` sigue ejecutando las inferencias nativas.

## Ejemplo

Partir de un entorno limpio sin otras variables `NEXA_LAB_*`. Usar rutas
absolutas fuera de Git. `$L` contiene los bancos y modelos del laboratorio,
`$lib` apunta a la biblioteca de ONNX Runtime y `$D` es una carpeta privada
nueva fuera de los bancos y modelos. Todas las salidas deben ser nuevas.

```sh
umask 077
export ORT_DYLIB_PATH="$lib"
export NEXA_LAB_BANK="$L/tune"
export NEXA_LAB_MODELS="$L/assets/models"
export NEXA_LAB_THRESHOLD=0.40
export NEXA_LAB_PROBE="$NEXA_LAB_MODELS/wakeword/probe-12.onnx"
export NEXA_LAB_PROBE_MIN=0.90
unset NEXA_LAB_CACHE_READ NEXA_LAB_CACHE_WRITE NEXA_LAB_PRIMARY_ONLY
unset NEXA_LAB_WAKE NEXA_LAB_SETTLE_MS NEXA_LAB_PROBE_DELAY_MS

run_synthetic_capture() {
  cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
    --test voice_lab -- --ignored --exact synthetic_capture
}

export NEXA_LAB_CACHE_WRITE="$D/inference.json"
export NEXA_LAB_CAPTURE="$D/native.jsonl"
run_synthetic_capture

unset NEXA_LAB_CACHE_WRITE
export NEXA_LAB_CACHE_READ="$D/inference.json"
export NEXA_LAB_CAPTURE="$D/replay.jsonl"
run_synthetic_capture
```

La escritura y la lectura son excluyentes. Para comparar un cambio de
umbral usar otra salida, conservando la misma lectura de caché. Se admite
`NEXA_LAB_SETTLE_MS` de 0, 720, 800 u 880. Con
`NEXA_LAB_PRIMARY_ONLY=1` se omite el banco multivelocidad. Al quitar
**ambas** variables de la sonda se omite P12. Cada motor solicitado debe
haber sido grabado. `NEXA_LAB_WAKE` permite una cabeza principal alternativa
siempre que su huella y sus dos modelos auxiliares coincidan entre pasadas.

Con banco multivelocidad y sonda se puede cambiar únicamente el instante en
que se ofrece la puntuación de la sonda. `NEXA_LAB_PROBE_DELAY_MS` admite
0, 480, 640 y 800. El primer valor conserva las decisiones originales. En
ajuste P12 se anticipaba al banco previo entre cuatro y trece bloques de
80 ms. El ensayo compara tres desplazamientos alrededor de su mediana.
Cada WAV empieza sin historia. Un reinicio o la ausencia de puntuación
descartan los valores previos. El detector habitual, el banco multivelocidad
y VAD reciben las muestras actuales. La política se anota en el informe de
caché. No usar este retardo en vivo. Una puntuación desplazada no informa
si cambiaron los permisos, las salas o la reproducción entre los bloques.

## Validación y límites

La caché guarda huellas y los bits exactos de las probabilidades por trama
de 1280 muestras. Separa Silero, la cabeza principal, el máximo del banco
multivelocidad y P12 antes del umbral. Se comprueban manifiesto, orden e
identidad de WAV, PCM en float32 little-endian, cada trama, pesos,
adaptadores y biblioteca de ejecución. La suma de integridad detecta daños
accidentales. Usar sólo archivos propios en la carpeta privada.

Se exige un único reinicio VAD y luego wake por onda, y una llamada VAD y
wake por cada trama en orden, verificando las muestras exactas en ambas.
La captura sólo se escribe completa. Un fallo puede dejar el archivo de
salida vacío. Usar otra ruta tras corregir el problema. El control de estado,
los cortes y la publicación siguen a cargo de `RoomPipeline`. Parakeet se
ejecuta sobre los clips que resulten, siempre que lo pida el flujo normal.

Cada salida tiene un informe adicional `<NEXA_LAB_CAPTURE>.cache.json`.
`trace[][2]` y `max_wake_ms` conservan el tiempo nativo del conjunto
**grabado**, incluso si sólo se reproduce una parte. En lectura son
históricos. `replay_lookup_sum_ms` mide la consulta de VAD y wake con sus
verificaciones de trama. `pipeline_wall_sum_ms` incluye las esperas de
publicación y del verificador y excluye la carga de pesos, WAV y caché.
Ninguno mide la latencia en vivo de una política nueva.

Las probabilidades se reproducen exactamente. El reloj del árbitro, la
competencia con publicaciones y el verificador siguen activos. Comparar los
dos resultados con política idéntica antes de hacer un barrido. Si hay
diferencias, repetir en modo nativo para evaluar la política. Desde la raíz
del checkout se pueden comparar las huellas sin las duraciones variables.

```sh
PYTHONPATH=tests-v2/voice_lab python - "$D" <<'PY'
from pathlib import Path
import sys
from measure import capture_keys
from recognize import indexed
root = Path(sys.argv[1])
a, b = [indexed(root / name) for name in ("native.jsonl", "replay.jsonl")]
assert len(a) == len(b) == 348 and a.keys() == b.keys()
assert capture_keys(a) == capture_keys(b)
PY

cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test voice_lab inference_cache::tests
```

## Ensayo de P12 subordinado en el simulador

Sólo `synthetic_capture` con `hardware,voice-lab` admite
`NEXA_LAB_PROBE_SUBORDINATE=1`. Para desactivarlo quitar la variable.
Cualquier otro valor, incluso `0` o una cadena vacía, invalida la corrida.
Se exige banco habitual, cabeza primaria de referencia, P12 con los mismos
modelos auxiliares, umbrales 0,40 y 0,90, demora y asentamiento en cero, y
una sola operación de caché sobre `tune`, `guard` o `holdout`.

Con el entorno y la función `run_synthetic_capture` del ejemplo inicial,
`CACHE_H90` es el archivo de inferencia H90 completo del banco seleccionado.
Usar destinos nuevos en `D`. Cada operación corre en un subproceso de shell
para aislar la variable experimental.

```sh
(
  export NEXA_LAB_PROBE_SUBORDINATE=1
  export NEXA_LAB_PROBE_MIN=0.90 NEXA_LAB_THRESHOLD=0.40
  unset NEXA_LAB_PRIMARY_ONLY NEXA_LAB_WAKE
  unset NEXA_LAB_PROBE_DELAY_MS NEXA_LAB_SETTLE_MS
  unset NEXA_LAB_CACHE_WRITE
  export NEXA_LAB_CACHE_READ="$CACHE_H90"
  export NEXA_LAB_CAPTURE="$D/subordinada-replay.jsonl"
  run_synthetic_capture
)
(
  export NEXA_LAB_PROBE_SUBORDINATE=1
  export NEXA_LAB_PROBE_MIN=0.90 NEXA_LAB_THRESHOLD=0.40
  unset NEXA_LAB_PRIMARY_ONLY NEXA_LAB_WAKE
  unset NEXA_LAB_PROBE_DELAY_MS NEXA_LAB_SETTLE_MS
  unset NEXA_LAB_CACHE_READ
  export NEXA_LAB_CACHE_WRITE="$D/subordinada-inferencia.json"
  export NEXA_LAB_CAPTURE="$D/subordinada-nativa.jsonl"
  run_synthetic_capture
)
```

Verificar `policy.probe_subordinate == true` en cada `.cache.json` antes de
comparar. El campo se omite en todas las políticas existentes. Conservar el
informe junto a la captura. La traza sigue teniendo tres columnas. La primera
es la primaria, la segunda contiene exclusivamente el máximo del banco de
velocidades y la tercera conserva el tiempo de inferencia del conjunto
grabado. Sobre la misma caché H90 debe coincidir cuadro por cuadro con una
lectura habitual que omita ambas variables de la sonda y la de subordinación.

La puntuación cruda de P12 llega a `lab_probe_score`, incluso bajo 0,90.
El selector del simulador decide si puede usarla. Se limpia al reiniciar,
antes de la siguiente inferencia y al cambiar de WAV. Este ensayo no ofrece
una ruta de control doméstico ni mide latencia real de la instalación.
