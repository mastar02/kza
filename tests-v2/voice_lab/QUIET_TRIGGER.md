# QD10-A · Ocultar un cruce de primaria tras 26 cuadros de nivel bajo

Prerregistro del 16 de diciembre de 2026 sobre `86dc7dad`. Productor de
capturas del laboratorio, separado de la evaluación. Se usarán únicamente
las 612 ondas sintéticas de [QD7](QUIET_FOLLOW.md). No se modifica ningún
motor, controlador, servicio, permiso ni política de la casa.

## Contraste congelado

Comparar dos corridas directas de `synthetic_capture` con el mismo binario
Linux, modelos, cronología, Parakeet y biblioteca ONNX. La A usa el camino
habitual de primaria sola a 0,40, sin bandera de intervención. La B cambia
exclusivamente el puntaje que recibe la máquina de captura.

En cada WAV iniciar en cero la longitud de la racha. Inferir Silero y la
primaria nativos en todos los cuadros, incluso en el de disparo, sin
cambiar el historial ni insertar muestras. Como en
`quiet_onsets.py:236-249`, un cuadro de 1.280 muestras a 16 kHz es bajo
si su RMS es ≤ 0,004 y su VAD es < 0,20, incluidos los ceros. Comparar
en f32. El RMS de `dsp::frame_rms` acumula la energía en f64 y convierte
la raíz final a f32. Para PCM S16 dividido por 32.768 la suma de cuadrados
de un cuadro es exacta en f64. Un cuadro que no sea bajo corta la racha.

Desde el cuadro bajo consecutivo 26 **incluido**, devolver 0,0 al consumidor
si la primaria bruta es ≥ 0,40. Conservar el valor original en cualquier
otro caso, incluso para un puntaje subumbral en una racha larga. Contar
cada cuadro alto, sin confundirlo con un flanco. No cancelar capturas por
otro mecanismo, rearmar el detector, saltar inferencias, promover una
secundaria ni suponer que el consumidor aceptará el próximo cruce. Pueden
cambiar las decisiones posteriores de la máquina normal. Conservar
`trace`, `peak` y tiempos de inferencia originales en la captura. Las
trazas de probabilidad de A y B deben coincidir aun si cambian las entregas.

## Entradas y límites

El brazo B requiere exactamente las seis variables `NEXA_LAB_*` del ejemplo.
Exigir la característica `voice-lab` junto con `hardware`. Cualquier otra
bandera, valor de activación o uso del indicador en otra prueba sintética
es inválido. Quedan excluidas la caché de lectura o escritura, la elección
de otro modelo, el banco multirritmo, la sonda, las demoras, la cadencia
regulada, los informes paralelos y las demás intervenciones. A conserva
el comportamiento habitual en ausencia del indicador. Usar directorios
canónicos externos al repositorio y salidas nuevas.

SHA256 de los insumos fijados para B, según QD6 y QD7.

| Archivo | SHA256 |
| --- | --- |
| `waves/manifest.jsonl` | `74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f` |
| `wakeword/nexa.onnx` | `9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11` |
| `wakeword/melspectrogram.onnx` | `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f` |
| `wakeword/embedding_model.onnx` | `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f` |
| `vad/silero_vad.onnx` | `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3` |

Conservar el lector y los controles WAV de QD7. Exigir un reinicio inicial
de VAD y detector por onda, un par ordenado de inferencias con las mismas
muestras por cuadro, valores finitos dentro de rango y cobertura completa.
Un salto, reinicio intermedio o dato inválido invalida la corrida. No
reinterpretarlo como un cuadro bajo. El lanzador comprueba y sella
también los activos de A, el binario, ORT y el verificador.

## Salida y reproducción

B publica un informe adicional al completar los 612 casos, sin reemplazar
otros archivos. Si la captura es `capture.jsonl`, el nombre exacto es
`capture.jsonl.qd10.jsonl`. Cada línea contiene sólo estos campos.

- `schema` vale `nexa-synthetic-quiet-trigger-v1`. `index` va de 0 a 611
  en orden de manifiesto. `id` y `sha256` coinciden con la onda.
- `frames` cuenta cuadros. `low26` cuenta cuadros con racha ≥ 26,
  incluso si su puntaje es bajo. `raw` cuenta cuadros de primaria ≥ 0,40.
- `masked` cuenta cruces ocultos y `valid` cruces que llegan al consumidor.
  Exigir `raw = masked + valid` y `masked ≤ low26 ≤ frames`. No guardar
  texto, muestras ni nuevas trazas en este informe.

Bash desde Linux con `L` externo, `D` un directorio nuevo por brazo que
contiene `waves/` validado por QD7, y `arm` igual a `a` o `b`.

```bash
set -euo pipefail
umask 077
(
  for k in "${!NEXA_LAB_@}"; do unset "$k"; done
  export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
  export NEXA_LAB_BANK="$D/waves" NEXA_LAB_MODELS="$L/assets/models"
  export NEXA_LAB_CAPTURE="$D/capture.jsonl"
  export NEXA_LAB_PRIMARY_ONLY=1 NEXA_LAB_THRESHOLD=0.40
  case "$arm" in
    a) ;;
    b) export NEXA_LAB_QUIET_TRIGGER=qd10 ;;
    *) exit 2 ;;
  esac
  cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
    --test voice_lab -- --ignored --exact synthetic_capture
)
```

Repetir `synthetic_activity` por separado como en QD7, siempre sin el
indicador. Rechazar archivos incompletos, huellas distintas o discrepancias
de los contadores frente a la actividad y las trazas originales. Las
612 ondas comparten fuentes en 204 celdas. Este ensayo no estima una tasa
doméstica de éxito ni prueba seguridad de acciones. Las reglas de evaluación
de recortes, transcripción e intención se registran por separado.
