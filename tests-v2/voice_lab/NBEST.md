# Cinco hipótesis de Whisper Turbo en recortes nativos

Este diagnóstico pregunta con qué frecuencia el nombre inicial y la frase
esperada aparecen entre las cinco hipótesis de una misma búsqueda. La
referencia sintética se consulta para puntuar después de transcribir. Ningún
texto alternativo se elige para responder, autorizar o ejecutar acciones.

## Ejecución local

Usá un checkout limpio, el entorno Python del worker y una corrida
`native` v2 de `experiment.py` con Turbo FP16 en GPU 0, haz de 5, sin
vocabulario ni VAD. Conservá la carpeta de referencia completa. `NATIVE_SHA`
es el SHA-256 de su `run.json` registrado al congelarla. `LAB`, `ASSETS`,
`NATIVE` y la carpeta madre de la salida deben estar fuera de Git.

```sh
umask 077
CUDA_VISIBLE_DEVICES=0 python tests-v2/voice_lab/nbest.py \
  "$LAB/tune" "$ASSETS" "$LAB/nbest-tune" \
  --native "$NATIVE/run.json" "$NATIVE_SHA"
```

Ejecutá por separado `tune`, `guard` y `holdout` con sus respectivas
referencias y carpetas nuevas. Solo se admiten esos nombres de banco. Si
usás los resultados para diseñar un selector futuro, ajustá sus parámetros
en `tune` y congelalos antes de mirar los otros conjuntos.

Se requieren el modelo local `$ASSETS/models/whisper-v3-turbo`,
faster-whisper 1.2.1 y CTranslate2 4.9.1. Las versiones de NumPy, SoundFile y
psutil deben coincidir con las registradas por la referencia. El proceso
usa los hilos de CPU de esa corrida y carga los pesos solo si hay recortes.
No descarga archivos ni invoca servicios, el detector o el simulador.

## Evidencia y lectura

El código verifica la grilla y las huellas del manifiesto, las ondas y los
artefactos de la corrida con `frozen_reference`. `verify_crops` contrasta el
PCM float32 de SoundFile con una reconstrucción independiente desde PCM16.
También comprueba las huellas del modelo, del adaptador y del worker. Usa
todos los recortes publicados en su orden, incluidos controles y duplicados.
La comparación siempre toma la primera lectura sin relleno. La relectura con
320 ms queda fuera.

`transcribe_blocking` sigue generando el texto final con temperatura cero,
idioma español y sin prompt, hotwords ni contexto anterior. Una envoltura
local de `model.generate` pide `num_hypotheses=5` y verifica `return_scores`.
Devuelve al worker el mismo resultado sin reordenar secuencias. Cada ventana
guarda sus cinco textos decodificados antes de los filtros de silencio y de
segmentación, incluso si se repiten. Para el nombre se exige el primer
token exacto `nexa` según
`measure.words`, que normaliza mayúsculas, acentos y puntuación. La frase
entera usa el mismo criterio del banco, incluida la escritura de 40 %.

- `run.json` contiene las versiones, parámetros y huellas en `protocol`, la
  huella de `nbest.jsonl`, los tiempos de carga e inferencia, p50/p95/p99 de
  CPU y reloj, el máximo RSS y muestras de memoria GPU del proceso. La
  latencia incluye la instrumentación y decodificación de alternativas.
  Las muestras de GPU pueden omitir el pico real.
- Cada fila de `nbest.jsonl` vincula el protocolo, la fila nativa, el WAV,
  los límites y el PCM mediante SHA-256. `row_sha256` cubre la fila salvo ese
  campo, con el JSON canónico de `fingerprint`. Cada ventana incluye la
  huella de sus parámetros efectivos y cada alternativa la de sus tokens.
- `result.parity` compara el texto final del worker con la primera lectura
  archivada, en forma literal y normalizada. También cuenta las coincidencias
  de las tres métricas con tolerancia absoluta de 0,000001. `asr_comparison`
  informa los cambios en WER, nombre, frase y latencia. Si cambia el primer
  texto, la comparación con el original mezcla efectos de la búsqueda y de la
  selección hipotética.
- `result.raw_oracle` considera los recortes con una única generación. No
  combina búsquedas de ventanas distintas. `aligned_oracle` exige además
  coincidencia de las palabras del primer candidato, el resultado del worker
  y la lectura nativa. La diferencia de cobertura importa cuando el worker
  descarta texto o se pierde paridad.
- Cada grupo informa casos, publicaciones y recortes evaluables. En
  `requests.topk`, para cada rango de 1 a 5, `first_name` y `first_phrase`
  usan exclusivamente el recorte 0 si es evaluable. Las tasas
  `_all` conservan todas las solicitudes en el denominador, incluidas las
  perdidas y las que no tienen oráculo. `any_clip_name` cuenta cada caso
  una vez si aparece en cualquiera de sus recortes evaluables.
- En `unnamed_controls` la aparición de Nexa inicial es espuria. En
  `named_nonorders` el nombre pertenece a la frase y no implica una orden.
  Las tasas condicionales quedan en `null` cuando faltan controles evaluables.
  Este ensayo no mide acciones accidentales ni acredita seguridad.
- `gap` mide el puntaje CT2 del primer candidato menos el de la alternativa.
  `runner_up_gap` usa el segundo puesto aunque repita el mismo texto.
  `name_margin` resta el mejor puntaje sin nombre al mejor con nombre y queda
  en `null` si falta un grupo. Los campos `lower_rank_*_gap` resumen solo los
  aciertos que aparecen por primera vez en los puestos 2 a 5. Los márgenes
  no son probabilidades. `avg_logprob` usa la fórmula de Faster Whisper con
  longitud de la secuencia original, incluidos los tokens de tiempo.

Una medición completa puede diagnosticar una referencia bloqueada. El campo
`protocol.native.state` conserva ese estado. El proceso devuelve 2 ante
errores y solo debe interpretarse una carpeta con `state=complete`.
Ningún resultado de este ensayo habilita promoción o control doméstico.
