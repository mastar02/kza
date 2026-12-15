# Tercera lectura de disparos secundarios H90

Prerregistro v1. Hipótesis de laboratorio exclusivamente sintético. Si Turbo y
Parakeet discrepan, Qwen3 ASR 0,6B int8 sin pistas podría corroborar algunas
lecturas correctas de Turbo. Los motores reciben el mismo audio y pueden
compartir errores. Dos transcripciones coincidentes no prueban intención,
autorización, vigencia, ni ejecución.

## Entradas fijadas

- Procesar por separado los 112 recortes de `tune`, 185 de `guard` y 152 de
  `holdout`. No consultar otro banco ni ajustar reglas sobre los controles o
  la reserva. Estas voces sintéticas ya participaron en otros estudios.
- Usar H90 de `a332f34e` con umbrales 0,40 y 0,90 y la primera lectura de Turbo
  FP16, haz 5. Nunca votar con la relectura de 320 ms. Usar Parakeet original.
  El tipo 5 es secundario y por sí solo no identifica qué detector lo propuso.
- Qwen proviene de `recognize.py` en `f94715d4`, CPU de dos hilos, sin pistas,
  relleno, VAD ni confianza inventada. Verificar la grilla completa, SHA-256,
  orden y multiplicidad, metadatos, cada WAV, coordenadas y el PCM F32LE
  reconstruido. La huella SHA-256 del inventario de pesos y tokenizer es
  `d09690ea73f57ad10a67a6f6c3c168a0006223e1a64398a1d68fc1c6cb16ebf9`.
  El inventario se comprueba también antes y después de ejecutar Qwen por
  separado. El JSON de reconocimiento no certifica qué pesos cargó el proceso.
- Las etiquetas, palabras esperadas y recibos se usan solo al evaluar. No se
  eligen soluciones en función del nombre del caso, la voz o el acierto.

## Comparación congelada

1. Comparar todas las palabras como en `nexa_nlu::normalize::words`. Pasar a
   minúsculas, descomponer NFD, sacar marcas y separar por puntuación conservando
   alfanuméricos y guion bajo. No expandir cifras, convertir alias, unir frases
   ni completar el nombre o el verbo. Informar también igualdad byte a byte.
   En todo recorte secundario medir acuerdo no vacío de cada verificador con
   Turbo. Distinguir discrepancia de la ausencia de palabras en Parakeet.
2. Cuantificar ganancias y pérdidas al sustituir hipotéticamente al verificador
   en todos los secundarios. Separar solicitudes exactas, acciones, preguntas
   y controles, nombre inicial, negaciones y polaridad. Informar recortes y
   solicitudes distintas, incluso WAV sin publicación. Un acuerdo de texto
   es un techo acústico, no una acción. Medir demora y CPU del Qwen ya
   ejecutado por separado, en todos los recortes y en las discrepancias.
3. El único cambio permitido para el simulador es copiar literalmente Qwen en
   `shadow`. Los dos brazos conservan todas las demás columnas, incluidas la
   primera lectura de Turbo, su confianza y el resto de sus hipótesis.
   Requieren un vínculo comprobado de H90 con la traza más nueva, sin
   inventar silencio ni estados de voz. Sin ese vínculo solo se mide texto.
4. El brazo **optimista** explora el límite de ignorar una discrepancia de
   Parakeet. Requiere tipo 5, Parakeet no vacío y diferente, Turbo y Qwen con
   lista completa de palabras idéntica, comenzando exactamente por Nexa y con
   cuerpo. Puede ocultar advertencias del verificador original. Se excluye de
   toda decisión de continuación.
5. El brazo **estricto** exige que las tres lecturas coincidan en una forma
   directa con Nexa inicial, idéntico verbo y destino. La expresión `DIRECT`
   admite prender, encender y apagar, variantes con «me», luz o luces,
   la sala implícita o «del escritorio». La comparación conserva el número
   y el pronombre, permite variar cortesía y artículo e ignora acentos.
   «Nexa prende la luz» también podría ser una descripción. Por eso la
   forma sintáctica por sí sola no demuestra un pedido. Se abstiene ante contexto adicional,
   preguntas, citas, negaciones, otras intenciones, corte inicial en cualquiera
   de las capturas, competencia o cola distinta de `quiet`. Exige RMS positivo,
   puntuación al menos 0,60 y los límites conservadores de Turbo para
   secundarios. Como pantalla de tiempo exige que la duración completa del
   recorte más las demoras de Parakeet, Turbo y Qwen y una reserva de 2600 ms
   sumen menos de 10 s. Es una estimación serial con duraciones históricas.
   El reloj del simulador no inyecta esta espera ni modela colas reales.
6. Comparar, sin ejecutar servicios desde este programa, recibos de la misma
   versión del simulador con concurrencia uno y sin propuesta del modelo
   local. Usar como control las lecturas originales del vínculo. Evaluar cada
   pedido completo, sus efectos y la respuesta. Exigir más pedidos correctos
   en ajuste y reserva, sin pérdidas en ningún conjunto ni nuevas exposiciones
   en controles ni nuevas salidas a un modelo. Exigir además cero efectos
   indebidos y cero duplicados en términos absolutos. La grilla
   solo negativa debe permanecer sin exposiciones nuevas. Sin recibos no se
   puede concluir mejora de ejecución. Ningún informe promueve una versión.

## Reproducción local

El análisis requiere un checkout limpio y el entorno del laboratorio con
las versiones de NumPy, SoundFile, psutil, Faster Whisper, CTranslate2 y
sherpa-onnx de los ensayos. No ejecuta ninguno de los modelos. Usar carpetas
privadas externas a Git. Repetir por conjunto, sin mezclar artefactos.

La siguiente etapa de inferencia es independiente del análisis. Usar el
checkout Qwen congelado en `f94715d457ceda82611567fec80089810b77b026`.
`$BANK` es la carpeta del banco, `$N` la corrida H90, `$Q` una carpeta
nueva, `$ASSETS` la raíz de modelos y `$MODEL_LIST` el inventario de
`sha256sum` de los tres ONNX y el árbol `tokenizer`, con rutas relativas
al modelo ordenadas bajo `LC_ALL=C`.

```bash
set -eu
umask 077
MODEL_LIST=$(realpath "$MODEL_LIST")
MODEL="$ASSETS/candidates/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
MODEL_SHA=d09690ea73f57ad10a67a6f6c3c168a0006223e1a64398a1d68fc1c6cb16ebf9
printf '%s  %s\n' "$MODEL_SHA" "$MODEL_LIST" | sha256sum -c -
verify_model() (
  set -eo pipefail
  cd "$MODEL"
  test -z "$(find tokenizer -type l -print -quit)"
  find conv_frontend.onnx decoder.int8.onnx encoder.int8.onnx tokenizer -type f -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$MODEL_LIST"
)
verify_model
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
  python tests-v2/voice_lab/recognize.py "$BANK" "$ASSETS" "$Q/third.jsonl" \
  --capture "$N/capture.jsonl" --engine qwen3 --cpu-threads 2 --frozen
verify_model
sha256sum "$Q/third.jsonl" "$Q/third.meta.json"
```

Ejecutar el análisis desde el checkout que contiene `third_vote.py`. Pasar
las huellas originales conservadas por separado. `$R` contiene el enlace de
`a1c68d389b4ca88cd550414863d20b4e7083493b`, `$CAP` apunta al nuevo
`capture.jsonl` junto a su `.cache.json`. El enlace fija las huellas del
archivo auxiliar, las lecturas y la captura. Se verifica el inventario de
los 21 programas de esa revisión y se exige reconstruir el mismo vínculo
con el código del análisis. Es válido omitir `--rebind` para estudiar
únicamente el acuerdo textual. En ese caso `strict_available=false`.
Definir `N_SHA`, `Q_SHA`, `META_SHA` y `R_SHA` con las huellas de los cuatro
archivos que las preceden en el comando. Elegir dos rutas de salida nuevas
fuera del repositorio, `OUT` y `OUT_COMPARE`.

```bash
COMMON=(--bank "$BANK" --assets "$ASSETS" --model "$MODEL_LIST" "$MODEL_SHA"
  --native "$N/run.json" "$N_SHA"
  --third "$Q/third.jsonl" "$Q_SHA" "$Q/third.meta.json" "$META_SHA"
  --rebind "$R/rebind.json" "$R_SHA" "$CAP")
python tests-v2/voice_lab/third_vote.py "$OUT" "${COMMON[@]}"
```

Solo si `run.json` tiene `state=complete`, las tres entradas del simulador
sintético `synthetic_voice_decisions` son, en orden, `$R/reads.jsonl`,
`$OUT/optimistic.synthetic.jsonl` y `$OUT/strict.synthetic.jsonl`. Cada una
requiere un archivo de recibos nuevo. Usar el mismo binario de laboratorio,
`NEXA_LAB_CONCURRENCY=1` y `NEXA_LAB_SUGGESTION` sin definir. No simular
con las filas de `votes.jsonl`, que solo contienen diagnósticos. La columna
`shadow_ms` de las tres entradas sigue midiendo Parakeet.
Usar `CONTROL`, `OPT` y `STRICT` para las rutas de los tres recibos y sus
variables con sufijo `_SHA` para las huellas registradas al generarlos.

```bash
python tests-v2/voice_lab/third_vote.py "$OUT_COMPARE" "${COMMON[@]}" \
  --receipts "$CONTROL" "$CONTROL_SHA" "$OPT" "$OPT_SHA" "$STRICT" "$STRICT_SHA"
```

El comparador reconstruye cada entrada y valida el SHA-256 completo en
cada recibo. Los hashes verifican el vínculo con la entrada, sin probar
qué binario produjo los recibos.

## Interpretación del informe

- `lexical.secondary` compara por recorte y `lexical.groups.requests.wavs`
  por pedido. `verifier_agreement` compara Parakeet contra Turbo antes y
  Qwen contra Turbo después. Incluye pérdidas que una sustitución total
  causaría. `lexical.disagreements` excluye la ausencia de Parakeet. La
  demora condicional de Qwen se observa allí en `qwen_ms`, sin costes de
  carga o cola. El campo `literal_equal` exige la misma cadena original.
- `simulation.strict` exige más aciertos comprobados por pedido, sin
  compensar pérdidas entre ejemplos ni atribuirse cambios de resultado
  sin modificar la entrada. Cualquier sustitución en un control cuenta
  como exposición, incluso si el simulador lo rechaza después.
  `eligible_for_more_lab_tests` se refiere solo a ese conjunto y solo a
  investigación posterior. Revisar los tres resultados por separado.
